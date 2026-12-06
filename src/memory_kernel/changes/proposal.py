"""What an agent's proposal must satisfy before the judge is asked: the closed reason codes, the checks of its slots
against the action and the messages, and the small pure helpers the service builds a change from.

The kernel does not trust the agent that proposes. A slot's value arrives as ``{"record": id}`` (a known record),
``{"new": name}`` (a name not on the list yet) or ``{"value": text}`` (a choices value, a text, a date span). Each is
checked here, and a refusal is a ``Refused`` whose only argument is a reason code, ``code`` or ``code:<slot>``: never a
message's text, a name or an exception's text. A text, a date and a new name must be a span of some source's text, on whole
words; the value that is kept is the source's own spelling of it (whitespace collapsed).

The speaker of an effect that stands on the speaker is a binding of its own (slot ``speaker``, a person record), made when
every source has one speaker and a person record lists that speaker, so a later confirming message by someone else never
changes who said it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date

from memory_kernel.changes.declare import SPEAKER, STATED, ActionSpec
from memory_kernel.changes.fold import latest_source
from memory_kernel.changes.judge import Verdict
from memory_kernel.changes.model import Binding, Candidate, Change, Need, Person, Record, Source, sentence
from memory_kernel.changes.store import effect_text, normal_name
from memory_kernel.knowledge.temporal_deixis import resolve_surface

UNKNOWN_ACTION = "unknown_action"
NO_SOURCES = "no_sources"
UNKNOWN_SLOT = "unknown_slot"
MISSING_SLOT = "missing_slot"
UNKNOWN_RECORD = "unknown_record"
NOT_A_CHOICE = "not_a_choice"
NOT_IN_MESSAGES = "not_in_messages"
#: what a ``NotAllowed`` carries
NOT_WAITING = "not_waiting"
NOT_RECORDED = "not_recorded"
STILL_NEEDS = "still_needs"
UNKNOWN_DECISION = "unknown_decision"

PERSON = "person"  # the kind of a record that is a person; the model fixes no name for it
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


class Refused(ValueError):
    """A proposal or an answer that cannot be taken: ``args[0]`` is the reason code (``code`` or ``code:<slot>``)."""


class NotAllowed(RuntimeError):
    """The change is not in the state the call needs (the route's 409): ``args[0]`` is ``not_waiting``,
    ``not_recorded`` or ``still_needs:<slot>``."""


class Unknown(LookupError):
    """No change has the id (the route's 404)."""


def coded(code: str, slot: str) -> str:
    return f"{code}:{slot}"


def latest(sources: Sequence[Source]) -> Source:
    """The source said last (by time, then the order given); sources are never empty where this is used."""
    found = latest_source(sources)
    if found is None:
        raise Refused(NO_SOURCES)
    return found


def words(text: str) -> str:
    """Text as it is compared: whitespace collapsed, case folded."""
    return " ".join(text.split()).casefold()


def iso_day(span: str, at: str) -> str | None:
    """``YYYY-MM-DD`` for a date slot's words: the words when they already are one, else what the temporal module
    resolves them to (a day only; a week or a month is no date), else None."""
    if _ISO_DAY.fullmatch(span):
        try:
            return date.fromisoformat(span).isoformat()
        except ValueError:
            return None
    resolved = resolve_surface(span, at)
    return resolved.value if resolved and resolved.grain == "day" else None


def _one(answer: object) -> tuple[str | None, str]:
    """The ``(key, value)`` of an answer that is a one-entry object of text; ``(None, "")`` for anything else."""
    if isinstance(answer, Mapping) and len(answer) == 1:
        [(key, value)] = answer.items()
        if isinstance(key, str) and isinstance(value, str):
            return key, value
    return None, ""


def span_in(value: str, sources: Sequence[Source]) -> tuple[str, Source] | None:
    """The source's own spelling of ``value`` and its source, when some source's text holds it as whole words (it may
    neither begin nor end inside a word; whitespace collapsed, case folded on both sides); the first source that does.
    When folding changes a text's length the stretch cannot be mapped back, and the value as given is kept."""
    parts = value.split()
    if not parts:
        return None
    pattern = re.compile(r"(?<!\w)" + r"\s+".join(re.escape(p.casefold()) for p in parts) + r"(?!\w)")
    for source in sources:
        folded = source.text.casefold()
        found = pattern.search(folded)
        if found:
            own = source.text[found.start() : found.end()] if len(folded) == len(source.text) else value
            return " ".join(own.split()), source
    return None


def known_record(records: Sequence[Record], kind: str | None, name: str) -> Record | None:
    """The record of ``kind`` whose name or an alias is ``name`` (case and whitespace aside)."""
    wanted = normal_name(name)
    return next(
        (r for r in records if r.kind == kind and wanted in {normal_name(n) for n in (r.name, *r.aliases)}), None
    )


def _spanned(slot: str, value: str, sources: Sequence[Source], typed: bool) -> tuple[str, Source]:
    """The text a value stands for and the source it is dated by. A ``typed`` value is a person's own words: it needs no
    span in the messages and is dated by the latest source."""
    if typed and value.strip():
        return " ".join(value.split()), latest(sources)
    found = span_in(value, sources)
    if found is None:
        raise Refused(coded(NOT_IN_MESSAGES, slot))
    return found


def _bound(slot: str, record: Record) -> Binding:
    return Binding(slot, "record", record.name, record.id, False, None, ())


def check_slot(
    slot: str,
    spec: ActionSpec,
    answer: object,
    sources: Sequence[Source],
    records: Sequence[Record],
    typed: bool = False,
) -> Binding:
    """The binding one slot's answer stands for, or a ``Refused``. ``typed``: a person gave it, so a text, a date or a
    new name need not be in the messages. A new name that already is a known record's name or alias binds that record."""
    fill = spec.slots[slot]
    key, value = _one(answer)
    if fill.kind == "record":
        if key == "record":
            for record in records:
                if record.id == value and record.kind == fill.record_kind:
                    return _bound(slot, record)
        if key == "new":
            name = _spanned(slot, value, sources, typed)[0]
            known = known_record(records, fill.record_kind, name)
            return _bound(slot, known) if known else Binding(slot, "record", name, None, True, None, ())
        raise Refused(coded(UNKNOWN_RECORD, slot))
    if key == "record":
        raise Refused(coded(UNKNOWN_RECORD, slot))
    if fill.kind == "choices":
        wanted = words(value)
        picked = next((c for c in fill.choices if key == "value" and words(c) == wanted), None)
        if picked is None:
            raise Refused(coded(NOT_A_CHOICE, slot))
        return Binding(slot, "choices", picked, None, False, None, ())
    if key != "value":
        raise Refused(coded(NOT_IN_MESSAGES, slot))
    text, source = _spanned(slot, value, sources, typed)
    return Binding(slot, fill.kind, text, None, False, iso_day(text, source.at) if fill.kind == "date" else None, ())


def check_proposal(
    spec: ActionSpec,
    slots: Mapping[str, Mapping[str, str]],
    sources: Sequence[Source],
    records: Sequence[Record],
) -> tuple[Binding, ...]:
    """One binding per slot of the action, in its order (an absent optional slot is unbound), or a ``Refused`` for the
    first thing wrong: the sources, every slot the action lacks, every required slot left out (in the action's order),
    then each slot's own value in the action's order. (An unknown action is the caller's refusal: there is no spec.)"""
    if not sources:
        raise Refused(NO_SOURCES)
    for slot in slots:
        if slot not in spec.slots:
            raise Refused(coded(UNKNOWN_SLOT, slot))
    for slot in spec.slots:
        if slot not in slots and slot not in spec.optional:
            raise Refused(coded(MISSING_SLOT, slot))
    return tuple(
        check_slot(slot, spec, slots[slot], sources, records)
        if slot in slots
        else Binding(slot, fill.kind, None, None, False, None, ())
        for slot, fill in spec.slots.items()
    )


def values_of(bindings: Sequence[Binding], closed_only: bool = False) -> dict[str, str]:
    """What each bound slot holds, normalised so that two readings of one fact compare equal: a record's id or
    ``new:<name>``, a choices value, ``text:<words>`` for a text or a date; a ``speaker`` binding is its person's id.
    With ``closed_only``, only the record and choices slots."""
    out: dict[str, str] = {}
    for b in bindings:
        if b.fill == "record":
            if b.record_id:
                out[b.slot] = b.record_id
            elif b.new and b.value:
                out[b.slot] = f"new:{words(b.value)}"
        elif b.fill == "choices":
            if b.value:
                out[b.slot] = b.value
        elif b.value and not closed_only:
            out[b.slot] = f"text:{words(b.value)}"
    return out


def proposed_of(bindings: Sequence[Binding]) -> dict[str, Candidate]:
    """The candidate each decided record or choices slot was proposed with."""
    closed = values_of(bindings, closed_only=True)
    return {b.slot: Candidate(b.record_id, b.value, b.new) for b in bindings if b.slot in closed and b.value}


def aligned(held: Mapping[str, str], values: Mapping[str, str]) -> dict[str, str]:
    """``held`` (a change's values) as it is compared with a proposal's ``values``: when the proposal could not tell its
    speaker, the speaker is not compared."""
    return dict(held) if SPEAKER in values else {k: v for k, v in held.items() if k != SPEAKER}


def proposal_values(
    spec: ActionSpec, bindings: Sequence[Binding], sources: Sequence[Source], records: Sequence[Record]
) -> dict[str, str]:
    """The normalised values of a proposal, with its speaker when the proposal can tell it."""
    out = values_of(bindings)
    speaker = speaker_binding(spec, sources, records)
    if speaker and speaker.record_id:
        out[SPEAKER] = speaker.record_id
    return out


def decided_agree(change: Change, values: Mapping[str, str]) -> bool:
    """Whether every record or choices slot ``change`` has decided holds the proposal's value too."""
    return all(
        values.get(slot) == value
        for slot, value in aligned(values_of(change.bindings, closed_only=True), values).items()
    )


# -- the speaker ------------------------------------------------------------------------------------------------------


def needs_speaker(spec: ActionSpec) -> bool:
    return bool(spec.effect and spec.effect.subject == SPEAKER)


def single_speaker(sources: Sequence[Source]) -> str | None:
    """The chat user id every source was said by; None when they were said by several people."""
    ids = {s.speaker_id for s in sources}
    return next(iter(ids)) if len(ids) == 1 else None


def speaker_binding(spec: ActionSpec, sources: Sequence[Source], records: Sequence[Record]) -> Binding | None:
    """The ``speaker`` binding when the effect stands on the speaker, every source has one speaker and a person record
    lists that speaker; otherwise None (and the change needs the speaker)."""
    user = single_speaker(sources)
    if not needs_speaker(spec) or user is None:
        return None
    person = next((r for r in records if r.kind == PERSON and user in r.chat_user_ids), None)
    return _bound(SPEAKER, person) if person else None


# -- proposing --------------------------------------------------------------------------------------------------------


def confirmed(verdict: Verdict | None, proposed: Mapping[str, Candidate]) -> bool:
    """Whether the judge called the messages stated and took every proposed record or choice for the one meant."""
    return (
        verdict is not None
        and verdict.stated == STATED
        and all(verdict.slots.get(slot) == c for slot, c in proposed.items())
    )


def proposal_change(
    spec: ActionSpec,
    bindings: tuple[Binding, ...],
    proposed: Mapping[str, Candidate],
    verdict: Verdict | None,
    sources: Sequence[Source],
    asked_by: Person | None,
    organiser: bool,
    records: Sequence[Record],
    now: str,
    heard: Change | None,
    change_id: str,
) -> Change:
    """The change a judged proposal stands for: recorded at once only when clean, from an organiser who is known, with no
    new name, an action that needs only the speaker's turn and a speaker already known; otherwise waiting."""
    speaker = speaker_binding(spec, sources, records)
    unmet = needs_speaker(spec) and speaker is None
    right = {slot for slot, c in proposed.items() if verdict is not None and verdict.slots.get(slot) == c}
    at_once = (
        confirmed(verdict, proposed)
        and organiser
        and asked_by is not None
        and not any(b.new for b in bindings)
        and spec.consent == "speaker_turn"
        and not unmet
    )
    needs: list[Need] = []
    if not at_once:
        for b in bindings:
            if verdict is not None and b.slot in proposed and b.slot not in right:
                needs.append(Need("choose", b.slot))
            elif b.new:
                needs.append(Need("new_name", b.slot))
        if unmet:
            needs.append(Need("speaker", SPEAKER))
        if verdict is None or verdict.stated is None:
            needs.append(Need("second_look", None))
        needs.append(Need("yes", None))
    if speaker:
        bindings = (*bindings, speaker)
    return Change(
        id=change_id,
        action=spec.name,
        status="recorded" if at_once else "waiting",
        origin=tuple(dict.fromkeys((*(heard.origin if heard else ()), "requested"))),  # type: ignore[arg-type]
        needs=tuple(needs),
        bindings=bindings,
        sources=tuple(sources),
        sentence=sentence(spec, bindings),
        matched=heard.matched if heard else None,
        reason=None,
        receipt=verdict.receipt if verdict else None,
        asked_by=heard.asked_by if heard and heard.asked_by else asked_by,  # whoever asked first stays the asker
        resolved_by=asked_by if at_once else None,
        revoked_by=None,
        said_at=latest(sources).at,
        created_at=heard.created_at if heard else now,
        resolved_at=now if at_once else None,
        revoked_at=None,
        edited_after=heard.edited_after if heard else False,  # a take-over never clears the mark
        effect=effect_text(spec),
    )


# -- resolving --------------------------------------------------------------------------------------------------------


@dataclass
class Plan:
    """What recording a change writes, worked out and checked before anything is written."""

    bindings: dict[str, Binding]
    creates: dict[str, Record] = field(default_factory=dict)  # slot -> a new record (no id yet) to create and bind
    updates: list[Record] = field(
        default_factory=list
    )  # records that already exist, to write with a chat user id added
    aliases: list[tuple[str, str]] = field(default_factory=list)  # (record id, alias)


def answered(
    change: Change, spec: ActionSpec | None, slots: Mapping[str, Mapping[str, str]], records: Sequence[Record]
) -> Plan:
    """Check ``slots`` against the action, then every need, then the corrections (``_corrected``), and say what recording
    writes; raises before anything is written. An action no longer in the catalogue (or one that lost the slot) has
    nothing to check an answer against: a need on such a slot is never answered, and no other answer is read."""
    plan = Plan({b.slot: b for b in change.bindings})
    needed = {need.slot for need in change.needs}
    for slot in slots if spec is not None else ():
        if slot not in needed and slot not in spec.slots and not (slot == SPEAKER and needs_speaker(spec)):
            raise Refused(coded(UNKNOWN_SLOT, slot))  # a slot the change needs is the need's to refuse (below)
    for need in change.needs:
        if need.slot is None:
            continue  # ``second_look`` and ``yes``: the call itself answers them
        answer = slots.get(need.slot)
        if (
            spec is None
            or (need.kind != "speaker" and need.slot not in spec.slots)
            or not isinstance(answer, Mapping)
            or not any(str(v).strip() for v in answer.values())
        ):
            raise NotAllowed(coded(STILL_NEEDS, need.slot))
        if need.kind == "speaker":
            _speaker_answer(plan, change, answer, records)
            continue
        binding = check_slot(need.slot, spec, answer, change.sources, records, typed=True)
        old = plan.bindings[need.slot]
        if binding.new:
            plan.creates[need.slot] = Record("", spec.slots[need.slot].record_kind or "", binding.value or "", (), ())
        elif need.kind == "new_name" and binding.record_id and old.value and _one(answer)[0] == "record":
            plan.aliases.append((binding.record_id, old.value))
        plan.bindings[need.slot] = replace(binding, candidates=old.candidates)
    if spec is not None:
        _corrected(plan, change, spec, {s: a for s, a in slots.items() if s not in needed}, records)
    return plan


#: the answer forms a record or choices slot takes: with no need on the slot such an answer is not read (a judged choice
#: is not what resolving corrects)
_JUDGED = {("record", "record"), ("record", "new"), ("choices", "value")}


def _corrected(
    plan: Plan, change: Change, spec: ActionSpec, slots: Mapping[str, Mapping[str, str]], records: Sequence[Record]
) -> None:
    """The answers for slots with no need (``slots`` holds only those, each a slot of the action): a ``{"value"}`` for a
    text or a date slot replaces its value, checked as a need's answer is (a person's words: trimmed, no span needed; a
    blank one is no answer and the value stays); a record or choices slot's own form is not read; any other form is
    refused as ``check_slot`` refuses it."""
    for slot, answer in slots.items():
        kind = "record" if slot == SPEAKER else spec.slots[slot].kind
        key, value = _one(answer)
        if (kind, key) in _JUDGED:
            continue
        if kind == "record":
            raise Refused(coded(UNKNOWN_RECORD, slot))  # a value for a record slot (``check_slot``'s refusal too)
        if key == "value" and not value.strip():
            continue
        binding = check_slot(slot, spec, answer, change.sources, records, typed=True)
        old = plan.bindings.get(slot)
        plan.bindings[slot] = replace(binding, candidates=old.candidates) if old else binding


def _speaker_answer(plan: Plan, change: Change, answer: Mapping[str, str], records: Sequence[Record]) -> None:
    """The speaker need: a person record (or a new person's name). The record gains the chat user id only when every
    source has the same speaker; with several speakers nothing is written onto it."""
    user = single_speaker(change.sources)
    key, value = _one(answer)
    if key == "record":
        person = next((r for r in records if r.id == value and r.kind == PERSON), None)
        if person is None:
            raise Refused(coded(UNKNOWN_RECORD, SPEAKER))
    elif key == "new":
        person = known_record(records, PERSON, value)
    else:
        raise Refused(coded(UNKNOWN_RECORD, SPEAKER))
    listed = any(user in r.chat_user_ids for r in records if r.kind == PERSON) if user else True
    if person is None:
        name = " ".join(value.split())
        plan.creates[SPEAKER] = Record("", PERSON, name, (), (user,) if user and not listed else ())
        plan.bindings[SPEAKER] = Binding(SPEAKER, "record", name, None, True, None, ())
        return
    if user and not listed:  # a chat user id sits on one person record at most
        plan.updates.append(replace(person, chat_user_ids=(*person.chat_user_ids, user)))
    plan.bindings[SPEAKER] = _bound(SPEAKER, person)
