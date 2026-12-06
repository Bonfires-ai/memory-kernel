"""The changes service: what the kernel does with chat messages and the bonfire's action catalogue.

Examining takes messages as they were said. The turn reader names the actions a message states, candidates are drawn from
the whole text (the reader's spans are dirty), and the judge is asked once per action found. The result is stored as a
``waiting`` change (with what it still needs) or an ``ignored`` one (with why). Examining never records anything:
recording is a person's decision.

Proposing is the other way in: a chat agent asks for a change and names the messages it rests on. The kernel does not trust
the agent: ``proposal.check_proposal`` checks it word for word against those messages, the judge is asked once whether they
state it and whether each proposed record is the one meant, and only a clean proposal from an organiser is recorded at once;
anything else waits for a person or is refused with a reason code. A person then ``resolve``s a waiting change (records
it, or dismisses it) or ``revoke``s a recorded one.

``judge.judge`` and every store method block, so each runs through ``asyncio.to_thread``. A message whose reading fails
writes nothing at all, and one whose judging fails writes no reading (only the ``edited_after`` marks, which come first); it
is reported back and the other messages go on. Nothing here logs: a message's text, names and an exception's text stay out
of the logs, and an error here carries a reason code only.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace

from memory_kernel.changes.candidates import cited_candidates, slot_candidates
from memory_kernel.changes.declare import NO_QUESTIONS, SPEAKER, STATED, ActionSpec
from memory_kernel.changes.find import Found, found_actions, reply_of
from memory_kernel.changes.fold import picture
from memory_kernel.changes.judge import Judge, JudgeFailed, NoQuestions, Verdict, examine_wire, proposal_wire
from memory_kernel.changes.model import (
    Binding,
    Candidate,
    Change,
    Need,
    Person,
    Record,
    Source,
    overheard_id,
    proposal_id,
    sentence,
)
from memory_kernel.changes.proposal import (
    MISSING_SLOT,
    NO_SOURCES,
    NOT_A_CHOICE,
    NOT_IN_MESSAGES,
    NOT_RECORDED,
    NOT_WAITING,
    STILL_NEEDS,
    UNKNOWN_ACTION,
    UNKNOWN_DECISION,
    UNKNOWN_RECORD,
    UNKNOWN_SLOT,
    NotAllowed,
    Plan,
    Refused,
    Unknown,
    answered,
    check_proposal,
    confirmed,
    iso_day,
    needs_speaker,
    proposal_change,
    proposal_values,
    proposed_of,
    speaker_binding,
)
from memory_kernel.changes.standing import (
    Search,
    covering,
    reread,
    resent,
    search,
    stored_text,
    takeover_sources,
)
from memory_kernel.changes.store import ChangeStore, effect_text


def _bindings(
    spec: ActionSpec, found: Found, source: Source, options: Mapping[str, list[Candidate]], verdict: Verdict
) -> tuple[Binding, ...]:
    """One binding per slot: the judge's accepted candidate for a record or choices slot, the reader's words for a date
    or text slot. Whatever is not decided stays unbound, with the candidates kept."""
    out = []
    for slot, fill in spec.slots.items():
        if fill.kind in ("record", "choices"):
            chosen = verdict.slots.get(slot)
            candidates = tuple(options.get(slot, ()))
            if chosen is None:
                out.append(Binding(slot, fill.kind, None, None, False, None, candidates))
            else:
                out.append(Binding(slot, fill.kind, chosen.name, chosen.record_id, chosen.new, None, candidates))
        else:
            span = found.spans.get(slot, "").strip() or None
            day = iso_day(span, source.at) if span and fill.kind == "date" else None
            out.append(Binding(slot, fill.kind, span, None, False, day, ()))
    return tuple(out)


def _nothing_for_a_slot(spec: ActionSpec, found: Found, options: Mapping[str, Sequence[Candidate]]) -> bool:
    """Whether the message gives no slot of the action anything: no candidate (a known record, a new name, a choices
    value) and none of the reader's own words. "Please record that" raises an action whose wordings use "record" and
    says nothing a person could choose from. An action with no slots is never such a reading."""
    return bool(spec.slots) and not any(options.get(s) or found.spans.get(s, "").strip() for s in spec.slots)


def _needs(spec: ActionSpec, bindings: Sequence[Binding], verdict: Verdict) -> tuple[Need, ...]:
    """What a waiting change still lacks, in slot order, then the speaker, then a second look."""
    needs = []
    for binding in bindings:
        if binding.fill in ("record", "choices"):
            if binding.value is None and binding.slot not in spec.optional:
                needs.append(Need("choose", binding.slot))
            elif binding.new:
                needs.append(Need("new_name", binding.slot))
        elif binding.value is None and binding.slot not in spec.optional:
            needs.append(Need("value", binding.slot))
    if needs_speaker(spec) and not any(b.slot == SPEAKER for b in bindings):
        needs.append(Need("speaker", SPEAKER))
    if verdict.stated is None:
        needs.append(Need("second_look", None))
    return tuple(needs)


def _change(
    spec: ActionSpec,
    found: Found,
    source: Source,
    options: Mapping[str, list[Candidate]],
    verdict: Verdict,
    records: Sequence[Record],
    now: str,
) -> Change:
    bindings = _bindings(spec, found, source, options, verdict)
    speaker = speaker_binding(spec, [source], records)
    if speaker:
        bindings = (*bindings, speaker)
    ignored = verdict.stated not in (None, STATED)
    return Change(
        id=overheard_id(spec.name, source.key),
        action=spec.name,
        status="ignored" if ignored else "waiting",
        origin=("overheard",),
        needs=() if ignored else _needs(spec, bindings, verdict),
        bindings=bindings,
        sources=(source,),
        sentence=sentence(spec, bindings),
        matched=found.matched,
        reason=verdict.stated if ignored else None,
        receipt=verdict.receipt,
        asked_by=None,
        resolved_by=None,
        revoked_by=None,
        said_at=source.at,
        created_at=now,
        resolved_at=None,
        revoked_at=None,
        edited_after=False,
        effect=effect_text(
            spec
        ),  # kept from the start, so a change of an action that is later retired can still be recorded
    )


__all__ = [
    "MISSING_SLOT",
    "NOT_A_CHOICE",
    "NOT_IN_MESSAGES",
    "NOT_RECORDED",
    "NOT_WAITING",
    "NO_QUESTIONS",
    "NO_SOURCES",
    "STILL_NEEDS",
    "UNKNOWN_ACTION",
    "UNKNOWN_DECISION",
    "UNKNOWN_RECORD",
    "UNKNOWN_SLOT",
    "Changes",
    "NotAllowed",
    "Refused",
    "Unknown",
]


class Changes:
    """Examines chat messages into changes. ``read`` is the turn reader (a message to its plan), ``actions`` the bonfire's
    action catalogue as it is now, ``now`` the clock, ``lock`` the bonfire's lock (its own when not given)."""

    def __init__(
        self,
        store: ChangeStore,
        read: Callable[[Source], Awaitable[dict]],
        judge: Judge,
        actions: Callable[[], Mapping[str, ActionSpec]],
        now: Callable[[], str],
        lock: asyncio.Lock | None = None,
    ) -> None:
        self._store = store
        self._read = read
        self._judge = judge
        self._actions = actions
        self._now = now
        # Every operation that decides from the store and then writes holds this lock from its first read to its last write,
        # so what it read is still true when it writes. Changes that share one bonfire share one lock (the store has no
        # conditional write, so two locks over one bonfire are not safe).
        self._lock = lock or asyncio.Lock()

    async def examine(self, messages: Sequence[Source], dry_run: bool = False) -> tuple[list[Change], list[str]]:
        """The changes the messages state, and the ids of the messages that could not be examined (the reader, the judge
        or the store failed). A judge failure writes no reading of its message (its marks are written first and stay); a
        store failure leaves what was already written and returns only that. With ``dry_run`` nothing is written for any
        message. The lock is held for one message at a time, so other calls run between the messages of a batch."""
        changes: list[Change] = []
        unexamined: list[str] = []
        for source in messages:
            try:
                plan = await self._read(source)
            except Exception:
                unexamined.append(source.message_id)
                continue
            try:
                async with self._lock:
                    await self._examine_message(source, plan, dry_run, changes)
            except Exception:  # the judge, the store driver: whatever it is, this message is reported, the rest go on
                unexamined.append(source.message_id)
        return changes, unexamined

    async def _examine_message(self, source: Source, plan: dict, dry_run: bool, out: list[Change]) -> None:
        """One message, in this order. MARK: every stored change that cites it with another text is marked
        ``edited_after``, whatever its origin and status (the message's own overheard change included), and the marks
        are written before the judge is asked, so a judge failure cannot lose them. Then, per action the message names
        with something for at least one of its slots (``_nothing_for_a_slot``; any other is skipped unjudged): a
        change at the overheard id that is not the message's own overheard one still waiting or ignored (asked for,
        recorded, dismissed, revoked), or that holds this very text, is kept; otherwise judge, and list nothing when the
        reading is waiting and a live change of another id already says it (``standing.covering``). The readings are
        written after all judging; a rewritten row is unmarked, as it was read from the text as it is now."""
        specs = self._actions()
        records = await asyncio.to_thread(self._store.records)
        held = await self._marked(source, dry_run)
        steps: list[tuple[Change, bool]] = []
        for found in found_actions(plan, specs):
            spec = specs[found.action]
            own = next((c for c in held if c.id == overheard_id(spec.name, source.key)), None)
            if own is not None and not (_fresh_overheard(own, source) and stored_text(own, source.key) != source.text):
                steps.append((own, False))  # kept as it is (its mark, if any, is already written)
                continue
            made = await self._judged(spec, found, source, records)
            if made is None:
                continue  # an action's word and nothing for any slot: no reading; a stale row stays marked
            if made.status == "waiting" and covering(made, [c for c in held if c.id != made.id]):
                continue  # a live change over this message already says it: nothing new; a stale row stays marked
            steps.append((made, True))
        for change, write in steps:
            if write and not dry_run:
                await asyncio.to_thread(self._store.replace, change.id, change)
            out.append(change)

    async def _marked(self, source: Source, dry_run: bool = False) -> list[Change]:
        """The MARK step of examining and proposing: the stored changes that cite ``source``, every one holding another
        text for it marked ``edited_after`` (any origin, any status) and the mark written now, unless ``dry_run``."""
        held: list[Change] = []
        for change in await asyncio.to_thread(self._store.by_message, source.key):
            if not change.edited_after and stored_text(change, source.key) != source.text:
                change = replace(change, edited_after=True)
                if not dry_run:
                    await asyncio.to_thread(self._store.replace, change.id, change)
            held.append(change)
        return held

    async def _judged(self, spec: ActionSpec, found: Found, source: Source, records: Sequence[Record]) -> Change | None:
        """The message's reading for one action it names, or None, with no judge call, when the message has nothing for
        any of the action's slots."""
        options = await asyncio.to_thread(slot_candidates, spec, source.text, records)
        if _nothing_for_a_slot(spec, found, options):
            return None
        if spec.questions is None:  # its catalogue declares no questions: the message is reported, nothing is paid
            raise NoQuestions(spec.name)
        verdict = await asyncio.to_thread(self._judge.judge, examine_wire(spec, source, options, found.spans))
        return _change(spec, found, source, options, verdict, records, self._now())

    # -- proposing ----------------------------------------------------------------------------------------------------

    async def propose(
        self,
        action: str,
        slots: Mapping[str, Mapping[str, str]],
        sources: Sequence[Source],
        asked_by: Person | None,
        organiser: bool,
    ) -> tuple[str, Change | None, str | None]:
        """``(outcome, change, reason)``: ``recorded``, ``waiting`` (the change, with what it needs) or ``refused`` (no
        change, the reason code). First, before any check, every change citing a sent message with another text is marked
        ``edited_after``, so the marks are written before the judge is asked, and a refusal keeps them. See ``standing`` for what a change that already says the
        same does: a recorded one, or a waiting one asked for by someone when the caller is no organiser, is returned
        without a judge call while it holds the texts sent; any other is judged over the texts sent and taken over (an
        edited recorded one is rewritten when the judge confirms it, never demoted). Nothing is recorded without a judge
        call made in this call. The whole call holds the lock: what it finds is still true when it writes."""
        async with self._lock:
            return await self._proposed(action, slots, sources, asked_by, organiser)

    async def _proposed(
        self,
        action: str,
        slots: Mapping[str, Mapping[str, str]],
        sources: Sequence[Source],
        asked_by: Person | None,
        organiser: bool,
    ) -> tuple[str, Change | None, str | None]:
        for source in sources:  # first: a message's text changed whatever is asked of it
            await self._marked(source)
        spec = self._actions().get(action)
        if spec is None:
            return "refused", None, UNKNOWN_ACTION
        if spec.questions is None:  # its catalogue declares no questions: not judged, so never recorded
            return "refused", None, NO_QUESTIONS
        records = await asyncio.to_thread(self._store.records)
        try:
            bindings = check_proposal(spec, slots, sources, records)
        except Refused as refusal:
            return "refused", None, str(refusal.args[0])
        values = proposal_values(spec, bindings, sources, records)
        found = await self._search(action, sources, values, organiser)
        if found.answer is not None:
            return found.answer.status, found.answer, None
        target = found.target
        judged = takeover_sources(target, sources)
        proposed = proposed_of(bindings)
        others = await asyncio.to_thread(cited_candidates, spec, judged, records, proposed)
        given = {b.slot: b.value for b in bindings if b.value}
        question = proposal_wire(spec, sentence(spec, bindings), judged, proposed, others, given)
        try:
            verdict: Verdict | None = await asyncio.to_thread(self._judge.judge, question)
        except JudgeFailed:
            verdict = None
        if verdict is not None and verdict.stated not in (None, STATED):
            return "refused", None, verdict.stated  # an edited target keeps the mark and its status
        # an edited target the judge confirms over the texts sent is current again (``standing.reread``, ``resent``)
        fresh = found.edited and confirmed(verdict, proposed)
        if target is not None and target.status == "recorded":  # edited: a recorded change is never demoted
            if verdict is not None and fresh:
                change = reread(target, judged, verdict, sources)
                await asyncio.to_thread(self._store.replace, change.id, change)
                return change.status, change, None
            target = found.spare  # not confirmed: the proposal waits beside the marked recorded change
        bindings = tuple(replace(b, candidates=question.options.get(b.slot, ())) for b in bindings)
        change = proposal_change(
            spec,
            bindings,
            proposed,
            verdict,
            judged,
            asked_by,
            organiser,
            records,
            self._now(),
            target,
            target.id if target else await self._free_id(action, sources, values),
        )
        if fresh and target is not None:
            change = replace(change, edited_after=not resent(target, sources))
        await asyncio.to_thread(self._store.replace, change.id, change)
        return change.status, change, None

    async def _search(
        self, action: str, sources: Sequence[Source], values: Mapping[str, str], organiser: bool
    ) -> Search:
        found: dict[str, Change] = {}
        for source in sources:  # read after the marks were written (``_proposed``), so every row holds its mark
            for change in await asyncio.to_thread(self._store.by_message, source.key):
                found.setdefault(change.id, change)
        return search(list(found.values()), action, values, organiser, sources)

    async def _free_id(self, action: str, sources: Sequence[Source], values: Mapping[str, str]) -> str:
        """The first id of this proposal that no change holds: a dismissed, revoked or rebound change stays as it is."""
        keys = [s.key for s in sources]
        again = 0
        while await asyncio.to_thread(self._store.get, new_id := proposal_id(action, keys, values, again)):
            again += 1
        return new_id

    # -- resolving ----------------------------------------------------------------------------------------------------

    async def resolve(
        self, change_id: str, decision: str, by: Person, slots: Mapping[str, Mapping[str, str]]
    ) -> Change:
        """Record or dismiss a waiting change. Recording needs every need answered by ``slots`` (and takes a ``value``
        for a text or date slot as its correction, ``proposal.answered``); nothing is written unless all are good
        (``NotAllowed("still_needs:<slot>")`` for the first need that is not answered, ``Refused`` for an answer that is
        no good or a slot the action lacks). ``Unknown`` for an id nobody has, ``NotAllowed("not_waiting")`` for a
        change that is not waiting."""
        if decision not in ("record", "dismiss"):
            raise ValueError(UNKNOWN_DECISION)
        async with self._lock:
            change = await self._get(change_id)
            if change.status != "waiting":
                raise NotAllowed(NOT_WAITING)
            now = self._now()
            if decision == "dismiss":
                done = replace(change, status="dismissed", resolved_by=by, resolved_at=now)
                await asyncio.to_thread(self._store.replace, change.id, done)
                return done
            spec = self._actions().get(change.action)
            records = await asyncio.to_thread(self._store.records)
            plan = answered(change, spec, slots, records)
            done = replace(change, status="recorded", needs=(), resolved_by=by, resolved_at=now)
            if spec is not None:
                bindings = await self._written_records(plan)
                done = replace(done, bindings=bindings, sentence=sentence(spec, bindings), effect=effect_text(spec))
            await asyncio.to_thread(self._store.replace, change.id, done)
            return done

    async def _written_records(self, plan: Plan) -> tuple[Binding, ...]:
        """Create the records, add the aliases, list the speaker: the bindings with their new records' ids."""
        rows = [*plan.creates.values(), *plan.updates]
        saved = await asyncio.to_thread(self._store.put_records, rows) if rows else []
        bindings = dict(plan.bindings)
        for slot, record in zip(plan.creates, saved[: len(plan.creates)], strict=True):
            bindings[slot] = replace(bindings[slot], record_id=record.id, new=False)
        for record_id, alias in plan.aliases:
            await asyncio.to_thread(self._store.add_alias, record_id, alias)
        return tuple(bindings.values())

    async def revoke(self, change_id: str, by: Person) -> Change:
        """Take a recorded change back: it leaves the picture. ``NotAllowed("not_recorded")`` for any other."""
        async with self._lock:
            change = await self._get(change_id)
            if change.status != "recorded":
                raise NotAllowed(NOT_RECORDED)
            done = replace(change, status="revoked", revoked_by=by, revoked_at=self._now())
            await asyncio.to_thread(self._store.replace, change_id, done)
            return done

    async def _get(self, change_id: str) -> Change:
        change = await asyncio.to_thread(self._store.get, change_id)
        if change is None:
            raise Unknown(change_id)
        return change

    # -- reading ------------------------------------------------------------------------------------------------------

    async def listing(self, status: str | None, origin: str | None, since: str | None) -> list[Change]:
        return await asyncio.to_thread(self._store.listing, status, origin, since)

    async def picture(self) -> dict:
        """The records as the recorded changes leave them."""
        records = await asyncio.to_thread(self._store.records)
        changes = await asyncio.to_thread(self._store.listing, None, None, None)
        return picture(records, changes, self._actions())

    async def seed(self, records: Sequence[Record]) -> list[Record]:
        async with self._lock:
            return await asyncio.to_thread(self._store.put_records, records)

    async def reply(self, text: str) -> str | None:
        """``yes`` or ``no`` when the reader takes the text for a bare reply, else None (also when the reader fails). The
        judge is never asked."""
        try:
            plan = await self._read(Source("", "", "", "", text, self._now()))
        except Exception:  # whatever the reader does, a failed reading is no reply
            return None
        return reply_of(plan)


def _fresh_overheard(change: Change, source: Source) -> bool:
    """Whether ``change`` is the message's own overheard change, still waiting or ignored: one examining reads afresh."""
    return (
        change.origin == ("overheard",)
        and change.status in ("waiting", "ignored")
        and change.id == overheard_id(change.action, source.key)
    )
