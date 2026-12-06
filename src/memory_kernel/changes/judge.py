"""The judge: one call to the decision model (jev) that says whether a message really states an action and which
candidate fills each slot.

The grammar finds an action cheaply but cannot tell "Zeta Labs will not sponsor ..." from "Zeta Labs will sponsor ...",
nor which known record a slot means. This module is the pure part of that call: the question documents ("wires"), the
acceptance rule and the reading of the answer. It sends through an injected ``send(wire) -> (answer, ms)`` and makes no
network call of its own, and it logs nothing: a wire holds the messages, so it never goes into an error or a log line.

**No sentence of a question is written here.** Every instruction and criterion comes from the action's ``Questions``
(its catalogue's ``judge`` object, see ``declare``); this module fixes only what is asked and how the answers combine:

- ``stated``, a jev ``choice``: what the speaker does with the candidate statement. The option ``stated`` is the yes.
- ``slot:<slot>``, a ``choice`` over the slot's **known** candidates (a known record, a listed value) and ``none``. Its
  option keys are ``c<i>``, ``<i>`` the candidate's place in the slot's whole candidate list.
- ``new:<slot>:<i>``, a jev ``noul`` (the probability that one statement is true) per **new name** of a record slot,
  the first ``MAX_NEW`` of them. The statement rests on the action's first wording: an action with no wording has no
  sentence to ask about, so its new names are not asked about and stay for a person to choose.

A slot is a known candidate the choice accepted; else, when the choice accepted ``none`` or was not asked, the new name
whose noul is accepted; else "none of them" when that is what every answer says; else undecided.

``examine_wire`` and ``proposal_wire`` return a ``Question``, the wire and its option order made together, and
``Judge.judge`` takes only that ``Question``, so a key is always mapped back through the order it was sent in.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from memory_kernel.changes.declare import PLACEHOLDER, STATED, ActionSpec, Questions
from memory_kernel.changes.model import Binding, Candidate, Source, sentence

MODEL = "typesafe/jev-1.13"
ACCEPT_P = 0.75
ACCEPT_MARGIN = 0.20
_EPS = 1e-9
MAX_NEW = 4  # the new names of one slot that are asked about
_NONE = "none"
_YES = "yes"  # the one key a noul's answer is kept under


class JudgeFailed(RuntimeError):
    """The call failed or its answer had no ``answers``. The message names only the exception's type."""


@dataclass(frozen=True)
class Verdict:
    """``stated``: the accepted reading of the message (None when none was accepted). ``slots``: the accepted candidate
    per decided slot, None where "none of them" was accepted. ``undecided``: slots with no accepted answer, and slots that had no candidate to ask
    about."""

    stated: str | None
    slots: dict[str, Candidate | None]
    undecided: frozenset[str]
    receipt: dict[str, Any]


@dataclass(frozen=True)
class Question:
    """What the judge sends and how to read the reply, together. ``options`` holds, per slot that has a candidate, all its
    candidates in order: a ``c<i>`` key of the slot's choice and the ``<i>`` of a ``new:<slot>:<i>`` question are places
    in it. ``known`` and ``asked_new`` are the places the choice offers and the places asked as new names. ``unasked``:
    the record or choices slots that had no candidate and so no question."""

    wire: dict[str, Any]
    options: Mapping[str, tuple[Candidate, ...]]
    unasked: frozenset[str]
    known: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    asked_new: Mapping[str, tuple[int, ...]] = field(default_factory=dict)


class NoQuestions(RuntimeError):
    """The action's catalogue declares no questions for it (``ActionSpec.questions`` is None): it cannot be judged."""


def accepted(probabilities: Mapping[str, float]) -> str | None:
    """The top option when it has at least ``ACCEPT_P`` and leads the second by at least ``ACCEPT_MARGIN``; else None."""
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked or ranked[0][1] < ACCEPT_P - _EPS:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < ACCEPT_MARGIN - _EPS:
        return None
    return ranked[0][0]


def _filled(template: str, **values: str) -> str:
    """``template`` with each ``{name}`` of ``values`` replaced, once and not again inside what was put in (a name may
    itself hold braces)."""
    return PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), template)


def _record_or_choices(spec: ActionSpec) -> list[str]:
    """The slots a question could be asked for: record or choices slots, in the action's order."""
    return [s for s, f in spec.slots.items() if f.kind in ("record", "choices")]


def _questions_of(spec: ActionSpec) -> Questions:
    if spec.questions is None:
        raise NoQuestions(spec.name)
    return spec.questions


def _slot_question(q: Questions, slot: str, known: Sequence[tuple[int, Candidate]]) -> dict[str, Any]:
    criteria = {f"c{i}": _filled(q.slot_candidate or "", candidate=c.name, slot=slot) for i, c in known}
    criteria[_NONE] = _filled(q.slot_none or "", slot=slot)
    return {"type": "choice", "criteria": criteria, "instructions": _filled(q.slot_instructions or "", slot=slot)}


def _slot_state(q: Questions, spec: ActionSpec, slot: str, known: Sequence[tuple[int, Candidate]]) -> dict[str, Any]:
    fill = spec.slots[slot]
    out: dict[str, Any] = {}
    asks = (q.asks_for or {}).get(fill.kind)
    if asks is not None:
        out["asks_for"] = _filled(asks, slot=slot, kind=fill.record_kind or "")
    out["options"] = [c.name for _, c in known]
    return out


def _question(
    spec: ActionSpec,
    state: dict[str, Any],
    options: Mapping[str, Sequence[Candidate]],
    statement: Callable[[str, Candidate], str],
) -> Question:
    """The one place a wire and the order of its options are made together. ``statement(slot, candidate)`` is the
    action's sentence with a new name in its slot, for that name's question."""
    q = _questions_of(spec)
    kept = {s: tuple(options[s]) for s in _record_or_choices(spec) if options.get(s)}
    unasked = frozenset(s for s in _record_or_choices(spec) if not options.get(s))
    known = {s: tuple(i for i, c in enumerate(cs) if not c.new) for s, cs in kept.items()}
    limit = MAX_NEW if spec.wordings else 0  # no wording, no sentence to ask about: its new names are left to a person
    asked_new = {s: tuple(i for i, c in enumerate(cs) if c.new)[:limit] for s, cs in kept.items()}
    state["action"] = spec.description or spec.name
    state["slots"] = {s: _slot_state(q, spec, s, [(i, kept[s][i]) for i in known[s]]) for s in kept if known[s]}
    questions: dict[str, Any] = {
        "stated": {"type": "choice", "criteria": dict(q.stated_options), "instructions": q.stated_instructions}
    }
    for s in kept:
        if known[s]:
            questions[f"slot:{s}"] = _slot_question(q, s, [(i, kept[s][i]) for i in known[s]])
        for i in asked_new[s]:
            candidate = kept[s][i]
            questions[f"new:{s}:{i}"] = {
                "type": "noul",
                "instructions": _filled(
                    q.new_name or "",
                    statement=statement(s, candidate),
                    candidate=candidate.name,
                    slot=s,
                    kind=spec.slots[s].record_kind or "",
                ),
            }
    return Question({"model": MODEL, "state": state, "questions": questions}, kept, unasked, known, asked_new)


def _as_binding(spec: ActionSpec, slot: str, candidate: Candidate) -> Binding:
    return Binding(slot, spec.slots[slot].kind, candidate.name, candidate.record_id, candidate.new, None, ())


def _best_known(spec: ActionSpec, options: Mapping[str, Sequence[Candidate]]) -> str:
    """The action's first wording with a slot that has exactly one candidate filled in; any other slot shows as "…"."""
    bindings = [_as_binding(spec, s, c[0]) for s, c in ((s, options.get(s, ())) for s in spec.slots) if len(c) == 1]
    return sentence(spec, bindings)


def _with_new_name(
    spec: ActionSpec,
    slot: str,
    candidate: Candidate,
    options: Mapping[str, Sequence[Candidate]],
    values: Mapping[str, str],
) -> str:
    """The action's first wording with ``candidate`` in ``slot``. Every other slot shows its value of ``values`` (what a
    proposal gives it, or the reader's words); failing that its only known candidate, or its only candidate; else "…".
    The name asked about is never its own company: a new name is offered to every record slot, and "X sponsors X" asks
    nothing of either."""
    bindings = [_as_binding(spec, slot, candidate)]
    for other, fill in spec.slots.items():
        if other == slot:
            continue
        value = (values.get(other) or "").strip()
        offered = [c for c in options.get(other, ()) if not (c.new and c.name == candidate.name)]
        known = [c for c in offered if not c.new]
        if value:
            bindings.append(Binding(other, fill.kind, value, None, False, None, ()))
        elif len(known) == 1:
            bindings.append(_as_binding(spec, other, known[0]))
        elif len(offered) == 1:
            bindings.append(_as_binding(spec, other, offered[0]))
    return sentence(spec, bindings)


def examine_wire(
    spec: ActionSpec,
    source: Source,
    candidates: Mapping[str, Sequence[Candidate]],
    spans: Mapping[str, str] | None = None,
) -> Question:
    """The question for one overheard message. ``spans``: the reader's own words per slot, shown in a new name's
    statement where a text or date slot has them."""
    state: dict[str, Any] = {
        "message": {"speaker": source.speaker_name, "text": source.text},
        "candidate_statement": _best_known(spec, candidates),
    }
    words = {s: w for s, w in (spans or {}).items() if s in spec.slots and spec.slots[s].kind in ("text", "date")}
    return _question(spec, state, candidates, lambda s, c: _with_new_name(spec, s, c, candidates, words))


def _same(a: Candidate, b: Candidate) -> bool:
    return a == b or (a.record_id is not None and a.record_id == b.record_id)


def proposal_wire(
    spec: ActionSpec,
    statement: str,
    sources: Sequence[Source],
    proposed: Mapping[str, Candidate],
    others: Mapping[str, Sequence[Candidate]],
    values: Mapping[str, str] | None = None,
) -> Question:
    """The question for a proposal over several messages. The proposed candidate leads each slot's options and appears
    once even when ``others`` holds it too. ``values``: what the proposal gives each slot, shown in a new name's
    statement."""
    options: dict[str, list[Candidate]] = {
        slot: [c, *(o for o in others.get(slot, ()) if not _same(o, c))] for slot, c in proposed.items()
    }
    options.update({s: list(c) for s, c in others.items() if s not in options})
    state: dict[str, Any] = {
        "messages": [{"speaker": s.speaker_name, "text": s.text} for s in sources],
        "candidate_statement": statement,
        "proposed": {slot: c.name for slot, c in proposed.items()},
    }
    given = dict(values or {})
    return _question(spec, state, options, lambda s, c: _with_new_name(spec, s, c, options, given))


def _numbers(raw: object, keys: Sequence[str]) -> dict[str, float]:
    """The ``{option: probability}`` of one answer for the offered ``keys``. Empty when it is not a mapping or one
    offered value is not a finite real number in [0, 1]; keys that were not offered are ignored."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        if key not in keys:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return {}
        try:
            number = float(value)
        except OverflowError:
            return {}
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            return {}
        out[key] = number
    return out


def _cost(cost: object) -> float | None:
    """The answer's cost in USD when it is a finite number of at least zero; None otherwise, as for no cost at all (a NaN
    or an infinity would make the stored change unwritable as JSON)."""
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        return None
    try:
        value = float(cost)
    except OverflowError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _latency(ms: object) -> int | None:
    if isinstance(ms, bool) or not isinstance(ms, (int, float)):
        return None
    try:
        return int(round(ms)) if math.isfinite(ms) else None
    except OverflowError:
        return None


class Judge:
    """Asks the decision model through ``send`` (one wire in, ``(answer, ms)`` out) and reads what it says."""

    def __init__(self, send: Callable[[dict], tuple[dict, float]]) -> None:
        self._send = send

    def judge(self, question: Question) -> Verdict:
        wire = question.wire
        try:
            answer, ms = self._send(wire)
        except Exception as exc:
            raise JudgeFailed(f"the jev call failed: {type(exc).__name__}") from exc
        try:
            return self._read(question, answer, ms)
        except JudgeFailed:
            raise
        except Exception as exc:
            raise JudgeFailed(f"the jev answer could not be read: {type(exc).__name__}") from exc

    @staticmethod
    def _read(question: Question, answer: Any, ms: object) -> Verdict:
        wire = question.wire
        answers = answer.get("answers") if isinstance(answer, Mapping) else None
        if not isinstance(answers, Mapping):
            raise JudgeFailed("the jev answer has no answers")
        read: dict[str, dict[str, float]] = {}
        for name, q in wire["questions"].items():
            reply = answers.get(name)
            if q["type"] == "noul":
                read[name] = _numbers({_YES: reply.get("noul")} if isinstance(reply, Mapping) else None, [_YES])
            else:
                read[name] = _numbers(
                    reply.get("probabilities") if isinstance(reply, Mapping) else None, list(q["criteria"])
                )
        slots: dict[str, Candidate | None] = {}
        undecided: set[str] = set(question.unasked)
        for slot, candidates in question.options.items():
            known = question.known.get(slot, ())
            key = accepted(read[f"slot:{slot}"]) if known else _NONE  # no known candidate: nothing to choose among
            index = re.fullmatch(r"c([0-9]+)", key) if key else None
            if index and int(index.group(1)) in known:
                slots[slot] = candidates[int(index.group(1))]
                continue
            if key != _NONE:
                undecided.add(slot)
                continue
            asked = question.asked_new.get(slot, ())
            nouls = {str(i): read[f"new:{slot}:{i}"].get(_YES) for i in asked}
            heard = {i: p for i, p in nouls.items() if p is not None}
            complete = len(heard) == len(asked)  # an asked name with no usable answer: nothing leads, nothing is none
            best = accepted(heard) if complete else None
            every_new_asked = len(asked) == sum(1 for c in candidates if c.new)
            if best is not None:
                slots[slot] = candidates[int(best)]
            elif complete and every_new_asked and all(p <= 1 - ACCEPT_P + _EPS for p in heard.values()):
                if known or asked:  # the choice said none, or every new name was said no to
                    slots[slot] = None
                else:
                    undecided.add(slot)
            else:
                undecided.add(slot)
        usage = answer.get("usage")
        cost = usage.get("cost") if isinstance(usage, Mapping) else None
        canon = json.dumps(wire, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        receipt = {
            "question_sha256": hashlib.sha256(canon).hexdigest(),
            "model": answer.get("model") or wire.get("model"),
            "probabilities": read,
            "cost_usd": _cost(cost),
            "ms": _latency(ms),
        }
        return Verdict(accepted(read[STATED]), slots, frozenset(undecided), receipt)
