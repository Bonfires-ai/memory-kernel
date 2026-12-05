"""The judge: one call to the decision model (jev) that says whether a message really states an action and which
candidate fills each slot.

The grammar finds an action cheaply but cannot tell "Zeta Labs will not sponsor ..." from "Zeta Labs will sponsor ...",
nor which known record a slot means. This module is the pure part of that call: the question documents ("wires"), the
acceptance rule and the reading of the answer. It sends through an injected ``send(wire) -> (answer, ms)`` and makes no
network call of its own, and it logs nothing: a wire holds the messages, so it never goes into an error or a log line.

A slot question's option keys are ``c0``, ``c1``, ... for the candidates in order and ``none``; the criteria text names
the candidate. ``examine_wire`` and ``proposal_wire`` return a ``Question``, the wire and its option order made together,
and ``Judge.judge`` takes only that ``Question``, so a key is always mapped back through the order it was sent in.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from memory_kernel.changes.declare import ActionSpec
from memory_kernel.changes.model import Binding, Candidate, Source, sentence

MODEL = "typesafe/jev-1.13"
ACCEPT_P = 0.75
ACCEPT_MARGIN = 0.20
_EPS = 1e-9
_NONE = "none"
_GAP = "…"

STATED_CRITERIA = {
    "stated": "The speaker states the candidate statement as a fact or a firm commitment.",
    "negated": "The speaker says the candidate statement is not so, or is not happening.",
    "conditional": "The candidate statement is only mentioned under a condition (if ..., in case ...) and is not "
    "stated as agreed.",
    "asked": "The speaker asks whether the candidate statement is so.",
    "hypothetical": "The candidate statement is only imagined, wished for or proposed, not stated as agreed.",
    "not_about_this": "The message is not about the candidate statement at all.",
}
STATED_INSTRUCTIONS = "Decide from the messages alone what the speaker does with the candidate statement."
SLOT_INSTRUCTIONS = (
    "Choose what the messages themselves name for this slot. A person being spoken to is not the answer unless the "
    "messages say so."
)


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
    """What the judge sends and how to read the reply, together. ``options`` holds, per asked slot, the candidates in
    exactly the order of that slot's ``c0, c1, ...`` keys on the wire; ``unasked`` the record or choices slots that had no
    candidate and so no question."""

    wire: dict[str, Any]
    options: Mapping[str, tuple[Candidate, ...]]
    unasked: frozenset[str]


def accepted(probabilities: Mapping[str, float]) -> str | None:
    """The top option when it has at least ``ACCEPT_P`` and leads the second by at least ``ACCEPT_MARGIN``; else None."""
    ranked = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked or ranked[0][1] < ACCEPT_P - _EPS:
        return None
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < ACCEPT_MARGIN - _EPS:
        return None
    return ranked[0][0]


def _asks_for(spec: ActionSpec, slot: str) -> str:
    fill = spec.slots[slot]
    return f"a known {fill.record_kind}" if fill.kind == "record" else "one of the listed values"


def _record_or_choices(spec: ActionSpec) -> list[str]:
    """The slots a question could be asked for: record or choices slots, in the action's order."""
    return [s for s, f in spec.slots.items() if f.kind in ("record", "choices")]


def _slot_question(slot: str, candidates: Sequence[Candidate]) -> dict[str, Any]:
    criteria = {
        f"c{i}": (
            f"The messages name {c.name}, which is not on the list yet, for the {slot}."
            if c.new
            else f"The messages mean {c.name} for the {slot}."
        )
        for i, c in enumerate(candidates)
    }
    criteria[_NONE] = f"None of the listed options is what the messages mean for the {slot}."
    return {"type": "choice", "criteria": criteria, "instructions": SLOT_INSTRUCTIONS}


def _question(spec: ActionSpec, state: dict[str, Any], options: Mapping[str, Sequence[Candidate]]) -> Question:
    """The one place a wire and the order of its options are made together."""
    asked = [s for s in _record_or_choices(spec) if options.get(s)]
    unasked = frozenset(s for s in _record_or_choices(spec) if not options.get(s))
    kept = {s: tuple(options[s]) for s in asked}
    state["action"] = spec.description or spec.name
    state["slots"] = {s: {"asks_for": _asks_for(spec, s), "options": [c.name for c in kept[s]]} for s in asked}
    questions: dict[str, Any] = {
        "stated": {"type": "choice", "criteria": dict(STATED_CRITERIA), "instructions": STATED_INSTRUCTIONS}
    }
    for s in asked:
        questions[f"slot:{s}"] = _slot_question(s, kept[s])
    return Question({"model": MODEL, "state": state, "questions": questions}, kept, unasked)


def _best_known(spec: ActionSpec, options: Mapping[str, Sequence[Candidate]]) -> str:
    """The action's first wording with a slot that has exactly one candidate filled in; any other slot shows as "…"."""
    bindings = [
        Binding(s, spec.slots[s].kind, c[0].name, c[0].record_id, c[0].new, None, tuple(c))
        for s, c in ((s, options.get(s, ())) for s in spec.slots)
        if len(c) == 1
    ]
    return sentence(spec, bindings)


def examine_wire(spec: ActionSpec, source: Source, candidates: Mapping[str, Sequence[Candidate]]) -> Question:
    """The question for one overheard message."""
    state: dict[str, Any] = {
        "message": {"speaker": source.speaker_name, "text": source.text},
        "candidate_statement": _best_known(spec, candidates),
    }
    return _question(spec, state, candidates)


def _same(a: Candidate, b: Candidate) -> bool:
    return a == b or (a.record_id is not None and a.record_id == b.record_id)


def proposal_wire(
    spec: ActionSpec,
    statement: str,
    sources: Sequence[Source],
    proposed: Mapping[str, Candidate],
    others: Mapping[str, Sequence[Candidate]],
) -> Question:
    """The question for a proposal over several messages. The proposed candidate leads each slot's options and appears
    once even when ``others`` holds it too."""
    options: dict[str, list[Candidate]] = {
        slot: [c, *(o for o in others.get(slot, ()) if not _same(o, c))] for slot, c in proposed.items()
    }
    options.update({s: list(c) for s, c in others.items() if s not in options})
    state: dict[str, Any] = {
        "messages": [{"speaker": s.speaker_name, "text": s.text} for s in sources],
        "candidate_statement": statement,
        "proposed": {slot: c.name for slot, c in proposed.items()},
    }
    return _question(spec, state, options)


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
            read[name] = _numbers(
                reply.get("probabilities") if isinstance(reply, Mapping) else None, list(q["criteria"])
            )
        slots: dict[str, Candidate | None] = {}
        undecided: set[str] = set(question.unasked)
        for slot, candidates in question.options.items():
            key = accepted(read[f"slot:{slot}"])
            index = re.fullmatch(r"c([0-9]+)", key) if key else None
            if key == _NONE:
                slots[slot] = None
            elif index and int(index.group(1)) < len(candidates):
                slots[slot] = candidates[int(index.group(1))]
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
        return Verdict(accepted(read["stated"]), slots, frozenset(undecided), receipt)
