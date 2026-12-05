"""The judge: the question documents, the acceptance rule and the reading of the answer, with a fake sender."""

from __future__ import annotations

import hashlib
import json

import pytest

from memory_kernel.changes.candidates import record_candidates
from memory_kernel.changes.declare import ActionSpec, Fill
from memory_kernel.changes.judge import (
    Judge,
    JudgeFailed,
    accepted,
    examine_wire,
    proposal_wire,
)
from memory_kernel.changes.model import Candidate, Record, Source

SPEC = ActionSpec(
    name="sponsor",
    wordings=("{sponsor} sponsors {part} at the {tier} tier on {when}.",),
    slots={
        "sponsor": Fill("record", "sponsor", ()),
        "part": Fill("record", "part", ()),
        "tier": Fill("choices", None, ("Gold", "Silver", "Bronze", "Media")),
        "when": Fill("date", None, ()),
        "note": Fill("text", None, ()),
    },
    optional=frozenset({"when", "note", "tier"}),
    effect=None,
    consent="confirm",
    description="sponsor: record that an organisation sponsors a part of the event",
)
ROSTER = [
    Record("u-ana", "person", "Ana", (), ("u-ana",)),
    Record("u-bruno", "person", "Bruno", (), ("u-bruno",)),
    Record("r-zeta", "sponsor", "Zeta Labs", (), ()),
    Record("r-acme", "sponsor", "Acme Robotics", ("Acme",), ()),
    Record("r-closing", "part", "the closing party", (), ()),
]
TEXT = "Bruno, Zeta Labs will sponsor the closing party."
SOURCE = Source("m1", "c1", "u-dana", "Dana", TEXT, "2026-12-04T10:00:00Z")
ZETA = Candidate("r-zeta", "Zeta Labs", False)
ACME = Candidate("r-acme", "Acme Robotics", False)
CLOSING = Candidate("r-closing", "the closing party", False)
NEW = Candidate(None, "Orbit Media", True)


def cands():
    return {
        "sponsor": record_candidates(TEXT, ROSTER, "sponsor"),
        "part": record_candidates(TEXT, ROSTER, "part"),
        "tier": [],
    }


def answer(stated: dict | None = None, **slots: dict) -> dict:
    out = {}
    if stated is not None:
        out["stated"] = {"probabilities": stated}
    for slot, probs in slots.items():
        out[f"slot:{slot}"] = {"probabilities": probs}
    return {
        "answers": out,
        "model": "typesafe/jev-1.13-20260917",
        "usage": {"input_tokens": 10, "output_tokens": 2, "cost": 0.0004},
    }


def judge_with(reply, question=None):
    sent = []

    def send(w):
        sent.append(w)
        return reply, 812.4

    return Judge(send).judge(question or examine_wire(SPEC, SOURCE, cands())), sent


def test_accepted_rule():
    assert accepted({"a": 0.76, "b": 0.24}) == "a"
    assert accepted({"a": 0.75, "b": 0.56}) is None
    assert accepted({"a": 0.74, "b": 0.01}) is None
    assert accepted({"a": 0.75}) == "a"
    assert accepted({"a": 0.95, "b": 0.75}) == "a"
    assert accepted({"a": 0.8, "b": 0.8}) is None
    assert accepted({}) is None


def test_examine_wire_lists_zeta_and_none_never_bruno():
    wire = examine_wire(SPEC, SOURCE, cands()).wire
    q = wire["questions"]["slot:sponsor"]
    assert q["type"] == "choice"
    assert list(q["criteria"]) == ["c0", "none"]
    assert "Zeta Labs" in q["criteria"]["c0"]
    assert "Bruno" not in json.dumps(wire["questions"])
    assert wire["state"]["slots"]["sponsor"] == {"asks_for": "a known sponsor", "options": ["Zeta Labs"]}
    assert wire["state"]["message"] == {"speaker": "Dana", "text": TEXT}
    assert wire["state"]["candidate_statement"] == "Zeta Labs sponsors the closing party at the … tier on …."
    assert wire["model"] == "typesafe/jev-1.13"
    assert wire["state"]["action"] == SPEC.description


def test_stated_question_has_six_options_and_the_sentence_in_the_state():
    wire = examine_wire(SPEC, SOURCE, cands()).wire
    stated = wire["questions"]["stated"]
    assert list(stated["criteria"]) == ["stated", "negated", "conditional", "asked", "hypothetical", "not_about_this"]
    assert "{" not in "".join(stated["criteria"].values())
    assert stated["instructions"].startswith("Decide from the messages alone")


def test_no_question_for_date_text_or_candidate_less_slots():
    question = examine_wire(SPEC, SOURCE, cands())
    assert set(question.wire["questions"]) == {"stated", "slot:sponsor", "slot:part"}
    assert question.unasked == frozenset({"tier"})


def test_choices_slot_asks_for_listed_values_and_new_names_are_marked():
    options = {"sponsor": [NEW, ACME], "tier": [Candidate(None, "Gold", False)]}
    wire = examine_wire(SPEC, SOURCE, options).wire
    assert wire["state"]["slots"]["tier"]["asks_for"] == "one of the listed values"
    crit = wire["questions"]["slot:sponsor"]["criteria"]
    assert crit["c0"] == "The messages name Orbit Media, which is not on the list yet, for the sponsor."
    assert crit["c1"] == "The messages mean Acme Robotics for the sponsor."
    assert crit["none"] == "None of the listed options is what the messages mean for the sponsor."
    assert wire["state"]["candidate_statement"].startswith("… sponsors … at the Gold tier")


def _proposal():
    other = Source("m2", "c1", "u-ana", "Ana", "Acme will take the hackathon prize", "2026-12-04T10:01:00Z")
    return proposal_wire(
        SPEC, "Zeta Labs sponsors the closing party.", [SOURCE, other], {"sponsor": ZETA}, {"sponsor": [ACME, ZETA]}
    )


def test_proposal_wire_puts_the_proposed_candidate_first_once():
    question = _proposal()
    wire = question.wire
    assert wire["state"]["proposed"] == {"sponsor": "Zeta Labs"}
    assert wire["state"]["slots"]["sponsor"]["options"] == ["Zeta Labs", "Acme Robotics"]
    assert wire["state"]["messages"] == [
        {"speaker": "Dana", "text": TEXT},
        {"speaker": "Ana", "text": "Acme will take the hackathon prize"},
    ]
    assert wire["state"]["candidate_statement"] == "Zeta Labs sponsors the closing party."
    assert list(wire["questions"]["slot:sponsor"]["criteria"]) == ["c0", "c1", "none"]
    assert "Zeta Labs" in wire["questions"]["slot:sponsor"]["criteria"]["c0"]
    assert set(wire["questions"]) == {"stated", "slot:sponsor"}
    assert question.options["sponsor"] == (ZETA, ACME)


def test_a_reordered_proposal_reads_back_in_the_wire_order():
    first, _ = judge_with(answer({"stated": 1.0}, sponsor={"c0": 0.9, "c1": 0.05, "none": 0.05}), _proposal())
    assert first.slots["sponsor"] == ZETA
    second, _ = judge_with(answer({"stated": 1.0}, sponsor={"c1": 0.9, "c0": 0.05, "none": 0.05}), _proposal())
    assert second.slots["sponsor"] == ACME


def test_a_negated_answer_is_the_verdict():
    reply = answer({"negated": 0.9, "stated": 0.1}, sponsor={"c0": 0.97, "none": 0.03}, part={"c0": 0.9, "none": 0.1})
    verdict, sent = judge_with(reply)
    assert verdict.stated == "negated"
    assert verdict.slots == {"sponsor": ZETA, "part": CLOSING}
    assert verdict.undecided == frozenset({"tier"})
    assert "tier" not in verdict.slots
    assert len(sent) == 1


def test_below_the_rule_lands_in_undecided():
    reply = answer({"stated": 0.9, "negated": 0.1}, sponsor={"c0": 0.6, "none": 0.4}, part={"c0": 0.9, "none": 0.1})
    verdict, _ = judge_with(reply)
    assert verdict.undecided == frozenset({"sponsor", "tier"})
    assert "sponsor" not in verdict.slots
    assert verdict.slots == {"part": CLOSING}


def test_stated_not_accepted_is_none():
    verdict, _ = judge_with(answer({"stated": 0.5, "negated": 0.5}, sponsor={"c0": 1.0}, part={"c0": 1.0}))
    assert verdict.stated is None


def test_none_accepted_is_decided_none():
    verdict, _ = judge_with(answer({"stated": 1.0}, sponsor={"c0": 0.02, "none": 0.98}, part={"c0": 1.0}))
    assert verdict.slots["sponsor"] is None
    assert "sponsor" not in verdict.undecided


def test_candidate_keys_map_back_in_order():
    question = examine_wire(SPEC, SOURCE, {"sponsor": [ACME, ZETA, NEW]})
    verdict, _ = judge_with(answer({"stated": 1.0}, sponsor={"c1": 0.9, "c0": 0.05, "c2": 0.05}), question)
    assert verdict.slots["sponsor"] == ZETA


def test_c10_is_the_eleventh_candidate():
    many = [Candidate(f"r{i}", f"Sponsor {i}", False) for i in range(11)]
    question = examine_wire(SPEC, SOURCE, {"sponsor": many})
    assert list(question.wire["questions"]["slot:sponsor"]["criteria"])[10] == "c10"
    verdict, _ = judge_with(answer({"stated": 1.0}, sponsor={"c10": 0.9, "c1": 0.1}), question)
    assert verdict.slots["sponsor"] == many[10]


@pytest.mark.parametrize(
    "probs",
    [
        {"c0": float("nan"), "none": 0.0},
        {"c0": float("inf"), "none": 0.0},
        {"c0": float("inf"), "none": float("inf")},
        {"c0": -0.1, "none": 0.0},
        {"c0": 1.5, "none": 0.0},
        {"c0": "0.9", "none": 0.1},
        {"c0": 10**400, "none": 0},
        {"c0": True, "none": 0},
    ],
)
def test_an_unusable_probability_makes_the_question_undecided(probs):
    verdict, _ = judge_with(answer({"stated": 1.0}, sponsor=probs, part={"c0": 1.0}))
    assert "sponsor" in verdict.undecided
    assert verdict.slots == {"part": CLOSING}


def test_an_option_that_was_not_offered_is_ignored():
    verdict, _ = judge_with(
        answer(
            {"stated": 1.0, "surprise": 5.0}, sponsor={"c0": 0.9, "zzz": float("nan"), "none": 0.1}, part={"c0": 1.0}
        )
    )
    assert verdict.slots["sponsor"] == ZETA
    assert "surprise" not in verdict.receipt["probabilities"]["stated"]
    assert "zzz" not in verdict.receipt["probabilities"]["slot:sponsor"]


def test_a_non_finite_latency_is_none_not_a_failure():
    reply = answer({"stated": 1.0}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    for ms in (float("nan"), float("inf"), "slow", None):
        verdict = Judge(lambda wire, ms=ms: (reply, ms)).judge(examine_wire(SPEC, SOURCE, cands()))
        assert verdict.receipt["ms"] is None


def test_a_lone_surrogate_in_the_wire_is_judge_failed_not_a_bare_error():
    source = Source("m1", "c1", "u-dana", "Dana", "Zeta Labs \ud800 sponsors", "2026-12-04T10:00:00Z")
    question = examine_wire(SPEC, source, cands())
    reply = answer({"stated": 1.0}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    with pytest.raises(JudgeFailed) as err:
        Judge(lambda wire: (reply, 1.0)).judge(question)
    assert "UnicodeEncodeError" in str(err.value)


def test_missing_or_malformed_slot_answers_are_undecided_not_errors():
    reply = answer({"stated": 1.0}, sponsor={"c0": 1.0})
    reply["answers"]["slot:part"] = "garbage"
    verdict, _ = judge_with(reply)
    assert verdict.undecided == frozenset({"part", "tier"})
    reply = answer({"stated": 1.0}, part={"c0": 1.0})
    verdict, _ = judge_with(reply)
    assert verdict.undecided == frozenset({"sponsor", "tier"})
    reply = answer({"stated": 1.0}, sponsor={"c7": 1.0}, part={"c0": "high"})
    verdict, _ = judge_with(reply)
    assert verdict.undecided == frozenset({"sponsor", "part", "tier"})


def test_receipt_fields_and_stable_hash():
    question = examine_wire(SPEC, SOURCE, cands())
    wire = question.wire
    reply = answer({"stated": 0.9, "negated": 0.1}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    verdict, _ = judge_with(reply, question)
    canon = json.dumps(wire, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert verdict.receipt == {
        "question_sha256": hashlib.sha256(canon).hexdigest(),
        "model": "typesafe/jev-1.13-20260917",
        "probabilities": {
            "stated": {"stated": 0.9, "negated": 0.1},
            "slot:sponsor": {"c0": 1.0},
            "slot:part": {"c0": 1.0},
        },
        "cost_usd": 0.0004,
        "ms": 812,
    }
    again, _ = judge_with(reply, examine_wire(SPEC, SOURCE, cands()))
    assert again.receipt["question_sha256"] == verdict.receipt["question_sha256"]


def test_receipt_falls_back_to_the_wires_model_and_no_cost():
    reply = answer({"stated": 1.0}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    del reply["model"]
    del reply["usage"]["cost"]
    verdict, _ = judge_with(reply)
    assert verdict.receipt["model"] == "typesafe/jev-1.13"
    assert verdict.receipt["cost_usd"] is None


@pytest.mark.parametrize(
    "cost", [float("nan"), float("inf"), float("-inf"), -0.01, pytest.param(10**400, id="huge-int"), "0.1", True]
)
def test_a_cost_that_is_not_a_finite_amount_of_at_least_zero_is_no_cost(cost):
    reply = answer({"stated": 1.0}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    reply["usage"]["cost"] = cost
    verdict, _ = judge_with(reply)
    assert verdict.receipt["cost_usd"] is None and verdict.stated == "stated"
    json.dumps(verdict.receipt, allow_nan=False)  # what a JSON answer of the change needs


def test_a_sender_that_raises_is_judge_failed_without_the_text():
    def send(wire):
        raise TimeoutError("secret message text Zeta Labs")

    with pytest.raises(JudgeFailed) as err:
        Judge(send).judge(examine_wire(SPEC, SOURCE, cands()))
    assert "TimeoutError" in str(err.value)
    assert "Zeta" not in str(err.value)
    assert isinstance(err.value.__cause__, TimeoutError)


@pytest.mark.parametrize("reply", [None, [], "x", {}, {"answers": []}, {"answers": None}])
def test_an_answer_without_answers_is_judge_failed(reply):
    with pytest.raises(JudgeFailed):
        Judge(lambda wire: (reply, 1.0)).judge(examine_wire(SPEC, SOURCE, cands()))
