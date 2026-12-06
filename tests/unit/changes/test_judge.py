"""The judge: the question documents, the acceptance rule and the reading of the answer, with a fake sender."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from memory_kernel.changes.candidates import record_candidates
from memory_kernel.changes.declare import ActionSpec, Fill, Questions, actions_of
from memory_kernel.changes.judge import (
    MAX_NEW,
    Judge,
    JudgeFailed,
    NoQuestions,
    accepted,
    examine_wire,
    proposal_wire,
)
from memory_kernel.changes.model import Candidate, Record, Source

_DOC = json.loads((Path(__file__).resolve().parents[2] / "fixtures" / "actions-catalogue.json").read_text())
FIXTURE = actions_of(_DOC["tools"], _DOC["judge"])  # the demo catalogue's actions, with the questions it declares
QUESTIONS = FIXTURE["sponsor"].questions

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
    questions=QUESTIONS,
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


def answer(stated: dict | None = None, new: dict | None = None, **slots: dict) -> dict:
    """``new``: ``{"<slot>:<i>": p}``, the yes probability of a new name's question."""
    out = {}
    if stated is not None:
        out["stated"] = {"probabilities": stated}
    for slot, probs in slots.items():
        out[f"slot:{slot}"] = {"probabilities": probs}
    for place, p in (new or {}).items():
        out[f"new:{place}"] = {"type": "noul", "noul": p}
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


def test_a_choices_slot_asks_for_listed_values_and_a_new_name_has_a_question_of_its_own():
    options = {"sponsor": [NEW, ACME], "tier": [Candidate(None, "Gold", False)]}
    question = examine_wire(SPEC, SOURCE, options)
    wire = question.wire
    assert wire["state"]["slots"]["tier"]["asks_for"] == "one of the listed values"
    crit = wire["questions"]["slot:sponsor"]["criteria"]
    assert crit == {  # the new name is no option of the choice; a key is the candidate's place among all of the slot's
        "c1": "The messages mean Acme Robotics for the sponsor.",
        "none": "None of the listed options is what the messages mean for the sponsor.",
    }
    assert wire["state"]["slots"]["sponsor"] == {"asks_for": "a known sponsor", "options": ["Acme Robotics"]}
    assert wire["questions"]["new:sponsor:0"] == {
        "type": "noul",
        "instructions": "The messages say this: Orbit Media sponsors … at the Gold tier on ….",
    }
    assert wire["state"]["candidate_statement"].startswith("… sponsors … at the Gold tier")
    assert (question.known["sponsor"], question.asked_new["sponsor"]) == ((1,), (0,))
    assert question.options["sponsor"] == (NEW, ACME)


# -- no sentence of a question is the kernel's --------------------------------------------------------------------------

MARKED = Questions(
    stated_instructions="§stated-instructions",
    stated_options={"stated": "§yes", "elsewhere": "§no"},
    slot_instructions="§slot-instructions {slot}",
    slot_candidate="§candidate {candidate} {slot}",
    slot_none="§none {slot}",
    asks_for={"record": "§record {kind}", "choices": "§choices"},
    new_name="§new {statement} / {candidate} / {slot} / {kind}",
)


def _texts(value) -> list[str]:
    if isinstance(value, dict):
        return [text for v in value.values() for text in _texts(v)]
    return [value] if isinstance(value, str) else []


def test_every_instruction_and_criterion_comes_from_the_actions_questions():
    spec = replace(SPEC, questions=MARKED)
    options = {"sponsor": [ACME, NEW], "part": [CLOSING], "tier": [Candidate(None, "Gold", False)]}
    other = Source("m2", "c1", "u-ana", "Ana", "Orbit Media is in", "2026-12-04T10:01:00Z")
    for question in (
        examine_wire(spec, SOURCE, options),
        proposal_wire(spec, "Orbit Media sponsors the closing party.", [SOURCE, other], {"sponsor": NEW}, options),
    ):
        wire = question.wire
        for q in wire["questions"].values():
            assert q["type"] in ("choice", "noul")
            for text in _texts({k: v for k, v in q.items() if k != "type"}):
                assert text.startswith("§"), text
        for entry in wire["state"]["slots"].values():
            assert entry["asks_for"].startswith("§")
    wire = examine_wire(spec, SOURCE, options).wire
    assert wire["questions"]["stated"] == {
        "type": "choice",
        "criteria": {"stated": "§yes", "elsewhere": "§no"},
        "instructions": "§stated-instructions",
    }
    assert wire["questions"]["slot:sponsor"]["criteria"] == {
        "c0": "§candidate Acme Robotics sponsor",
        "none": "§none sponsor",
    }
    assert wire["questions"]["slot:sponsor"]["instructions"] == "§slot-instructions sponsor"
    assert wire["state"]["slots"]["sponsor"]["asks_for"] == "§record sponsor"
    assert wire["questions"]["new:sponsor:1"]["instructions"] == (
        "§new Orbit Media sponsors the closing party at the Gold tier on …. / Orbit Media / sponsor / sponsor"
    )


def test_a_reason_is_whatever_the_catalogue_calls_it():
    spec = replace(SPEC, questions=MARKED)
    reply = answer({"elsewhere": 0.9, "stated": 0.1}, sponsor={"c0": 1.0}, part={"c0": 1.0})
    verdict, _ = judge_with(reply, examine_wire(spec, SOURCE, cands()))
    assert verdict.stated == "elsewhere"


def test_without_asks_for_the_state_says_only_the_options():
    spec = replace(SPEC, questions=replace(MARKED, asks_for=None))
    assert examine_wire(spec, SOURCE, cands()).wire["state"]["slots"]["sponsor"] == {"options": ["Zeta Labs"]}


def test_a_name_with_braces_is_put_in_as_it_is():
    odd = Candidate("r-odd", "{slot} Media {statement}", False)
    crit = examine_wire(SPEC, SOURCE, {"sponsor": [odd]}).wire["questions"]["slot:sponsor"]["criteria"]
    assert crit["c0"] == "The messages mean {slot} Media {statement} for the sponsor."


def test_an_action_without_questions_is_not_asked_about():
    with pytest.raises(NoQuestions):
        examine_wire(replace(SPEC, questions=None), SOURCE, cands())


def _sha(question) -> str:
    canon = json.dumps(question.wire, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(canon).hexdigest()


def test_known_candidates_get_the_document_2_3_1_sent():
    """The demo catalogue's ``stated`` and ``slot`` words are 2.3.1's, moved: for a message whose candidates are all
    known the question document is the same, byte for byte (hashes taken from 2.3.1 before the words moved)."""
    zeta, party = Candidate("r-zeta", "Zeta Labs", False), Candidate("r-party", "the closing party", False)
    source = Source(
        "m1", "c", "u-bruno", "Bruno", "Zeta Labs will sponsor the closing party.", "2026-12-05T10:00:00+00:00"
    )
    known = {"sponsor": [zeta], "target": [party]}
    assert _sha(examine_wire(FIXTURE["sponsor"], source, known)) == (
        "cb94813ae9de51c80178e585816db42bef007cf186226b24bc5fd4706b97985a"
    )
    tier_source = replace(source, text="Zeta Labs is our Gold sponsor.")
    tier = {"sponsor": [zeta], "tier": [Candidate(None, "Gold", False)]}
    assert _sha(examine_wire(FIXTURE["tier"], tier_source, tier)) == (
        "c9b377d9c094d0ffa915338a82451f304db143ebefb2863e9b4af8cd497104cb"
    )
    proposal = proposal_wire(
        FIXTURE["sponsor"], "Zeta Labs sponsors the closing party", [source], {"sponsor": zeta, "target": party}, known
    )
    assert _sha(proposal) == "be43e9eba28ec32fdd4e7c2b54280a7d347d22bda40c7f57e0c0d681ca48989b"


# -- a new name -----------------------------------------------------------------------------------------------------------

POLAR = Candidate(None, "Polar Systems", True)
NOVA = Candidate(None, "Nova Bank", True)
PARTY = Candidate("r-party", "the afterparty", False)


def _new_name_question(sponsors, target=(PARTY,)):
    source = Source(
        "m1", "c", "u-dana", "Dana", "@desk Polar Systems will sponsor the afterparty.", "2026-12-05T10:00:00Z"
    )
    return examine_wire(FIXTURE["sponsor"], source, {"sponsor": list(sponsors), "target": list(target)})


def test_a_new_name_is_asked_as_the_actions_own_sentence_and_no_choice_is_asked_for_its_slot():
    wire = _new_name_question([POLAR]).wire
    assert set(wire["questions"]) == {"stated", "slot:target", "new:sponsor:0"}
    assert wire["questions"]["new:sponsor:0"] == {
        "type": "noul",
        "instructions": "The messages say this: Polar Systems sponsors the afterparty",
    }
    assert "sponsor" not in wire["state"]["slots"]  # nothing to choose among: the slot has no known candidate


def test_another_slot_of_a_new_names_sentence_shows_its_only_known_candidate_before_its_only_candidate():
    both = _new_name_question([POLAR], target=(PARTY, POLAR)).wire["questions"]
    assert both["new:sponsor:0"]["instructions"].endswith("Polar Systems sponsors the afterparty")
    # the name asked about is never put beside itself: the other slot, with nothing else for it, stays open
    assert both["new:target:1"]["instructions"].endswith("… sponsors Polar Systems")
    open_ = _new_name_question([POLAR], target=(PARTY, Candidate("r-closing", "the closing party", False)))
    assert open_.wire["questions"]["new:sponsor:0"]["instructions"].endswith("Polar Systems sponsors …")


def test_a_proposals_new_name_is_asked_with_what_the_proposal_gives_the_other_slots():
    source = Source("m1", "c", "u-dana", "Dana", "Polar Systems paid 5000", "2026-12-05T10:00:00Z")
    question = proposal_wire(
        FIXTURE["paid"],
        "Polar Systems paid 5000",
        [source],
        {"sponsor": POLAR},
        {"sponsor": [POLAR]},
        {"amount": "5000"},
    )
    assert (
        question.wire["questions"]["new:sponsor:0"]["instructions"] == "The messages say this: Polar Systems paid 5000"
    )


@pytest.mark.parametrize(
    ("new", "expected"),
    [
        ({"sponsor:0": 0.97}, POLAR),  # the staging case: accepted
        ({"sponsor:0": 0.75}, POLAR),
        ({"sponsor:0": 0.6}, "undecided"),  # neither a yes nor a no
        ({"sponsor:0": 0.25}, None),  # a no: none of them
        ({}, "undecided"),  # the answer is missing
        ({"sponsor:0": "high"}, "undecided"),
        ({"sponsor:0": 1.2}, "undecided"),
    ],
)
def test_a_lone_new_name_is_taken_on_a_yes_and_is_none_on_a_no(new, expected):
    verdict, _ = judge_with(answer({"stated": 1.0}, new=new, target={"c0": 1.0}), _new_name_question([POLAR]))
    if expected == "undecided":
        assert "sponsor" in verdict.undecided and "sponsor" not in verdict.slots
    else:
        assert verdict.slots["sponsor"] == expected and "sponsor" not in verdict.undecided
    assert verdict.slots["target"] == PARTY


def test_a_known_record_the_choice_accepts_wins_over_any_new_name():
    question = _new_name_question([ZETA, POLAR])
    reply = answer({"stated": 1.0}, new={"sponsor:1": 0.99}, sponsor={"c0": 0.95, "none": 0.05}, target={"c0": 1.0})
    assert judge_with(reply, question)[0].slots["sponsor"] == ZETA


def test_a_new_name_is_considered_only_when_the_choice_says_none():
    question = _new_name_question([ZETA, POLAR])
    none = answer({"stated": 1.0}, new={"sponsor:1": 0.97}, sponsor={"c0": 0.02, "none": 0.98}, target={"c0": 1.0})
    assert judge_with(none, question)[0].slots["sponsor"] == POLAR
    torn = answer({"stated": 1.0}, new={"sponsor:1": 0.97}, sponsor={"c0": 0.5, "none": 0.5}, target={"c0": 1.0})
    assert "sponsor" in judge_with(torn, question)[0].undecided
    nobody = answer({"stated": 1.0}, new={"sponsor:1": 0.03}, sponsor={"c0": 0.02, "none": 0.98}, target={"c0": 1.0})
    verdict, _ = judge_with(nobody, question)
    assert verdict.slots["sponsor"] is None and "sponsor" not in verdict.undecided


def test_two_new_names_need_a_lead():
    question = _new_name_question([POLAR, NOVA])
    led = answer({"stated": 1.0}, new={"sponsor:0": 0.2, "sponsor:1": 0.96}, target={"c0": 1.0})
    assert judge_with(led, question)[0].slots["sponsor"] == NOVA
    tied = answer({"stated": 1.0}, new={"sponsor:0": 0.9, "sponsor:1": 0.96}, target={"c0": 1.0})
    assert "sponsor" in judge_with(tied, question)[0].undecided


def test_only_the_first_new_names_of_a_slot_are_asked_and_the_rest_are_never_none():
    many = [Candidate(None, f"Name {i}", True) for i in range(MAX_NEW + 2)]
    question = _new_name_question(many)
    asked = [name for name in question.wire["questions"] if name.startswith("new:sponsor:")]
    assert asked == [f"new:sponsor:{i}" for i in range(MAX_NEW)]
    assert question.options["sponsor"] == tuple(many)
    low = answer({"stated": 1.0}, new={f"sponsor:{i}": 0.01 for i in range(MAX_NEW)}, target={"c0": 1.0})
    assert "sponsor" in judge_with(low, question)[0].undecided  # two names were never asked about
    yes = answer({"stated": 1.0}, new={"sponsor:2": 0.97}, target={"c0": 1.0})
    assert "sponsor" in judge_with(yes, question)[0].undecided  # three answers are missing: nothing leads
    full = {f"sponsor:{i}": 0.02 for i in range(MAX_NEW)} | {"sponsor:2": 0.97}
    assert judge_with(answer({"stated": 1.0}, new=full, target={"c0": 1.0}), question)[0].slots["sponsor"] == many[2]


def test_a_new_names_answer_is_kept_in_the_receipt():
    reply = answer({"stated": 1.0}, new={"sponsor:0": 0.97}, target={"c0": 1.0})
    receipt = judge_with(reply, _new_name_question([POLAR]))[0].receipt
    assert receipt["probabilities"]["new:sponsor:0"] == {"yes": 0.97}
    json.dumps(receipt, allow_nan=False)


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


def test_a_name_offered_to_two_slots_is_asked_about_once_per_slot_and_never_beside_itself():
    """ "Nova Bank will sponsor the welcome drinks", the part on no record: the one new name is offered to both slots."""
    nova = Candidate(None, "Nova Bank", True)
    asked = _new_name_question([nova], target=(nova,)).wire["questions"]
    assert asked["new:sponsor:0"]["instructions"] == "The messages say this: Nova Bank sponsors …"
    assert asked["new:target:0"]["instructions"] == "The messages say this: … sponsors Nova Bank"


@pytest.mark.parametrize(
    "wording", ["{Sponsor} sponsors {Target}", "{ sponsor } sponsors { target }", "{sponsor:np} sponsors {target:np}"]
)
def test_a_wordings_slot_is_read_as_the_wording_parser_reads_it(wording):
    spec = replace(FIXTURE["sponsor"], wordings=(wording,))
    source = Source("m1", "c", "u-dana", "Dana", "Polar Systems will sponsor the afterparty.", "2026-12-05T10:00:00Z")
    question = examine_wire(spec, source, {"sponsor": [POLAR], "target": [PARTY]})
    assert question.wire["questions"]["new:sponsor:0"]["instructions"] == (
        "The messages say this: Polar Systems sponsors the afterparty"
    )
    assert question.wire["state"]["candidate_statement"] == "Polar Systems sponsors the afterparty"


def test_a_slot_declared_with_a_capital_fills_its_lower_case_place_in_the_wording():
    from memory_kernel.changes.model import Binding, sentence

    spec = replace(SPEC, wordings=("{sponsor} sponsors {part}",))
    bound = [Binding("Sponsor", "record", "Zeta Labs", "r-zeta", False, None, ())]
    assert sentence(spec, bound) == "Zeta Labs sponsors …"


def test_an_action_with_no_wording_asks_about_no_new_name_and_leaves_it_undecided():
    spec = replace(FIXTURE["sponsor"], wordings=())
    source = Source("m1", "c", "u-dana", "Dana", "Polar Systems will sponsor the afterparty.", "2026-12-05T10:00:00Z")
    question = examine_wire(spec, source, {"sponsor": [POLAR], "target": [PARTY]})
    assert set(question.wire["questions"]) == {"stated", "slot:target"} and question.asked_new["sponsor"] == ()
    verdict, _ = judge_with(answer({"stated": 1.0}, target={"c0": 1.0}), question)
    assert "sponsor" in verdict.undecided and verdict.slots == {"target": PARTY}
