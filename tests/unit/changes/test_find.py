"""What a reading names: the actions among a plan's frames, and a bare yes or no, from plans a real kernel returned."""

from __future__ import annotations

import json
from pathlib import Path

from memory_kernel.changes.find import Found, found_actions, reply_of

PLANS = Path(__file__).parents[2] / "fixtures" / "changes" / "plans"
KNOWN = {"sponsor", "tier", "pledge"}


def plan(name: str) -> dict:
    return json.loads((PLANS / f"{name}.json").read_bytes())["plan"]


def test_a_card_and_a_frame_part_both_name_their_action():
    # two alternates of one action are still one Found, matched by the first in the plan's order
    assert found_actions(plan("card_sponsor"), KNOWN) == [
        Found("sponsor", "card.sponsor.1", {"sponsor": "Zeta Labs", "target": "closing party"})
    ]
    # a frame part has no tool step, so no spans
    assert found_actions(plan("held_badges_ready"), KNOWN) == [Found("pledge", "frame.pledge.promise", {})]


def test_the_spans_are_reported_as_the_reader_wrote_them():
    assert found_actions(plan("vocative_sponsor"), KNOWN)[0].spans["sponsor"] == "Bruno, Zeta Labs"
    assert found_actions(plan("negated_sponsor"), KNOWN)[0].spans["sponsor"] == "Zeta Labs will not"


def test_a_message_nothing_reads_finds_nothing():
    for name in ("nothing_thanks", "asked_sponsor", "held_sponsorship_noun"):
        assert found_actions(plan(name), KNOWN) == []


def test_an_action_outside_the_catalogue_is_ignored():
    assert found_actions(plan("card_tier"), {"sponsor"}) == []


def test_a_construction_id_with_a_suffix_or_another_shape_is_read_by_its_shape():
    p = {
        "frames": [
            {"kind": "tool", "construction": "card.tier.0#v1"},
            {"kind": "tool", "construction": "something.else"},
            {"kind": "tool", "construction": "card.sponsor.0"},
        ],
        "tool_steps": [{"tool": "tier", "args": {"tier": "Gold"}}],
    }
    assert found_actions(p, KNOWN) == [
        Found("tier", "card.tier.0#v1", {"tier": "Gold"}),
        Found("sponsor", "card.sponsor.0", {}),
    ]


def test_an_action_named_with_capitals_hyphens_or_dots_is_found_under_its_catalogue_name():
    # a construction id is lowercase (``card.<name lowercased>.<n>``); the catalogue keeps the name as declared
    p = {
        "frames": [
            {"kind": "tool", "construction": "card.sponsor.0"},
            {"kind": "tool", "construction": "frame.set-tier.put"},
            {"kind": "tool", "construction": "card.paid.v2.1#v1"},
        ],
        "tool_steps": [{"tool": "Sponsor", "args": {"sponsor": "Zeta Labs"}}, {"tool": "paid.v2", "args": {}}],
    }
    assert found_actions(p, {"Sponsor", "set-tier", "paid.v2"}) == [
        Found("Sponsor", "card.sponsor.0", {"sponsor": "Zeta Labs"}),
        Found("set-tier", "frame.set-tier.put", {}),
        Found("paid.v2", "card.paid.v2.1#v1", {}),
    ]


def test_the_spans_of_a_tool_step_are_found_whatever_case_the_step_names_its_tool_in():
    p = {
        "frames": [{"kind": "tool", "construction": "card.sponsor.1"}],
        "tool_steps": [{"tool": "sponsor", "args": {"sponsor": "Zeta Labs"}}],
    }
    assert found_actions(p, {"SPONSOR"}) == [Found("SPONSOR", "card.sponsor.1", {"sponsor": "Zeta Labs"})]


def test_a_plan_with_nothing_in_it_finds_nothing():
    assert found_actions({}, KNOWN) == []
    assert found_actions({"frames": None, "tool_steps": None}, KNOWN) == []
    assert reply_of({}) is None
    assert reply_of({"frames": None}) is None


def test_yes_and_no_are_read_as_replies():
    assert reply_of(plan("reply_yes")) == "yes"
    assert reply_of(plan("reply_yes_capital")) == "yes"
    assert reply_of(plan("reply_no")) == "no"
    assert reply_of(plan("nothing_thanks")) is None
    assert reply_of(plan("reply_no_thanks")) is None
    assert reply_of(plan("card_sponsor")) is None
