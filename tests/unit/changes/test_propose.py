"""Proposals: what an agent asks to have recorded is checked against the messages, judged, then recorded, kept waiting or
refused. Plan fixtures, the real judge fed by a scripted sender, an in-memory store."""

from __future__ import annotations

from dataclasses import replace

import pytest

from memory_kernel.changes.model import Need, Person, Record, proposal_id
from unit.changes.rig import (
    AT,
    DANA,
    NOW,
    PLEDGE,
    PLEDGE_TEXT,
    ROSTER,
    SPONSOR_TEXT,
    ZETA_PARTY,
    Rig,
    backer_tools,
    msg,
    plan_of,
    propose,
    run,
    tools_with,
)

BRUNO = Person("u-bruno", "Bruno")


def test_an_organisers_clean_proposal_is_recorded_at_once():
    rig = Rig()
    outcome, change, reason = propose(rig)
    assert (outcome, reason) == ("recorded", None)
    assert change is not None and change.status == "recorded" and change.needs == ()
    assert (change.origin, change.asked_by, change.resolved_by) == (("requested",), DANA, DANA)
    assert (change.resolved_at, change.created_at, change.said_at) == (NOW, NOW, AT)
    assert change.effect == "link sponsor sponsors target"
    assert change.sentence == "Zeta Labs sponsors the closing party"
    assert change.receipt and len(rig.sent) == 1
    assert rig.store.get(change.id) == change
    assert change.id == proposal_id("sponsor", ["chat-1:m1"], {"sponsor": "r-zeta", "target": "r-closing"})
    [zeta] = [r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "r-zeta"]
    assert zeta["links"][0]["rel"] == "sponsors"


def test_the_same_proposal_from_someone_else_waits_for_a_yes():
    rig = Rig()
    outcome, change, _ = propose(rig, organiser=False)
    assert outcome == "waiting" and change is not None
    assert (change.status, change.needs, change.resolved_by) == ("waiting", (Need("yes", None),), None)
    assert change.effect == "link sponsor sponsors target"


def test_a_proposal_the_messages_negate_is_refused():
    rig = Rig(script={"stated": {"negated": 0.96, "stated": 0.02}})
    source = [msg("Dana", "Zeta Labs will not sponsor the closing party.")]
    assert propose(rig, sources=source) == ("refused", None, "negated")
    assert rig.changes() == [] and len(rig.sent) == 1


@pytest.mark.parametrize("option", ["negated", "conditional", "asked", "hypothetical", "not_about_this"])
def test_each_option_the_judge_can_accept_instead_of_stated_is_the_reason(option):
    rig = Rig(script={"stated": {option: 0.97, "stated": 0.03}})
    assert propose(rig) == ("refused", None, option) and rig.changes() == []


def test_text_the_messages_do_not_contain_is_refused_before_any_judge_call():
    rig = Rig()
    source = [msg("Dana", PLEDGE_TEXT)]
    bad = {**PLEDGE, "what": {"value": "invoices"}}
    assert propose(rig, bad, source, action="pledge") == ("refused", None, "not_in_messages:what")
    assert rig.sent == [] and rig.changes() == []


def test_a_new_name_always_waits_even_for_an_organiser():
    rig = Rig()
    slots = {"sponsor": {"new": "Orbit Media"}, "target": {"record": "r-closing"}}
    source = [msg("Dana", "Orbit Media will sponsor the closing party.")]
    outcome, change, _ = propose(rig, slots, source)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("new_name", "sponsor"), Need("yes", None))
    sponsor = change.bindings[0]
    assert (sponsor.value, sponsor.record_id, sponsor.new) == ("Orbit Media", None, True)


def test_a_new_name_typed_after_the_agents_handle_is_the_only_name_offered():
    """The sentence is the one the parser hangs "@desk" on the name in (on both of its models)."""
    rig = Rig(records=[*ROSTER, Record("r-afterparty", "part", "the afterparty", (), ())])
    slots = {"sponsor": {"new": "Polar Systems"}, "target": {"record": "r-afterparty"}}
    source = [msg("Dana", "@desk Polar Systems will sponsor the afterparty.")]
    outcome, change, _ = propose(rig, slots, source)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("new_name", "sponsor"), Need("yes", None))
    assert [c.name for c in change.bindings[0].candidates] == ["Polar Systems"]


def test_a_proposal_adopts_the_overheard_change_for_that_message():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    sources = [msg("Ana", SPONSOR_TEXT), msg("Dana", "yes, record it", "m2")]
    outcome, change, _ = propose(rig, sources=sources, asked_by=DANA, organiser=False)
    assert outcome == "waiting" and change is not None
    assert (change.id, change.origin, change.asked_by) == (heard.id, ("overheard", "requested"), DANA)
    assert [s.message_id for s in change.sources] == ["m1", "m2"]
    assert len(rig.changes()) == 1 and rig.store.get(heard.id) == change
    again = propose(rig, sources=sources, organiser=False)
    assert again == ("waiting", change, None) and len(rig.sent) == 2  # one to examine, one to propose


def test_an_ignored_overheard_change_is_never_adopted():
    plan = plan_of("negated_sponsor")
    text = plan["turn"]["text"]
    rig = Rig([plan], script={"stated": {"negated": 0.96, "stated": 0.02}})
    [ignored], _ = run(rig.svc.examine([msg("Ana", text)]))
    assert ignored.status == "ignored"
    rig.script = {}  # the proposal's own judge call decides
    outcome, change, _ = propose(rig, sources=[msg("Ana", text)])
    assert outcome == "recorded" and change is not None and change.id != ignored.id
    assert rig.store.get(ignored.id) == ignored and len(rig.changes()) == 2


def test_an_overheard_change_with_other_bindings_is_not_adopted():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    slots = {"sponsor": {"record": "r-acme"}, "target": {"record": "r-closing"}}
    _, change, _ = propose(rig, slots, [msg("Ana", "Acme Robotics and Zeta Labs will sponsor the closing party.")])
    assert change is not None and change.id != heard.id


def test_a_judge_failure_leaves_the_proposal_waiting_for_a_second_look():
    rig = Rig(fail_on={1})
    outcome, change, _ = propose(rig)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("second_look", None), Need("yes", None))
    assert change.receipt is None and [b.record_id for b in change.bindings] == ["r-zeta", "r-closing"]


def test_an_unclear_stated_asks_for_a_second_look():
    rig = Rig(script={"stated": {"stated": 0.5, "negated": 0.5}})
    outcome, change, _ = propose(rig)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("second_look", None), Need("yes", None))


def test_consent_confirm_waits_even_when_clean():
    rig = Rig(tools=tools_with(**{"x-consent": "confirm"}))
    outcome, change, _ = propose(rig)
    assert outcome == "waiting" and change is not None and change.needs == (Need("yes", None),)


def test_no_asker_means_never_recorded_at_once():
    rig = Rig()
    outcome, change, _ = propose(rig, asked_by=None, organiser=True)
    assert outcome == "waiting" and change is not None
    assert change.asked_by is None and change.needs == (Need("yes", None),)


def test_a_slot_the_judge_takes_for_a_different_record_waits_for_a_choice():
    rig = Rig(script={"slot:sponsor": {"c1": 0.95, "none": 0.05}})
    source = [msg("Dana", "Zeta Labs and Acme Robotics will sponsor the closing party.")]
    outcome, change, _ = propose(rig, sources=source)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("choose", "sponsor"), Need("yes", None))
    sponsor = change.bindings[0]
    assert sponsor.record_id == "r-zeta" and [c.record_id for c in sponsor.candidates] == ["r-zeta", "r-acme"]


def test_a_slot_the_judge_takes_for_none_waits_for_a_choice():
    rig = Rig(script={"slot:target": {"none": 0.95, "c0": 0.05}})
    outcome, change, _ = propose(rig)
    assert outcome == "waiting" and change is not None and change.needs == (Need("choose", "target"), Need("yes", None))


def test_the_stored_text_is_the_source_own_spelling():
    rig = Rig()
    outcome, change, _ = propose(rig, PLEDGE, [msg("Dana", PLEDGE_TEXT)], action="pledge")
    assert outcome == "recorded" and change is not None
    by_slot = {b.slot: b for b in change.bindings}
    assert (by_slot["due"].value, by_slot["due"].date) == ("December 20", "2026-12-20")
    assert by_slot["what"].value == "badges"


def test_an_optional_slot_left_out_is_an_unbound_binding():
    rig = Rig()
    slots = {k: v for k, v in PLEDGE.items() if k != "due"}
    _, change, _ = propose(rig, slots, [msg("Dana", PLEDGE_TEXT)], action="pledge")
    assert change is not None and {b.slot: b.value for b in change.bindings}["due"] is None


def test_a_name_across_a_line_break_still_matches_its_message():
    rig = Rig()
    source = [msg("Dana", "Orbit\n  Media will sponsor the closing party.")]
    slots = {"sponsor": {"new": "orbit media"}, "target": {"record": "r-closing"}}
    _, change, _ = propose(rig, slots, source)
    assert change is not None and change.bindings[0].value == "Orbit Media"


def test_an_identical_second_proposal_makes_no_second_judge_call():
    rig = Rig()
    first = propose(rig)
    assert propose(rig) == first and len(rig.sent) == 1 and len(rig.changes()) == 1
    other = [msg("Dana", SPONSOR_TEXT, "m2")]
    waiting = propose(rig, sources=other, organiser=False)
    assert propose(rig, sources=other, organiser=False) == waiting and len(rig.sent) == 2


def test_an_organiser_taking_over_a_clean_waiting_proposal_records_it_after_a_judge_call_of_its_own():
    rig = Rig()
    outcome, waiting, _ = propose(rig, asked_by=BRUNO, organiser=False)
    assert outcome == "waiting" and waiting is not None and waiting.needs == (Need("yes", None),)
    outcome, done, _ = propose(rig, asked_by=DANA, organiser=True)
    assert outcome == "recorded" and done is not None and done.id == waiting.id
    assert (done.status, done.needs, done.resolved_by, done.resolved_at) == ("recorded", (), DANA, NOW)
    assert (
        done.asked_by == BRUNO
        and done.created_at == waiting.created_at
        and done.effect == "link sponsor sponsors target"
    )
    assert len(rig.sent) == 2 and rig.store.get(done.id) == done and len(rig.changes()) == 1


def test_an_organiser_taking_over_does_not_record_when_the_action_needs_a_confirmation():
    rig = Rig(tools=tools_with(**{"x-consent": "confirm"}))
    _, waiting, _ = propose(rig, asked_by=BRUNO, organiser=False)
    outcome, taken, _ = propose(rig, asked_by=DANA, organiser=True)
    assert outcome == "waiting" and taken is not None and taken.id == waiting.id
    assert (taken.asked_by, taken.needs) == (BRUNO, (Need("yes", None),)) and len(rig.sent) == 2


def test_a_non_organiser_asking_again_gets_the_waiting_change_back_with_no_judge_call():
    rig = Rig()
    first = propose(rig, asked_by=BRUNO, organiser=False)
    assert propose(rig, asked_by=DANA, organiser=False) == first and len(rig.sent) == 1


def test_a_taken_over_change_is_judged_over_its_stored_messages_with_the_edited_copy_in_place():
    rig = Rig()
    _, waiting, _ = propose(rig, sources=[msg("Dana", SPONSOR_TEXT, "m1"), msg("Dana", "yes", "m2")], organiser=False)
    assert waiting is not None
    cited = [msg("Dana", "yes, do it", "m2"), msg("Dana", "more", "m3")]
    _, done, _ = propose(rig, sources=cited, organiser=True)
    assert done is not None and done.id == waiting.id
    assert [(s.message_id, s.text) for s in done.sources] == [
        ("m1", SPONSOR_TEXT),
        ("m2", "yes, do it"),
        ("m3", "more"),
    ]
    assert [m["text"] for m in rig.sent[1]["state"]["messages"]] == [SPONSOR_TEXT, "yes, do it", "more"]


def test_an_organiser_citing_a_message_that_now_negates_it_is_refused_and_the_waiting_change_is_only_marked():
    rig = Rig([plan_of("card_sponsor")])
    run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, waiting, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], asked_by=BRUNO, organiser=False)
    assert waiting is not None
    sent = len(rig.sent)
    rig.script = {"stated": {"negated": 0.96, "stated": 0.02}}
    negating = "Zeta Labs will not sponsor the closing party."
    assert propose(rig, sources=[msg("Ana", negating)], organiser=True) == ("refused", None, "negated")
    # still waiting, still the old text: a page click then records it knowing the message changed
    assert len(rig.sent) == sent + 1 and rig.store.get(waiting.id) == replace(waiting, edited_after=True)


def test_an_organiser_adopting_a_clean_overheard_change_records_it_under_its_id():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    outcome, done, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], asked_by=DANA, organiser=True)
    assert outcome == "recorded" and done is not None
    assert (done.id, done.origin, done.resolved_by) == (heard.id, ("overheard", "requested"), DANA)
    assert len(rig.changes()) == 1


def test_an_adopted_change_keeps_the_overheard_message_first_whatever_order_the_agent_cites():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, done, _ = propose(rig, sources=[msg("Dana", "yes", "m2"), msg("Ana", SPONSOR_TEXT)], organiser=False)
    assert done is not None and done.id == heard.id and [s.message_id for s in done.sources] == ["m1", "m2"]


def test_a_recorded_overheard_change_answers_the_same_proposal_without_a_second_change():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    recorded = run(rig.svc.resolve(heard.id, "record", DANA, {}))
    assert propose(rig, sources=[msg("Ana", SPONSOR_TEXT)]) == ("recorded", recorded, None)
    assert len(rig.sent) == 1 and [n["status"] for n in rig.changes()] == ["recorded"]


def test_a_proposal_over_more_messages_is_answered_by_the_standing_change_on_one_of_them():
    rig = Rig()
    _, first, _ = propose(rig)
    outcome, again, _ = propose(rig, sources=[msg("Dana", SPONSOR_TEXT), msg("Dana", "more", "m3")])
    assert outcome == "recorded" and again == first and len(rig.changes()) == 1 and len(rig.sent) == 1


def test_a_different_text_value_over_the_same_messages_is_a_new_change():
    rig = Rig()
    source = [msg("Dana", "I will deliver the badges and the banners to Zeta Labs.")]
    base = {"to": {"record": "r-zeta"}}
    _, one, _ = propose(rig, {**base, "what": {"value": "badges"}}, source, action="pledge")
    outcome, two, _ = propose(rig, {**base, "what": {"value": "banners"}}, source, action="pledge")
    assert one is not None and two is not None and outcome == "recorded" and one.id != two.id
    assert len(rig.changes()) == 2 and len(rig.sent) == 2


def test_a_change_rebound_by_resolve_is_not_the_answer_to_the_original_proposal():
    rig = Rig(script={"slot:sponsor": {"c1": 0.95, "none": 0.05}})
    source = [msg("Dana", "Zeta Labs and Acme Robotics will sponsor the closing party.")]
    _, first, _ = propose(rig, sources=source)
    assert first is not None and first.needs == (Need("choose", "sponsor"), Need("yes", None))
    rebound = run(rig.svc.resolve(first.id, "record", DANA, {"sponsor": {"record": "r-acme"}}))
    assert rebound.bindings[0].record_id == "r-acme"
    rig.script = {}
    outcome, second, _ = propose(rig, sources=source)  # the original binding, Zeta Labs, again
    assert outcome == "recorded" and second is not None and second.id != first.id
    assert second.bindings[0].record_id == "r-zeta" and len(rig.changes()) == 2


@pytest.mark.parametrize("status", ["dismissed", "revoked", "ignored"])
def test_a_change_that_no_longer_stands_stays_as_history_and_the_proposal_is_a_new_change(status):
    rig = Rig()
    _, old, _ = propose(rig, organiser=False)
    assert old is not None
    gone = replace(old, status=status, reason="negated" if status == "ignored" else None)
    rig.store.put(gone)
    outcome, change, _ = propose(rig)
    assert outcome == "recorded" and change is not None and change.id != old.id
    assert rig.store.get(old.id) == gone and len(rig.changes()) == 2 and len(rig.sent) == 2


def test_a_re_delivered_message_leaves_an_adopted_change_alone_whatever_its_source_order():
    plan = plan_of("card_sponsor")
    edited = dict(plan, turn={"text": "Zeta Labs will sponsor the closing party, I think."})
    rig = Rig([plan, edited])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, adopted, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT), msg("Dana", "yes", "m2")], organiser=False)
    assert adopted is not None
    swapped = replace(adopted, sources=tuple(reversed(adopted.sources)))
    rig.store.replace(adopted.id, swapped)
    sent = len(rig.sent)
    assert run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)])) == ([swapped], []) and len(rig.sent) == sent
    [kept], _ = run(rig.svc.examine([msg("Ana", edited["turn"]["text"])]))
    assert (kept.edited_after, kept.asked_by, kept.origin, kept.status) == (
        True,
        DANA,
        ("overheard", "requested"),
        "waiting",
    )
    assert kept.id == heard.id and len(rig.sent) == sent and rig.store.get(kept.id) == kept


def test_an_edited_message_marks_a_recorded_adopted_change_and_never_re_judges_it():
    plan = plan_of("card_sponsor")
    edited = dict(plan, turn={"text": "Zeta Labs will sponsor the closing party, I think."})
    rig = Rig([plan, edited])
    run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, done, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=True)
    assert done is not None and done.status == "recorded"
    sent = len(rig.sent)
    [kept], _ = run(rig.svc.examine([msg("Ana", edited["turn"]["text"])]))
    assert (kept.status, kept.edited_after, kept.asked_by) == ("recorded", True, DANA) and len(rig.sent) == sent


def test_a_known_single_speaker_is_bound_as_the_speaker():
    outcome, change, _ = propose(Rig(tools=backer_tools()), ZETA_PARTY, [msg("Ana", SPONSOR_TEXT)], action="backer")
    assert outcome == "recorded" and change is not None
    assert [(b.slot, b.record_id) for b in change.bindings if b.slot == "speaker"] == [("speaker", "u-ana")]


def test_the_requesters_confirming_message_does_not_make_them_the_speaker():
    rig = Rig(tools=backer_tools())
    carla = replace(msg("Carla", "Zeta Labs will back the closing party.", "m1"), at="2026-12-04T09:00:00Z")
    later = msg("Bruno", "yes, please record it", "m2")  # said later, and Bruno has a person record
    outcome, change, _ = propose(rig, ZETA_PARTY, [carla, later], action="backer", asked_by=BRUNO, organiser=False)
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("speaker", "speaker"), Need("yes", None))
    assert not any(b.slot == "speaker" for b in change.bindings)
    # the same two messages from a single known speaker are bound
    ana = [msg("Ana", "Zeta Labs will back the closing party.", "m1"), msg("Ana", "yes", "m2")]
    _, bound, _ = propose(Rig(tools=backer_tools()), ZETA_PARTY, ana, action="backer", organiser=False)
    assert bound is not None and bound.needs == (Need("yes", None),)


def test_needs_come_in_order_new_name_then_speaker_then_yes():
    rig = Rig(tools=backer_tools())
    source = [msg("Dana", "Orbit Media will sponsor the closing party.")]  # Dana has no person record
    slots = {"sponsor": {"new": "Orbit Media"}, "target": {"record": "r-closing"}}
    _, change, _ = propose(rig, slots, source, action="backer")
    assert change is not None
    assert change.needs == (Need("new_name", "sponsor"), Need("speaker", "speaker"), Need("yes", None))


@pytest.mark.parametrize(
    ("action", "slots", "sources", "reason"),
    [
        ("nope", ZETA_PARTY, "default", "unknown_action"),
        ("sponsor", ZETA_PARTY, [], "no_sources"),
        ("sponsor", {**ZETA_PARTY, "colour": {"value": "red"}}, "default", "unknown_slot:colour"),
        ("sponsor", {"sponsor": {"record": "r-zeta"}}, "default", "missing_slot:target"),
        ("sponsor", {**ZETA_PARTY, "sponsor": {"record": "r-closing"}}, "default", "unknown_record:sponsor"),
        ("sponsor", {**ZETA_PARTY, "sponsor": {"record": "r-gone"}}, "default", "unknown_record:sponsor"),
        ("sponsor", {**ZETA_PARTY, "sponsor": {"value": "Zeta Labs"}}, "default", "unknown_record:sponsor"),
        ("pledge", {**PLEDGE, "what": {"record": "r-zeta"}}, "pledge", "unknown_record:what"),
        ("sponsor", {**ZETA_PARTY, "sponsor": {"new": "Orbit Media"}}, "default", "not_in_messages:sponsor"),
        ("pledge", {**PLEDGE, "due": {"value": "next week"}}, "pledge", "not_in_messages:due"),
        ("pledge", {**PLEDGE, "what": {"value": "  "}}, "pledge", "not_in_messages:what"),
        ("tier", {"sponsor": {"record": "r-zeta"}, "tier": {"value": "Builder Demo Day"}}, "tier", "not_a_choice:tier"),
    ],
)
def test_a_proposal_that_fails_validation_is_refused_with_its_code_and_writes_nothing(action, slots, sources, reason):
    rig = Rig()
    texts = {"pledge": PLEDGE_TEXT, "tier": "Zeta Labs is our Gold sponsor."}
    if sources == "default":
        sources = [msg("Dana", SPONSOR_TEXT)]
    elif sources in ("pledge", "tier"):
        sources = [msg("Dana", texts[sources])]
    assert propose(rig, slots, sources, action=action) == ("refused", None, reason)
    assert rig.sent == [] and rig.changes() == []


def test_the_first_failing_slot_in_the_actions_order_is_the_reason():
    rig = Rig()
    slots = {"target": {"record": "r-zeta"}, "sponsor": {"record": "r-closing"}}  # both wrong; sponsor comes first
    assert propose(rig, slots) == ("refused", None, "unknown_record:sponsor")
    slots = {"target": {"record": "r-zeta"}, "colour": {"value": "red"}, "shape": {"value": "round"}}
    assert propose(rig, slots) == ("refused", None, "unknown_slot:colour")  # unknown slots before any missing one
    assert rig.sent == []


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("badge", PLEDGE_TEXT),  # inside "badges"
        ("old", "Acme Robotics is our Gold sponsor."),
        ("Lab", "Zeta Labs will sponsor the closing party."),
        ("the badges", "I will deliver the"),  # only across two messages
    ],
)
def test_a_value_inside_a_word_or_across_two_messages_is_not_in_the_messages(value, text):
    rig = Rig()
    sources = (
        [msg("Dana", text), msg("Dana", "badges to Zeta Labs", "m2")] if value == "the badges" else [msg("Dana", text)]
    )
    slots = {"to": {"record": "r-zeta"}, "what": {"value": value}}
    assert propose(rig, slots, sources, action="pledge") == ("refused", None, "not_in_messages:what")
    assert rig.sent == []


def test_a_value_that_ends_in_punctuation_passes_on_whole_words():
    rig = Rig()
    slots = {"to": {"record": "r-zeta"}, "what": {"value": "badges."}}
    outcome, change, _ = propose(
        rig, slots, [msg("Dana", "I will deliver the badges. Zeta Labs wants them.")], action="pledge"
    )
    assert outcome == "recorded" and change is not None and change.bindings[1].value == "badges."


def test_a_new_name_that_is_a_known_alias_binds_that_record_instead_of_a_duplicate():
    rig = Rig()
    slots = {"sponsor": {"new": "acme"}, "target": {"record": "r-closing"}}
    outcome, change, _ = propose(rig, slots, [msg("Dana", "Acme will sponsor the closing party.")])
    assert outcome == "recorded" and change is not None
    assert (change.bindings[0].record_id, change.bindings[0].new) == ("r-acme", False)
    assert len(rig.store.records()) == len(ROSTER)


def test_a_choices_slot_is_checked_and_judged():
    rig = Rig()
    slots = {"sponsor": {"record": "r-zeta"}, "tier": {"value": "gold"}}
    outcome, change, _ = propose(rig, slots, [msg("Dana", "Zeta Labs is our Gold sponsor.")], action="tier")
    assert outcome == "recorded" and change is not None
    assert {b.slot: b.value for b in change.bindings}["tier"] == "Gold"


# -- a proposal over a message whose text has changed ----------------------------------------------------------------

AGREED = "Zeta Labs will sponsor the closing party, as agreed."
NOT_SPONSORING = "Zeta Labs will not sponsor the closing party."
NEGATED = {"stated": {"negated": 0.96, "stated": 0.02}}
UNSURE = {"stated": {"stated": 0.5, "negated": 0.45}}


def dana(text: str, message_id: str = "m1") -> list:
    return [msg("Dana", text, message_id, speaker_id="u-dana")]


def stored(rig: Rig, change_id: str):
    change = rig.store.get(change_id)
    assert change is not None
    return change


@pytest.mark.parametrize(("asker", "organiser"), [(DANA, True), (BRUNO, False)])
def test_a_recorded_change_over_an_edited_text_the_judge_still_calls_stated_is_rewritten_from_it(asker, organiser):
    rig = Rig()
    _, recorded, _ = propose(rig)
    assert recorded is not None and recorded.status == "recorded"
    outcome, again, reason = propose(rig, sources=dana(AGREED), asked_by=asker, organiser=organiser)
    assert (outcome, reason) == ("recorded", None) and again is not None
    assert again.id == recorded.id and [s.text for s in again.sources] == [AGREED] and again.edited_after is False
    assert (again.status, again.resolved_by, again.resolved_at, again.asked_by) == ("recorded", DANA, NOW, DANA)
    assert (again.created_at, again.said_at, again.bindings) == (
        recorded.created_at,
        recorded.said_at,
        recorded.bindings,
    )
    assert again.receipt != recorded.receipt and stored(rig, again.id) == again
    assert len(rig.sent) == 2 and len(rig.changes()) == 1
    assert [m["text"] for m in rig.sent[1]["state"]["messages"]] == [AGREED]


@pytest.mark.parametrize(("asker", "organiser"), [(DANA, True), (BRUNO, False)])
def test_a_recorded_change_over_an_edited_text_the_judge_does_not_call_stated_is_refused_and_marked(asker, organiser):
    rig = Rig()
    _, recorded, _ = propose(rig)
    assert recorded is not None
    rig.script = NEGATED
    assert propose(rig, sources=dana(NOT_SPONSORING), asked_by=asker, organiser=organiser) == (
        "refused",
        None,
        "negated",
    )
    assert stored(rig, recorded.id) == replace(recorded, edited_after=True)  # still recorded, its old text, marked
    assert len(rig.sent) == 2 and len(rig.changes()) == 1


@pytest.mark.parametrize(("asker", "organiser"), [(DANA, True), (BRUNO, False)])
def test_a_waiting_asked_for_change_over_a_negating_text_is_refused_and_marked(asker, organiser):
    rig = Rig()
    _, waiting, _ = propose(rig, asked_by=BRUNO, organiser=False)
    assert waiting is not None and waiting.status == "waiting"
    rig.script = NEGATED
    assert propose(rig, sources=dana(NOT_SPONSORING), asked_by=asker, organiser=organiser) == (
        "refused",
        None,
        "negated",
    )
    assert stored(rig, waiting.id) == replace(waiting, edited_after=True) and len(rig.sent) == 2


@pytest.mark.parametrize(("asker", "organiser", "status"), [(DANA, True, "recorded"), (BRUNO, False, "waiting")])
def test_a_waiting_asked_for_change_over_an_edited_text_still_stating_it_is_taken_over_unmarked(
    asker, organiser, status
):
    rig = Rig()
    _, waiting, _ = propose(rig, asked_by=BRUNO, organiser=False)
    assert waiting is not None
    outcome, again, _ = propose(rig, sources=dana(AGREED), asked_by=asker, organiser=organiser)
    assert outcome == status and again is not None and again.id == waiting.id and again.asked_by == BRUNO
    assert [s.text for s in again.sources] == [AGREED] and again.edited_after is False
    assert len(rig.sent) == 2 and len(rig.changes()) == 1 and stored(rig, again.id) == again


def test_the_same_text_again_makes_no_judge_call_and_no_mark():
    rig = Rig()
    _, recorded, _ = propose(rig)
    for organiser in (True, False):
        assert propose(rig, asked_by=BRUNO, organiser=organiser) == ("recorded", recorded, None)
    assert len(rig.sent) == 1 and stored(rig, recorded.id) == recorded


def test_two_cited_messages_of_which_one_changed():
    rig = Rig()
    yes, yes_edited = "yes, record it", "yes, record it please"
    _, recorded, _ = propose(rig, sources=[*dana(SPONSOR_TEXT), *dana(yes, "m2")])
    assert recorded is not None and recorded.status == "recorded"
    outcome, again, _ = propose(rig, sources=[*dana(SPONSOR_TEXT), *dana(yes_edited, "m2")])
    assert outcome == "recorded" and again is not None and again.id == recorded.id
    assert [s.text for s in again.sources] == [SPONSOR_TEXT, yes_edited] and again.edited_after is False
    assert len(rig.sent) == 2 and len(rig.changes()) == 1
    # citing only the changed one: rewritten from it, but the message not sent again keeps the change marked
    outcome, third, _ = propose(rig, sources=dana("yes, record it now", "m2"))
    assert outcome == "recorded" and third is not None and third.id == recorded.id
    assert [s.text for s in third.sources] == [SPONSOR_TEXT, "yes, record it now"] and third.edited_after is True


def test_a_recorded_change_over_an_edited_text_the_judge_is_unsure_of_stays_and_the_proposal_waits_beside_it():
    rig = Rig()
    _, recorded, _ = propose(rig)
    assert recorded is not None
    rig.script = UNSURE
    outcome, fresh, _ = propose(rig, sources=dana(AGREED))
    assert outcome == "waiting" and fresh is not None and fresh.id != recorded.id
    assert (Need("second_look", None) in fresh.needs) and [s.text for s in fresh.sources] == [AGREED]
    assert stored(rig, recorded.id) == replace(recorded, edited_after=True)
    again = propose(rig, sources=dana(AGREED))  # asked again: the waiting one is taken over, not a third change
    assert again[0] == "waiting" and again[1] is not None and again[1].id == fresh.id and len(rig.changes()) == 2


def test_a_judge_failure_over_an_edited_text_leaves_the_recorded_change_marked():
    rig = Rig(fail_on=(2,))
    _, recorded, _ = propose(rig)
    assert recorded is not None
    outcome, fresh, _ = propose(rig, sources=dana(AGREED))
    assert outcome == "waiting" and fresh is not None and fresh.id != recorded.id
    assert stored(rig, recorded.id) == replace(recorded, edited_after=True)


def test_a_proposal_refused_before_the_judge_still_marks_the_changes_over_its_edited_text():
    rig = Rig()
    _, recorded, _ = propose(rig)
    assert recorded is not None
    refused = propose(rig, {**ZETA_PARTY, "colour": {"value": "red"}}, dana(AGREED))
    assert refused == ("refused", None, "unknown_slot:colour") and len(rig.sent) == 1
    assert stored(rig, recorded.id) == replace(recorded, edited_after=True)  # the text changed, whatever was asked
    unknown = Rig()
    _, other, _ = propose(unknown)
    assert other is not None
    assert propose(unknown, action="nothing", sources=dana(AGREED)) == ("refused", None, "unknown_action")
    assert stored(unknown, other.id) == replace(other, edited_after=True)


# -- a new name, asked as the action's own sentence ---------------------------------------------------------------------

POLAR = {"sponsor": {"new": "Polar Systems"}, "target": {"record": "r-afterparty"}}
POLAR_TEXT = "@desk Polar Systems will sponsor the afterparty."
WITH_AFTERPARTY = [*ROSTER, Record("r-afterparty", "part", "the afterparty", (), ())]


def test_a_new_sponsor_asked_from_chat_waits_for_its_name_and_a_yes_then_records():
    """The staging case of 2026-12-06: the one new name is asked about on its own, as the action's sentence."""
    rig = Rig(records=WITH_AFTERPARTY, script={"new:sponsor:0": 0.96})
    outcome, change, _ = propose(rig, POLAR, [msg("Dana", POLAR_TEXT)])
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("new_name", "sponsor"), Need("yes", None))
    [wire] = rig.sent
    # the name is new for every record slot it could fill: the part's choice is asked first, and wins
    assert set(wire["questions"]) == {"stated", "slot:target", "new:sponsor:0", "new:target:1"}
    assert list(wire["questions"]["slot:target"]["criteria"]) == ["c0", "none"]
    assert wire["questions"]["new:sponsor:0"] == {
        "type": "noul",
        "instructions": "The messages say this: Polar Systems sponsors the afterparty",
    }
    assert change.receipt["probabilities"]["new:sponsor:0"] == {"yes": 0.96}
    done = run(rig.svc.resolve(change.id, "record", BRUNO, {"sponsor": {"new": "Polar Systems"}}))
    assert done.status == "recorded" and done.sentence == "Polar Systems sponsors the afterparty"
    assert any(r.name == "Polar Systems" and r.kind == "sponsor" for r in rig.store.records())
    assert len(rig.sent) == 1  # the yes costs no second question


@pytest.mark.parametrize("p", [0.6, 0.1])
def test_a_new_name_the_judge_does_not_take_waits_for_a_choice(p):
    rig = Rig(records=WITH_AFTERPARTY, script={"new:sponsor:0": p})
    outcome, change, _ = propose(rig, POLAR, [msg("Dana", POLAR_TEXT)])
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("choose", "sponsor"), Need("yes", None))


def test_a_known_record_the_messages_name_wins_over_the_new_name_asked_for():
    rig = Rig(records=WITH_AFTERPARTY, script={"slot:sponsor": {"c1": 0.95, "none": 0.05}, "new:sponsor:0": 0.9})
    text = "Polar Systems is out, Zeta Labs will sponsor the afterparty."
    outcome, change, _ = propose(rig, POLAR, [msg("Dana", text)])
    assert outcome == "waiting" and change is not None
    assert change.needs == (Need("choose", "sponsor"), Need("yes", None))
    assert [c.name for c in change.bindings[0].candidates] == ["Polar Systems", "Zeta Labs"]


# -- a catalogue that declares no questions ------------------------------------------------------------------------------


def test_an_action_without_questions_is_refused_with_no_judge_call_and_nothing_written():
    rig = Rig(judge=None)
    assert propose(rig) == ("refused", None, "no_questions")
    assert propose(rig, action="nothing") == ("refused", None, "unknown_action")  # an unknown action is told first
    assert rig.sent == [] and rig.changes() == []


def test_a_refusal_for_no_questions_still_marks_the_changes_over_an_edited_message():
    rig = Rig()
    _, recorded, _ = propose(rig)
    assert recorded is not None and recorded.status == "recorded"
    rig.specs = Rig(judge=None).specs  # the same actions as a catalogue from before the questions moved has them
    edited = [msg("Dana", "Zeta Labs will not sponsor the closing party.", speaker_id="u-dana")]
    assert propose(rig, sources=edited) == ("refused", None, "no_questions")
    assert rig.store.get(recorded.id) == replace(recorded, edited_after=True) and len(rig.sent) == 1
