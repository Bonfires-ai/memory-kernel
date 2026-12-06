"""Examining messages: plan fixtures read by a fake reader, the real judge fed by a scripted sender, an in-memory store."""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.judge import Judge
from memory_kernel.changes.model import Need, Person, Record, overheard_id
from memory_kernel.changes.service import Changes
from unit.changes.memory_store import MemoryChangeStore
from unit.changes.rig import AT, CATALOGUE, DANA, JUDGE, NOW, ROSTER, SPONSOR_TEXT, Rig, msg, plan_of, propose, run

OTHER_SPONSOR = "Acme Robotics will sponsor the closing party."
ACME = {"sponsor": {"record": "r-acme"}, "target": {"record": "r-closing"}}
NEG_TEXT = "Zeta Labs will not sponsor the closing party."
NEGATED = {"stated": {"negated": 0.96, "stated": 0.02}}
NO_ACTION = "Never mind, forget what I said."


def test_nothing_found_means_no_judge_call_and_no_change():
    text = plan_of("nothing_thanks")["turn"]["text"]
    rig = Rig([plan_of("nothing_thanks")])
    assert run(rig.svc.examine([msg("Ana", text)])) == ([], [])
    assert rig.sent == [] and rig.changes() == []


def test_a_stated_sponsorship_waits_with_both_records_bound():
    rig = Rig([plan_of("card_sponsor")])
    [change], unexamined = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party.")]))
    assert unexamined == []
    assert (change.status, change.origin, change.needs) == ("waiting", ("overheard",), ())
    assert change.sentence == "Zeta Labs sponsors the closing party"
    assert [(b.slot, b.record_id, b.value, b.new) for b in change.bindings] == [
        ("sponsor", "r-zeta", "Zeta Labs", False),
        ("target", "r-closing", "the closing party", False),
    ]
    assert change.id == overheard_id("sponsor", "chat-1:m1")
    assert (change.matched, change.said_at, change.created_at, change.effect) == (
        "card.sponsor.1",
        AT,
        NOW,
        "link sponsor sponsors target",
    )
    assert (change.asked_by, change.resolved_by, change.revoked_by, change.edited_after) == (None, None, None, False)
    assert change.receipt and change.receipt["probabilities"]["stated"]["stated"] == 0.97
    assert rig.store.get(change.id) == change and len(rig.sent) == 1


def test_an_action_named_with_a_capital_or_a_hyphen_is_found_and_stored_under_its_catalogue_name():
    tools = copy.deepcopy(CATALOGUE)
    next(t for t in tools if t["name"] == "sponsor")["name"] = "Sponsor"
    next(t for t in tools if t["name"] == "tier")["name"] = "set-tier"
    tier = json.loads(json.dumps(plan_of("card_tier")).replace("card.tier.", "card.set-tier."))
    tier["plan"]["tool_steps"][0]["tool"] = "set-tier"
    rig = Rig([plan_of("card_sponsor"), tier], tools=tools)
    changes, unexamined = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT, "m1"), msg("Ana", tier["turn"]["text"], "m2")]))
    assert unexamined == [] and [(c.action, c.matched) for c in changes] == [
        ("Sponsor", "card.sponsor.1"),
        ("set-tier", "card.set-tier.0"),
    ]
    assert changes[1].bindings[1].value == "Gold" and len(rig.sent) == 2


def test_a_negated_line_is_stored_as_ignored_with_the_reason():
    rig = Rig([plan_of("negated_sponsor")], script={"stated": {"negated": 0.96, "stated": 0.02}})
    [change], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will not sponsor the closing party.")]))
    assert (change.status, change.reason, change.needs) == ("ignored", "negated", ())
    assert change.bindings[0].record_id == "r-zeta"
    assert rig.store.get(change.id) == change


def test_an_unknown_sponsor_waits_on_a_new_name():
    rig = Rig([plan_of("card_sponsor")], records=[r for r in ROSTER if r.id != "r-zeta"])
    [change], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party.")]))
    assert change.status == "waiting" and change.needs == (Need("new_name", "sponsor"),)
    sponsor = change.bindings[0]
    assert (sponsor.value, sponsor.record_id, sponsor.new) == ("Zeta Labs", None, True)
    assert change.sentence == "Zeta Labs sponsors the closing party"


def test_a_promise_keeps_its_text_and_gets_a_date():
    # the parser offers "December" as a new name for the recipient; the judge says it is none of the options
    rig = Rig([plan_of("card_pledge")], script={"new:to:0": 0.03})
    [change], _ = run(rig.svc.examine([msg("Carla", "I will deliver the badges by December 20.")]))
    by_slot = {b.slot: b for b in change.bindings}
    assert (by_slot["due"].value, by_slot["due"].date) == ("December 20", "2026-12-20")
    assert (by_slot["what"].value, by_slot["what"].date) == ("badges", None)
    # the required recipient is decided none, so it is still to choose; the optional date and the text are not needs
    assert change.needs == (Need("choose", "to"),)


def test_a_date_that_resolves_to_nothing_keeps_its_text_and_an_iso_date_is_kept():
    plan = copy.deepcopy(plan_of("card_pledge"))
    for span, date in (("sometime soon", None), ("2026-12-24", "2026-12-24")):
        plan["plan"]["tool_steps"][0]["args"]["due"] = span
        rig = Rig([plan])
        [change], _ = run(rig.svc.examine([msg("Carla", plan["turn"]["text"])]))
        due = {b.slot: b for b in change.bindings}["due"]
        assert (due.value, due.date) == (span, date)


def test_the_same_message_twice_gives_the_same_change_and_one_judge_call():
    rig = Rig([plan_of("card_sponsor")])
    text = "Zeta Labs will sponsor the closing party."
    [first], _ = run(rig.svc.examine([msg("Ana", text)]))
    [second], _ = run(rig.svc.examine([msg("Ana", text)]))
    assert second == first and len(rig.sent) == 1 and len(rig.changes()) == 1


def test_an_edit_replaces_a_waiting_change_and_marks_a_recorded_one():
    plan = plan_of("card_sponsor")
    edited = dict(plan, turn={"text": "Zeta Labs will sponsor the closing party, I think."})
    rig = Rig([plan, edited])
    [first], _ = run(rig.svc.examine([msg("Ana", plan["turn"]["text"])]))
    [second], _ = run(rig.svc.examine([msg("Ana", edited["turn"]["text"])]))
    assert second.id == first.id and second.sources[0].text.endswith("I think.") and len(rig.sent) == 2
    assert rig.store.get(first.id) == second and len(rig.changes()) == 1

    recorded = replace(second, status="recorded")
    rig.store.put(recorded)
    [third], _ = run(rig.svc.examine([msg("Ana", plan["turn"]["text"])]))
    assert (third.status, third.edited_after, third.sources) == ("recorded", True, recorded.sources)
    assert rig.store.get(first.id) == third and len(rig.sent) == 2


def test_dismissed_and_revoked_changes_are_left_exactly_as_they_are():
    plan = plan_of("card_sponsor")
    rig = Rig([dict(plan, turn={"text": "Zeta Labs will sponsor the closing party, honest."})])
    [made], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party, honest.")]))
    for status in ("dismissed", "revoked"):
        kept = replace(made, status=status, sources=(msg("Ana", "something older"),))
        rig.store.put(kept)
        [back], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party, honest.")]))
        marked = replace(kept, edited_after=True)  # only the mark is written: its text is now said otherwise
        assert back == marked and rig.store.get(made.id) == marked
    assert len(rig.sent) == 1


def test_a_judge_failure_writes_nothing_and_reports_the_message():
    rig = Rig([plan_of("card_sponsor")], fail_on={1})
    text = "Zeta Labs will sponsor the closing party."
    assert run(rig.svc.examine([msg("Ana", text, "m1"), msg("Bruno", "hello", "m2")])) == ([], ["m1"])
    assert rig.changes() == []


def test_a_message_naming_two_actions_gives_two_changes_and_two_judge_calls():
    rig = Rig(plans=[_two_actions()])
    changes, unexamined = run(rig.svc.examine([msg("Ana", _TWO_TEXT)]))
    assert unexamined == [] and len(rig.sent) == 2
    assert [c.action for c in changes] == ["sponsor", "tier"]
    assert changes[0].id != changes[1].id and len(rig.changes()) == 2
    assert {b.slot: b.value for b in changes[1].bindings}["tier"] == "Gold"


def test_a_judge_failure_on_the_second_action_writes_nothing_for_that_message():
    rig = Rig(plans=[_two_actions()], fail_on={2})
    assert run(rig.svc.examine([msg("Ana", _TWO_TEXT)])) == ([], ["m1"])
    assert rig.changes() == [] and len(rig.sent) == 2


def test_a_reader_that_raises_reports_the_message_and_the_others_go_on():
    rig = Rig([plan_of("card_sponsor")])
    changes, unexamined = run(
        rig.svc.examine([msg("Ana", "boom", "m1"), msg("Ana", "Zeta Labs will sponsor the closing party.", "m2")])
    )
    assert unexamined == ["m1"] and [c.id for c in changes] == [overheard_id("sponsor", "chat-1:m2")]


def test_the_vocative_line_binds_zeta_labs_and_never_offers_bruno_for_the_sponsor():
    rig = Rig([plan_of("vocative_sponsor")], script={"slot:sponsor": {"c0": 0.95, "none": 0.05}})
    [change], _ = run(rig.svc.examine([msg("Ana", "Bruno, Zeta Labs will sponsor the closing party.")]))
    assert change.bindings[0].record_id == "r-zeta" and change.needs == ()
    assert rig.sent[0]["state"]["slots"]["sponsor"]["options"] == ["Zeta Labs"]
    assert "Bruno" not in json.dumps(rig.sent[0]["questions"])


def test_a_choice_the_judge_cannot_decide_stays_open_and_an_unclear_stated_asks_for_a_second_look():
    rig = Rig(
        [plan_of("card_sponsor")],
        script={"slot:sponsor": {"c0": 0.5, "none": 0.5}, "stated": {"stated": 0.5, "negated": 0.5}},
    )
    [change], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party.")]))
    assert change.status == "waiting"
    assert change.needs == (Need("choose", "sponsor"), Need("second_look", None))
    assert change.bindings[0].value is None and change.bindings[0].candidates[0].record_id == "r-zeta"
    assert change.sentence == "… sponsors the closing party"


def test_an_effect_on_the_speaker_needs_a_record_that_lists_the_speaker():
    tools = copy.deepcopy(CATALOGUE)
    tool = next(t for t in tools if t["name"] == "sponsor")
    tool["name"], tool["x-effect"] = "backer", "add speaker backs {sponsor}"
    plan = copy.deepcopy(plan_of("card_sponsor"))
    plan["plan"]["frames"] = [
        dict(f, construction=f["construction"].replace("sponsor", "backer")) for f in plan["plan"]["frames"]
    ]
    plan["plan"]["tool_steps"][0]["tool"] = "backer"
    text = plan["turn"]["text"]
    known = Rig([plan], tools=tools)
    [change], _ = run(known.svc.examine([msg("Ana", text)]))
    assert change.needs == ()
    stranger = Rig([plan], tools=tools)
    [change], _ = run(stranger.svc.examine([msg("Zed", text, speaker_id="u-zed")]))
    assert change.needs == (Need("speaker", "speaker"),)


def part_plan(text: str, word: str = "record") -> dict:
    """A reading in which only a frame part of the sponsor action applied: the action is named, no words for a slot."""
    frame = {"kind": "tool", "name": "sponsor", "construction": f"frame.sponsor.{word}", "roles": {}}
    return {"turn": {"text": text}, "plan": {"frames": [frame], "tool_steps": []}}


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_message_with_an_actions_word_and_nothing_for_any_slot_is_not_kept_and_the_judge_is_not_asked(dry_run):
    """ "@desk please record that": "record" is a word of the sponsor action, and the message names no sponsor and no
    part of the event. Nobody could choose anything on such a row."""
    text = "@desk please record that"
    rig = Rig([part_plan(text)])
    assert run(rig.svc.examine([msg("Dana", text)], dry_run=dry_run)) == ([], [])
    assert rig.sent == [] and rig.changes() == []


def test_an_actions_word_beside_a_name_is_still_examined():
    text = "Please record Zeta Labs for the closing party."
    rig = Rig([part_plan(text)])
    [change], _ = run(rig.svc.examine([msg("Dana", text)]))
    assert (change.status, change.matched, len(rig.sent)) == ("waiting", "frame.sponsor.record", 1)
    assert [b.record_id for b in change.bindings] == ["r-zeta", "r-closing"]


def test_a_wording_read_whole_is_kept_when_its_words_are_on_no_record():
    """The reader's own words for a slot are something to go on, even when no record or new name matches them."""
    plan = copy.deepcopy(plan_of("card_sponsor"))
    text = "the bank will sponsor the dinner"
    plan["turn"]["text"] = text
    plan["plan"]["tool_steps"][0]["args"] = {"sponsor": "the bank", "target": "the dinner"}
    rig = Rig([plan])
    [change], _ = run(rig.svc.examine([msg("Ana", text)]))
    assert (change.status, change.needs) == ("waiting", (Need("choose", "sponsor"), Need("choose", "target")))
    assert rig.store.get(change.id) == change


def test_an_edit_down_to_an_actions_word_alone_marks_the_old_reading_and_writes_no_new_one():
    edited = "please record that"
    rig = Rig([plan_of("card_sponsor"), part_plan(edited)])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    assert run(rig.svc.examine([msg("Ana", edited)])) == ([], [])
    assert rig.store.get(heard.id) == replace(heard, edited_after=True) and len(rig.sent) == 1


def test_a_dry_run_computes_and_calls_the_judge_but_writes_nothing():
    rig = Rig([plan_of("card_sponsor")])
    [change], _ = run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party.")], dry_run=True))
    assert change.status == "waiting" and len(rig.sent) == 1 and rig.changes() == []


def test_a_removed_action_is_skipped_silently():
    rig = Rig([plan_of("card_sponsor")], tools=[t for t in CATALOGUE if t["name"] != "sponsor"])
    assert run(rig.svc.examine([msg("Ana", "Zeta Labs will sponsor the closing party.")])) == ([], [])
    assert rig.sent == []


@pytest.mark.parametrize("text", ["", "👍", "Zeta Labs will sponsor the closing party. " * 250])
def test_an_empty_an_emoji_only_and_a_ten_thousand_character_message_do_not_raise(text):
    rig = Rig()
    assert run(rig.svc.examine([msg("Ana", text)])) == ([], []) and rig.sent == []


_TWO_TEXT = "Zeta Labs will sponsor the closing party. Acme Robotics is our Gold sponsor."


def _two_actions() -> dict:
    """The two real plans of one sentence each, read as the plan of one message of two sentences."""
    one, two = plan_of("card_sponsor")["plan"], plan_of("card_tier")["plan"]
    both = {"frames": [*one["frames"], *two["frames"]], "tool_steps": [*one["tool_steps"], *two["tool_steps"]]}
    return {"turn": {"text": _TWO_TEXT}, "plan": both}


class FlakyStore(MemoryChangeStore):
    """A memory store whose writes can fail, and whose first read of a change can trigger a hook (a person acting)."""

    def __init__(self, fail_replace_on=(), on_first_get=None):
        super().__init__()
        self.fail_replace_on, self.on_first_get = set(fail_replace_on), on_first_get
        self.replaces, self.gets = 0, 0

    def get(self, change_id):
        self.gets += 1
        found = super().get(change_id)
        if self.gets == 1 and self.on_first_get:
            self.on_first_get(self)
        return found

    def replace(self, old_id, new):
        self.replaces += 1
        if self.replaces in self.fail_replace_on:
            raise RuntimeError("the store fell over")
        super().replace(old_id, new)


def _rig_on(store: MemoryChangeStore, plans) -> Rig:
    rig = Rig(plans)
    store.put_records(list(ROSTER))
    rig.store = store
    specs = actions_of(CATALOGUE, JUDGE)
    rig.svc = Changes(store, rig._read, Judge(rig._send), lambda: specs, lambda: NOW)
    return rig


def test_the_same_message_id_in_two_chats_gives_two_changes_and_an_edit_in_one_leaves_the_other():
    plan = plan_of("card_sponsor")
    edited = dict(plan, turn={"text": "Zeta Labs will sponsor the closing party, I think."})
    rig = Rig([plan, edited])
    text = plan["turn"]["text"]
    [a], _ = run(rig.svc.examine([msg("Ana", text, "7", chat_id="chat-a")]))
    [b], _ = run(rig.svc.examine([msg("Ana", text, "7", chat_id="chat-b")]))
    assert a.id != b.id and len(rig.changes()) == 2 and len(rig.sent) == 2
    run(rig.svc.examine([msg("Ana", edited["turn"]["text"], "7", chat_id="chat-a")]))
    assert rig.store.get(b.id) == b and rig.store.get(a.id).sources[0].text.endswith("I think.")


def test_a_store_that_fails_on_the_second_action_keeps_the_first_and_reports_the_message():
    store = FlakyStore(fail_replace_on={2})
    rig = _rig_on(store, [_two_actions()])
    changes, unexamined = run(rig.svc.examine([msg("Ana", _TWO_TEXT, "m1"), msg("Ana", "hello", "m2")]))
    assert unexamined == ["m1"]
    assert [c.action for c in changes] == ["sponsor"]
    assert [n["action"] for n in rig.changes()] == ["sponsor"]
    # examining the same text again returns the stored one and examines the missing one
    again, unexamined = run(rig.svc.examine([msg("Ana", _TWO_TEXT, "m1")]))
    assert unexamined == [] and [c.action for c in again] == ["sponsor", "tier"] and len(rig.sent) == 3


def test_a_store_that_raises_for_one_message_does_not_stop_the_next():
    store = FlakyStore(fail_replace_on={1})
    rig = _rig_on(store, [plan_of("card_sponsor")])
    text = plan_of("card_sponsor")["turn"]["text"]
    changes, unexamined = run(rig.svc.examine([msg("Ana", text, "m1"), msg("Ana", text, "m2")]))
    assert unexamined == ["m1"] and [c.id for c in changes] == [overheard_id("sponsor", "chat-1:m2")]
    assert [n["id"] for n in rig.changes()] == [c.id for c in changes]


def test_a_sponsor_record_that_lists_the_speaker_does_not_satisfy_the_speaker_need():
    tools = copy.deepcopy(CATALOGUE)
    tool = next(t for t in tools if t["name"] == "sponsor")
    tool["name"], tool["x-effect"] = "backer", "add speaker backs {sponsor}"
    plan = copy.deepcopy(plan_of("card_sponsor"))
    plan["plan"]["frames"] = [
        dict(f, construction=f["construction"].replace("sponsor", "backer")) for f in plan["plan"]["frames"]
    ]
    plan["plan"]["tool_steps"][0]["tool"] = "backer"
    roster = [*ROSTER, Record("r-odd", "sponsor", "Odd Sponsor", (), ("u-zed",))]
    rig = Rig([plan], tools=tools, records=roster)
    [change], _ = run(rig.svc.examine([msg("Zed", plan["turn"]["text"], speaker_id="u-zed")]))
    assert change.needs == (Need("speaker", "speaker"),)


# -- edits: every change still holding an old text of the message is marked; only a rewritten one is not --------------


def test_an_overheard_change_an_edit_does_not_rewrite_is_marked_and_stays_marked_when_recorded():
    plan = plan_of("card_sponsor")
    rig = Rig([plan, dict(plan, turn={"text": OTHER_SPONSOR})])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, acme, _ = propose(rig, ACME, [msg("Ana", OTHER_SPONSOR)], organiser=True)
    assert acme is not None and acme.status == "recorded" and acme.id != heard.id
    # the edit's reading (Acme Robotics) is said by the recorded proposal already: nothing new, the old row stays
    assert run(rig.svc.examine([msg("Ana", OTHER_SPONSOR)])) == ([], [])
    assert rig.store.get(heard.id) == replace(heard, edited_after=True) and len(rig.changes()) == 2
    done = run(rig.svc.resolve(heard.id, "record", DANA, {}))
    assert (done.status, done.edited_after, done.sources) == ("recorded", True, heard.sources)


@pytest.mark.parametrize(
    ("fixture", "script", "status"), [("card_sponsor", {}, "waiting"), ("negated_sponsor", NEGATED, "ignored")]
)
def test_an_edit_that_names_no_action_marks_the_messages_own_overheard_change(fixture, script, status):
    plan = plan_of(fixture)
    rig = Rig([plan], script=script)
    [heard], _ = run(rig.svc.examine([msg("Ana", plan["turn"]["text"])]))
    assert heard.status == status
    assert run(rig.svc.examine([msg("Ana", NO_ACTION)])) == ([], [])
    assert rig.store.get(heard.id) == replace(heard, edited_after=True) and len(rig.sent) == 1


def test_a_judge_failure_on_an_edit_still_writes_the_marks_and_examining_again_goes_on():
    store = FlakyStore()
    rig = _rig_on(store, [plan_of("negated_sponsor")])
    _, done, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=True)
    assert done is not None and done.status == "recorded"
    rig.fail_on, rig.script = {2}, NEGATED  # the proposal made call 1; the examining's call fails
    assert run(rig.svc.examine([msg("Ana", NEG_TEXT)])) == ([], ["m1"])
    marked = replace(done, edited_after=True)
    assert rig.store.get(done.id) == marked and len(rig.changes()) == 1  # the mark, and no reading
    writes = store.replaces
    [ignored], unexamined = run(rig.svc.examine([msg("Ana", NEG_TEXT)]))
    assert unexamined == [] and (ignored.status, ignored.reason, ignored.edited_after) == ("ignored", "negated", False)
    assert store.replaces == writes + 1 and rig.store.get(done.id) == marked  # only the reading is written


def test_a_dry_run_of_an_edit_writes_no_mark():
    plan = plan_of("card_sponsor")
    rig = Rig([plan, dict(plan, turn={"text": OTHER_SPONSOR})])
    run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    propose(rig, ACME, [msg("Ana", OTHER_SPONSOR)], organiser=True)
    before = rig.changes()
    for text in (NO_ACTION, OTHER_SPONSOR, SPONSOR_TEXT):
        run(rig.svc.examine([msg("Ana", text)], dry_run=True))
        assert rig.changes() == before


def test_an_ignored_reading_replaces_the_stale_overheard_change_even_beside_a_recorded_change_that_says_it():
    plan = plan_of("card_sponsor")
    rig = Rig([dict(plan, turn={"text": OTHER_SPONSOR}), plan_of("negated_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", OTHER_SPONSOR)]))
    _, zeta, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=True)
    assert zeta is not None and zeta.status == "recorded" and zeta.id != heard.id
    rig.script = NEGATED
    [now], _ = run(rig.svc.examine([msg("Ana", NEG_TEXT)]))
    assert (now.id, now.status, now.reason, now.edited_after) == (heard.id, "ignored", "negated", False)
    assert now.sources[0].text == NEG_TEXT and rig.store.get(heard.id) == now
    assert rig.store.get(zeta.id) == replace(zeta, edited_after=True)


# -- a catalogue that declares no questions ------------------------------------------------------------------------------


def test_a_message_naming_an_action_without_questions_is_unexamined_and_nothing_is_asked_or_written():
    rig = Rig([plan_of("card_sponsor")], judge=None)
    assert run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)])) == ([], ["m1"])
    assert rig.sent == [] and rig.changes() == []


def test_an_action_without_questions_still_marks_what_an_edit_made_stale_and_reads_and_resolves_as_before():
    rig = Rig([plan_of("card_sponsor")])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    edited = copy.deepcopy(plan_of("card_sponsor"))
    edited["turn"]["text"] = "Zeta Labs will sponsor the closing party!"
    rig.plans[edited["turn"]["text"]] = edited["plan"]
    rig.specs = Rig(judge=None).specs  # a catalogue from before the questions moved
    assert run(rig.svc.examine([msg("Ana", edited["turn"]["text"])])) == ([], ["m1"])
    marked = replace(heard, edited_after=True)
    assert rig.store.get(heard.id) == marked and len(rig.sent) == 1  # the mark is written; no second question
    assert run(rig.svc.listing(None, None, None)) == [marked]
    done = run(rig.svc.resolve(heard.id, "dismiss", Person("u-bruno", "Bruno"), {}))
    assert done.status == "dismissed"


def test_a_new_name_overheard_is_asked_as_the_actions_sentence_with_the_known_part_in_it():
    text = "Nova Bank will sponsor the closing party."
    plan = copy.deepcopy(plan_of("card_sponsor"))
    plan["turn"]["text"] = text
    plan["plan"]["tool_steps"][0]["args"] = {"sponsor": "Nova Bank", "target": "the closing party"}
    rig = Rig([plan])
    [change], _ = run(rig.svc.examine([msg("Ana", text)]))
    [wire] = rig.sent
    assert wire["questions"]["new:sponsor:0"]["instructions"] == (
        "The messages say this: Nova Bank sponsors the closing party"
    )
    assert "slot:sponsor" not in wire["questions"] and "sponsor" not in wire["state"]["slots"]
    assert (change.status, change.needs) == ("waiting", (Need("new_name", "sponsor"),))
