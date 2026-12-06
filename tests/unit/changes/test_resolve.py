"""Resolving and revoking: a person records or dismisses a waiting change, or takes a recorded one back."""

from __future__ import annotations

from dataclasses import replace

import pytest

from memory_kernel.changes.model import Change, Need, Person
from memory_kernel.changes.service import NotAllowed, Refused, Unknown
from unit.changes.rig import (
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
)

BRUNO = Person("u-bruno", "Bruno")
NEW_SPONSOR = {"sponsor": {"new": "Orbit Media"}, "target": {"record": "r-closing"}}
ORBIT = [msg("Dana", "Orbit Media will sponsor the closing party.")]


def waiting_new_name(rig: Rig) -> Change:
    _, change, _ = propose(rig, NEW_SPONSOR, ORBIT)
    assert change is not None and change.status == "waiting"
    return change


def waiting_plain(rig: Rig) -> Change:
    _, change, _ = propose(rig, organiser=False)
    assert change is not None and change.status == "waiting"
    return change


def resolve(rig: Rig, change: Change, decision="record", slots=None, by=BRUNO) -> Change:
    return run(rig.svc.resolve(change.id, decision, by, slots or {}))


def test_recording_a_new_name_creates_the_record():
    rig = Rig()
    change = waiting_new_name(rig)
    assert change.needs == (Need("new_name", "sponsor"), Need("yes", None))
    done = resolve(rig, change, slots={"sponsor": {"new": "Orbit Media"}})
    [orbit] = [r for r in rig.store.records() if r.name == "Orbit Media"]
    assert orbit.kind == "sponsor" and orbit.id.startswith("rec_")
    assert (done.status, done.needs, done.resolved_by, done.resolved_at) == ("recorded", (), BRUNO, NOW)
    assert (done.bindings[0].record_id, done.bindings[0].new) == (orbit.id, False)
    assert done.effect == "link sponsor sponsors target" and done.sentence == "Orbit Media sponsors the closing party"
    assert rig.store.get(change.id) == done
    [rec] = [r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == orbit.id]
    assert rec["links"][0]["to"]["id"] == "r-closing"


def test_this_name_is_that_record_adds_an_alias():
    rig = Rig()
    change = waiting_new_name(rig)
    done = resolve(rig, change, slots={"sponsor": {"record": "r-acme"}})
    acme = next(r for r in rig.store.records() if r.id == "r-acme")
    assert acme.aliases == ("Acme", "Orbit Media") and not any(r.name == "Orbit Media" for r in rig.store.records())
    assert (done.bindings[0].record_id, done.bindings[0].value) == ("r-acme", "Acme Robotics")
    assert done.sentence == "Acme Robotics sponsors the closing party"


def test_a_new_name_need_left_unanswered_cannot_be_recorded():
    rig = Rig()
    change = waiting_new_name(rig)
    with pytest.raises(NotAllowed) as caught:
        resolve(rig, change)
    assert caught.value.args == ("still_needs:sponsor",) and rig.store.get(change.id) == change


def test_a_value_need_left_unanswered_cannot_be_recorded():
    rig = Rig()
    _, change, _ = propose(rig, PLEDGE, [msg("Dana", PLEDGE_TEXT)], action="pledge", organiser=False)
    assert change is not None
    waiting = replace(change, needs=(Need("value", "what"), Need("yes", None)))
    rig.store.replace(change.id, waiting)
    before = rig.store.records()
    for slots in ({}, {"what": {"value": "  "}}):
        with pytest.raises(NotAllowed) as caught:
            resolve(rig, waiting, slots=slots)
        assert caught.value.args == ("still_needs:what",)
    assert rig.store.records() == before and rig.store.get(change.id) == waiting


def test_a_need_on_a_slot_the_action_no_longer_has_is_never_answered():
    rig = Rig()
    waiting = waiting_plain(rig)
    odd = replace(waiting, needs=(Need("choose", "gone"), Need("yes", None)))
    rig.store.replace(waiting.id, odd)
    with pytest.raises(NotAllowed) as caught:
        resolve(rig, odd, slots={"gone": {"record": "r-zeta"}})
    assert caught.value.args == ("still_needs:gone",)


def test_a_new_name_that_is_a_known_alias_binds_that_record_with_no_duplicate():
    rig = Rig()
    change = waiting_new_name(rig)
    done = resolve(rig, change, slots={"sponsor": {"new": "acme"}})
    assert done.bindings[0].record_id == "r-acme" and len(rig.store.records()) == len(ROSTER)
    assert next(r for r in rig.store.records() if r.id == "r-acme").aliases == ("Acme",)


def test_the_reason_codes_can_be_imported_from_the_service():
    from memory_kernel.changes import service

    for name in ("UNKNOWN_ACTION", "NO_SOURCES", "UNKNOWN_SLOT", "MISSING_SLOT", "UNKNOWN_RECORD", "NOT_A_CHOICE"):
        assert getattr(service, name)
    for name in ("NOT_IN_MESSAGES", "NOT_WAITING", "NOT_RECORDED", "STILL_NEEDS", "NotAllowed", "Refused", "Unknown"):
        assert getattr(service, name)
    assert service.NO_QUESTIONS == "no_questions"
    assert not hasattr(service, "JUDGE_REASONS")  # the judge's reasons are the catalogue's, not the kernel's


def test_a_resolve_with_one_need_unanswered_writes_nothing_at_all():
    rig = Rig()
    slots = {"sponsor": {"new": "Orbit Media"}, "target": {"new": "the hackathon prize"}}
    _, change, _ = propose(rig, slots, [msg("Dana", "Orbit Media will sponsor the hackathon prize.")])
    assert change is not None and change.needs[:2] == (Need("new_name", "sponsor"), Need("new_name", "target"))
    before = rig.store.records()
    with pytest.raises(NotAllowed) as caught:
        resolve(rig, change, slots={"sponsor": {"record": "r-acme"}})
    assert caught.value.args == ("still_needs:target",)
    assert rig.store.records() == before and rig.store.get(change.id) == change


def test_a_second_resolve_does_nothing():
    rig = Rig()
    change = waiting_plain(rig)
    done = resolve(rig, change)
    for decision in ("record", "dismiss"):
        with pytest.raises(NotAllowed) as caught:
            resolve(rig, done, decision)
        assert caught.value.args == ("not_waiting",)
    assert rig.store.get(change.id) == done


def test_a_dismissed_change_keeps_its_needs_and_cannot_be_recorded():
    rig = Rig()
    change = waiting_new_name(rig)
    gone = resolve(rig, change, "dismiss")
    assert (gone.status, gone.needs, gone.resolved_by, gone.resolved_at) == ("dismissed", change.needs, BRUNO, NOW)
    with pytest.raises(NotAllowed):
        resolve(rig, change, slots={"sponsor": {"new": "Orbit Media"}})


def test_an_unknown_change_and_an_unknown_decision():
    rig = Rig()
    for call in (rig.svc.resolve("nope", "record", BRUNO, {}), rig.svc.revoke("nope", BRUNO)):
        with pytest.raises(Unknown):
            run(call)
    with pytest.raises(ValueError, match="unknown_decision"):
        resolve(rig, waiting_plain(rig), "maybe")


def test_a_choose_need_is_answered_by_a_record_or_a_value_and_checked():
    rig = Rig(script={"slot:tier": {"none": 0.95, "c0": 0.05}})
    slots = {"sponsor": {"record": "r-zeta"}, "tier": {"value": "Gold"}}
    _, change, _ = propose(rig, slots, [msg("Dana", "Zeta Labs is our Gold sponsor.")], action="tier")
    assert change is not None and change.needs == (Need("choose", "tier"), Need("yes", None))
    for bad, code in (
        ({"value": "Builder Demo Day"}, "not_a_choice:tier"),
        ({"record": "r-zeta"}, "unknown_record:tier"),
    ):
        with pytest.raises(Refused) as caught:
            resolve(rig, change, slots={"tier": bad})
        assert caught.value.args == (code,)
    assert rig.store.get(change.id) == change
    done = resolve(rig, change, slots={"tier": {"value": "Silver"}})
    assert {b.slot: b.value for b in done.bindings}[
        "tier"
    ] == "Silver" and done.sentence == "Zeta Labs is our Silver sponsor"


def test_a_choose_need_on_a_record_slot_takes_a_record_of_its_kind_only():
    rig = Rig(script={"slot:target": {"none": 0.95, "c0": 0.05}})
    _, change, _ = propose(rig)
    assert change is not None and change.needs[0] == Need("choose", "target")
    with pytest.raises(Refused) as caught:
        resolve(rig, change, slots={"target": {"record": "r-zeta"}})
    assert caught.value.args == ("unknown_record:target",)
    done = resolve(rig, change, slots={"target": {"record": "r-closing"}})
    assert done.status == "recorded" and done.bindings[1].record_id == "r-closing"


def test_a_value_need_is_answered_by_typed_text_and_a_date_is_worked_out():
    rig = Rig()
    _, change, _ = propose(rig, PLEDGE, [msg("Dana", PLEDGE_TEXT)], action="pledge", organiser=False)
    assert change is not None
    empty = tuple(replace(b, value=None, date=None) if b.slot in ("what", "due") else b for b in change.bindings)
    rig.store.replace(change.id, replace(change, bindings=empty, needs=(Need("value", "what"), Need("value", "due"))))
    done = resolve(rig, change, slots={"what": {"value": "name tags"}, "due": {"value": "December 24"}})
    by_slot = {b.slot: b for b in done.bindings}
    assert (by_slot["what"].value, by_slot["due"].value, by_slot["due"].date) == (
        "name tags",
        "December 24",
        "2026-12-24",
    )


def test_the_speaker_need_is_answered_by_a_person_record_that_then_lists_the_speaker():
    rig = Rig(tools=backer_tools())
    _, change, _ = propose(rig, ZETA_PARTY, [msg("Dana", SPONSOR_TEXT)], action="backer")  # Dana has no person record
    assert change is not None and change.needs == (Need("speaker", "speaker"), Need("yes", None))
    with pytest.raises(Refused) as caught:
        resolve(rig, change, slots={"speaker": {"record": "r-zeta"}})  # a sponsor, not a person
    assert caught.value.args == ("unknown_record:speaker",)
    done = resolve(rig, change, slots={"speaker": {"record": "u-ana"}})
    ana = next(r for r in rig.store.records() if r.id == "u-ana")
    assert ana.chat_user_ids == ("u-ana", "u-dana") and done.status == "recorded"
    [rec] = [r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "u-ana"]
    assert rec["lists"]["backs"][0]["item"] == {"sponsor": "Zeta Labs"}


def test_the_speaker_need_can_name_a_new_person():
    rig = Rig(tools=backer_tools())
    _, change, _ = propose(rig, ZETA_PARTY, [msg("Dana", SPONSOR_TEXT)], action="backer")
    assert change is not None
    done = resolve(rig, change, slots={"speaker": {"new": "Dana"}})
    [dana] = [r for r in rig.store.records() if r.name == "Dana"]
    assert (dana.kind, dana.chat_user_ids) == ("person", ("u-dana",))
    assert [b.record_id for b in done.bindings if b.slot == "speaker"] == [dana.id]


def test_with_several_speakers_the_chosen_person_is_bound_and_no_chat_id_is_written():
    rig = Rig(tools=backer_tools())
    carla = replace(msg("Carla", SPONSOR_TEXT, "m1"), at="2026-12-04T09:00:00Z")
    _, change, _ = propose(rig, ZETA_PARTY, [carla, msg("Dana", "yes, record it", "m2")], action="backer")
    assert change is not None and change.needs == (Need("speaker", "speaker"), Need("yes", None))
    before = rig.store.records()
    done = resolve(rig, change, slots={"speaker": {"record": "u-carla"}})
    assert rig.store.records() == before and done.status == "recorded"
    [rec] = [r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "u-carla"]
    assert rec["lists"]["backs"][0]["item"] == {"sponsor": "Zeta Labs"}
    [ana] = [r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "u-ana"]
    assert ana["lists"] == {}


def test_a_new_person_with_several_speakers_gets_no_chat_id():
    rig = Rig(tools=backer_tools(), records=[r for r in ROSTER if r.id != "u-bruno"])
    two = [msg("Dana", SPONSOR_TEXT, "m1"), msg("Bruno", "yes", "m2")]
    _, change, _ = propose(rig, ZETA_PARTY, two, action="backer")
    assert change is not None
    resolve(rig, change, slots={"speaker": {"new": "Bruno"}})
    [bruno] = [r for r in rig.store.records() if r.name == "Bruno"]
    assert bruno.chat_user_ids == ()


def test_a_chat_user_id_is_written_onto_one_person_record_at_most():
    rig = Rig(tools=backer_tools())
    _, first, _ = propose(rig, ZETA_PARTY, [msg("Dana", SPONSOR_TEXT, "m1")], action="backer", organiser=False)
    acme = {"sponsor": {"record": "r-acme"}, "target": {"record": "r-closing"}}
    _, second, _ = propose(
        rig, acme, [msg("Dana", "Acme will back the closing party.", "m2")], action="backer", organiser=False
    )
    assert first is not None and second is not None
    resolve(rig, first, slots={"speaker": {"new": "Dana"}})
    again = resolve(rig, second, slots={"speaker": {"record": "u-ana"}})  # Dana's id is already Dana's
    assert [r.name for r in rig.store.records() if "u-dana" in r.chat_user_ids] == ["Dana"]
    assert [b.record_id for b in again.bindings if b.slot == "speaker"] == ["u-ana"]
    _, third, _ = propose(rig, ZETA_PARTY, [msg("Dana", SPONSOR_TEXT, "m3")], action="backer")
    dana = next(r for r in rig.store.records() if r.name == "Dana")
    assert third is not None and [b.record_id for b in third.bindings if b.slot == "speaker"] == [dana.id]


def test_an_answer_for_a_slot_with_no_need_is_ignored():
    rig = Rig()
    done = resolve(rig, waiting_plain(rig), slots={"target": {"record": "r-acme"}})
    assert done.bindings[1].record_id == "r-closing"


def waiting_pledge(rig: Rig) -> Change:
    _, change, _ = propose(rig, PLEDGE, [msg("Dana", PLEDGE_TEXT)], action="pledge", organiser=False)
    assert change is not None and change.needs == (Need("yes", None),)
    return change


def test_a_value_answer_corrects_a_text_or_a_date_slot_that_has_no_need():
    rig = Rig()
    change = waiting_pledge(rig)
    slots = {"what": {"value": "  the corrected   thing "}, "due": {"value": "December 24"}}
    done = resolve(rig, change, slots=slots)
    what, due = done.bindings[1], done.bindings[2]
    assert (what.value, what.date) == ("the corrected thing", None)  # trimmed and collapsed, as a need's answer is
    assert (due.value, due.date) == ("December 24", "2026-12-24")
    assert done.status == "recorded" and "the corrected thing" in done.sentence and rig.store.get(change.id) == done


def test_a_correction_needs_no_span_in_the_messages_and_a_blank_one_leaves_the_value():
    rig = Rig()
    done = resolve(rig, waiting_pledge(rig), slots={"what": {"value": "   "}, "due": {"value": "next Friday"}})
    assert done.bindings[1].value == "badges" and done.bindings[2].value == "next Friday"


def test_an_answer_naming_a_slot_the_action_does_not_declare_is_refused_and_nothing_is_written():
    rig = Rig()
    change = waiting_pledge(rig)
    for slots in ({"nonsense": {"value": "x"}}, {"what": {"value": "fine"}, "colour": {"value": "red"}}):
        with pytest.raises(Refused) as caught:
            resolve(rig, change, slots=slots)
        assert caught.value.args == (f"unknown_slot:{next(s for s in slots if s not in ('what',))}",)
    assert rig.store.get(change.id) == change


def test_an_undeclared_slot_is_refused_before_a_need_is_found_unanswered():
    rig = Rig()
    change = waiting_new_name(rig)
    with pytest.raises(Refused) as caught:
        resolve(rig, change, slots={"nonsense": {"value": "x"}})
    assert caught.value.args == ("unknown_slot:nonsense",) and rig.store.get(change.id) == change


@pytest.mark.parametrize(
    ("slots", "reason"),
    [
        ({"what": {"record": "r-zeta"}}, "unknown_record:what"),
        ({"due": {"new": "Zeta Labs"}}, "not_in_messages:due"),
        ({"to": {"value": "Zeta Labs"}}, "unknown_record:to"),
    ],
)
def test_an_answer_of_the_wrong_form_for_a_slot_with_no_need_is_refused_as_propose_refuses_it(slots, reason):
    rig = Rig()
    change = waiting_pledge(rig)
    with pytest.raises(Refused) as caught:
        resolve(rig, change, slots=slots)
    assert caught.value.args == (reason,) and rig.store.get(change.id) == change


def test_a_choices_slot_with_no_need_keeps_its_judged_value_and_refuses_a_record():
    rig = Rig()
    source = [msg("Dana", "Zeta Labs is our Gold sponsor.")]
    tier = {"sponsor": {"record": "r-zeta"}, "tier": {"value": "Gold"}}
    _, change, _ = propose(rig, tier, source, action="tier", organiser=False)
    assert change is not None
    with pytest.raises(Refused) as caught:
        resolve(rig, change, slots={"tier": {"record": "r-zeta"}})
    assert caught.value.args == ("unknown_record:tier",)
    done = resolve(rig, change, slots={"tier": {"value": "Silver"}})
    assert done.bindings[1].value == "Gold"


def test_the_speaker_is_a_slot_of_an_action_on_the_speaker_and_unknown_to_any_other():
    rig = Rig(tools=backer_tools())
    _, change, _ = propose(
        rig, ZETA_PARTY, [msg("Ana", SPONSOR_TEXT, speaker_id="u-ana")], action="backer", organiser=False
    )
    assert change is not None and [b.record_id for b in change.bindings if b.slot == "speaker"] == ["u-ana"]
    done = resolve(rig, change, slots={"speaker": {"record": "u-bruno"}})  # no speaker need: a judged binding, kept
    assert [b.record_id for b in done.bindings if b.slot == "speaker"] == ["u-ana"]
    plain = Rig()
    with pytest.raises(Refused) as caught:
        resolve(plain, waiting_plain(plain), slots={"speaker": {"record": "u-bruno"}})
    assert caught.value.args == ("unknown_slot:speaker",)


def test_dismissing_reads_no_answer():
    rig = Rig()
    done = resolve(rig, waiting_pledge(rig), "dismiss", slots={"nonsense": {"value": "x"}, "what": {"record": "r"}})
    assert done.status == "dismissed" and done.bindings[1].value == "badges"


def test_revoking_takes_the_line_out_of_the_picture():
    rig = Rig()
    _, change, _ = propose(rig)
    assert change is not None

    def links() -> list:
        return next(r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "r-zeta")["links"]

    assert len(links()) == 1
    revoked = run(rig.svc.revoke(change.id, BRUNO))
    assert (revoked.status, revoked.revoked_by, revoked.revoked_at) == ("revoked", BRUNO, NOW)
    assert revoked.resolved_by == DANA and links() == [] and rig.store.get(change.id) == revoked
    with pytest.raises(NotAllowed) as caught:
        run(rig.svc.revoke(change.id, BRUNO))
    assert caught.value.args == ("not_recorded",)


def test_only_a_recorded_change_can_be_revoked():
    rig = Rig()
    change = waiting_plain(rig)
    with pytest.raises(NotAllowed) as caught:
        run(rig.svc.revoke(change.id, BRUNO))
    assert caught.value.args == ("not_recorded",)


def test_a_change_of_a_retired_action_can_still_be_resolved_and_revoked():
    rig = Rig()
    _, recorded, _ = propose(rig)
    waiting = waiting_other(rig, "m8")
    to_dismiss = waiting_other(rig, "m9")
    rig.specs.clear()  # the catalogue no longer holds any action
    lines = next(r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "r-zeta")["links"]
    assert recorded is not None and len(lines) == 1  # it still folds, from the effect it was recorded with
    done = resolve(rig, waiting)
    assert (
        done.status == "recorded"
        and done.effect == "link sponsor sponsors target"
        and done.sentence == waiting.sentence
    )
    assert resolve(rig, to_dismiss, "dismiss").status == "dismissed"
    assert run(rig.svc.revoke(recorded.id, BRUNO)).status == "revoked"
    lines = next(r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "r-zeta")["links"]
    assert [ln["change_id"] for ln in lines] == [done.id]


def waiting_other(rig: Rig, message_id: str) -> Change:
    """A waiting change over another message, so it has its own id."""
    _, change, _ = propose(rig, sources=[msg("Dana", SPONSOR_TEXT, message_id)], organiser=False)
    assert change is not None
    return change


def test_a_retired_change_with_slot_needs_cannot_be_recorded():
    rig = Rig()
    change = waiting_new_name(rig)
    rig.specs.clear()
    with pytest.raises(NotAllowed) as caught:
        resolve(rig, change, slots={"sponsor": {"new": "Orbit Media"}})
    assert caught.value.args == ("still_needs:sponsor",)
    assert resolve(rig, change, "dismiss").status == "dismissed"


def test_a_reply_is_read_through_the_reader_and_never_asks_the_judge():
    rig = Rig([plan_of("reply_yes"), plan_of("reply_no")])
    assert run(rig.svc.reply(plan_of("reply_yes")["turn"]["text"])) == "yes"
    assert run(rig.svc.reply(plan_of("reply_no")["turn"]["text"])) == "no"
    assert run(rig.svc.reply("something else")) is None and rig.sent == []


def test_a_reader_that_raises_gives_no_reply():
    assert run(Rig().svc.reply("boom")) is None


def test_listing_and_seeding():
    rig = Rig()
    run(rig.svc.seed([replace(rig.store.records()[0], id="", name="Nova Bank", kind="sponsor")]))
    assert any(r.name == "Nova Bank" for r in rig.store.records())
    waiting = waiting_plain(rig)
    assert run(rig.svc.listing("waiting", None, None)) == [waiting]
    assert run(rig.svc.listing("recorded", None, None)) == []
