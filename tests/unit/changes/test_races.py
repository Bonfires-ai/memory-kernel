"""Calls in flight at once. Every operation holds the lock from its first read to its last write, so calls made together end
in the state the same calls made one after the other would give, in the order the calls started. The judge is made slow by
the rig's ``before_send`` hook, and the store's read of the records by its ``records_delay`` (``resolve`` asks no judge), so
that the calls really overlap in the service's threads."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.judge import Judge
from memory_kernel.changes.model import Need, Person
from memory_kernel.changes.service import Changes
from unit.changes.rig import (
    CATALOGUE,
    DANA,
    JUDGE,
    NOW,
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
EDITED = "Zeta Labs will sponsor the closing party, I think."
OTHER_SPONSOR = "Acme Robotics will sponsor the closing party."
ACME = {"sponsor": {"record": "r-acme"}, "target": {"record": "r-closing"}}
ASKED = ("sponsor", ZETA_PARTY)


def slow(rig: Rig, seconds: float = 0.2) -> None:
    rig.before_send = lambda _wire: time.sleep(seconds)


def together(*calls):
    """The awaitables started in this order (each gets to its first await before the next starts), gathered."""

    async def go():
        tasks = []
        for call in calls:
            tasks.append(asyncio.ensure_future(call))
            await asyncio.sleep(0.03)
        return await asyncio.gather(*tasks)

    return run(go())


def state(rig: Rig) -> list[tuple]:
    """What is stored, without ids: (status, origin, asker, edited_after, needs) per change, sorted."""
    out = []
    for n in rig.changes():
        c = rig.store.get(n["id"])
        assert c is not None
        out.append(
            (c.status, c.origin, c.asked_by.id if c.asked_by else None, c.edited_after, tuple(x.kind for x in c.needs))
        )
    return sorted(out, key=str)


def texts(wire: dict) -> list[str]:
    st = wire["state"]
    return [m["text"] for m in st["messages"]] if "messages" in st else [st["message"]["text"]]


def backer_plan(text: str) -> dict:
    raw = json.dumps(plan_of("card_sponsor")).replace("card.sponsor.", "card.backer.")
    plan = json.loads(raw.replace('"tool": "sponsor"', '"tool": "backer"'))
    plan["turn"] = {"text": text}
    return plan


def test_two_identical_organiser_proposals_in_flight_make_one_recorded_change():
    rig = Rig()
    slow(rig)
    call = ("sponsor", ZETA_PARTY, [msg("Dana", SPONSOR_TEXT)], DANA, True)
    (one, first, _), (two, second, _) = together(rig.svc.propose(*call), rig.svc.propose(*call))
    assert (one, two) == ("recorded", "recorded") and first is not None and second is not None
    assert first.id == second.id and [s[0] for s in state(rig)] == ["recorded"]
    assert len(rig.sent) == 1  # the second finds the recorded change and needs no call
    run(rig.svc.revoke(first.id, DANA))
    zeta = next(r for r in run(rig.svc.picture())["records"] if r["record"]["id"] == "r-zeta")
    assert zeta["links"] == []


def test_a_proposal_over_more_messages_does_not_record_what_its_judge_doubted_whichever_comes_first():
    m1, m9 = msg("Dana", SPONSOR_TEXT, "m1"), msg("Bruno", "Hmm, maybe it is Acme Robotics and not Zeta Labs.", "m9")

    def rig_that_doubts_m9() -> Rig:
        rig = Rig()
        rig.script_for = lambda wire: (
            {"slot:sponsor": {"c1": 0.9, "c0": 0.05, "none": 0.05}} if "Hmm" in " ".join(texts(wire)) else {}
        )
        return rig

    organiser = ("sponsor", ZETA_PARTY, [m1], DANA, True)
    bruno = ("sponsor", ZETA_PARTY, [m1, m9], BRUNO, False)
    for order in ((organiser, bruno), (bruno, organiser)):
        concurrent, sequential = rig_that_doubts_m9(), rig_that_doubts_m9()
        slow(concurrent, 0.1)
        got = together(*(concurrent.svc.propose(*c) for c in order))
        want = [run(sequential.svc.propose(*c)) for c in order]
        assert [(o, c.needs if c else None) for o, c, _ in got] == [(o, c.needs if c else None) for o, c, _ in want]
        assert state(concurrent) == state(sequential)


def test_an_examining_and_a_proposal_over_one_message_end_as_they_would_one_after_the_other():
    for first_is_examine in (True, False):
        calls = lambda rig: [  # noqa: E731
            rig.svc.examine([msg("Ana", SPONSOR_TEXT)]),
            rig.svc.propose("sponsor", ZETA_PARTY, [msg("Ana", SPONSOR_TEXT)], DANA, False),
        ]
        concurrent, sequential = Rig([plan_of("card_sponsor")]), Rig([plan_of("card_sponsor")])
        slow(concurrent)
        order = (lambda c: c) if first_is_examine else (lambda c: c[::-1])
        together(*order(calls(concurrent)))
        for call in order(calls(sequential)):
            run(call)
        assert state(concurrent) == state(sequential) and len(state(concurrent)) == 1
        if first_is_examine:  # the request is made on the overheard change, under its id
            assert state(concurrent) == [("waiting", ("overheard", "requested"), "u-dana", False, ("yes",))]
        else:  # examining then lists nothing beside it
            assert state(concurrent)[0][1] == ("requested",)


def test_a_resolve_and_a_take_over_made_together_end_as_they_would_one_after_the_other():
    for resolve_first in (True, False):
        stored = []
        for concurrent in (True, False):
            rig = Rig([plan_of("card_sponsor")])
            [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
            slow(rig, 0.1)
            resolving = rig.svc.resolve(heard.id, "record", BRUNO, {})
            taking = rig.svc.propose("sponsor", ZETA_PARTY, [msg("Ana", SPONSOR_TEXT)], DANA, False)
            calls = (resolving, taking) if resolve_first else (taking, resolving)
            if concurrent:
                together(*calls)
            else:
                for call in calls:
                    run(call)
            stored.append((state(rig), rig.store.get(heard.id)))
        assert stored[0][0] == stored[1][0]
        change = stored[0][1]
        assert change is not None and change.status == "recorded" and change.resolved_by == BRUNO
        # whichever came first, the change is one consistent row: a take-over first keeps its asker through the resolve
        assert (change.asked_by == DANA) == (not resolve_first)


def test_two_resolves_made_together_write_one_chat_user_id_onto_one_person():
    rig = Rig(tools=backer_tools())
    a = msg("Dana", "Zeta Labs will back the closing party.", "m1")
    b = msg("Dana", "Acme Robotics will back the closing party.", "m2")
    _, one, _ = propose(rig, ZETA_PARTY, [a], action="backer", organiser=False)
    _, two, _ = propose(rig, ACME, [b], action="backer", organiser=False)
    assert one is not None and two is not None
    rig.store.records_delay = 0.2  # unserialised, both resolves would read the records before either writes
    together(
        rig.svc.resolve(one.id, "record", DANA, {"speaker": {"record": "u-ana"}}),
        rig.svc.resolve(two.id, "record", DANA, {"speaker": {"record": "u-carla"}}),
    )
    assert [r.name for r in rig.store.records() if "u-dana" in r.chat_user_ids] == ["Ana"]


def test_two_resolves_made_together_naming_one_new_person_make_one_record():
    rig = Rig(tools=backer_tools(), records=[r for r in ROSTER if r.id != "u-bruno"])
    a = msg("Dana", "Zeta Labs will back the closing party.", "m1")
    b = msg("Dana", "Acme Robotics will back the closing party.", "m2")
    _, one, _ = propose(rig, ZETA_PARTY, [a], action="backer", organiser=False)
    _, two, _ = propose(rig, ACME, [b], action="backer", organiser=False)
    assert one is not None and two is not None
    rig.store.records_delay = 0.2  # unserialised, both resolves would read the records before either writes
    done = together(
        rig.svc.resolve(one.id, "record", DANA, {"speaker": {"new": "Bruno"}}),
        rig.svc.resolve(
            two.id, "record", DANA, {"speaker": {"new": "bruno"}}
        ),  # the same new person, spelled otherwise
    )
    [bruno] = [
        r for r in rig.store.records() if r.name == "Bruno"
    ]  # the second finds the first's record, not renames it
    assert bruno.chat_user_ids == ("u-dana",)
    assert [r.name for r in rig.store.records() if "u-dana" in r.chat_user_ids] == ["Bruno"]
    assert [[b.record_id for b in c.bindings if b.slot == "speaker"] for c in done] == [[bruno.id], [bruno.id]]


def test_an_edit_that_an_organiser_already_recorded_lists_no_second_live_change():
    cond = "Zeta Labs might sponsor the closing party if the budget allows."
    plan = plan_of("card_sponsor")
    rig = Rig([dict(plan, turn={"text": cond}), plan])
    rig.script = {"stated": {"conditional": 0.9, "stated": 0.05}}
    [ignored], _ = run(rig.svc.examine([msg("Ana", cond)]))
    assert ignored.status == "ignored"
    rig.script = {}
    _, done, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=True)
    assert done is not None and done.status == "recorded"
    assert run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)])) == ([], [])
    assert sorted(n["status"] for n in rig.changes()) == ["ignored", "recorded"]
    assert rig.store.get(ignored.id) == replace(ignored, edited_after=True)  # not rewritten, so it holds an old text


def test_a_persons_own_fact_is_listed_beside_a_recorded_change_of_another_speaker():
    t1, t2 = "Zeta Labs will back the closing party.", "Zeta Labs will back the closing party, me too."
    rig = Rig([backer_plan(t2)], tools=backer_tools())
    carla = replace(msg("Carla", t1, "m1"), at="2026-12-04T09:00:00Z")
    bruno = msg("Bruno", t2, "m2")
    _, waiting, _ = propose(rig, ZETA_PARTY, [carla, bruno], action="backer", organiser=True)
    assert waiting is not None and waiting.needs[0] == Need("speaker", "speaker")
    run(rig.svc.resolve(waiting.id, "record", DANA, {"speaker": {"record": "u-carla"}}))
    [listed], _ = run(rig.svc.examine([bruno]))
    assert listed.status == "waiting" and [b.record_id for b in listed.bindings if b.slot == "speaker"] == ["u-bruno"]


def test_a_mark_on_an_asked_for_change_survives_an_organisers_take_over_with_the_old_copy():
    plan = plan_of("card_sponsor")
    neg = "Zeta Labs will not sponsor the closing party."
    rig = Rig([plan, dict(plan, turn={"text": neg})])
    run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, waiting, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], asked_by=BRUNO, organiser=False)
    assert waiting is not None
    run(rig.svc.examine([msg("Ana", neg)]))
    assert rig.store.get(waiting.id).edited_after is True
    _, done, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], asked_by=DANA, organiser=True)
    assert done is not None and done.id == waiting.id and done.edited_after is True and done.asked_by == BRUNO


def test_a_take_over_and_an_examining_of_an_edit_made_together_leave_the_asked_for_change_recorded_and_marked():
    edited = "Acme Robotics will sponsor the closing party."
    plan = plan_of("card_sponsor")
    rig = Rig([plan, dict(plan, turn={"text": edited})])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    slow(rig, 0.1)
    together(
        rig.svc.propose("sponsor", ZETA_PARTY, [msg("Ana", SPONSOR_TEXT)], DANA, True),
        rig.svc.examine([msg("Ana", edited)]),
    )
    taken = rig.store.get(heard.id)
    assert taken is not None and (taken.status, taken.edited_after) == ("recorded", True)
    assert taken.bindings[0].record_id == "r-zeta"
    assert len(rig.changes()) == 1  # the row at the overheard id is the asked-for one: kept, not replaced by the edit


def test_an_edit_under_a_proposal_marks_it_and_lists_an_edit_that_states_something_else():
    plan = plan_of("card_sponsor")
    for edit, listed_count in ((EDITED, 0), (OTHER_SPONSOR, 1)):
        rig = Rig([plan, dict(plan, turn={"text": edit})])
        _, proposal, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=True)
        assert proposal is not None
        listed, _ = run(rig.svc.examine([msg("Ana", edit)]))
        assert rig.store.get(proposal.id).edited_after is True and len(listed) == listed_count
        assert len(rig.changes()) == 1 + listed_count


def test_examining_two_messages_lets_other_calls_run_between_them():
    plan = plan_of("card_sponsor")
    first, second = SPONSOR_TEXT, "Zeta Labs will sponsor the closing party, again."
    rig = Rig([plan, dict(plan, turn={"text": second})])
    log: list[str] = []

    def before(wire: dict) -> None:
        log.append("judge " + texts(wire)[0] + (" (proposal)" if "messages" in wire["state"] else ""))
        time.sleep(0.2)

    rig.before_send = before

    async def go():
        batch = asyncio.ensure_future(rig.svc.examine([msg("Ana", first, "m1"), msg("Ana", second, "m2")]))
        await asyncio.sleep(0.05)  # the first message is being judged
        await rig.svc.propose("sponsor", ACME, [msg("Dana", OTHER_SPONSOR, "m7")], DANA, True)
        log.append("proposal done")
        return await batch

    run(go())
    assert log.index("proposal done") < max(i for i, line in enumerate(log) if "again" in line)


def test_two_services_that_share_a_lock_serialise_with_each_other():
    rig = Rig()
    slow(rig)
    second = Changes(
        rig.store, rig._read, Judge(rig._send), lambda: actions_of(CATALOGUE, JUDGE), lambda: NOW, rig.svc._lock
    )
    call = ("sponsor", ZETA_PARTY, [msg("Dana", SPONSOR_TEXT)], DANA, True)
    (_, one, _), (_, two, _) = together(rig.svc.propose(*call), second.propose(*call))
    assert one is not None and two is not None and one.id == two.id
    assert [s[0] for s in state(rig)] == ["recorded"] and len(rig.sent) == 1


def test_an_asked_for_change_is_marked_when_its_message_is_edited_whatever_its_status():
    plan = plan_of("card_sponsor")
    rig = Rig([plan, dict(plan, turn={"text": EDITED})])
    [heard], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    _, adopted, _ = propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=False)
    assert adopted is not None
    run(rig.svc.resolve(adopted.id, "dismiss", DANA, {}))
    [kept], _ = run(rig.svc.examine([msg("Ana", EDITED)]))
    assert (kept.status, kept.origin, kept.edited_after) == ("dismissed", ("overheard", "requested"), True)
    assert rig.store.get(heard.id) == kept and len(rig.sent) == 2


def test_a_proposal_that_can_tell_its_speaker_is_not_answered_by_a_change_resolved_for_another():
    rig = Rig(tools=backer_tools())
    carla = replace(msg("Carla", "Zeta Labs will back the closing party.", "m1"), at="2026-12-04T09:00:00Z")
    _, waiting, _ = propose(
        rig, ZETA_PARTY, [carla, msg("Bruno", "yes, record it", "m2")], action="backer", organiser=False
    )
    assert waiting is not None and waiting.needs == (Need("speaker", "speaker"), Need("yes", None))
    run(rig.svc.resolve(waiting.id, "record", DANA, {"speaker": {"record": "u-bruno"}}))
    sent = len(rig.sent)
    outcome, fresh, _ = propose(rig, ZETA_PARTY, [carla], action="backer", organiser=True)
    assert outcome == "recorded" and fresh is not None and fresh.id != waiting.id and len(rig.sent) == sent + 1
    assert [b.record_id for b in fresh.bindings if b.slot == "speaker"] == ["u-carla"]


def test_an_examining_after_a_proposal_lists_nothing_new_when_the_proposal_is_recorded_or_waiting():
    for organiser, status in ((True, "recorded"), (False, "waiting")):
        rig = Rig([plan_of("card_sponsor")])
        propose(rig, sources=[msg("Ana", SPONSOR_TEXT)], organiser=organiser)
        sent = len(rig.sent)
        assert run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)])) == ([], []) and len(rig.sent) == sent + 1
        assert [s[0] for s in state(rig)] == [status]


def test_a_message_stating_another_sponsor_is_still_listed_beside_a_proposal_for_the_first():
    rig = Rig([plan_of("card_sponsor")])
    propose(rig, ACME, [msg("Ana", SPONSOR_TEXT)], organiser=True)
    [listed], _ = run(rig.svc.examine([msg("Ana", SPONSOR_TEXT)]))
    assert listed.status == "waiting" and sorted(s[0] for s in state(rig)) == ["recorded", "waiting"]
