"""The picture: every record with its fields, lists and links, folded from the recorded changes."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.fold import picture
from memory_kernel.changes.model import Binding, Change, Record, Source

FIXTURE = Path(__file__).parents[2] / "fixtures" / "actions-catalogue.json"
ACTIONS = actions_of(json.loads(FIXTURE.read_bytes())["tools"])

ACME = Record("r-acme", "sponsor", "Acme Robotics", (), ())
ZETA = Record("r-zeta", "sponsor", "Zeta Labs", (), ())
PARTY = Record("r-party", "part", "the closing party", (), ())
ANA = Record("r-ana", "person", "Ana", (), ("u-ana",))
RECORDS = [ACME, ZETA, PARTY, ANA]
EFFECTS = {
    "sponsor": "link sponsor sponsors target",
    "tier": "set sponsor tier tier",
    "pledge": "add to promised {what, due}",
    "paid": "add sponsor payments {amount}",
}


def rec(record: Record, slot: str) -> Binding:
    return Binding(slot, "record", record.name, record.id, False, None, ())


def text(slot: str, value: str, date: str | None = None) -> Binding:
    return Binding(slot, "date" if date else "text", value, None, False, date, ())


def recorded(action: str, slots: dict, *, said_at: str, resolved_at: str, id: str | None = None, speaker="u-dana"):
    bindings = tuple(
        rec(v, k) if isinstance(v, Record) else (v if isinstance(v, Binding) else text(k, v)) for k, v in slots.items()
    )
    return Change(
        id=id or f"{action}-{said_at}",
        action=action,
        status="recorded",
        origin=("overheard",),
        needs=(),
        bindings=bindings,
        sources=(Source(f"m-{said_at}", "chat-1", speaker, "Someone", "words", said_at),),
        sentence="",
        matched=None,
        reason=None,
        receipt=None,
        asked_by=None,
        resolved_by=None,
        revoked_by=None,
        said_at=said_at,
        created_at=said_at,
        resolved_at=resolved_at,
        revoked_at=None,
        edited_after=False,
        effect=EFFECTS[action],
    )


def revoked(change: Change) -> Change:
    return dataclasses.replace(change, status="revoked", revoked_at="2026-12-12T00:00:00Z")


def entry(pic: dict, record: Record) -> dict:
    return next(e for e in pic["records"] if e["record"]["id"] == record.id)


def tier_of(pic: dict, record: Record = ACME):
    field = entry(pic, record)["fields"].get("tier")
    return (field["value"], field["change_id"]) if field else None


def test_logging_yesterdays_gold_after_todays_silver_leaves_silver():
    gold = recorded(
        "tier", {"sponsor": ACME, "tier": "Gold"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-11T18:00:00Z"
    )
    silver = recorded(
        "tier", {"sponsor": ACME, "tier": "Silver"}, said_at="2026-12-11T09:00:00Z", resolved_at="2026-12-11T09:01:00Z"
    )
    assert tier_of(picture(RECORDS, [gold, silver], ACTIONS)) == ("Silver", silver.id)
    assert tier_of(picture(RECORDS, [silver, gold], ACTIONS)) == ("Silver", silver.id)
    assert tier_of(picture(RECORDS, [gold, revoked(silver)], ACTIONS)) == ("Gold", gold.id)


def test_equal_said_at_falls_back_to_resolved_at_then_id():
    a = recorded(
        "tier",
        {"sponsor": ACME, "tier": "Gold"},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-11T10:00:00Z",
        id="a",
    )
    b = recorded(
        "tier",
        {"sponsor": ACME, "tier": "Silver"},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-11T11:00:00Z",
        id="b",
    )
    assert tier_of(picture(RECORDS, [a, b], ACTIONS)) == ("Silver", "b")
    assert tier_of(picture(RECORDS, [b, a], ACTIONS)) == ("Silver", "b")
    same_a = dataclasses.replace(a, resolved_at=b.resolved_at)
    assert tier_of(picture(RECORDS, [same_a, b], ACTIONS)) == ("Silver", "b")
    assert tier_of(picture(RECORDS, [b, same_a], ACTIONS)) == ("Silver", "b")


def test_times_are_compared_as_instants_not_strings():
    later = recorded(
        "tier",
        {"sponsor": ACME, "tier": "Gold"},
        said_at="2026-12-10T10:30:00+00:00",
        resolved_at="2026-12-10T11:00:00Z",
        id="later",
    )
    earlier = recorded(
        "tier",
        {"sponsor": ACME, "tier": "Silver"},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-10T11:00:00Z",
        id="earlier",
    )
    assert tier_of(picture(RECORDS, [later, earlier], ACTIONS)) == ("Gold", "later")


def test_a_change_of_a_retired_action_still_folds():
    tier = recorded(
        "tier", {"sponsor": ACME, "tier": "Gold"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z"
    )
    assert tier_of(picture(RECORDS, [tier], {})) == ("Gold", tier.id)


def test_a_change_with_neither_action_nor_effect_is_left_out():
    tier = dataclasses.replace(
        recorded(
            "tier",
            {"sponsor": ACME, "tier": "Gold"},
            said_at="2026-12-10T10:00:00Z",
            resolved_at="2026-12-10T10:01:00Z",
        ),
        effect=None,
    )
    assert tier_of(picture(RECORDS, [tier], {})) is None


def test_waiting_dismissed_ignored_and_revoked_changes_are_left_out():
    base = recorded(
        "tier", {"sponsor": ACME, "tier": "Gold"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z"
    )
    for status in ("waiting", "dismissed", "ignored", "revoked"):
        assert tier_of(picture(RECORDS, [dataclasses.replace(base, status=status)], ACTIONS)) is None
    assert tier_of(picture(RECORDS, [base], ACTIONS)) == ("Gold", base.id)


def test_every_value_carries_its_change_id_and_said_at():
    tier = recorded(
        "tier",
        {"sponsor": ACME, "tier": "Gold"},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-10T10:01:00Z",
        id="t1",
    )
    paid = recorded(
        "paid",
        {"sponsor": ACME, "amount": "5000"},
        said_at="2026-12-10T11:00:00Z",
        resolved_at="2026-12-10T11:01:00Z",
        id="p1",
    )
    link = recorded(
        "sponsor",
        {"sponsor": ZETA, "target": PARTY},
        said_at="2026-12-10T12:00:00Z",
        resolved_at="2026-12-10T12:01:00Z",
        id="l1",
    )
    pic = picture(RECORDS, [tier, paid, link], ACTIONS)
    assert entry(pic, ACME)["fields"]["tier"] == {"value": "Gold", "change_id": "t1", "said_at": "2026-12-10T10:00:00Z"}
    assert entry(pic, ACME)["lists"]["payments"] == [
        {"item": {"amount": "5000"}, "change_id": "p1", "said_at": "2026-12-10T11:00:00Z"}
    ]
    assert entry(pic, ZETA)["links"] == [
        {"rel": "sponsors", "to": PARTY.to_json(), "change_id": "l1", "said_at": "2026-12-10T12:00:00Z"}
    ]
    assert entry(pic, PARTY)["links"] == []
    assert entry(pic, ACME)["record"] == ACME.to_json()


def test_add_appends_and_uses_the_resolved_date_and_skips_unbound_slots():
    first = recorded(
        "pledge",
        {"to": ACME, "what": "the banner", "due": text("due", "next Friday", "2026-12-18")},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-10T10:01:00Z",
        id="a1",
    )
    second = recorded(
        "pledge",
        {"to": ACME, "what": "the invoice"},
        said_at="2026-12-11T10:00:00Z",
        resolved_at="2026-12-11T10:01:00Z",
        id="a2",
    )
    promised = entry(picture(RECORDS, [second, first], ACTIONS), ACME)["lists"]["promised"]
    assert [p["item"] for p in promised] == [{"what": "the banner", "due": "2026-12-18"}, {"what": "the invoice"}]


def test_a_record_valued_set_is_the_records_name():
    odd = recorded(
        "tier", {"sponsor": ACME, "tier": ZETA}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z"
    )
    assert tier_of(picture(RECORDS, [odd], ACTIONS)) == ("Zeta Labs", odd.id)


def test_speaker_as_subject_is_the_record_holding_the_latest_sources_speaker():
    effects = dict(EFFECTS, tier="set speaker tier tier")
    change = recorded(
        "tier", {"tier": "Media"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z", speaker="u-ana"
    )
    change = dataclasses.replace(change, effect=effects["tier"])
    assert tier_of(picture(RECORDS, [change], {}), ANA) == ("Media", change.id)
    stranger = dataclasses.replace(change, sources=(dataclasses.replace(change.sources[0], speaker_id="u-nobody"),))
    assert tier_of(picture(RECORDS, [stranger], {}), ANA) is None


def test_a_speaker_binding_names_the_subject_whoever_said_the_later_messages():
    change = recorded(
        "tier", {"tier": "Media"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z", speaker="u-dana"
    )
    bound = dataclasses.replace(
        change, effect="set speaker tier tier", bindings=(*change.bindings, rec(ANA, "speaker"))
    )
    assert tier_of(picture(RECORDS, [bound], {}), ANA) == ("Media", change.id)  # Dana's message, Ana the speaker bound


def test_a_binding_to_a_record_that_is_gone_is_skipped_not_raised():
    link = recorded(
        "sponsor",
        {"sponsor": ZETA, "target": PARTY},
        said_at="2026-12-10T10:00:00Z",
        resolved_at="2026-12-10T10:01:00Z",
    )
    pic = picture([ZETA], [link], ACTIONS)
    assert entry(pic, ZETA)["links"] == []
    gone = recorded(
        "tier", {"sponsor": ACME, "tier": "Gold"}, said_at="2026-12-10T10:00:00Z", resolved_at="2026-12-10T10:01:00Z"
    )
    assert picture([ZETA], [gone], ACTIONS)["records"][0]["fields"] == {}


def test_a_record_with_nothing_recorded_is_still_in_the_picture():
    pic = picture(RECORDS, [], ACTIONS)
    assert [e["record"]["id"] for e in pic["records"]] == ["r-acme", "r-zeta", "r-party", "r-ana"]
    assert entry(pic, ACME) == {"record": ACME.to_json(), "fields": {}, "lists": {}, "links": []}


def _link(target: Record, id: str, said_at: str):
    return recorded("sponsor", {"sponsor": ZETA, "target": target}, said_at=said_at, resolved_at=said_at, id=id)


def test_the_same_link_stated_twice_is_one_line_carried_by_the_earlier_change():
    early = _link(PARTY, "early", "2026-12-10T10:00:00Z")
    late = _link(PARTY, "late", "2026-12-11T10:00:00Z")
    links = entry(picture(RECORDS, [late, early], ACTIONS), ZETA)["links"]
    assert [ln["change_id"] for ln in links] == ["early"]
    links = entry(picture(RECORDS, [late, revoked(early)], ACTIONS), ZETA)["links"]
    assert [ln["change_id"] for ln in links] == ["late"]


def test_two_different_targets_are_two_link_lines():
    prize = Record("r-prize", "part", "the hackathon prize", (), ())
    a = _link(PARTY, "a", "2026-12-10T10:00:00Z")
    b = _link(prize, "b", "2026-12-11T10:00:00Z")
    links = entry(picture([*RECORDS, prize], [a, b], ACTIONS), ZETA)["links"]
    assert [ln["to"]["id"] for ln in links] == ["r-party", "r-prize"]


def test_a_stored_effect_that_does_not_parse_is_skipped_not_raised():
    bad = dataclasses.replace(
        recorded(
            "tier",
            {"sponsor": ACME, "tier": "Gold"},
            said_at="2026-12-10T10:00:00Z",
            resolved_at="2026-12-10T10:01:00Z",
        ),
        effect="erase everything",
    )
    assert tier_of(picture(RECORDS, [bad], ACTIONS)) is None


def test_a_change_without_a_stored_effect_folds_through_its_action():
    tier = dataclasses.replace(
        recorded(
            "tier",
            {"sponsor": ACME, "tier": "Gold"},
            said_at="2026-12-10T10:00:00Z",
            resolved_at="2026-12-10T10:01:00Z",
        ),
        effect=None,
    )
    assert tier_of(picture(RECORDS, [tier], ACTIONS)) == ("Gold", tier.id)
