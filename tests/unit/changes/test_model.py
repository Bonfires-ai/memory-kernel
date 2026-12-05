"""The model of changes and records: JSON round trips, stable ids and the sentence of a change."""

from __future__ import annotations

import json
from pathlib import Path

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.model import (
    Binding,
    Candidate,
    Change,
    Need,
    Person,
    Record,
    Source,
    overheard_id,
    proposal_id,
    sentence,
)

FIXTURE = Path(__file__).parents[2] / "fixtures" / "actions-catalogue.json"
ACTIONS = actions_of(json.loads(FIXTURE.read_bytes())["tools"])


def _record_binding(slot: str, name: str, record_id: str) -> Binding:
    return Binding(slot, "record", name, record_id, False, None, ())


def _change(**over) -> Change:
    base = {
        "id": "c1",
        "action": "tier",
        "status": "recorded",
        "origin": ("overheard",),
        "needs": (),
        "bindings": (_record_binding("sponsor", "Acme Robotics", "r-acme"),),
        "sources": (Source("m1", "chat-1", "u-dana", "Dana", "Acme is Gold", "2026-12-10T10:00:00Z"),),
        "sentence": "Acme Robotics is our Gold sponsor",
        "matched": None,
        "reason": None,
        "receipt": None,
        "asked_by": None,
        "resolved_by": Person("u-dana", "Dana"),
        "revoked_by": None,
        "said_at": "2026-12-10T10:00:00Z",
        "created_at": "2026-12-10T10:00:01Z",
        "resolved_at": "2026-12-10T10:01:00Z",
        "revoked_at": None,
        "edited_after": False,
        "effect": "set sponsor tier tier",
    }
    return Change(**{**base, **over})


def test_a_change_round_trips_through_its_public_json_without_the_effect():
    change = _change(needs=(Need("choose", "tier"),))
    data = change.to_json()
    assert "effect" not in data
    assert data["needs"] == [{"kind": "choose", "slot": "tier"}]
    assert data["origin"] == ["overheard"]
    assert data["resolved_by"] == {"id": "u-dana", "name": "Dana"}
    assert data["sources"][0]["message_id"] == "m1"
    assert Change.from_json(json.loads(json.dumps(data))).to_json() == data


def test_the_internal_form_keeps_the_effect_it_was_recorded_with():
    change = _change()
    internal = change.to_json(internal=True)
    assert internal["effect"] == "set sponsor tier tier"
    assert Change.from_json(internal) == change
    assert Change.from_json(change.to_json()).effect is None


def test_a_binding_and_a_record_round_trip():
    binding = Binding("sponsor", "record", "Zeta Labs", None, True, None, (Candidate(None, "Zeta Labs", True),))
    assert binding.to_json()["candidates"] == [{"record_id": None, "name": "Zeta Labs", "new": True}]
    assert Binding.from_json(binding.to_json()) == binding
    record = Record("r-acme", "sponsor", "Acme Robotics", ("Acme",), ("u-ana",))
    assert record.to_json() == {
        "id": "r-acme",
        "kind": "sponsor",
        "name": "Acme Robotics",
        "aliases": ["Acme"],
        "chat_user_ids": ["u-ana"],
    }
    assert Record.from_json(record.to_json()) == record


def test_ids_are_stable_and_distinct():
    assert overheard_id("tier", "c1:m1") == overheard_id("tier", "c1:m1")
    assert overheard_id("tier", "c1:m1") != overheard_id("tier", "c1:m2")
    assert overheard_id("tier", "c1:m1") != overheard_id("paid", "c1:m1")
    assert len(overheard_id("tier", "c1:m1")) == 32
    closed = {"sponsor": "r-acme", "target": "new:the closing party"}
    first = proposal_id("sponsor", ["c1:m1", "c1:m2"], closed)
    assert first == proposal_id("sponsor", ["c1:m2", "c1:m1"], closed)
    assert first != proposal_id("sponsor", ["c1:m1", "c1:m2"], {**closed, "target": "r-party"})
    assert first != proposal_id("sponsor", ["c1:m1"], closed)
    assert first != proposal_id("tier", ["c1:m1", "c1:m2"], closed)
    assert len(first) == 32
    assert first == proposal_id("sponsor", ["c1:m1", "c1:m2"], closed, 0)
    assert proposal_id("sponsor", ["c1:m1", "c1:m2"], closed, 1) not in (
        first,
        proposal_id("sponsor", ["c1:m1", "c1:m2"], closed, 2),
    )


def test_sentence_fills_the_first_wording():
    bindings = [
        Binding("sponsor", "record", "Zeta Labs", None, True, None, ()),
        _record_binding("target", "the closing party", "r-party"),
    ]
    assert sentence(ACTIONS["sponsor"], bindings) == "Zeta Labs sponsors the closing party"


def test_sentence_leaves_a_visible_gap_for_an_unbound_slot():
    bindings = [_record_binding("sponsor", "Orbit Media", "r-orbit")]
    assert sentence(ACTIONS["sponsor"], bindings) == "Orbit Media sponsors …"
