"""The behaviour of the change store, run on its in-memory twin (the Cypher is pinned in ``test_store.py``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.model import Binding, Candidate, Change, Need, Person, Record, Source
from memory_kernel.changes.store import ChangeStoreError
from unit.changes.memory_store import MemoryChangeStore

FIXTURE = Path(__file__).parents[2] / "fixtures" / "actions-catalogue.json"
TOOLS = json.loads(FIXTURE.read_bytes())["tools"]
ACTIONS = actions_of(TOOLS)


ACME = Record("rec_acme", "sponsor", "Acme Robotics", (), ())  # the record ``_change`` binds


def seeded(store):
    """``store`` holding the record the default change binds (a change may only bind records the group holds)."""
    store.put_records([ACME])
    return store


@pytest.fixture
def store() -> MemoryChangeStore:
    return seeded(MemoryChangeStore())


def _change(**over) -> Change:
    base = {
        "id": "c1",
        "action": "tier",
        "status": "waiting",
        "origin": ("overheard",),
        "needs": (Need("yes", None),),
        "bindings": (
            Binding(
                "sponsor",
                "record",
                "Acme Robotics",
                "rec_acme",
                False,
                None,
                (Candidate("rec_acme", "Acme Robotics", False), Candidate(None, "Acme", True)),
            ),
            Binding("tier", "choices", "Gold", None, False, None, ()),
        ),
        "sources": (Source("m1", "chat-1", "u-dana", "Dana", "Acme is Gold", "2026-12-10T10:00:00Z"),),
        "sentence": "Acme Robotics is our Gold sponsor",
        "matched": "tier",
        "reason": None,
        "receipt": {"applied": ["link"], "n": 1},
        "asked_by": Person("u-ana", "Ana"),
        "resolved_by": None,
        "revoked_by": None,
        "said_at": "2026-12-10T10:00:00Z",
        "created_at": "2026-12-10T10:00:01Z",
        "resolved_at": None,
        "revoked_at": None,
        "edited_after": True,
        "effect": "set sponsor tier tier",
    }
    return Change(**{**base, **over})


def test_installing_the_actions_twice_changes_nothing(store):
    store.sync_actions(ACTIONS)
    first = store.actions()
    store.sync_actions(ACTIONS)
    assert store.actions() == first
    assert first and set(first) == set(ACTIONS) and not any(first.values())


def test_a_tool_that_leaves_the_catalogue_is_retired_and_kept(store):
    store.sync_actions(ACTIONS)
    gone = sorted(ACTIONS)[0]
    store.sync_actions({k: v for k, v in ACTIONS.items() if k != gone})
    assert store.actions()[gone] is True
    assert sorted(k for k, retired in store.actions().items() if not retired) == sorted(set(ACTIONS) - {gone})
    store.sync_actions(ACTIONS)  # it comes back
    assert store.actions()[gone] is False


def test_a_catalogue_with_no_actions_retires_them_all(store):
    store.sync_actions(ACTIONS)
    store.sync_actions({})
    assert store.actions() and all(store.actions().values())


def test_put_then_get_round_trips_a_change_exactly_with_its_effect(store):
    change = _change()
    store.put(change)
    assert store.get("c1") == change
    assert store.get("c1").effect == "set sponsor tier tier"
    assert store.get("missing") is None


def test_a_second_put_replaces_the_change(store):
    store.put(_change())
    done = _change(
        status="recorded", needs=(), resolved_by=Person("u-dana", "Dana"), resolved_at="2026-12-10T11:00:00Z"
    )
    store.put(done)
    assert store.get("c1") == done
    assert [c.id for c in store.listing(None, None, None)] == ["c1"]


def test_listing_filters_by_status_origin_and_since_and_orders_newest_first(store):
    store.put(_change(id="a", created_at="2026-12-10T10:00:00Z"))
    store.put(_change(id="b", created_at="2026-12-10T12:00:00Z", origin=("requested",)))
    store.put(_change(id="c", created_at="2026-12-10T12:00:00Z", origin=("overheard", "requested")))
    store.put(_change(id="d", created_at="2026-12-10T09:00:00Z", status="dismissed"))
    ids = lambda **kw: [c.id for c in store.listing(**{"status": None, "origin": None, "since": None, **kw})]  # noqa: E731
    assert ids() == ["b", "c", "a", "d"]
    assert ids(status="waiting", origin="overheard") == ["c", "a"]
    assert ids(origin="requested") == ["b", "c"]
    assert ids(since="2026-12-10T10:00:00Z") == ["b", "c", "a"]
    assert ids(status="dismissed") == ["d"]


def test_by_message_finds_the_changes_resting_on_a_message(store):
    other = Source("m2", "chat-1", "u-bruno", "Bruno", "yes", "2026-12-10T10:05:00Z")
    store.put(_change(id="a"))
    store.put(_change(id="b", sources=(other, _change().sources[0])))
    store.put(_change(id="c", sources=(other,)))
    assert [c.id for c in store.by_message("chat-1:m1")] == ["a", "b"]
    assert {c.id for c in store.by_message("chat-1:m2")} == {"b", "c"}
    assert store.by_message("nope") == []
    elsewhere = Source("m1", "chat-2", "u-ana", "Ana", "hi", "2026-12-10T10:00:00Z")
    store.put(_change(id="d", sources=(elsewhere,)))
    assert [c.id for c in store.by_message("chat-1:m1")] == ["a", "b"]  # the same id in another chat is another message
    assert [c.id for c in store.by_message("chat-2:m1")] == ["d"]
    assert "message_keys" not in store.get("d").to_json(internal=True)


def test_replace_removes_the_old_change_and_writes_the_new(store):
    store.put(_change(id="old"))
    store.replace("old", _change(id="new"))
    assert store.get("old") is None and store.get("new") is not None
    store.replace("new", None)
    assert store.get("new") is None


def test_records_get_a_stable_id_and_the_same_name_keeps_one_record(store):
    [first] = store.put_records([Record("", "sponsor", "Zeta Labs", (), ())])
    assert first.id.startswith("rec_") and len(first.id) == len("rec_") + 12
    [again] = store.put_records([Record("", "sponsor", "  zeta   LABS ", ("Zeta",), ("u-x",))])
    assert again.id == first.id
    assert (
        [r for r in store.records() if r.id == first.id] == [again]
        and again.aliases == ("Zeta",)
        and again.chat_user_ids == ("u-x",)
    )
    [other] = store.put_records([Record("", "part", "Zeta Labs", (), ())])  # another kind: another record
    assert other.id != first.id and len(store.records()) == 3  # with the seeded one


def test_a_record_given_an_id_keeps_it(store):
    [given] = store.put_records([Record("rec_mine", "sponsor", "Zeta Labs", (), ())])
    assert given.id == "rec_mine" and "rec_mine" in [r.id for r in store.records()]


def test_add_alias_adds_once_and_refuses_an_unknown_record(store):
    [rec] = store.put_records([Record("", "sponsor", "Orbit Media", (), ())])
    store.add_alias(rec.id, "Orbit")
    store.add_alias(rec.id, "Orbit")
    assert next(r for r in store.records() if r.id == rec.id).aliases == ("Orbit",)
    with pytest.raises(LookupError):
        store.add_alias("rec_none", "x")


def test_the_store_keeps_nothing_labelled_entity_or_episodic(store):
    store.sync_actions(ACTIONS)
    store.put(_change())
    assert {n["label"] for n in store.nodes} == {"Action", "Record", "Change"}


def test_a_change_for_an_action_never_synced_makes_it_and_a_later_sync_retires_it(store):
    store.put(_change())
    assert store.actions() == {"tier": False}
    store.sync_actions({k: v for k, v in ACTIONS.items() if k != "tier"})
    assert store.actions()["tier"] is True
    assert store.get("c1") is not None


def test_a_binding_to_an_unknown_record_raises_and_stores_nothing(store):
    store.put(_change())
    bad = _change(id="c2", bindings=(Binding("sponsor", "record", "Zeta", "rec_zeta", False, None, ()),))
    with pytest.raises(ChangeStoreError, match=r"'c2'.*rec_zeta"):
        store.put(bad)
    assert store.get("c2") is None
    with pytest.raises(ChangeStoreError):
        store.replace("c1", bad)
    assert store.get("c1") is not None  # a refused replace leaves the old change
