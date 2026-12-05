"""The Cypher the change store runs, through a recording driver (no Neo4j): the labels and edges it writes, the group on
every node and match, and the pin that the second write path of ``mk serve`` touches nothing else."""

from __future__ import annotations

import contextlib
import json
import re

import pytest

from memory_kernel.changes import store as store_module
from memory_kernel.changes.model import Record
from memory_kernel.changes.store import WRITES, ChangeStore, ChangeStoreError
from memory_kernel.graph.kg_contract import NODE_KINDS
from unit.changes.test_memory_store import ACTIONS, _change


class _Driver:
    """Records every statement with its parameters; every statement answers no rows."""

    def __init__(self, records: set[str] | None = None) -> None:
        self.ran: list[tuple[str, dict]] = []
        self.transactions = 0
        self.records = records  # the record ids the "graph" holds (None: every one)

    def session(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_write(self, fn):
        self.transactions += 1
        return fn(self)

    def run(self, cypher, **params):
        self.ran.append((cypher, params))
        if cypher == store_module.LINK_BINDS:  # one row back per record that exists
            return _Rows(r for r in params["rows"] if self.records is None or r["record_id"] in self.records)
        return _Rows()


class _Rows(list):
    def consume(self):
        return None


def _store(records: set[str] | None = None) -> tuple[ChangeStore, _Driver]:
    driver = _Driver(records)
    return ChangeStore(driver, "g1"), driver


def _node_labels(cypher: str) -> set[str]:
    return set(re.findall(r"\(\w*:(\w+)", cypher))


def _edge_types(cypher: str) -> set[str]:
    return {t for group in re.findall(r"\[\w*:([\w|]+)", cypher) for t in group.split("|")}


def test_put_is_one_transaction_that_writes_the_node_and_its_three_edges():
    store, driver = _store()
    store.put(_change())
    assert driver.transactions == 1
    text = "\n".join(c for c, _ in driver.ran)
    assert {"OF", "BINDS", "CITES"} <= _edge_types(text)
    node = next(p for c, p in driver.ran if c == store_module.PUT_CHANGE)
    props = node["props"]
    assert props["group_id"] == "g1" and props["id"] == "c1" and props["action"] == "tier"
    assert props["status"] == "waiting" and props["origin"] == ["overheard"] and props["message_ids"] == ["m1"]
    assert props["message_keys"] == ["chat-1:m1"]
    assert json.loads(props["bindings_json"])[0]["slot"] == "sponsor"
    assert props["effect"] == "set sponsor tier tier"
    binds = next(p for c, p in driver.ran if c == store_module.LINK_BINDS)
    assert binds["rows"] == [{"slot": "sponsor", "record_id": "rec_acme"}]  # the choices slot binds no record
    assert "[:BINDS {slot: b.slot}]" in store_module.LINK_BINDS
    cites = next(p for c, p in driver.ran if c == store_module.LINK_CITES)
    assert cites["ids"] == ["m1"]


def test_every_statement_carries_the_group_on_each_node_it_names():
    store, driver = _store()
    store.sync_actions(ACTIONS)
    store.put_records([Record("", "sponsor", "Acme Robotics", (), ())])
    with contextlib.suppress(LookupError):  # the recording driver holds no records
        store.add_alias("rec_x", "a")
    store.put(_change())
    store.replace("c1", None)
    store.get("c1")
    store.listing("waiting", "overheard", "2026-12-01")
    store.by_message("chat-1:m1")
    store.records()
    store.actions()
    assert driver.ran
    for cypher, params in driver.ran:
        assert params["g"] == "g1", cypher
        patterns = re.findall(r"\(\w*:\w+[^)]*\)", cypher)
        assert patterns
        for pattern in patterns:
            assert "group_id: $g" in pattern, (pattern, cypher)


def test_the_store_writes_only_action_record_change_and_never_entity_or_episodic():
    assert WRITES
    for statement in WRITES:
        assert _node_labels(statement) <= {"Action", "Record", "Change", "Episodic"}, statement
        assert _edge_types(statement) <= {"OF", "BINDS", "CITES"}, statement
        if "Episodic" in statement:  # CITES reads an existing message node, never writes one
            assert statement == store_module.LINK_CITES
            assert "MATCH (e:Episodic" in statement and not re.search(r"(CREATE|MERGE)\s*\(\w*:Episodic", statement)
        assert not re.search(r"\bSET\s+\w+:", statement) and not re.search(r"\bSET\s+\w+\s*:", statement)
        assert "Entity" not in statement


def test_ids_made_without_an_id_are_the_sha_of_the_kind_and_the_normalised_name():
    store, driver = _store()
    [rec] = store.put_records([Record("", "sponsor", " Acme   Robotics ", (), ())])
    assert rec.id == store_module.record_id("sponsor", "acme robotics")
    assert rec.id == store_module.record_id("sponsor", "Acme Robotics")
    rows = next(p for c, p in driver.ran if c == store_module.PUT_RECORDS)["rows"]
    assert rows[0]["id"] == rec.id


def test_a_binding_to_a_missing_record_raises_inside_the_transaction():
    store, driver = _store(records=set())
    with pytest.raises(ChangeStoreError, match=r"'c1'.*rec_acme"):
        store.put(_change())
    assert driver.transactions == 1  # the raise happened inside execute_write: the driver rolls it back


def test_put_makes_the_action_when_absent_and_hands_it_the_changes_effect():
    store, driver = _store()
    store.put(_change())
    link = next(p for c, p in driver.ran if c == store_module.LINK_ACTION)
    assert link["action"] == "tier" and link["effect"] == "set sponsor tier tier"
    assert re.search(
        r"MERGE \(a:Action \{group_id: \$g, name: \$action\}\) ON CREATE SET a\.retired = false",
        store_module.LINK_ACTION,
    )


def test_the_new_labels_stay_out_of_the_builds_node_kinds_and_no_edge_carries_a_group_id():
    # the build's read_group reads the nodes of NODE_KINDS and EVERY edge with a group_id property
    assert {"Action", "Record", "Change"}.isdisjoint(NODE_KINDS)
    for statement in WRITES:
        for edge in re.findall(r"\[\w*:[\w|]+(?: \{([^}]*)\})?\]", statement):
            assert "group_id" not in edge, statement
        assert not re.search(r"\b(e|r)\.group_id\s*=", statement), statement
