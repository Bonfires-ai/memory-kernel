"""``ChangeStore`` against a real Neo4j (skipped without ``MK_TEST_NEO4J_URI``): the behaviour the in-memory twin is
tested for, run through the shared test bodies of ``test_memory_store``, plus what only a graph shows: edges, group
isolation and labels."""

from __future__ import annotations

import dataclasses

import pytest
from neo4j import GraphDatabase

from memory_kernel.changes.model import Record
from memory_kernel.changes.store import ChangeStore
from memory_kernel.graph.kg_writer import read_group
from unit.changes import test_memory_store as shared

pytestmark = pytest.mark.needs_neo4j


@pytest.fixture
def driver(neo4j_target):
    with GraphDatabase.driver(neo4j_target.uri, auth=(neo4j_target.user, neo4j_target.password)) as d:
        yield d


@pytest.fixture
def store(driver, neo4j_target) -> ChangeStore:
    return shared.seeded(ChangeStore(driver, neo4j_target.group))


def _rows(driver, cypher: str, **params):
    records, _, _ = driver.execute_query(cypher, **params)
    return [dict(r) for r in records]


def test_installing_the_actions_twice_changes_nothing(store):
    shared.test_installing_the_actions_twice_changes_nothing(store)


def test_a_tool_that_leaves_the_catalogue_is_retired_and_kept(store):
    shared.test_a_tool_that_leaves_the_catalogue_is_retired_and_kept(store)


def test_a_catalogue_with_no_actions_retires_them_all(store):
    shared.test_a_catalogue_with_no_actions_retires_them_all(store)


def test_put_then_get_round_trips_a_change_exactly_with_its_effect(store):
    shared.test_put_then_get_round_trips_a_change_exactly_with_its_effect(store)


def test_a_second_put_replaces_the_change(store):
    shared.test_a_second_put_replaces_the_change(store)


def test_listing_filters_by_status_origin_and_since_and_orders_newest_first(store):
    shared.test_listing_filters_by_status_origin_and_since_and_orders_newest_first(store)


def test_by_message_finds_the_changes_resting_on_a_message(store):
    shared.test_by_message_finds_the_changes_resting_on_a_message(store)


def test_replace_removes_the_old_change_and_writes_the_new(store):
    shared.test_replace_removes_the_old_change_and_writes_the_new(store)


def test_records_get_a_stable_id_and_the_same_name_keeps_one_record(store):
    shared.test_records_get_a_stable_id_and_the_same_name_keeps_one_record(store)


def test_a_record_given_an_id_keeps_it(store):
    shared.test_a_record_given_an_id_keeps_it(store)


def test_add_alias_adds_once_and_refuses_an_unknown_record(store):
    shared.test_add_alias_adds_once_and_refuses_an_unknown_record(store)


def test_a_second_put_leaves_one_edge_of_each_kind_and_drops_the_old_ones(store, driver, neo4j_target):
    store.sync_actions(shared.ACTIONS)
    acme = shared.ACME
    [zeta] = store.put_records([Record("", "sponsor", "Zeta Labs", (), ())])
    change = dataclasses.replace(
        shared._change(),
        bindings=tuple(
            dataclasses.replace(b, record_id=acme.id) if b.fill == "record" else b for b in shared._change().bindings
        ),
    )
    edges = (
        "MATCH (c:Change {group_id: $g, id: 'c1'})-[e]->(t) "
        "RETURN type(e) AS type, e.slot AS slot, t.id AS rid, t.name AS name ORDER BY type, slot"
    )
    store.put(change)
    store.put(change)
    first = _rows(driver, edges, g=neo4j_target.group)
    assert [(r["type"], r["slot"]) for r in first] == [("BINDS", "sponsor"), ("OF", None)]  # twice put: one of each
    assert next(r for r in first if r["type"] == "BINDS")["rid"] == acme.id
    moved = dataclasses.replace(change, bindings=(dataclasses.replace(change.bindings[0], record_id=zeta.id),))
    store.put(moved)
    after = _rows(driver, edges, g=neo4j_target.group)
    assert [(r["type"], r["slot"]) for r in after] == [("BINDS", "sponsor"), ("OF", None)]
    assert next(r for r in after if r["type"] == "BINDS")["rid"] == zeta.id
    assert store.get("c1") == moved


def test_cites_links_only_the_episodic_nodes_of_the_group_that_exist(store, driver, neo4j_target):
    g = neo4j_target.group
    driver.execute_query("CREATE (:Episodic {group_id: $g, message_id: 'm1'})", g=g)
    driver.execute_query("CREATE (:Episodic {group_id: 'someone-else', message_id: 'm1'})")
    try:
        store.put(shared._change())
        store.put(shared._change())
        cited = _rows(driver, "MATCH (:Change {group_id: $g})-[e:CITES]->(x) RETURN x.group_id AS g", g=g)
        assert cited == [{"g": g}]
        assert _rows(driver, "MATCH (n:Episodic {group_id: $g}) RETURN count(n) AS n", g=g) == [{"n": 1}]
    finally:
        driver.execute_query("MATCH (n:Episodic {group_id: 'someone-else'}) DETACH DELETE n")


def test_a_second_group_sees_nothing_of_the_first(driver, neo4j_target):
    other_group = f"{neo4j_target.group}-b"
    first, other = ChangeStore(driver, neo4j_target.group), ChangeStore(driver, other_group)
    try:
        shared.seeded(first)
        first.put(shared._change())
        first.sync_actions(shared.ACTIONS)
        assert other.records() == [] and other.get("c1") is None and other.actions() == {}
        assert other.listing(None, None, None) == [] and other.by_message("chat-1:m1") == []
        shared.seeded(other)
        other.put(shared._change(status="dismissed"))
        assert first.get("c1").status == "waiting" and other.get("c1").status == "dismissed"
    finally:
        driver.execute_query("MATCH (n {group_id: $g}) DETACH DELETE n", g=other_group)


def test_the_store_writes_nothing_labelled_entity_or_episodic(store, driver, neo4j_target):
    store.sync_actions(shared.ACTIONS)
    store.put(shared._change())
    labels = _rows(driver, "MATCH (n {group_id: $g}) UNWIND labels(n) AS l RETURN DISTINCT l", g=neo4j_target.group)
    assert {r["l"] for r in labels} == {"Action", "Record", "Change"}


def test_a_change_for_an_action_never_synced_makes_it_and_a_later_sync_retires_it(store, driver, neo4j_target):
    shared.test_a_change_for_an_action_never_synced_makes_it_and_a_later_sync_retires_it(store)
    of = _rows(driver, "MATCH (:Change {group_id: $g})-[:OF]->(a:Action) RETURN a.name AS name", g=neo4j_target.group)
    assert of == [{"name": "tier"}]


def test_a_binding_to_an_unknown_record_raises_and_writes_nothing(store, driver, neo4j_target):
    shared.test_a_binding_to_an_unknown_record_raises_and_stores_nothing(store)
    ids = _rows(driver, "MATCH (c:Change {group_id: $g}) RETURN c.id AS id", g=neo4j_target.group)
    assert ids == [{"id": "c1"}]  # the rolled-back c2 left no node behind


def test_the_builds_read_group_sees_none_of_the_new_nodes_or_edges(store, driver, neo4j_target):
    import asyncio

    from neo4j import AsyncGraphDatabase

    store.sync_actions(shared.ACTIONS)
    driver.execute_query("CREATE (:Episodic {group_id: $g, uuid: 'e1', message_id: 'm1'})", g=neo4j_target.group)
    store.put(shared._change())
    assert (
        _rows(
            driver, "MATCH (:Change {group_id: $g})-[e:BINDS|CITES|OF]->() RETURN count(e) AS n", g=neo4j_target.group
        )[0]["n"]
        == 3
    )

    async def read():
        async_driver = AsyncGraphDatabase.driver(neo4j_target.uri, auth=(neo4j_target.user, neo4j_target.password))
        try:
            return await read_group(async_driver, neo4j_target.group)
        finally:
            await async_driver.close()

    nodes, edges = asyncio.run(read())
    assert {label for n in nodes for label in n["labels_neo4j"]} == {"Episodic"}  # only the node the test made itself
    assert edges == []
