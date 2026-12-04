"""``pipeline.reembed`` (kernel 2.2, ``mk bonfire reembed``): a group whose stored vectors another embedding model made
is embedded again from the text the graph holds, search keys last. Real Neo4j, the stand-in embedder of
``test_commit`` (a deterministic vector per text); invented names only."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import pytest

from memory_kernel.graph.kg_writer import KEY_EMBED_DIM, KEY_EMBED_MODEL
from memory_kernel.graph.state import MESSAGE_EMBEDDING_MODEL
from memory_kernel.pipeline import reembed
from memory_kernel.pipeline.embed import message_texts
from memory_kernel.pipeline.saga_vectors import CENTROID_MODEL
from memory_kernel.search import kg_index
from unit.pipeline import test_commit as tc

pytestmark = pytest.mark.needs_neo4j
OLD = [0.25] * KEY_EMBED_DIM  # what the other model left behind
TAG = kg_index.model_tag(KEY_EMBED_MODEL, KEY_EMBED_DIM)
#: the group as the model before left it: every stored vector, its stamps, and a centroid on every Saga
AGE = (
    "MATCH (n:Entity {group_id: $g}) WHERE n.name_embedding IS NOT NULL SET n.name_embedding = $old",
    "MATCH ()-[e {group_id: $g}]->() WHERE e.fact_embedding IS NOT NULL SET e.fact_embedding = $old",
    "MATCH (m:Episodic {group_id: $g}) SET m.message_embedding = $old, m.message_embedding_model = 'voyage-3/document',"
    " m.search_key_embedding = $old, m.search_key_model = 'voyage-3:1024'",
    "MATCH (s:Saga {group_id: $g}) SET s.centroid_embedding = $old, s.centroid_model = 'voyage-3/document',"
    " s.centroid_messages = 0",
)


async def rows(driver, query: str, **params: Any) -> list[dict]:
    async with driver.session() as s:
        return [dict(r) async for r in await s.run(query, **params)]


async def aged(driver, group: str) -> None:
    await tc.seed(driver, group)
    for query in AGE:
        await rows(driver, query, g=group, old=OLD)


def test_a_group_of_another_model_is_embedded_again_from_its_text(neo4j_target):
    group = neo4j_target.group

    async def go(driver):
        await aged(driver, group)
        with pytest.raises(kg_index.IndexModelMismatch):  # search refuses the group as it stands
            await kg_index.load_index(driver, group, model=KEY_EMBED_MODEL, dim=KEY_EMBED_DIM, key_render=tc.RENDER)
        out = await reembed.reembed_group(driver, group, tc.FakeVoyage(), key_render=tc.RENDER)
        entities = await rows(
            driver, "MATCH (n:Entity {group_id: $g}) RETURN n.name AS t, n.name_embedding AS v", g=group
        )
        facts = await rows(
            driver,
            "MATCH ()-[e {group_id: $g}]->() WHERE e.fact IS NOT NULL RETURN e.fact AS t, e.fact_embedding AS v",
            g=group,
        )
        messages = await rows(
            driver,
            "MATCH (m:Episodic {group_id: $g}) RETURN m.uuid AS uuid, m.source_row_json AS row, m.message_embedding AS v, "
            "m.message_embedding_model AS model, m.message_text_sha256 AS sha, m.search_key AS key, "
            "m.search_key_embedding AS kv, m.search_key_model AS tag",
            g=group,
        )
        sagas = await rows(
            driver,
            "MATCH (s:Saga {group_id: $g})-[:HAS_EPISODE]->(m:Episodic) RETURN s.uuid AS uuid, s.centroid_embedding AS v, "
            "s.centroid_model AS model, s.centroid_messages AS n, collect(m.uuid) AS members",
            g=group,
        )
        idx = await kg_index.load_index(driver, group, model=KEY_EMBED_MODEL, dim=KEY_EMBED_DIM, key_render=tc.RENDER)
        return out, entities, facts, messages, sagas, idx

    out, entities, facts, messages, sagas, idx = tc.neo(neo4j_target, go)
    assert out["status"] == "reembedded" and out["models_before"] == {"voyage-3:1024": len(messages)}
    assert (out["entities"], out["facts"], out["messages"], out["sagas"]) == (
        len(entities), len(facts), len(messages), len(sagas),
    )  # fmt: skip
    assert out["keys"]["embedded"] == len(messages) and out["message_texts_changed"] == 0
    assert entities and facts and messages and sagas
    assert all(r["v"] == tc.vector(r["t"]) for r in (*entities, *facts))
    texts = {}
    for m in messages:
        row = json.loads(m["row"])
        texts[m["uuid"]] = message_texts([row])[row["message_id"]]
        assert m["v"] == tc.vector(texts[m["uuid"]]) and m["model"] == MESSAGE_EMBEDDING_MODEL
        assert m["sha"] == hashlib.sha256(texts[m["uuid"]].encode()).hexdigest()
        assert m["kv"] == tc.vector(m["key"]) and m["tag"] == TAG
    for s in sagas:
        columns = zip(*(tc.vector(texts[u]) for u in s["members"]), strict=True)
        mean = [math.fsum(c) / len(s["members"]) for c in columns]
        norm = math.sqrt(math.fsum(x * x for x in mean))
        assert s["v"] == pytest.approx([x / norm for x in mean]) and (s["model"], s["n"]) == (
            CENTROID_MODEL,
            len(s["members"]),
        )
    assert not idx.stale and not idx.missing


def test_a_current_group_is_left_alone_unless_forced(neo4j_target):
    group = neo4j_target.group

    async def go(driver):
        await tc.seed(driver, group)
        before = await tc.snapshot(driver, group)
        idle = tc.FakeVoyage()
        out = await reembed.reembed_group(driver, group, idle, key_render=tc.RENDER)
        same = await tc.snapshot(driver, group) == before
        forced = tc.FakeVoyage()
        again = await reembed.reembed_group(driver, group, forced, force=True, key_render=tc.RENDER)
        return out, idle.texts, same, again, forced.texts

    out, idle_texts, same, again, forced_texts = tc.neo(neo4j_target, go)
    assert out["status"] == "current" and out["model"] == TAG and idle_texts == [] and same
    assert again["status"] == "reembedded" and forced_texts
    assert again["keys"]["embedded"] == 0  # the keys were current: only the unstamped vectors were sent again


def test_a_run_that_stops_before_the_keys_leaves_the_group_refused_and_finishes_when_run_again(neo4j_target):
    group = neo4j_target.group

    class Stops(tc.FakeVoyage):
        def __call__(self, texts: list[str]) -> list[list[float]]:
            if len(self.texts) > 2:
                raise RuntimeError("the provider went away")
            return super().__call__(texts)

    async def go(driver):
        await aged(driver, group)
        with pytest.raises(RuntimeError, match="went away"):
            await reembed.reembed_group(driver, group, Stops(), key_render=tc.RENDER)
        with pytest.raises(kg_index.IndexModelMismatch):
            await kg_index.load_index(driver, group, model=KEY_EMBED_MODEL, dim=KEY_EMBED_DIM, key_render=tc.RENDER)
        return await reembed.reembed_group(driver, group, tc.FakeVoyage(), key_render=tc.RENDER)

    assert tc.neo(neo4j_target, go)["status"] == "reembedded"


def test_a_group_with_no_messages_or_another_key_recipe_is_refused(neo4j_target):
    group = neo4j_target.group

    async def go(driver):
        with pytest.raises(reembed.ReembedRefused, match="holds no messages"):
            await reembed.reembed_group(driver, group, tc.FakeVoyage(), key_render=tc.RENDER)
        await aged(driver, group)
        idle = tc.FakeVoyage()
        with pytest.raises(reembed.ReembedRefused, match="key recipe"):
            await reembed.reembed_group(driver, group, idle, key_render="expanded")
        return idle.texts

    assert tc.neo(neo4j_target, go) == []


def test_the_command_refuses_without_a_password_or_a_key(monkeypatch, capsys):
    from memory_kernel import cli

    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    assert cli.main(["bonfire", "reembed", "some-group"]) == cli.REFUSED
    assert "NEO4J_PASSWORD" in capsys.readouterr().out
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert cli.main(["bonfire", "reembed", "some-group"]) == cli.REFUSED
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out
