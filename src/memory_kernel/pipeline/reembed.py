"""Re-embed a group's stored vectors with the embedding model in force (``mk bonfire reembed``).

A change of embedding model leaves every vector a group stores in another space: same length, unrelated. Search
refuses such a group (``kg_index.IndexModelMismatch``: each message's search key is stamped with its model), and an
append would add vectors of the new model beside the old ones. ``reembed_group`` embeds again, from the text the graph
holds, everything the kernel stores a vector for:

1. every ``:Entity``'s ``name_embedding`` (from ``name``) and every fact edge's ``fact_embedding`` (from ``fact``);
2. every ``:Episodic``'s ``message_embedding`` (from ``source_row_json``, the text ``embed.message_texts`` gives),
   with its model and text sha;
3. every ``:Saga``'s centroid, as the mean of its messages' new vectors (``saga_vectors.saga_centroids``);
4. every message's search key (``kg_index.persist_keys``), then the index is loaded once as serving loads it.

The search keys go last and carry the only model stamp search checks, so a run that stops part-way leaves the group
refused by search, and running it again finishes the work. A group whose keys all carry the current stamp is left
alone unless ``force``. Nothing but vectors, their model stamps and the message text sha is written.

It takes no lease: run it while no append to the group is running.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from memory_kernel.graph.kg_writer import KEY_EMBED_DIM, KEY_EMBED_MODEL, _label_clause
from memory_kernel.graph.state import MESSAGE_EMBEDDING_MODEL
from memory_kernel.pipeline import embed as embed_mod
from memory_kernel.pipeline.saga_vectors import saga_centroids
from memory_kernel.search import kg_index
from memory_kernel.search.kg_recipe import SEALED_RECIPE

Embed = Callable[[list[str]], list[list[float]]]

_STAMPS = (
    "MATCH (m:Episodic {group_id: $g}) RETURN m.search_key_model AS model, m.search_key_recipe AS recipe, count(*) AS n"
)
_ENTITIES = "MATCH (n:Entity {group_id: $g}) WHERE n.name_embedding IS NOT NULL RETURN n.uuid AS uuid, n.name AS text"
_FACTS = (
    "MATCH ()-[e {group_id: $g}]->() WHERE e.fact_embedding IS NOT NULL "
    "RETURN e.uuid AS uuid, type(e) AS type, e.fact AS text"
)
_MESSAGES = (
    "MATCH (e:Episodic {group_id: $g}) WHERE e.message_embedding IS NOT NULL "
    "RETURN e.uuid AS uuid, e.source_row_json AS row, e.message_text_sha256 AS sha"
)
_SAGAS = (
    "MATCH (s:Saga {group_id: $g}) WHERE s.centroid_embedding IS NOT NULL "
    "OPTIONAL MATCH (s)-[:HAS_EPISODE]->(e:Episodic) "
    "RETURN s.uuid AS uuid, [u IN collect(e.uuid) WHERE u IS NOT NULL] AS members"
)
_SET_ENTITIES = "UNWIND $rows AS r MATCH (n:Entity {uuid: r.uuid, group_id: $g}) SET n.name_embedding = r.emb"
_SET_MESSAGES = (
    "UNWIND $rows AS r MATCH (e:Episodic {uuid: r.uuid, group_id: $g}) "
    "SET e.message_embedding = r.emb, e.message_embedding_model = $model, e.message_text_sha256 = r.sha"
)
_SET_SAGAS = (
    "UNWIND $rows AS r MATCH (s:Saga {uuid: r.uuid, group_id: $g}) "
    "SET s.centroid_embedding = r.emb, s.centroid_model = r.model, s.centroid_messages = r.n"
)


class ReembedRefused(ValueError):
    """The group cannot be re-embedded as it stands (no messages, another key recipe, a row with no text)."""


async def _rows(driver: Any, query: str, **params: Any) -> list[dict[str, Any]]:
    async with driver.session() as s:
        return [dict(r) async for r in await s.run(query, **params)]


async def _write(driver: Any, query: str, rows: list[dict[str, Any]], **params: Any) -> None:
    for i in range(0, len(rows), kg_index.WRITE_BATCH):
        async with driver.session() as s:
            await (await s.run(query, rows=rows[i : i + kg_index.WRITE_BATCH], **params)).consume()


async def _vectors(embed: Embed, texts: list[str]) -> dict[str, list[float]]:
    """Text -> vector for the distinct ``texts``, sent in ``kg_index.EMBED_BATCH`` requests."""
    todo = sorted(set(texts))
    out: dict[str, list[float]] = {}
    for i in range(0, len(todo), kg_index.EMBED_BATCH):
        chunk = todo[i : i + kg_index.EMBED_BATCH]
        got = await asyncio.to_thread(embed, chunk)
        if len(got) != len(chunk) or any(len(v) != KEY_EMBED_DIM for v in got):
            raise kg_index.IndexModelMismatch(f"embedder returned vectors that are not {KEY_EMBED_DIM}-dimensional")
        out.update({t: [float(x) for x in v] for t, v in zip(chunk, got, strict=True)})
    return out


def _texts(rows: list[dict[str, Any]], what: str) -> None:
    blank = sorted(r["uuid"] for r in rows if not isinstance(r["text"], str) or not r["text"])
    if blank:
        raise ReembedRefused(f"{len(blank)} {what} hold a vector and no text to embed again: {blank[:5]}")


async def reembed_group(
    driver: Any, group: str, embed: Embed, *, force: bool = False, key_render: str = SEALED_RECIPE.key_render
) -> dict[str, Any]:
    """Embed ``group``'s stored vectors again with ``embed`` (the document embedder of the model in force) and return
    what was done. ``status`` is ``"current"`` when every search key already carries the model stamp (nothing is
    sent or written, unless ``force``), else ``"reembedded"``. ``ReembedRefused`` for a group with no messages, one
    indexed under another key recipe, or a stored vector with no text; ``kg_index.IndexStale`` when the index does not
    load clean afterwards."""
    tag = kg_index.model_tag(KEY_EMBED_MODEL, KEY_EMBED_DIM)
    recipe = kg_index.recipe_tag(key_render)
    stamps = await _rows(driver, _STAMPS, g=group)
    if not stamps:
        raise ReembedRefused(f"group {group!r} holds no messages")
    other = sorted({r["recipe"] for r in stamps if r["recipe"] not in (None, recipe)})
    if other:
        raise ReembedRefused(f"group {group!r} is indexed under the key recipe {other}; this build's is {recipe!r}")
    models_before = {str(r["model"]): int(r["n"]) for r in stamps}
    out: dict[str, Any] = {"group": group, "model": tag, "models_before": models_before}
    if set(models_before) == {tag} and not force:
        return out | {"status": "current"}

    entities = await _rows(driver, _ENTITIES, g=group)
    facts = await _rows(driver, _FACTS, g=group)
    _texts(entities, "entities")
    _texts(facts, "facts")
    vectors = await _vectors(embed, [r["text"] for r in (*entities, *facts)])
    await _write(driver, _SET_ENTITIES, [{"uuid": r["uuid"], "emb": vectors[r["text"]]} for r in entities], g=group)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in facts:
        by_type[r["type"]].append({"uuid": r["uuid"], "emb": vectors[r["text"]]})
    for etype, rows in sorted(by_type.items()):
        await _write(
            driver,
            f"UNWIND $rows AS r MATCH ()-[e:{_label_clause([etype])} {{uuid: r.uuid, group_id: $g}}]->() "
            "SET e.fact_embedding = r.emb",
            rows,
            g=group,
        )

    messages = await _rows(driver, _MESSAGES, g=group)
    no_row = sorted(m["uuid"] for m in messages if not m["row"])
    if no_row:
        raise ReembedRefused(f"{len(no_row)} messages hold a vector and no source row: {no_row[:5]}")
    text_of: dict[str, str] = {}
    for m in messages:
        row = json.loads(m["row"])
        text_of[m["uuid"]] = embed_mod.message_texts([row])[row["message_id"]]
    message_vectors = await _vectors(embed, list(text_of.values()))
    shas = {u: hashlib.sha256(t.encode()).hexdigest() for u, t in text_of.items()}
    await _write(
        driver,
        _SET_MESSAGES,
        [{"uuid": u, "emb": message_vectors[t], "sha": shas[u]} for u, t in sorted(text_of.items())],
        g=group,
        model=MESSAGE_EMBEDDING_MODEL,
    )

    sagas = await _rows(driver, _SAGAS, g=group)
    centroids = saga_centroids({s["uuid"]: sorted(s["members"]) for s in sagas}, text_of, message_vectors)
    await _write(
        driver,
        _SET_SAGAS,
        [
            {"uuid": u, "emb": c["centroid_embedding"], "model": c["centroid_model"], "n": c["centroid_messages"]}
            for u, c in sorted(centroids.items())
        ],
        g=group,
    )

    compact = await kg_index.read_compact_rows(driver, group) if key_render == "compact" else None
    msgs, key_facts, mentions = await kg_index.read_key_rows(driver, group)
    keys = kg_index.keys_from_graph(msgs, key_facts, mentions, key_render=key_render, compact=compact)
    persisted = await kg_index.persist_keys(driver, group, keys, embed, key_render=key_render)
    idx = await kg_index.load_index(driver, group, model=KEY_EMBED_MODEL, dim=KEY_EMBED_DIM, key_render=key_render)
    if idx.stale or idx.missing:
        raise kg_index.IndexStale(idx.stale, idx.missing)
    return out | {
        "status": "reembedded",
        "entities": len(entities),
        "facts": len(facts),
        "messages": len(messages),
        "message_texts_changed": sum(1 for m in messages if m["sha"] != shas[m["uuid"]]),
        "sagas": len(centroids),
        "keys": persisted,
    }
