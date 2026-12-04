"""The drivers ``mk serve`` keeps open between questions test a connection that sat idle before using it: a managed
Neo4j drops idle connections without a word, and the first query on a dropped one fails (``SessionExpired`` /
``ServiceUnavailable``: "Failed to read from defunct connection") although the database is up."""

from __future__ import annotations

from typing import Any

import neo4j

from memory_kernel.graph.neo4j_driver import LONG_LIVED_DRIVER_OPTIONS
from memory_kernel.runtime import graph_store
from memory_kernel.serve import answer
from memory_kernel.serve.answer import ServeConfig


def test_the_long_lived_options_test_an_idle_connection_and_fail_fast() -> None:
    assert 0 < LONG_LIVED_DRIVER_OPTIONS["liveness_check_timeout"] <= 60
    assert LONG_LIVED_DRIVER_OPTIONS["connection_timeout"] == 5
    assert LONG_LIVED_DRIVER_OPTIONS["connection_acquisition_timeout"] == 10


def test_the_serving_reader_opens_with_the_long_lived_options(monkeypatch: Any) -> None:
    seen: dict[str, Any] = {}

    def driver(uri: str, **kwargs: Any) -> object:
        seen.update(kwargs, uri=uri)
        return object()

    monkeypatch.setattr(neo4j.AsyncGraphDatabase, "driver", staticmethod(driver))
    answer.open_driver(ServeConfig(group="g", neo4j_uri="bolt://db:7687", neo4j_password="pw"))
    assert seen["uri"] == "bolt://db:7687"
    assert {k: seen[k] for k in LONG_LIVED_DRIVER_OPTIONS} == LONG_LIVED_DRIVER_OPTIONS


def test_the_runtime_writer_opens_with_the_long_lived_options(monkeypatch: Any) -> None:
    seen: dict[str, Any] = {}

    def driver(uri: str, **kwargs: Any) -> object:
        seen.update(kwargs, uri=uri)
        return object()

    monkeypatch.setattr(neo4j.GraphDatabase, "driver", staticmethod(driver))
    graph_store.open_sync_driver("bolt://db:7687", "neo4j", "pw")
    assert {k: seen[k] for k in LONG_LIVED_DRIVER_OPTIONS} == LONG_LIVED_DRIVER_OPTIONS
