"""``Runtime.plan(probe=True)``, the changes reader's way of reading a turn: the plan is not kept (the plan table and the
chat's turn window are as they were), no standing is recorded, and an engine fault raises; without ``probe`` nothing
changes. The engine is a stand-in: ``_comprehend`` is the one seam replaced."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from memory_kernel.runtime import api
from memory_kernel.runtime.api import Runtime, _Plan, _Reads
from memory_kernel.runtime.engine import Refused, Runaway, RuntimeEngineError
from memory_kernel.runtime.executor import Turn
from memory_kernel.runtime.lexicon import Lexicon, QuestionMap
from memory_kernel.runtime.normalise import Normalised
from unit.runtime.memory_writer import memory_store


def _runtime(
    monkeypatch: pytest.MonkeyPatch,
    fault: Exception | Callable[[str], Exception | None] | None = None,
    load: Exception | None = None,
    engine: Any = None,
) -> Runtime:
    """A runtime over a stand-in engine: ``fault`` is what the turn's own read raises (or a function of its text), ``load``
    what loading the grammar raises."""
    runtime = Runtime(
        "b", engine or object(), object(), None, lexicon=Lexicon([], QuestionMap.load()), store=memory_store()
    )

    async def started() -> None:
        if load is not None:
            raise load

    def comprehend(turn: Turn, context: Any) -> Any:
        raised = fault(turn.text) if callable(fault) else fault
        if raised is not None:
            raise raised
        return _Reads(Normalised(turn.text, None), None, [], 0.0, False, None), None, None, None  # type: ignore[arg-type]

    monkeypatch.setattr(runtime, "_ensure_started", started)
    monkeypatch.setattr(runtime, "_comprehend", comprehend)
    monkeypatch.setattr(api, "surface_left", lambda reading, norm: [])
    return runtime


def _turn(text: str, chat: str) -> Turn:
    return Turn(text, "Ana", None, (), chat, None, "2026-12-04T10:00:00Z")


def test_a_probe_keeps_nothing_and_a_real_chats_waiting_plan_still_resumes(monkeypatch):
    runtime = _runtime(monkeypatch)
    real = asyncio.run(runtime.plan(_turn("hello", "chat-1")))
    kept = list(runtime._plans)
    assert kept == [real.plan_id] and runtime._latest == {}
    for i in range(300):  # more than the table holds
        out = asyncio.run(runtime.plan(_turn(f"hello {i}", "changes:chat-1"), probe=True))
        assert out.status == "unread" and out.plan_id not in runtime._plans
    assert list(runtime._plans) == kept and runtime._latest == {}
    assert runtime._get(real.plan_id).plan is real  # not evicted: it can still be resumed
    assert asyncio.run(runtime.plan(_turn("hello", "chat-1"))).plan_id in runtime._plans  # a plain plan still keeps


def test_a_probe_records_no_standing(monkeypatch):
    runtime = _runtime(monkeypatch)
    seen: list[Any] = []
    monkeypatch.setattr(runtime.store, "record_uses", lambda uses: seen.append(uses) or {})
    plan = asyncio.run(runtime.plan(_turn("hello", "c")))
    monkeypatch.setattr(runtime.store, "known_specs", lambda: [type("S", (), {"id": "card-x"})()])
    record = _Plan(plan, 0, 0, _turn("hello", "c"), False, uses=frozenset({"card-x"}))

    async def ending(probe: bool) -> None:
        token = api._PROBE.set(probe)
        try:
            await runtime._end(record)
        finally:
            api._PROBE.reset(token)

    asyncio.run(ending(True))
    assert seen == [] and record.recorded is False  # a probe records nothing
    asyncio.run(ending(False))
    assert len(seen) == 1 and list(seen[0]) == ["card-x"]  # as before without it


def test_an_engine_fault_raises_for_a_probe_and_is_an_unread_plan_otherwise(monkeypatch):
    runtime = _runtime(monkeypatch, fault=RuntimeEngineError("the engine fell over"))
    with pytest.raises(RuntimeEngineError):
        asyncio.run(runtime.plan(_turn("hello", "c"), probe=True))
    assert runtime._plans == {}
    plain = asyncio.run(runtime.plan(_turn("hello", "c")))
    assert plain.status == "unread" and plain.diagnostics[0].startswith("runtime engine: ")
    assert plain.plan_id in runtime._plans


@pytest.mark.parametrize("exc", [Refused("HTTP 400"), Runaway("ran away")])
def test_a_probe_whose_own_read_was_refused_or_ran_away_read_a_turn_that_names_nothing(monkeypatch, exc, caplog):
    runtime = _runtime(monkeypatch, fault=exc)
    with caplog.at_level("INFO"):
        out = asyncio.run(runtime.plan(_turn("hello", "c"), probe=True))
    assert out.status == "unread" and out.frames == [] and out.tool_steps == [] and runtime._plans == {}
    line = [r.getMessage() for r in caplog.records if r.name == "memory_kernel.runtime.api"]
    assert line == [f"bonfire b: a probe read of a turn was {type(exc).__name__}: it names nothing"]
    with pytest.raises(type(exc)):  # without a probe (and for raise_engine_errors) nothing changes
        runtime.raise_engine_errors = True
        asyncio.run(runtime.plan(_turn("hello", "c")))
    runtime.raise_engine_errors = False
    plain = asyncio.run(runtime.plan(_turn("hello", "c")))
    assert plain.diagnostics[0].startswith("runtime engine: ") and plain.plan_id in runtime._plans


@pytest.mark.parametrize("load", [Refused("grammar refused"), RuntimeEngineError("did not start")])
def test_a_fault_loading_the_grammar_stays_unreadable_for_a_probe(monkeypatch, load):
    runtime = _runtime(monkeypatch, load=load)
    with pytest.raises(RuntimeEngineError):
        asyncio.run(runtime.plan(_turn("hello", "c"), probe=True))


def test_a_timeout_in_the_turns_own_read_stays_unreadable_for_a_probe(monkeypatch):
    runtime = _runtime(monkeypatch, fault=RuntimeEngineError("no answer within 10 s"))
    with pytest.raises(RuntimeEngineError):
        asyncio.run(runtime.plan(_turn("hello", "c"), probe=True))
