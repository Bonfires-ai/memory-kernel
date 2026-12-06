"""Installing a catalogue also writes its actions: one ``Action`` node each, the missing ones retired."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from memory_kernel.serve.runtime import Runtimes
from unit.changes.memory_store import MemoryChangeStore
from unit.runtime.memory_writer import MemoryWriter

FIXTURE = Path(__file__).parents[2] / "fixtures" / "actions-catalogue.json"
RAW = FIXTURE.read_bytes()
TOOLS = json.loads(RAW)["tools"]
EFFECTFUL = sorted(t["name"] for t in TOOLS if "x-effect" in t)
PLAIN = json.dumps({**json.loads(RAW), "tools": [t for t in TOOLS if "x-effect" not in t]}).encode()


def _runtimes(**kw) -> Runtimes:
    return Runtimes(SimpleNamespace(reason=str, overrides={}), **kw)


def test_a_catalogue_installs_its_actions_and_a_later_one_retires_the_missing():
    writer, store = MemoryWriter(), MemoryChangeStore()
    runtimes = _runtimes(writer_factory=lambda _id: writer, change_store_factory=lambda _id: store)
    status, _ = asyncio.run(runtimes.set_catalogue("b1", {}, RAW))
    assert status == 200 and EFFECTFUL
    assert store.actions() == {name: False for name in EFFECTFUL}
    status, _ = asyncio.run(runtimes.set_catalogue("b1", {}, PLAIN))  # no tool has an effect: all actions retired
    assert status == 200 and store.actions() == {name: True for name in EFFECTFUL}
    assert [c[0] for c in writer.calls] == ["set_catalogue", "set_catalogue"]


def test_a_failing_action_sync_is_the_same_503_as_a_failing_catalogue_write():
    store = MemoryChangeStore()

    def boom(_specs):
        raise RuntimeError("neo4j down")

    store.sync_actions = boom  # type: ignore[method-assign]
    runtimes = _runtimes(writer_factory=lambda _id: MemoryWriter(), change_store_factory=lambda _id: store)
    status, body = asyncio.run(runtimes.set_catalogue("b1", {}, RAW))
    assert status == 503 and "could not be installed" in body["reason"]


def test_a_catalogue_2_2_accepted_installs_and_reads_back_with_a_speaker_parameter_and_an_odd_required():
    data = json.loads(RAW)
    data["tools"].append(
        {
            "name": "note",
            "x-side-effect": True,
            "input_schema": {"properties": {"speaker": {"type": "string"}}, "required": None},
            "x-args": {"speaker": {"role": "agent"}},
            "x-forms": ["note {speaker}"],
        }
    )
    next(t for t in data["tools"] if t["name"] == "tier")["input_schema"]["required"] = True
    raw = json.dumps(data).encode()
    writer, store = MemoryWriter(), MemoryChangeStore()
    runtimes = _runtimes(writer_factory=lambda _id: writer, change_store_factory=lambda _id: store)
    assert asyncio.run(runtimes.set_catalogue("b1", {}, raw))[0] == 200
    status, body = asyncio.run(runtimes.catalogue("b1"))
    assert status == 200 and "note" in [t["name"] for t in body["tools"]]
    assert "note" not in store.actions()


def test_a_catalogue_whose_actions_lack_their_questions_is_refused_and_nothing_is_written():
    writer, store = MemoryWriter(), MemoryChangeStore()
    runtimes = _runtimes(writer_factory=lambda _id: writer, change_store_factory=lambda _id: store)
    old = json.dumps({k: v for k, v in json.loads(RAW).items() if k != "judge"}).encode()
    status, body = asyncio.run(runtimes.set_catalogue("b1", {}, old))
    assert status == 400 and "an action needs the judge's questions" in body["reason"]
    assert writer.calls == [] and store.actions() == {}
    status, body = asyncio.run(runtimes.set_catalogue("b1", {}, PLAIN))  # no action: nothing to ask, no judge needed
    assert status == 200


def test_the_catalogue_answer_carries_the_judges_questions():
    writer, store = MemoryWriter(), MemoryChangeStore()
    runtimes = _runtimes(writer_factory=lambda _id: writer, change_store_factory=lambda _id: store)
    status, put = asyncio.run(runtimes.set_catalogue("b1", {}, RAW))
    assert status == 200 and put["judge"] == json.loads(RAW)["judge"] and put["tools"] == TOOLS
    writer.stored_catalogue = RAW.decode()
    status, got = asyncio.run(runtimes.catalogue("b1"))
    assert status == 200 and got == put
    old = {k: v for k, v in json.loads(RAW).items() if k != "judge"}
    writer.stored_catalogue = json.dumps(old)  # one installed before the questions moved is still read
    status, got = asyncio.run(runtimes.catalogue("b1"))
    assert status == 200 and "judge" not in got and got["tools"] == TOOLS
