"""The changes routes of ``mk serve`` (``serve.changes_routes``): off unless ``MK_SERVE_CHANGES`` is set, the contract's nine
routes with their statuses, the one lock per bonfire, a write that survives its request being cancelled, and logs that
carry counts, ids and exception types only. The plan reader is a fake runtime that answers a message with a recorded plan;
the judge is the changes tests' scripted sender; the store is their in-memory one."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from memory_kernel.runtime.engine import Refused, Runaway, RuntimeEngineError
from memory_kernel.serve import http
from memory_kernel.serve.runtime import EnginesBusy, RuntimeSettings
from unit.changes.memory_store import MemoryChangeStore
from unit.changes.rig import CATALOGUE, JUDGE, ROSTER, SPONSOR_TEXT, ZETA_PARTY, Rig, msg, plan_of, propose
from unit.runtime.memory_writer import MemoryWriter
from unit.serve.fakes import FakeRegistry
from unit.serve.test_runtime_routes import FakeEngine, FakeRuntime

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

FIRE = "ember"
OTHER = "cinder"
OFF = "changes are off for this deployment"
PLANS = {p["turn"]["text"]: p["plan"] for p in (plan_of(n) for n in ("card_sponsor", "reply_yes", "reply_no"))}
CATALOGUE_JSON = json.dumps({"schema_version": "kernel-catalogue/v1", "judge": JUDGE, "tools": CATALOGUE})
BASE = f"/v1/bonfires/{FIRE}"
CHANGE_KEYS = {
    "id", "action", "status", "origin", "needs", "bindings", "sources", "sentence", "matched", "reason", "receipt",
    "asked_by", "resolved_by", "revoked_by", "said_at", "created_at", "resolved_at", "revoked_at", "edited_after",
}  # fmt: skip
SOURCE = {
    "message_id": "m1",
    "chat_id": "chat-1",
    "speaker_id": "u-dana",
    "speaker_name": "Dana",
    "text": SPONSOR_TEXT,
    "at": "2026-12-04T10:00:00Z",
}
DANA = {"id": "u-dana", "name": "Dana"}
BRUNO = {"id": "u-bruno", "name": "Bruno"}
NEW_SPONSOR = {"sponsor": {"new": "Orbit Media"}, "target": {"record": "r-closing"}}
ORBIT = {**SOURCE, "message_id": "m2", "text": "Orbit Media will sponsor the closing party."}
ROUTES = [
    ("post", "/changes/examine", {"messages": [SOURCE], "dry_run": False}),
    ("post", "/changes", {"action": "sponsor", "slots": {}, "sources": [], "asked_by": None, "organiser": False}),
    ("post", "/changes/abc/resolve", {"decision": "dismiss", "by": BRUNO, "slots": {}}),
    ("post", "/changes/abc/revoke", {"by": BRUNO}),
    ("get", "/changes", None),
    ("get", "/records", None),
    ("put", "/records", {"records": []}),
    ("get", "/picture", None),
    ("post", "/reply", {"text": "yes"}),
]


class Reading(FakeRuntime):
    """A runtime whose plan of a message is the recorded one (the turns it was asked are kept). A message that starts
    "engine fault" is one the engine fails on when the read is a probe."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.probes: list[bool] = []

    async def plan(self, turn: Any, committed: Any = (), context: Any = (), probe: bool = False) -> Any:
        self.turns.append(turn)
        self.probes.append(probe)
        if probe and turn.text.startswith("engine fault"):
            raise RuntimeEngineError("the engine fell over")
        if turn.text in PLANS:
            return SimpleNamespace(to_json=lambda: PLANS[turn.text])
        return await super().plan(turn, committed, context)


class World:
    """An app over two bonfires with the changes routes on (or off), plus what its factories were asked."""

    def __init__(self, *, on: bool = True, rig: Rig | None = None, sender: bool = True, **overrides: Any) -> None:
        self.rig = rig or Rig()
        self.other_store = MemoryChangeStore()
        self.stores_asked: list[str] = []
        self.senders_asked: list[str | None] = []
        self.runtimes_made: dict[str, Reading] = {}
        registry = FakeRegistry().add(FIRE).add(OTHER)
        registry.metas[FIRE]["catalogue_json"] = CATALOGUE_JSON
        self.app = http.create_app(
            registry,
            runtime_settings=RuntimeSettings(changes=on, teach_wait_ms=0),
            runtime_factory=self._runtime,
            engine_factory=lambda port: FakeEngine(port, []),
            writer_factory=lambda _id: MemoryWriter(),
            change_store_factory=self._store,
            sender_factory=self._sender if sender else None,
            **overrides,
        )
        self.runtimes = self.app.state.pool.runtimes

    def _runtime(self, bonfire_id: str, _meta: Any, engine: Any) -> Reading:
        self.runtimes_made[bonfire_id] = Reading(bonfire_id, engine)
        return self.runtimes_made[bonfire_id]

    def _store(self, bonfire_id: str) -> MemoryChangeStore:
        self.stores_asked.append(bonfire_id)
        return self.rig.store if bonfire_id == FIRE else self.other_store

    def _sender(self, api_key: str | None) -> Any:
        self.senders_asked.append(api_key)
        return lambda wire, **_kw: self.rig._send(wire)

    def meta(self) -> dict[str, Any]:
        return {"catalogue_json": CATALOGUE_JSON}


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture
def client(world: World):
    with TestClient(world.app) as c:
        yield c


def assert_change(change: dict[str, Any]) -> None:
    assert set(change) == CHANGE_KEYS
    for need in change["needs"]:
        assert set(need) == {"kind", "slot"}
    for binding in change["bindings"]:
        assert set(binding) == {"slot", "fill", "value", "record_id", "new", "date", "candidates"}
        for candidate in binding["candidates"]:
            assert set(candidate) == {"record_id", "name", "new"}
    for source in change["sources"]:
        assert set(source) == set(SOURCE)


def propose_body(slots: dict | None = None, *, organiser: bool = True, sources: list | None = None, **kw: Any) -> dict:
    body = {
        "action": "sponsor",
        "slots": ZETA_PARTY if slots is None else slots,
        "sources": [SOURCE] if sources is None else sources,
        "asked_by": DANA,
        "organiser": organiser,
    }
    return body | kw


def waiting(client: TestClient, **kw: Any) -> dict:
    """A waiting change over Orbit Media (a new name: it needs an answer before it can be recorded)."""
    body = propose_body(NEW_SPONSOR, sources=[ORBIT], **kw)
    out = client.post(f"{BASE}/changes", json=body).json()
    assert out["outcome"] == "waiting"
    return out["change"]


def recorded(client: TestClient) -> dict:
    out = client.post(f"{BASE}/changes", json=propose_body()).json()
    assert out["outcome"] == "recorded"
    return out["change"]


# -- off unless switched on ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path", "body"), ROUTES)
def test_every_route_answers_404_when_the_setting_is_off_and_nothing_is_made(method, path, body):
    world = World(on=False)
    with TestClient(world.app) as client:
        out = client.request(method, BASE + path, json=body)
    assert out.status_code == 404 and out.json() == {"engine": "kernel", "degraded": True, "reason": OFF}
    assert world.stores_asked == [] and world.senders_asked == [] and world.runtimes_made == {}


def test_the_setting_is_read_from_mk_serve_changes(monkeypatch):
    assert RuntimeSettings.env_names()["changes"] == "MK_SERVE_CHANGES"
    monkeypatch.delenv("MK_SERVE_CHANGES", raising=False)
    assert RuntimeSettings.from_env().changes is False
    for raw, expected in (("1", True), ("true", True), ("0", False), ("false", False), ("", False)):
        monkeypatch.setenv("MK_SERVE_CHANGES", raw)
        assert RuntimeSettings.from_env().changes is expected


@pytest.mark.parametrize("on", [False, True])
def test_the_plan_route_is_as_before_with_the_setting_on_or_off(on):
    with TestClient(World(on=on).app) as client:
        turn = {
            "text": "where does Kira Dace work?",
            "speaker": "Ana",
            "participants": ["Ana", "Milo"],
            "chat_id": "c1",
        }
        body = client.post(f"{BASE}/plan", json=turn).json()
        assert body["status"] == "answered" and body["licence"] == [] and body["answer"][0]["name"] == "Zorvex"
        unread = client.post(f"{BASE}/plan", json=turn | {"text": "nothing reads this"}).json()
        assert unread["status"] == "unread" and unread["licence"] is None
        assert client.post(f"{BASE}/plan", json={"chat_id": "c1"}).status_code == 422


def test_an_unknown_bonfire_is_404_with_its_own_reason(client):
    out = client.get("/v1/bonfires/nobody/changes")
    assert out.status_code == 404 and "unknown bonfire" in out.json()["reason"] and out.json()["reason"] != OFF


# -- examine -------------------------------------------------------------------------------------------------------------


def test_examine_answers_the_contract_keys_for_two_messages(client, world):
    quiet = {**SOURCE, "message_id": "m9", "text": "see you at nine"}
    out = client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE, quiet], "dry_run": False})
    assert out.status_code == 200
    body = out.json()
    assert set(body) == {"changes", "unexamined"} and body["unexamined"] == []
    [change] = body["changes"]
    assert_change(change)
    assert (change["action"], change["status"], change["origin"]) == ("sponsor", "waiting", ["overheard"])
    assert [n["id"] for n in world.rig.changes()] == [change["id"]]
    # the reader saw the message on its own turn window, never on the chat's
    assert {t.chat_id for t in world.runtimes_made[FIRE].turns} == {"changes:chat-1"}


def test_examine_dry_run_writes_nothing(client, world):
    out = client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE], "dry_run": True}).json()
    assert len(out["changes"]) == 1 and world.rig.changes() == []


def test_a_message_the_reader_cannot_read_now_is_unexamined(client, world):
    world.runtimes._teach_begin(FIRE)  # the bonfire teaches: its plans answer unread, busy
    out = client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE], "dry_run": False}).json()
    assert out == {"changes": [], "unexamined": ["m1"]} and world.rig.changes() == []


def test_a_message_nothing_reads_is_examined_and_names_no_action(client, world):
    quiet = {**SOURCE, "message_id": "m9", "text": "nothing reads this"}  # an unread plan that is a reading
    out = client.post(f"{BASE}/changes/examine", json={"messages": [quiet], "dry_run": False}).json()
    assert out == {"changes": [], "unexamined": []}


def _examine(client: TestClient, *texts: str) -> dict:
    messages = [{**SOURCE, "message_id": f"m{i}", "text": text} for i, text in enumerate(texts)]
    return client.post(f"{BASE}/changes/examine", json={"messages": messages, "dry_run": False}).json()


def _counting(world: World) -> list[int]:
    """The reads the examine made (``_read_plan`` calls), counted."""
    calls: list[int] = []
    real = world.runtimes._read_plan

    async def counted(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        return await real(*args, **kw)

    world.runtimes._read_plan = counted  # type: ignore[method-assign]
    return calls


def _real_runtimes(monkeypatch: pytest.MonkeyPatch, fault: Any = None, load: Any = None) -> World:
    """A world whose runtimes are real ``Runtime``s over a stand-in engine, so the examine read goes through ``plan``."""
    from unit.runtime.test_plan_probe import _runtime

    world = World()

    def make(bonfire_id: str, _meta: Any, engine: Any) -> Any:
        runtime = _runtime(monkeypatch, fault, load, SimpleNamespace(port=engine.port, pid=None))
        monkeypatch.setattr(runtime, "start", lambda: None)
        monkeypatch.setattr(runtime, "stop", lambda: None)
        return runtime

    world.runtimes.runtime_factory = make
    return world


@pytest.mark.parametrize("kind", [Refused, Runaway])
def test_messages_the_engine_refuses_or_runs_away_on_are_read_as_naming_nothing(monkeypatch, kind):
    world = _real_runtimes(monkeypatch, fault=lambda text: kind("x") if text.startswith("bad") else None)
    calls = _counting(world)
    with TestClient(world.app) as client:
        out = _examine(client, "bad one", "bad two", "fine")
    assert out == {"changes": [], "unexamined": []} and len(calls) == 3 and world.rig.changes() == []


def test_a_refusal_loading_the_grammar_is_unexamined_and_two_in_a_row_skip_the_rest(monkeypatch):
    world = _real_runtimes(monkeypatch, load=Refused("grammar refused"))
    calls = _counting(world)
    with TestClient(world.app) as client:
        out = _examine(client, "a", "b", "c")
    assert out == {"changes": [], "unexamined": ["m0", "m1", "m2"]} and len(calls) == 2


def test_a_timeout_in_the_read_is_unexamined(monkeypatch):
    world = _real_runtimes(monkeypatch, fault=RuntimeEngineError("no answer"))
    with TestClient(world.app) as client:
        assert _examine(client, "a") == {"changes": [], "unexamined": ["m0"]}


def test_a_plan_of_such_a_message_is_as_before(monkeypatch):
    world = _real_runtimes(monkeypatch, fault=Refused("x"))
    with TestClient(world.app) as client:
        body = client.post(f"{BASE}/plan", json={"text": "bad", "chat_id": "c1"}).json()
    assert body["status"] == "unread" and body["diagnostics"][0].startswith("runtime engine: ")


def test_an_engine_fault_leaves_the_message_unexamined_and_writes_nothing(client, world):
    out = _examine(client, "engine fault", SPONSOR_TEXT)
    assert out["unexamined"] == ["m0"] and [c["sources"][0]["message_id"] for c in out["changes"]] == ["m1"]
    assert len(world.rig.changes()) == 1
    assert set(world.runtimes_made[FIRE].probes) == {True}  # every changes read is a probe


def test_a_plan_call_never_asks_for_a_probe(client, world):
    client.post(f"{BASE}/plan", json={"text": "hi there", "chat_id": "c1"})
    assert world.runtimes_made[FIRE].probes == [False]


def test_engines_busy_leaves_the_message_unexamined_and_writes_nothing(client, world):
    async def busy(*_a: Any, **_kw: Any) -> Any:
        raise EnginesBusy("every engine is in use")

    world.runtimes._engaged = busy  # type: ignore[method-assign]
    assert _examine(client, SPONSOR_TEXT) == {"changes": [], "unexamined": ["m0"]} and world.rig.changes() == []


def test_after_a_teach_or_busy_engines_the_rest_of_the_examine_is_unexamined_without_a_read(client, world):
    calls = _counting(world)
    world.runtimes._teach_begin(FIRE)
    out = _examine(client, SPONSOR_TEXT, SPONSOR_TEXT, "hello")
    assert out == {"changes": [], "unexamined": ["m0", "m1", "m2"]} and len(calls) == 1


def test_one_engine_fault_does_not_skip_the_rest_but_two_in_a_row_do(client, world):
    calls = _counting(world)
    one = _examine(client, "engine fault", SPONSOR_TEXT, "engine fault again")
    assert one["unexamined"] == ["m0", "m2"] and len(one["changes"]) == 1 and len(calls) == 3
    calls.clear()
    two = _examine(client, "engine fault 1", "engine fault 2", SPONSOR_TEXT, "hello")
    assert two["unexamined"] == ["m0", "m1", "m2", "m3"] and len(calls) == 2


def test_a_failing_judge_leaves_the_message_unexamined():
    world = World(rig=Rig(fail_on=(1,)))
    with TestClient(world.app) as client:
        out = client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE], "dry_run": False}).json()
    assert out == {"changes": [], "unexamined": ["m1"]} and world.rig.changes() == []


def test_a_bonfire_with_no_key_still_serves_and_its_judged_call_waits_for_a_second_look():
    world = World(sender=False, serve_cfg_overrides={"openrouter_api_key": None})
    with TestClient(world.app) as client:
        assert client.get(f"{BASE}/changes").status_code == 200
        out = client.post(f"{BASE}/changes", json=propose_body()).json()
    assert out["outcome"] == "waiting" and {"kind": "second_look", "slot": None} in out["change"]["needs"]


def test_the_bonfires_openrouter_key_is_the_judge_senders():
    world = World(sender=False, serve_cfg_overrides={"openrouter_api_key": "sk-for-ember"})
    world.runtimes.changes_for(FIRE, world.meta())
    assert world.runtimes._senders[FIRE].api_key == "sk-for-ember"


# -- propose -------------------------------------------------------------------------------------------------------------


def test_an_organiser_proposal_is_recorded_and_the_answer_has_all_three_keys(client, world):
    out = client.post(f"{BASE}/changes", json=propose_body())
    assert out.status_code == 200
    body = out.json()
    assert set(body) == {"outcome", "change", "reason"} and (body["outcome"], body["reason"]) == ("recorded", None)
    assert_change(body["change"])
    assert body["change"]["status"] == "recorded" and body["change"]["asked_by"] == DANA
    assert body["change"]["sentence"] == "Zeta Labs sponsors the closing party"


def test_a_proposal_from_someone_else_waits_and_asked_by_may_be_null(client):
    out = client.post(f"{BASE}/changes", json=propose_body(organiser=False, asked_by=None)).json()
    assert out["outcome"] == "waiting" and out["reason"] is None and out["change"]["asked_by"] is None
    assert_change(out["change"])
    assert {n["kind"] for n in out["change"]["needs"]} == {"yes"}


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (propose_body(action="nope"), "unknown_action"),
        (propose_body(sources=[]), "no_sources"),
        (propose_body({**ZETA_PARTY, "colour": {"value": "red"}}), "unknown_slot:colour"),
        (propose_body({"sponsor": {"record": "r-zeta"}}), "missing_slot:target"),
        (propose_body({**ZETA_PARTY, "sponsor": {"record": "r-gone"}}), "unknown_record:sponsor"),
        (propose_body({**ZETA_PARTY, "sponsor": {"new": "Nowhere Inc"}}), "not_in_messages:sponsor"),
        (
            propose_body(
                {"sponsor": {"record": "r-zeta"}, "tier": {"value": "Builder Demo Day"}},
                action="tier",
                sources=[{**SOURCE, "text": "Zeta Labs is our Gold sponsor."}],
            ),
            "not_a_choice:tier",
        ),
    ],
)
def test_a_refused_proposal_is_a_200_refused_with_its_code(client, world, body, reason):
    out = client.post(f"{BASE}/changes", json=body)
    assert out.status_code == 200 and out.json() == {"outcome": "refused", "change": None, "reason": reason}
    assert world.rig.changes() == []


def test_a_judge_answer_with_a_cost_that_is_not_a_number_does_not_spoil_the_listing(world):
    real = world.rig._send
    world.rig._send = lambda wire: ({**real(wire)[0], "usage": {"cost": float("nan")}}, 5.0)
    with TestClient(world.app) as client:
        out = client.post(f"{BASE}/changes", json=propose_body())
        listing = client.get(f"{BASE}/changes")
    assert out.status_code == 200 and out.json()["outcome"] == "recorded"
    assert out.json()["change"]["receipt"]["cost_usd"] is None
    assert listing.status_code == 200 and len(listing.json()["changes"]) == 1


@pytest.mark.parametrize("option", ["negated", "conditional", "asked", "hypothetical", "not_about_this"])
def test_the_judges_options_are_refusal_reasons(option):
    odds = {k: 0.01 for k in ("stated", "negated", "asked", "conditional", "hypothetical", "not_about_this")}
    world = World(rig=Rig(script={"stated": {**odds, option: 0.95}}))
    with TestClient(world.app) as client:
        out = client.post(f"{BASE}/changes", json=propose_body()).json()
    assert out == {"outcome": "refused", "change": None, "reason": option}


# -- resolve and revoke --------------------------------------------------------------------------------------------------


def test_resolving_a_waiting_change_records_it(client):
    change = waiting(client)
    out = client.post(
        f"{BASE}/changes/{change['id']}/resolve",
        json={"decision": "record", "by": BRUNO, "slots": {"sponsor": {"new": "Orbit Media"}}},
    )
    assert out.status_code == 200 and set(out.json()) == {"change"}
    done = out.json()["change"]
    assert_change(done)
    assert (done["status"], done["resolved_by"], done["needs"]) == ("recorded", BRUNO, [])
    assert datetime.fromisoformat(done["resolved_at"]) and done["sentence"] == "Orbit Media sponsors the closing party"


def test_dismissing_a_waiting_change(client):
    change = waiting(client)
    out = client.post(f"{BASE}/changes/{change['id']}/resolve", json={"decision": "dismiss", "by": BRUNO, "slots": {}})
    assert out.status_code == 200 and out.json()["change"]["status"] == "dismissed"


def test_resolving_a_change_that_is_not_waiting_is_409_not_waiting(client):
    change = recorded(client)
    out = client.post(f"{BASE}/changes/{change['id']}/resolve", json={"decision": "record", "by": BRUNO, "slots": {}})
    assert out.status_code == 409 and out.json() == {"engine": "kernel", "degraded": True, "reason": "not_waiting"}


def test_resolving_with_a_need_unanswered_is_409_still_needs(client):
    change = waiting(client)
    out = client.post(f"{BASE}/changes/{change['id']}/resolve", json={"decision": "record", "by": BRUNO, "slots": {}})
    assert out.status_code == 409 and out.json()["reason"] == "still_needs:sponsor"
    assert client.get(f"{BASE}/changes", params={"status": "waiting"}).json()["changes"][0]["id"] == change["id"]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [({"record": "r-closing"}, "unknown_record:sponsor"), ({"record": "r-gone"}, "unknown_record:sponsor")],
)
def test_an_answer_that_is_no_good_is_422_with_its_code(client, answer, reason):
    change = waiting(client)
    out = client.post(
        f"{BASE}/changes/{change['id']}/resolve", json={"decision": "record", "by": BRUNO, "slots": {"sponsor": answer}}
    )
    assert out.status_code == 422 and out.json() == {"engine": "kernel", "degraded": True, "reason": reason}


def test_an_answer_naming_a_slot_the_action_lacks_is_422_unknown_slot_and_writes_nothing(client):
    change = waiting(client)
    slots = {"sponsor": {"new": "Orbit Media"}, "colour": {"value": "red"}}
    out = client.post(
        f"{BASE}/changes/{change['id']}/resolve", json={"decision": "record", "by": BRUNO, "slots": slots}
    )
    assert out.status_code == 422 and out.json() == {
        "engine": "kernel",
        "degraded": True,
        "reason": "unknown_slot:colour",
    }
    assert client.get(f"{BASE}/changes", params={"status": "waiting"}).json()["changes"][0]["id"] == change["id"]


def test_an_answer_that_is_not_a_choice_is_422_not_a_choice():
    world = World(rig=Rig(script={"slot:tier": {"none": 0.95, "c0": 0.05}}))
    with TestClient(world.app) as client:
        body = propose_body(
            {"sponsor": {"record": "r-zeta"}, "tier": {"value": "Gold"}},
            action="tier",
            sources=[{**SOURCE, "text": "Zeta Labs is our Gold sponsor."}],
        )
        change = client.post(f"{BASE}/changes", json=body).json()["change"]
        out = client.post(
            f"{BASE}/changes/{change['id']}/resolve",
            json={"decision": "record", "by": BRUNO, "slots": {"tier": {"value": "Builder Demo Day"}}},
        )
    assert out.status_code == 422 and out.json()["reason"] == "not_a_choice:tier"


def test_an_unknown_change_is_404_and_not_the_off_text(client):
    for path, body in (
        ("resolve", {"decision": "record", "by": BRUNO, "slots": {}}),
        ("revoke", {"by": BRUNO}),
    ):
        out = client.post(f"{BASE}/changes/nope/{path}", json=body)
        assert out.status_code == 404 and out.json()["engine"] == "kernel" and out.json()["degraded"] is True
        assert "unknown change" in out.json()["reason"] and out.json()["reason"] != OFF


def test_revoking_a_recorded_change_and_a_change_that_is_not_recorded(client):
    change = recorded(client)
    out = client.post(f"{BASE}/changes/{change['id']}/revoke", json={"by": BRUNO})
    assert out.status_code == 200 and set(out.json()) == {"change"}
    gone = out.json()["change"]
    assert_change(gone)
    assert (gone["status"], gone["revoked_by"]) == ("revoked", BRUNO) and datetime.fromisoformat(gone["revoked_at"])
    again = client.post(f"{BASE}/changes/{change['id']}/revoke", json={"by": BRUNO})
    assert again.status_code == 409 and again.json() == {"engine": "kernel", "degraded": True, "reason": "not_recorded"}


# -- reading -------------------------------------------------------------------------------------------------------------


def test_the_listing_filters_by_status_origin_and_since(client):
    client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE], "dry_run": False})  # overheard, waiting
    waiting(client)  # requested, waiting
    everything = client.get(f"{BASE}/changes").json()["changes"]
    assert len(everything) == 2
    for change in everything:
        assert_change(change)
    mine = client.get(f"{BASE}/changes", params={"status": "waiting", "origin": "overheard"}).json()["changes"]
    assert len(mine) == 1 and mine[0]["origin"] == ["overheard"] and mine[0]["status"] == "waiting"
    asked = client.get(f"{BASE}/changes", params={"origin": "requested"}).json()["changes"]
    assert len(asked) == 1 and asked[0]["origin"] == ["requested"]
    assert client.get(f"{BASE}/changes", params={"status": "recorded"}).json() == {"changes": []}
    assert client.get(f"{BASE}/changes", params={"since": "2999-01-01T00:00:00Z"}).json() == {"changes": []}


def test_since_is_compared_as_a_moment_whatever_offset_it_is_written_in(client):
    created = datetime.fromisoformat(recorded(client)["created_at"])
    assert created.utcoffset() is not None and created.utcoffset().total_seconds() == 0  # the store's own form

    def listed(since: datetime, offset_hours: int) -> int:
        local = since.astimezone(timezone(timedelta(hours=offset_hours)))
        params = {"since": local.isoformat()}
        return len(client.get(f"{BASE}/changes", params=params).json()["changes"])

    half_hour = timedelta(minutes=30)
    assert listed(created - half_hour, 1) == 1  # 30 minutes before, written with +01:00: a later-reading string
    assert listed(created + half_hour, -5) == 0  # 30 minutes after, written with -05:00: an earlier-reading string
    assert listed(created - half_hour, 0) == 1 and listed(created + half_hour, 0) == 0


def test_parse_filters_puts_since_in_the_form_the_store_writes_created_at_in():
    from memory_kernel.serve.changes_routes import parse_filters

    assert parse_filters({"since": "2026-12-04T12:30:00+01:00"}) == (None, None, "2026-12-04T11:30:00+00:00")
    assert parse_filters({"since": "2026-12-04T11:30:00Z"}) == (None, None, "2026-12-04T11:30:00+00:00")
    assert parse_filters({"since": "2026-12-04T11:30:00"}) == (None, None, "2026-12-04T11:30:00+00:00")  # read as UTC
    assert parse_filters({"since": "2026-12-04T11:30:00.750+00:00"})[2] == "2026-12-04T11:30:00+00:00"  # seconds
    assert parse_filters({}) == (None, None, None)


def test_a_since_whose_utc_time_is_outside_the_calendar_is_still_a_200_keeping_nothing_or_everything(client):
    recorded(client)
    late = client.get(f"{BASE}/changes", params={"since": "9999-12-31T23:59:59-05:00"})  # later than any change
    early = client.get(f"{BASE}/changes", params={"since": "0001-01-01T00:00:00+05:00"})  # earlier than any change
    assert (late.status_code, len(late.json()["changes"])) == (200, 0)
    assert (early.status_code, len(early.json()["changes"])) == (200, 1)


@pytest.mark.parametrize("params", [{"status": "done"}, {"origin": "heard"}, {"since": "yesterday"}])
def test_a_listing_filter_that_means_nothing_is_422(client, params):
    out = client.get(f"{BASE}/changes", params=params)
    assert out.status_code == 422 and out.json()["degraded"] is True


def test_records_are_seeded_by_put_and_read_by_get(client):
    rows = [{"kind": "sponsor", "name": "Orbit Media", "aliases": ["Orbit"], "chat_user_ids": []}]
    out = client.put(f"{BASE}/records", json={"records": rows})
    assert out.status_code == 200
    [saved] = out.json()["records"]
    assert set(saved) == {"id", "kind", "name", "aliases", "chat_user_ids"} and saved["id"]
    assert saved["name"] == "Orbit Media" and saved["aliases"] == ["Orbit"]
    listed = client.get(f"{BASE}/records").json()["records"]
    assert saved in listed and {r["name"] for r in listed} >= {"Zeta Labs", "Ana", "Orbit Media"}
    kept = client.put(
        f"{BASE}/records", json={"records": [{**saved, "aliases": ["Orbit", "OM"]}]}
    ).json()  # a record with its id
    assert kept["records"][0]["id"] == saved["id"] and kept["records"][0]["aliases"] == ["Orbit", "OM"]


def test_the_picture_has_every_record_and_what_recorded_changes_left(client):
    recorded(client)
    out = client.get(f"{BASE}/picture")
    assert out.status_code == 200 and set(out.json()) == {"records"}
    entries = {e["record"]["id"]: e for e in out.json()["records"]}
    assert set(entries["r-zeta"]) == {"record", "fields", "lists", "links"}
    [link] = entries["r-zeta"]["links"]
    assert (
        link["rel"] == "sponsors"
        and link["to"]["id"] == "r-closing"
        and set(link) == {"rel", "to", "change_id", "said_at"}
    )


def test_reply_answers_yes_no_or_null(client):
    for text, expected in (("yes", "yes"), ("no", "no"), ("banana", None)):
        out = client.post(f"{BASE}/reply", json={"text": text})
        assert out.status_code == 200 and out.json() == {"reply": expected}


# -- bodies --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/changes/examine", {"dry_run": False}),
        ("/changes/examine", {"messages": "m1"}),
        ("/changes/examine", {"messages": [{**SOURCE, "at": "yesterday"}]}),
        ("/changes/examine", {"messages": [{k: v for k, v in SOURCE.items() if k != "text"}]}),
        ("/changes/examine", {"messages": [{**SOURCE, "extra": 1}]}),
        ("/changes/examine", {"messages": [{**SOURCE, "text": "lone \ud800"}]}),
        ("/changes/examine", {"messages": [SOURCE], "dry_run": "yes"}),
        ("/changes/examine", [SOURCE]),
        ("/changes", propose_body(action="")),
        ("/changes", propose_body(slots={"sponsor": {"record": "r-zeta", "new": "x"}})),
        ("/changes", propose_body(slots={"sponsor": {"colour": "red"}})),
        ("/changes", propose_body(slots={"sponsor": "Zeta"})),
        ("/changes", propose_body(asked_by={"id": "u-dana"})),
        ("/changes", propose_body(organiser="yes")),
        ("/changes/abc/resolve", {"decision": "maybe", "by": BRUNO, "slots": {}}),
        ("/changes/abc/resolve", {"decision": "record", "slots": {}}),
        ("/changes/abc/revoke", {}),
        ("/reply", {}),
        ("/reply", {"text": 7}),
        ("/records", {"records": [{"kind": "sponsor"}]}),
        ("/records", {"records": "all"}),
    ],
)
def test_a_malformed_body_is_422(client, path, body):
    send = client.put if path == "/records" else client.post
    # as text with ASCII escapes: a lone surrogate travels as "\\ud800", as a client may send it
    out = send(BASE + path, content=json.dumps(body), headers={"content-type": "application/json"})
    assert out.status_code == 422 and out.json()["engine"] == "kernel" and out.json()["degraded"] is True


def test_a_body_that_is_not_json_is_422(client):
    out = client.post(f"{BASE}/reply", content=b"{nope", headers={"content-type": "application/json"})
    assert out.status_code == 422


def test_a_store_that_does_not_open_is_a_503_naming_only_the_exception_type(world):
    def refuse(_bonfire: str) -> Any:
        raise ValueError("no Neo4j password configured for sk-secret")

    world.runtimes.change_store_factory = refuse
    with TestClient(world.app) as client:
        out = client.get(f"{BASE}/changes")
    assert out.status_code == 503 and out.json()["degraded"] is True and "sk-secret" not in out.text


# -- the lock ------------------------------------------------------------------------------------------------------------


def test_every_changes_of_a_bonfire_shares_its_lock_and_bonfires_do_not(world):
    one, two = world.runtimes.changes_for(FIRE, world.meta()), world.runtimes.changes_for(FIRE, world.meta())
    other = world.runtimes.changes_for(OTHER, world.meta())
    assert one is not two and one._lock is two._lock is world.runtimes.change_lock(FIRE)
    assert other._lock is not one._lock


def test_the_lock_survives_a_reload_of_the_runtime(world):
    before = world.runtimes.change_lock(FIRE)
    with TestClient(world.app) as client:
        client.post(f"{BASE}/plan", json={"text": "hi there", "chat_id": "c1"})  # a runtime exists
        assert FIRE in world.runtimes._slots
        assert client.put(f"{BASE}/catalogue", content=CATALOGUE_JSON).status_code == 200
        assert FIRE not in world.runtimes._slots  # the catalogue PUT dropped it
    assert world.runtimes.change_lock(FIRE) is before
    assert world.runtimes.changes_for(FIRE, world.meta())._lock is before


# -- cancellation --------------------------------------------------------------------------------------------------------


def _slow_writes(store: MemoryChangeStore, seconds: float) -> threading.Event:
    """Every write of the store takes ``seconds`` before it lands (in the service's thread); the event is set when the
    first one has begun."""
    begun = threading.Event()
    for name in ("replace", "put_records"):
        real = getattr(store, name)

        def slow(*args: Any, _real: Any = real, **kw: Any) -> Any:
            begun.set()
            time.sleep(seconds)
            return _real(*args, **kw)

        setattr(store, name, slow)
    return begun


def _cancelled_cases(world: World) -> dict[str, tuple[str, str, Any, Any]]:
    """name -> (method, path, body, what the store holds once the write has landed)."""
    waiting_change = propose(world.rig, organiser=False)[1]
    acme = [msg("Dana", "Acme Robotics will sponsor the closing party.", message_id="m5", speaker_id="u-dana")]
    recorded_change = propose(world.rig, {"sponsor": {"record": "r-acme"}, "target": {"record": "r-closing"}}, acme)[1]
    assert waiting_change is not None and recorded_change is not None and waiting_change.id != recorded_change.id
    status = lambda change: world.rig.store.get(change.id).status  # noqa: E731
    return {
        "examine": (
            "post",
            "/changes/examine",
            {"messages": [{**SOURCE, "message_id": "m7"}], "dry_run": False},
            lambda: "",
        ),
        "propose": ("post", "/changes", propose_body(NEW_SPONSOR, sources=[ORBIT]), lambda: "new"),
        "resolve": (
            "post",
            f"/changes/{waiting_change.id}/resolve",
            {"decision": "dismiss", "by": BRUNO, "slots": {}},
            lambda: status(waiting_change),
        ),
        "revoke": ("post", f"/changes/{recorded_change.id}/revoke", {"by": BRUNO}, lambda: status(recorded_change)),
        "seed": ("put", "/records", {"records": [{"kind": "sponsor", "name": "Orbit Media"}]}, lambda: "orbit"),
    }


@pytest.mark.parametrize("name", ["examine", "propose", "resolve", "revoke", "seed"])
def test_a_request_cancelled_mid_write_keeps_the_lock_until_the_write_lands(name):
    httpx = pytest.importorskip("httpx")
    world = World(rig=Rig(records=ROSTER))
    method, path, body, _ = cases = _cancelled_cases(world)[name]
    before = len(world.rig.store.nodes)
    begun = _slow_writes(world.rig.store, 0.5)
    lock = world.runtimes.change_lock(FIRE)

    async def scenario() -> tuple[bool, bool]:
        transport = httpx.ASGITransport(app=world.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            request = asyncio.ensure_future(client.request(method, BASE + path, json=body))
            for _ in range(2000):  # the first examine loads a language model: wait for the write itself
                if begun.is_set():
                    break
                await asyncio.sleep(0.01)
            assert begun.is_set() and lock.locked()  # a store write is running in its thread, under the lock
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            held = lock.locked()  # the caller has hung up: the lock is still the write's
            for _ in range(100):
                if not lock.locked():
                    break
                await asyncio.sleep(0.05)
            listing = await client.get(f"{BASE}/changes")  # a following call: a consistent state
            return held, listing.status_code == 200

    held, listed = asyncio.run(scenario())
    assert held is True and lock.locked() is False and listed
    nodes = world.rig.store.nodes
    if name == "examine":
        assert [n["origin"] for n in world.rig.changes()].count(["overheard"]) == 1
    elif name == "propose":
        assert any(n["label"] == "Change" and n["origin"] != ["overheard"] for n in nodes) and len(nodes) > before
    elif name == "resolve":
        assert cases[3]() == "dismissed"
    elif name == "revoke":
        assert cases[3]() == "revoked"
    else:
        assert any(n["label"] == "Record" and n["name"] == "Orbit Media" for n in nodes)


def _error_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "memory_kernel.serve.changes" and r.levelno >= 40]


def test_a_routine_refusal_writes_no_error_line(client, caplog):
    change = recorded(client)
    with caplog.at_level(logging.DEBUG):
        assert (
            client.post(f"{BASE}/changes/{change['id']}/resolve", json={"decision": "record", "by": BRUNO}).status_code
            == 409
        )
        assert client.post(f"{BASE}/changes/nope/revoke", json={"by": BRUNO}).status_code == 404
        waiting_change = waiting(client)
        bad = {"decision": "record", "by": BRUNO, "slots": {"sponsor": {"record": "r-gone"}}}
        assert client.post(f"{BASE}/changes/{waiting_change['id']}/resolve", json=bad).status_code == 422
    assert _error_lines(caplog) == []


def test_a_cancelled_request_whose_write_later_fails_logs_one_line_with_the_type_only(caplog):
    httpx = pytest.importorskip("httpx")
    world = World()
    begun = threading.Event()

    def failing(*_a: Any, **_kw: Any) -> Any:
        begun.set()
        time.sleep(0.3)
        raise RuntimeError("the graph said Zeta Labs is gone")

    world.rig.store.replace = failing  # type: ignore[method-assign]
    lock = world.runtimes.change_lock(FIRE)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=world.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            request = asyncio.ensure_future(client.post(f"{BASE}/changes", json=propose_body()))
            for _ in range(2000):
                if begun.is_set():
                    break
                await asyncio.sleep(0.01)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
            for _ in range(200):
                if not lock.locked():
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.1)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(scenario())
    lines = _error_lines(caplog)
    assert len(lines) == 1 and "RuntimeError" in lines[0] and "Zeta" not in lines[0]


def test_a_failing_write_whose_caller_waits_is_logged_once_by_the_route(caplog):
    world = World()

    def failing(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("the graph said Zeta Labs is gone")

    world.rig.store.replace = failing  # type: ignore[method-assign]
    with TestClient(world.app) as client, caplog.at_level(logging.DEBUG):
        out = client.post(f"{BASE}/changes", json=propose_body())
    assert out.status_code == 503 and len(_error_lines(caplog)) == 1 and "left failed" not in _error_lines(caplog)[0]


# -- logs ----------------------------------------------------------------------------------------------------------------


def test_nothing_a_message_says_reaches_the_log(client, caplog, world):
    secret_bits = [SPONSOR_TEXT, "Zeta Labs", "closing party", "Dana", "Orbit Media", "Bruno", "u-dana"]
    with caplog.at_level(logging.DEBUG):
        client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE, ORBIT], "dry_run": False})
        change = waiting(client)
        client.post(f"{BASE}/changes", json=propose_body())
        client.post(
            f"{BASE}/changes/{change['id']}/resolve",
            json={"decision": "record", "by": BRUNO, "slots": {"sponsor": {"new": "Orbit Media"}}},
        )
        client.post(f"{BASE}/changes/{change['id']}/revoke", json={"by": BRUNO})
        client.put(f"{BASE}/records", json={"records": [{"kind": "sponsor", "name": "Orbit Media"}]})
    mine = [r for r in caplog.records if r.name.startswith("memory_kernel.serve")]
    assert mine, "the routes log their counts"
    text = "\n".join(r.getMessage() for r in mine)
    assert [bit for bit in secret_bits if bit in text] == []
    assert "changes" in text


def test_a_refusal_naming_a_slot_the_agent_chose_logs_the_code_only_and_answers_it_whole(client, caplog):
    slot = "zq-agent-chosen-slot"
    with caplog.at_level(logging.DEBUG):
        out = client.post(f"{BASE}/changes", json=propose_body({**ZETA_PARTY, slot: {"value": "x"}})).json()
    assert out["reason"] == f"unknown_slot:{slot}"
    lines = [r.getMessage() for r in caplog.records if r.name == "memory_kernel.serve.changes"]
    assert any("refused unknown_slot" in line for line in lines) and slot not in caplog.text


def test_a_failing_judge_logs_its_type_only(caplog):
    world = World(rig=Rig(fail_on=(1,)))
    with TestClient(world.app) as client, caplog.at_level(logging.DEBUG):
        client.post(f"{BASE}/changes/examine", json={"messages": [SOURCE], "dry_run": False})
    assert (
        SPONSOR_TEXT not in caplog.text and "Zeta Labs" not in caplog.text and "the jev call failed" not in caplog.text
    )


# -- a catalogue installed while an examine batch runs ---------------------------------------------------------------

NEW_CATALOGUE = json.dumps(json.loads(CATALOGUE_JSON), indent=1)  # the same actions, another text: builds tell apart


class Reload:
    """A world whose catalogue PUT writes the registry's meta, and whose runtimes say which catalogue each was made
    from. ``hold_judge`` / ``hold_build`` stop the first judge call / runtime build until ``go`` is set."""

    def __init__(self, *, hold_judge: bool = False, hold_build: bool = False) -> None:
        self.world = World()
        self.pool = self.world.app.state.pool
        self.built: list[str] = []
        self.waiting, self.go = threading.Event(), threading.Event()
        registry = self.pool.registry
        world = self.world

        class Writer(MemoryWriter):
            def set_catalogue(self, raw: str) -> None:
                super().set_catalogue(raw)
                registry.metas[FIRE]["catalogue_json"] = raw

        def runtime(bonfire_id: str, meta: Any, engine: Any) -> Reading:
            if hold_build and not self.built:
                self.waiting.set()
                assert self.go.wait(5)
            self.built.append("new" if meta.get("catalogue_json") == NEW_CATALOGUE else "old")
            return world._runtime(bonfire_id, meta, engine)

        def judge(_wire: dict) -> None:
            if hold_judge and len(world.rig.sent) == 1:
                self.waiting.set()
                assert self.go.wait(5)

        registry.metas[FIRE]["catalogue_json"] = CATALOGUE_JSON
        world.runtimes.writer_factory = lambda _id: Writer()
        world.runtimes.runtime_factory = runtime
        world.rig.before_send = judge

    async def examine_across_a_put(self, *texts: str) -> tuple[int, list, list]:
        """An examine batch over ``texts`` with the meta read before it starts, and a catalogue PUT run once the held
        call is reached; the PUT's status, then the batch's changes and unexamined."""
        runtimes = self.world.runtimes
        since = runtimes.reloads(FIRE)
        meta = await self.pool.meta(FIRE)
        messages = [msg("Dana", text, f"m{i}", speaker_id="u-dana") for i, text in enumerate(texts)]
        batch = asyncio.create_task(runtimes.changes_for(FIRE, meta, since).examine(messages, False))
        while not self.waiting.is_set():
            await asyncio.sleep(0.005)
        status, _ = await runtimes.set_catalogue(FIRE, meta, NEW_CATALOGUE.encode())
        self.go.set()
        changes, unexamined = await batch
        return status, changes, unexamined


def test_a_catalogue_installed_while_the_batch_judges_stops_the_batch_and_no_runtime_is_made_from_the_old_meta():
    reload = Reload(hold_judge=True)
    status, changes, unexamined = asyncio.run(reload.examine_across_a_put(SPONSOR_TEXT, SPONSOR_TEXT))
    assert status == 200 and [c.sources[0].message_id for c in changes] == ["m0"] and unexamined == ["m1"]
    assert reload.built == ["old"] and FIRE not in reload.world.runtimes.engines()  # nothing kept from the old meta
    assert len(reload.world.rig.sent) == 1  # the second message was never read nor judged
    with TestClient(reload.world.app) as client:  # the caller sends the rest again: fresh meta, the new catalogue
        assert _examine(client, SPONSOR_TEXT)["unexamined"] == []
        assert client.post(f"{BASE}/plan", json={"text": "hi there", "chat_id": "c1"}).status_code == 200
    assert reload.built == ["old", "new"]


def test_a_runtime_made_from_the_old_meta_while_the_catalogue_was_installed_is_not_kept():
    reload = Reload(hold_build=True)
    status, changes, unexamined = asyncio.run(reload.examine_across_a_put(SPONSOR_TEXT, SPONSOR_TEXT))
    assert status == 200 and changes == [] and unexamined == ["m0", "m1"]
    assert reload.built == ["old"] and FIRE not in reload.world.runtimes._slots
    assert reload.world.rig.sent == []


def test_a_batch_whose_meta_was_read_before_a_finished_install_reads_nothing():
    reload = Reload()
    runtimes = reload.world.runtimes

    async def go() -> tuple[list, list]:
        since = runtimes.reloads(FIRE)
        meta = await reload.pool.meta(FIRE)  # read, then the install lands before the batch starts
        assert (await runtimes.set_catalogue(FIRE, meta, NEW_CATALOGUE.encode()))[0] == 200
        return await runtimes.changes_for(FIRE, meta, since).examine([msg("Dana", SPONSOR_TEXT)], False)

    assert asyncio.run(go()) == ([], ["m1"]) and reload.built == []


def test_a_batch_with_no_install_in_between_reads_every_message_on_one_runtime():
    reload = Reload()

    async def go() -> tuple[list, list]:
        meta = await reload.pool.meta(FIRE)
        messages = [msg("Dana", SPONSOR_TEXT, f"m{i}", speaker_id="u-dana") for i in range(3)]
        return await reload.world.runtimes.changes_for(FIRE, meta).examine(messages, False)

    changes, unexamined = asyncio.run(go())
    assert unexamined == [] and len(changes) == 3 and reload.built == ["old"]


def _reload_after_the_meta_read(world: World) -> None:
    """Every meta read is followed by a whole catalogue reload (its two counts), as a PUT that lands while the route
    awaits the body would leave it."""
    registry = world.app.state.pool.registry
    read = registry.meta

    async def meta_then_reload(bonfire_id: str) -> Any:
        meta = await read(bonfire_id)
        world.runtimes._reloads[bonfire_id] += 2
        return meta

    registry.meta = meta_then_reload


def test_a_reply_whose_meta_a_reload_overtook_makes_no_runtime_and_reads_no_reply():
    world = World()
    with TestClient(world.app) as client:
        _reload_after_the_meta_read(world)
        out = client.post(f"{BASE}/reply", json={"text": "yes"})
    assert (out.status_code, out.json()) == (200, {"reply": None}) and FIRE not in world.runtimes_made


def test_an_examine_whose_meta_a_reload_overtook_makes_no_runtime_and_reads_nothing():
    world = World()
    with TestClient(world.app) as client:
        _reload_after_the_meta_read(world)
        out = _examine(client, SPONSOR_TEXT, SPONSOR_TEXT)
    assert out == {"changes": [], "unexamined": ["m0", "m1"]} and FIRE not in world.runtimes_made
    assert world.rig.sent == []


# -- a catalogue installed before the judge's questions moved into it ---------------------------------------------------


def test_a_bonfire_whose_catalogue_declares_no_questions_refuses_a_proposal_and_reports_a_message_unexamined():
    world = World()
    old = json.dumps({"schema_version": "kernel-catalogue/v1", "tools": CATALOGUE})
    world.app.state.pool.registry.metas[FIRE]["catalogue_json"] = old
    with TestClient(world.app) as client:
        out = client.post(f"{BASE}/changes", json=propose_body())
        assert out.status_code == 200 and out.json() == {"outcome": "refused", "change": None, "reason": "no_questions"}
        body = {"messages": [SOURCE], "dry_run": False}
        out = client.post(f"{BASE}/changes/examine", json=body).json()
        assert out == {"changes": [], "unexamined": [SOURCE["message_id"]]}
        assert client.get(f"{BASE}/changes").json()["changes"] == []
    assert world.rig.sent == []
