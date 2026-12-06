"""A shared rig for the service tests: plan fixtures read by a fake reader, the real judge fed by a scripted sender, an
in-memory store."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

from memory_kernel.changes.declare import actions_of
from memory_kernel.changes.judge import Judge
from memory_kernel.changes.model import Person, Record, Source
from memory_kernel.changes.service import Changes
from unit.changes.memory_store import MemoryChangeStore

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
_DOC = json.loads((FIXTURES / "actions-catalogue.json").read_text())
CATALOGUE = _DOC["tools"]
JUDGE = _DOC["judge"]  # the judge's questions the fixture catalogue declares
NOW = "2026-12-04T12:00:00Z"
AT = "2026-12-04T10:00:00Z"
ROSTER = [
    Record("u-ana", "person", "Ana", (), ("u-ana",)),
    Record("u-bruno", "person", "Bruno", (), ("u-bruno",)),
    Record("u-carla", "person", "Carla", (), ("u-carla",)),
    Record("r-zeta", "sponsor", "Zeta Labs", (), ()),
    Record("r-acme", "sponsor", "Acme Robotics", ("Acme",), ()),
    Record("r-closing", "part", "the closing party", (), ()),
]


def plan_of(name: str) -> dict:
    return json.loads((FIXTURES / "changes" / "plans" / f"{name}.json").read_text())


def msg(
    speaker: str, text: str, message_id: str = "m1", speaker_id: str | None = None, chat_id: str = "chat-1"
) -> Source:
    return Source(message_id, chat_id, speaker_id or f"u-{speaker.lower()}", speaker, text, AT)


class Rig:
    """A ``Changes`` over a memory store with a fake reader and a scripted sender; counts what was sent."""

    def __init__(self, plans=(), *, records=ROSTER, tools=CATALOGUE, script=None, fail_on=(), judge=JUDGE):
        self.plans = {p["turn"]["text"]: p["plan"] for p in plans}
        self.sent: list[dict] = []
        self.script = script or {}
        self.script_for = None  # a test may set a callable(wire) -> script, to answer one wire differently from another
        self.fail_on = set(fail_on)
        self.before_send = None  # a test may set a callable(wire) that runs in the judge's thread, to make a call slow
        self.store = MemoryChangeStore()
        self.store.put_records(list(records))
        self.specs = actions_of(tools, judge)  # a test may empty it to retire every action
        self.svc = Changes(self.store, self._read, Judge(self._send), lambda: self.specs, lambda: NOW)

    async def _read(self, source: Source) -> dict:
        if source.text == "boom":
            raise RuntimeError("the reader fell over")
        return self.plans.get(source.text, {})

    def _send(self, wire: dict) -> tuple[dict, float]:
        self.sent.append(wire)
        if self.before_send:
            self.before_send(wire)
        if len(self.sent) in self.fail_on:
            raise ConnectionError("down")
        script = self.script_for(wire) if self.script_for else self.script
        answers = {}
        for name, question in wire["questions"].items():
            # unscripted, the judge takes a slot's first candidate: a known one by the choice, a new name by its noul
            if question["type"] == "noul":  # a new name: a yes probability, scripted as a number
                answers[name] = {"type": "noul", "noul": script.get(name, 0.95 if name.endswith(":0") else 0.05)}
                continue
            if name in script:
                probs = script[name]
            elif name == "stated":
                probs = {"stated": 0.97, "negated": 0.01, "asked": 0.01, "conditional": 0.005, "hypothetical": 0.005}
            elif "c0" in question["criteria"]:
                probs = {"c0": 0.95, "none": 0.05}
            else:
                probs = {"none": 0.95}
            answers[name] = {"probabilities": {k: v for k, v in probs.items() if k in question["criteria"]}}
        return {"answers": answers}, 5.0

    def changes(self) -> list[dict]:
        return [n for n in self.store.nodes if n["label"] == "Change"]


def run(coro):
    return asyncio.run(coro)


DANA = Person("u-dana", "Dana")
SPONSOR_TEXT = "Zeta Labs will sponsor the closing party."
ZETA_PARTY = {"sponsor": {"record": "r-zeta"}, "target": {"record": "r-closing"}}
PLEDGE_TEXT = "I will deliver the badges to Zeta Labs by December 20."
PLEDGE = {"to": {"record": "r-zeta"}, "what": {"value": "badges"}, "due": {"value": "december 20"}}


def propose(rig: Rig, slots=None, sources=None, *, action="sponsor", asked_by=DANA, organiser=True):
    sources = [msg("Dana", SPONSOR_TEXT, speaker_id="u-dana")] if sources is None else sources
    return run(rig.svc.propose(action, ZETA_PARTY if slots is None else slots, sources, asked_by, organiser))


def tools_with(**changes) -> list[dict]:
    tools = copy.deepcopy(CATALOGUE)
    next(t for t in tools if t["name"] == "sponsor").update(changes)
    return tools


def backer_tools() -> list[dict]:
    return tools_with(name="backer", **{"x-effect": "add speaker backs {sponsor}"})
