"""What a reading names: which of the bonfire's actions a message states, and whether it is a bare yes or no.

The kernel's turn reader answers a message with a plan; when the message matches one of an action's wordings the plan
carries a frame whose construction id names the action (``card.<action>.<n>`` for a complete card, ``frame.<action>.<word>``
for a frame part). This module only reads that plan: no I/O, no model. The ``spans`` it reports are the reader's own
words for each slot, unclean on purpose ("Bruno, Zeta Labs", "Zeta Labs will not"); the candidates and the judge that
follow decide what they mean.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Literal

#: ``card.<name>.<n>`` or ``frame.<name>.<word>``, an optional ``#`` suffix. ``<name>`` is the action's name lowercased, in
#: the charset the catalogue lets a tool name have (``catalogue._check_name``: a-z, 0-9, ``.``, ``_``, ``-``); the last
#: component never holds a dot, so the name is everything between the first and the last dot
_CONSTRUCTION = re.compile(r"^(?:card|frame)\.([a-z0-9._-]+)\.[^.#]+(?:#.*)?$")


@dataclass(frozen=True)
class Found:
    """An action a message names: ``matched`` is the construction id of the first frame that named it, ``spans`` the
    reader's words for each slot (empty for a frame part, which has no tool step)."""

    action: str
    matched: str
    spans: dict[str, str]


def _frames(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [f for f in plan.get("frames") or () if isinstance(f, Mapping)]


def found_actions(plan: Mapping[str, Any], known: Collection[str]) -> list[Found]:
    """One ``Found`` per distinct action of ``known`` among the plan's tool frames, in order of first appearance, named as
    ``known`` writes it. Names are compared lowercased, as the construction ids hold them (the catalogue refuses two tool
    names that differ only in case)."""
    names = {name.lower(): name for name in known}
    spans: dict[str, dict[str, str]] = {}
    for step in plan.get("tool_steps") or ():
        if isinstance(step, Mapping) and isinstance(step.get("tool"), str):
            spans.setdefault(step["tool"].lower(), dict(step.get("args") or {}))
    found: dict[str, Found] = {}
    for frame in _frames(plan):
        construction = frame.get("construction")
        if frame.get("kind") != "tool" or not isinstance(construction, str):
            continue
        shape = _CONSTRUCTION.match(construction)
        name = names.get(shape[1]) if shape else None
        if name is not None and name not in found:
            found[name] = Found(name, construction, spans.get(shape[1], {}))
    return list(found.values())


def reply_of(plan: Mapping[str, Any]) -> Literal["yes", "no"] | None:
    """``yes`` or ``no`` when the reader took the whole message for a bare reply, else None."""
    for frame in _frames(plan):
        if frame.get("kind") == "reply" and frame.get("name") in ("yes", "no"):
            return frame["name"]
    return None
