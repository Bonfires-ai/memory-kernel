"""Declaring an action: a catalogue tool with two optional additions, what may fill each slot (``x-args.<slot>.fill``,
``.optional``) and one effect on records (``x-effect``).

An action is a tool that declares an effect; a tool without ``x-effect`` is an ordinary tool and is left out of
``actions_of``. The catalogue parser calls ``check_tool`` per tool, so a bad declaration refuses the whole catalogue and
names the tool; nothing downstream has to re-validate.

Effect syntax (one string): ``link <A> <rel> <B>``, ``set <A> <field> <S>``, ``add <A> <list> {<s1>, <s2>}``. ``A`` is a
record slot or the word ``speaker``; ``B`` is a record slot; ``S`` and ``s1``.. are any slots of the tool.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from memory_kernel.runtime.catalogue import CatalogueError

SPEAKER = "speaker"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ADD = re.compile(r"^add\s+(\S+)\s+(\S+)\s+\{([^{}]*)\}$")


@dataclass(frozen=True)
class Fill:
    """What may fill a slot: a record of ``record_kind``, one of ``choices``, a date, or free text."""

    kind: Literal["record", "choices", "date", "text"]
    record_kind: str | None
    choices: tuple[str, ...]


@dataclass(frozen=True)
class Effect:
    """The one change an action makes: ``link`` subject -name-> slots[0], ``set`` subject.name = slots[0], or ``add``
    the slots' values to the list ``name`` of the subject."""

    kind: Literal["link", "set", "add"]
    subject: str
    name: str
    slots: tuple[str, ...]


@dataclass(frozen=True)
class ActionSpec:
    name: str
    wordings: tuple[str, ...]
    slots: dict[str, Fill]
    optional: frozenset[str]
    effect: Effect | None
    consent: str
    description: str = ""


def _fill(note: Mapping, where: str) -> Fill:
    if "fill" not in note:
        return Fill("text", None, ())
    fill = note["fill"]
    if fill == "date":
        return Fill("date", None, ())
    if isinstance(fill, Mapping) and set(fill) == {"record"}:
        kind = fill["record"]
        if isinstance(kind, str) and kind.strip():
            return Fill("record", kind, ())
    if isinstance(fill, Mapping) and set(fill) == {"choices"}:
        choices = fill["choices"]
        if isinstance(choices, list) and choices and all(isinstance(c, str) and c.strip() for c in choices):
            return Fill("choices", None, tuple(choices))
    raise CatalogueError(
        f'{where}.fill must be {{"record": "<kind>"}}, {{"choices": ["<a>", ...]}} (non-empty) or "date"'
    )


def _optional(note: Mapping, where: str) -> bool:
    value = note.get("optional", False)
    if not isinstance(value, bool):
        raise CatalogueError(f"{where}.optional must be a boolean")
    return value


def _shape(text: str, where: str) -> tuple[str, str, str, list[str]]:
    """Split an effect string into ``(kind, subject, name, slots)``; the syntax only, no slot checks."""
    shapes = "link <A> <rel> <B> | set <A> <field> <S> | add <A> <list> {<s1>, <s2>}"
    adds = _ADD.match(text.strip())
    words = text.split()
    if adds:
        kind, subject, label = "add", adds.group(1), adds.group(2)
        used = [s.strip() for s in adds.group(3).split(",")]
        if not all(used):
            raise CatalogueError(f"{where} {text!r}: the braces must hold slot names separated by commas")
    elif len(words) == 4 and words[0] in ("link", "set"):
        kind, subject, label, last = words
        used = [last]
    else:
        raise CatalogueError(f"{where} {text!r} is not one of: {shapes}")
    if not _NAME.match(label):
        raise CatalogueError(f"{where} {text!r}: {label!r} is not a name")
    return kind, subject, label, used


def parse_effect(text: str) -> Effect:
    """The ``Effect`` an effect string states (``CatalogueError`` when it is not one of the three shapes)."""
    kind, subject, label, used = _shape(text, "effect")
    return Effect(kind, subject, label, tuple(used))  # type: ignore[arg-type]


def _effect(text: object, name: str, slots: Mapping[str, Fill]) -> Effect:
    where = f"tool {name!r}: x-effect"
    if not isinstance(text, str):
        raise CatalogueError(f"{where} must be a string")
    kind, subject, label, used = _shape(text, where)
    records = {s for s, f in slots.items() if f.kind == "record"}
    if subject != SPEAKER and subject not in records:
        raise CatalogueError(f"{where} {text!r}: {subject!r} must be a record slot or '{SPEAKER}'")
    for slot in used:
        if kind == "link" and slot not in records:
            raise CatalogueError(f"{where} {text!r}: {slot!r} must be a record slot")
        if slot not in slots:
            raise CatalogueError(f"{where} {text!r}: {slot!r} is not a slot of the tool")
    return Effect(kind, subject, label, tuple(used))  # type: ignore[arg-type]


def _required(row: Mapping) -> set[str]:
    """The names ``input_schema.required`` lists: its string entries when it is a list, else none (2.2 never read it, so
    a catalogue that holds anything else there must still load)."""
    schema = row.get("input_schema")
    required = schema.get("required") if isinstance(schema, Mapping) else None
    return {slot for slot in required if isinstance(slot, str)} if isinstance(required, list) else set()


def _declared(row: Mapping, params: Sequence[str]) -> tuple[dict[str, Fill], frozenset[str], Effect | None]:
    name = row.get("name")
    notes = row.get("x-args", {})
    slots: dict[str, Fill] = {}
    optional: set[str] = set()
    for slot in params:
        note = notes.get(slot, {}) if isinstance(notes, Mapping) else {}
        where = f"tool {name!r}: x-args.{slot}"
        if "x-effect" in row and slot.lower() == SPEAKER:  # an action's own word; an ordinary tool may use it
            raise CatalogueError(f"tool {name!r}: {slot!r} is reserved and cannot be a slot")
        slots[slot] = _fill(note, where)
        if _optional(note, where):
            optional.add(slot)
    for slot in sorted(optional & _required(row)):
        raise CatalogueError(f"tool {name!r}: {slot!r} is optional but listed in input_schema.required")
    effect = _effect(row["x-effect"], str(name), slots) if "x-effect" in row else None
    if effect is not None:
        for slot in (effect.subject, *effect.slots) if effect.kind == "link" else (effect.subject,):
            if slot in optional:
                raise CatalogueError(f"tool {name!r}: {slot!r} is a record the effect stands on and cannot be optional")
    return slots, frozenset(optional), effect


def check_tool(row: Mapping, params: Sequence[str]) -> None:
    """Refuse (``CatalogueError`` naming the tool) a bad ``fill``, ``optional`` or ``x-effect`` on ``row``."""
    _declared(row, params)


def actions_of(tools: Sequence[Mapping]) -> dict[str, ActionSpec]:
    """The actions among ``tools`` (catalogue rows) by name: the tools that declare an ``x-effect``."""
    out: dict[str, ActionSpec] = {}
    for row in tools:
        if "x-effect" not in row:
            continue
        schema = row.get("input_schema")
        props = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
        slots, optional, effect = _declared(row, list(props))
        name = str(row["name"])
        out[name] = ActionSpec(
            name,
            tuple(row.get("x-forms", ())),
            slots,
            optional,
            effect,
            str(row.get("x-consent", "confirm")),
            str(row.get("description") or ""),
        )
    return out
