"""Declaring an action: a catalogue tool with two optional additions, what may fill each slot (``x-args.<slot>.fill``,
``.optional``) and one effect on records (``x-effect``), and the questions the judge asks about it.

The kernel holds no sentence of a question. A catalogue declares them in a top-level ``judge`` object, and an action
may replace any of its three parts (``stated``, ``slot``, ``new_name``) in its own ``x-judge``. ``Questions`` is what one
action ends up with; an action whose catalogue does not declare what it needs has none, and is not judged.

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
STATED = "stated"  # the one option of a ``stated`` question that means yes; every other key is a reason
NO_QUESTIONS = "no_questions"
#: the kernel's own refusal codes: a catalogue may not use one as the key of a ``stated`` option
RESERVED_REASONS = frozenset(
    {
        "unknown_action",
        "no_sources",
        "missing_slot",
        "unknown_record",
        "not_a_choice",
        "not_in_messages",
        "not_recorded",
        "not_waiting",
        "still_needs",
        "unknown_decision",
        "unknown_slot",
        NO_QUESTIONS,
    }
)
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PLACEHOLDER = re.compile(r"\{([A-Za-z_]+)\}")
#: the placeholders each template may hold
_ALLOWED = {
    "slot.candidate": {"candidate", "slot"},
    "slot.none": {"slot"},
    "slot.instructions": {"slot"},
    "slot.asks_for.record": {"slot", "kind"},
    "slot.asks_for.choices": {"slot"},
    "new_name.instructions": {"statement", "candidate", "slot", "kind"},
}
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
class Questions:
    """The judge's questions for one action, every word from its catalogue. ``stated``: the instructions and the options
    (key -> definition, the key ``stated`` among them). ``slot_*``: the templates of a slot's choice among known
    candidates, None when the catalogue declares no ``slot``. ``new_name``: the template of the yes/no question about a
    name that is not a record yet, None when it declares none."""

    stated_instructions: str
    stated_options: dict[str, str]
    slot_instructions: str | None = None
    slot_candidate: str | None = None
    slot_none: str | None = None
    asks_for: dict[str, str] | None = None
    new_name: str | None = None


@dataclass(frozen=True)
class ActionSpec:
    name: str
    wordings: tuple[str, ...]
    slots: dict[str, Fill]
    optional: frozenset[str]
    effect: Effect | None
    consent: str
    description: str = ""
    questions: Questions | None = None  # None: the catalogue does not declare what judging this action needs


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


# -- the judge's questions --------------------------------------------------------------------------------------------


def _text(block: Mapping, key: str, where: str) -> str:
    value = block.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CatalogueError(f"{where}.{key} must be a non-empty string")
    return value


def _template(block: Mapping, key: str, where: str, part: str, needs: Sequence[str] = ()) -> str:
    """A template of ``block``: a non-empty string whose placeholders are ones ``part`` allows, with one of ``needs``."""
    value = _text(block, key, where)
    for name in PLACEHOLDER.findall(value):
        if name not in _ALLOWED[part]:
            raise CatalogueError(f"{where}.{key}: {{{name}}} is not a placeholder allowed there")
    if needs and not any(f"{{{name}}}" in value for name in needs):
        raise CatalogueError(f"{where}.{key} must hold " + " or ".join(f"{{{name}}}" for name in needs))
    return value


def _only(block: object, keys: Sequence[str], where: str) -> Mapping:
    if not isinstance(block, Mapping):
        raise CatalogueError(f"{where} must be an object")
    for key in block:
        if key not in keys:
            raise CatalogueError(f"{where}: {key!r} is not one of {list(keys)}")
    return block


def _stated(block: object, where: str) -> tuple[str, dict[str, str]]:
    block = _only(block, ("instructions", "options"), where)
    options = block.get("options")
    if not isinstance(options, Mapping) or STATED not in options or len(options) < 2:
        raise CatalogueError(f"{where}.options must be an object that holds {STATED!r} and at least one other option")
    for key in options:
        if not isinstance(key, str) or not _NAME.fullmatch(key):
            raise CatalogueError(f"{where}.options: {key!r} is not a name")
        if key in RESERVED_REASONS:
            raise CatalogueError(f"{where}.options: {key!r} is one of the kernel's own refusal codes")
        _text(options, key, f"{where}.options")
    return _text(block, "instructions", where), {str(k): str(v) for k, v in options.items()}


def _slot(block: object, where: str) -> tuple[str, str, str, dict[str, str] | None]:
    block = _only(block, ("instructions", "candidate", "none", "asks_for"), where)
    asks = block.get("asks_for")
    if asks is not None:
        asks = _only(asks, ("record", "choices"), f"{where}.asks_for")
        asks = {str(k): _template(asks, k, f"{where}.asks_for", f"slot.asks_for.{k}") for k in asks}
    return (
        _template(block, "instructions", where, "slot.instructions"),
        _template(block, "candidate", where, "slot.candidate", ("candidate",)),
        _template(block, "none", where, "slot.none"),
        asks,
    )


def _new_name(block: object, where: str) -> str:
    block = _only(block, ("instructions",), where)
    return _template(block, "instructions", where, "new_name.instructions", ("statement", "candidate"))


def check_judge(judge: object, where: str = "judge") -> None:
    """Refuse (``CatalogueError``) a ``judge`` or ``x-judge`` object that is present and malformed. Absent is fine here:
    what an action lacks is told by ``_questions``."""
    if judge is None:
        return
    block = _only(judge, ("stated", "slot", "new_name"), where)
    if "stated" in block:
        _stated(block["stated"], f"{where}.stated")
    if "slot" in block:
        _slot(block["slot"], f"{where}.slot")
    if "new_name" in block:
        _new_name(block["new_name"], f"{where}.new_name")


def _questions(row: Mapping, slots: Mapping[str, Fill], judge: object) -> tuple[Questions | None, list[str]]:
    """The action's questions and what it lacks: each of ``stated``, ``slot``, ``new_name`` whole from the action's
    ``x-judge`` when it is there, else from the catalogue's ``judge``. An action needs ``stated``; ``slot`` when it has a
    record or choices slot; ``new_name`` when it has a record slot. With anything lacking it has no questions."""
    where = f"tool {row.get('name')!r}: x-judge"
    own = row.get("x-judge")
    check_judge(own, where)
    parts: dict[str, tuple[object, str]] = {}
    for key in ("stated", "slot", "new_name"):
        if isinstance(own, Mapping) and key in own:
            parts[key] = (own[key], f"{where}.{key}")
        elif isinstance(judge, Mapping) and key in judge:
            parts[key] = (judge[key], f"judge.{key}")
    closed = any(f.kind in ("record", "choices") for f in slots.values())
    named = any(f.kind == "record" for f in slots.values())
    lacking = [
        k for k, needed in (("stated", True), ("slot", closed), ("new_name", named)) if needed and k not in parts
    ]
    if lacking:
        return None, lacking
    instructions, options = _stated(*parts["stated"])
    slot = _slot(*parts["slot"]) if "slot" in parts else (None, None, None, None)
    new_name = _new_name(*parts["new_name"]) if "new_name" in parts else None
    return Questions(instructions, options, slot[0], slot[1], slot[2], slot[3], new_name), []


def check_tool(row: Mapping, params: Sequence[str], judge: object = None, questions: bool = False) -> None:
    """Refuse (``CatalogueError`` naming the tool) a bad ``fill``, ``optional``, ``x-effect`` or ``x-judge`` on ``row``.
    With ``questions`` (a catalogue being installed), also an action that lacks one of the questions it needs."""
    slots, _optional_slots, effect = _declared(row, params)
    if effect is None:
        check_judge(row.get("x-judge"), f"tool {row.get('name')!r}: x-judge")
        return
    _made, lacking = _questions(row, slots, judge)
    if questions and lacking:
        raise CatalogueError(
            f"tool {row.get('name')!r}: an action needs the judge's questions, and neither the catalogue's judge nor "
            f"its x-judge declares {', '.join(lacking)}"
        )


def actions_of(tools: Sequence[Mapping], judge: object = None) -> dict[str, ActionSpec]:
    """The actions among ``tools`` (catalogue rows) by name: the tools that declare an ``x-effect``. ``judge`` is the
    catalogue's top-level ``judge`` object; an action that lacks a question it needs has ``questions`` None."""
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
            _questions(row, slots, judge)[0],
        )
    return out
