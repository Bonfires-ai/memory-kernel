"""The model of changes and records: what was said (``Source``), who (``Person``), the things written about
(``Record``), what filled each slot of an action (``Binding``) and one use of an action (``Change``).

All are frozen and carry the exact JSON of the contract between kernel and core (``to_json`` / ``from_json``). ``Change``
holds one extra field, ``effect``: the action's effect string as it was when the change was recorded, so the change still
folds into the picture after its action leaves the catalogue. It appears in ``to_json(internal=True)`` only, which is the
form a store keeps; the public form is the contract's object.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from memory_kernel.changes.declare import ActionSpec

_SLOT = re.compile(r"\{([^{}]+)\}")
_GAP = "…"


@dataclass(frozen=True)
class Source:
    """One chat message a change rests on."""

    message_id: str
    chat_id: str
    speaker_id: str
    speaker_name: str
    text: str
    at: str

    @property
    def key(self) -> str:
        """The message's identity across chats: chat platforms number messages per chat, so an id alone can repeat."""
        return f"{self.chat_id}:{self.message_id}"

    def to_json(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "chat_id": self.chat_id,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "text": self.text,
            "at": self.at,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Source:
        return cls(
            data["message_id"], data["chat_id"], data["speaker_id"], data["speaker_name"], data["text"], data["at"]
        )


@dataclass(frozen=True)
class Person:
    id: str
    name: str

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Person:
        return cls(data["id"], data["name"])


@dataclass(frozen=True)
class Record:
    """A thing the picture is about: a sponsor, a part of the event, a person."""

    id: str
    kind: str
    name: str
    aliases: tuple[str, ...]
    chat_user_ids: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "aliases": list(self.aliases),
            "chat_user_ids": list(self.chat_user_ids),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Record:
        return cls(
            data["id"], data["kind"], data["name"], tuple(data.get("aliases", ())), tuple(data.get("chat_user_ids", ()))
        )


@dataclass(frozen=True)
class Candidate:
    """One record (or new name) a slot might be filled with."""

    record_id: str | None
    name: str
    new: bool

    def to_json(self) -> dict[str, Any]:
        return {"record_id": self.record_id, "name": self.name, "new": self.new}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Candidate:
        return cls(data.get("record_id"), data["name"], bool(data.get("new", False)))


@dataclass(frozen=True)
class Binding:
    """What filled one slot: ``value`` is the record's name, the chosen value or the text as written."""

    slot: str
    fill: Literal["record", "choices", "date", "text"]
    value: str | None
    record_id: str | None
    new: bool
    date: str | None
    candidates: tuple[Candidate, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "fill": self.fill,
            "value": self.value,
            "record_id": self.record_id,
            "new": self.new,
            "date": self.date,
            "candidates": [c.to_json() for c in self.candidates],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Binding:
        return cls(
            data["slot"],
            data["fill"],
            data.get("value"),
            data.get("record_id"),
            bool(data.get("new", False)),
            data.get("date"),
            tuple(Candidate.from_json(c) for c in data.get("candidates", ())),
        )


@dataclass(frozen=True)
class Need:
    """Something a waiting change still lacks."""

    kind: Literal["choose", "new_name", "value", "speaker", "second_look", "yes"]
    slot: str | None

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "slot": self.slot}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Need:
        return cls(data["kind"], data.get("slot"))


@dataclass(frozen=True)
class Change:
    """One use of an action: what filled each slot, the messages it rests on and where it stands."""

    id: str
    action: str
    status: Literal["waiting", "recorded", "dismissed", "ignored", "revoked"]
    origin: tuple[Literal["overheard", "requested"], ...]
    needs: tuple[Need, ...]
    bindings: tuple[Binding, ...]
    sources: tuple[Source, ...]
    sentence: str
    matched: str | None
    reason: str | None
    receipt: dict[str, Any] | None
    asked_by: Person | None
    resolved_by: Person | None
    revoked_by: Person | None
    said_at: str
    created_at: str
    resolved_at: str | None
    revoked_at: str | None
    edited_after: bool
    effect: str | None = None

    def to_json(self, *, internal: bool = False) -> dict[str, Any]:
        """The contract's Change; with ``internal`` also the ``effect`` the change was recorded with."""
        out: dict[str, Any] = {
            "id": self.id,
            "action": self.action,
            "status": self.status,
            "origin": list(self.origin),
            "needs": [n.to_json() for n in self.needs],
            "bindings": [b.to_json() for b in self.bindings],
            "sources": [s.to_json() for s in self.sources],
            "sentence": self.sentence,
            "matched": self.matched,
            "reason": self.reason,
            "receipt": self.receipt,
            "asked_by": self.asked_by.to_json() if self.asked_by else None,
            "resolved_by": self.resolved_by.to_json() if self.resolved_by else None,
            "revoked_by": self.revoked_by.to_json() if self.revoked_by else None,
            "said_at": self.said_at,
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "revoked_at": self.revoked_at,
            "edited_after": self.edited_after,
        }
        if internal:
            out["effect"] = self.effect
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Change:
        """Read either form: the public one or the internal one with ``effect``."""

        def person(key: str) -> Person | None:
            return Person.from_json(data[key]) if data.get(key) else None

        return cls(
            id=data["id"],
            action=data["action"],
            status=data["status"],
            origin=tuple(data.get("origin", ())),
            needs=tuple(Need.from_json(n) for n in data.get("needs", ())),
            bindings=tuple(Binding.from_json(b) for b in data.get("bindings", ())),
            sources=tuple(Source.from_json(s) for s in data.get("sources", ())),
            sentence=data["sentence"],
            matched=data.get("matched"),
            reason=data.get("reason"),
            receipt=data.get("receipt"),
            asked_by=person("asked_by"),
            resolved_by=person("resolved_by"),
            revoked_by=person("revoked_by"),
            said_at=data["said_at"],
            created_at=data["created_at"],
            resolved_at=data.get("resolved_at"),
            revoked_at=data.get("revoked_at"),
            edited_after=bool(data.get("edited_after", False)),
            effect=data.get("effect"),
        )


def _digest(parts: Sequence[Any]) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:32]


def overheard_id(action: str, source_key: str) -> str:
    """The id of the change an action overheard in one message (``Source.key``): the same message and action always give
    the same id."""
    return _digest(["overheard", action, source_key])


def proposal_id(action: str, source_keys: Sequence[str], values: Mapping[str, str], again: int = 0) -> str:
    """The id of a proposal: stable under the order of its sources and slots. ``values`` maps each bound slot to its
    normalised value (a record id, ``new:<name>``, a chosen value or ``text:<words>``). ``again`` is the counter that
    makes a new id when the first is taken; it is mixed in only when it is not zero, so the first id never changes."""
    parts: list[Any] = ["proposal", action, sorted(source_keys), sorted(values.items())]
    if again:
        parts.append(again)
    return _digest(parts)


def _slot_of(marker: str) -> str:
    """The slot a wording's ``{...}`` names, read as the wording parser reads it: the name before any ``:kind``, without
    the spaces around it, in lower case (``{Sponsor}``, ``{ sponsor }`` and ``{sponsor:np}`` are one slot)."""
    return marker.partition(":")[0].strip().lower()


def sentence(spec: ActionSpec, bindings: Sequence[Binding]) -> str:
    """The action's first wording with each slot's value in place; an unbound slot leaves "…"."""
    values = {b.slot.lower(): b.value for b in bindings if b.value}
    wording = spec.wordings[0] if spec.wordings else spec.name
    return _SLOT.sub(lambda m: values.get(_slot_of(m.group(1))) or _GAP, wording)
