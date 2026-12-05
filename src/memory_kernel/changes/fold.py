"""The picture: every record with its fields, lists and links, folded from the recorded changes.

Only ``recorded`` changes count. They are applied in the order they were said (``said_at``, then ``resolved_at``, then
``id``), compared as instants, so logging an old remark late never overrides a newer one. A ``set`` keeps the last value,
an ``add`` appends, a ``link`` appears on the subject's record once per (rel, target), carried by the earliest change. A change reads its effect from its own ``effect`` (kept
when it was recorded) and falls back to its action's, so it still folds after the action leaves the catalogue. A change
that stands on a record which is gone, or has no effect, is skipped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from memory_kernel.changes.declare import SPEAKER, ActionSpec, Effect, parse_effect
from memory_kernel.changes.model import Binding, Change, Record, Source
from memory_kernel.runtime.catalogue import CatalogueError

_EARLIEST = datetime.min.replace(tzinfo=UTC)


def instant(text: str | None) -> datetime:
    if not text:
        return _EARLIEST
    when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _order(change: Change) -> tuple[datetime, datetime, str]:
    return instant(change.said_at), instant(change.resolved_at), change.id


def _effect_of(change: Change, actions: Mapping[str, ActionSpec]) -> Effect | None:
    if change.effect:
        try:
            return parse_effect(change.effect)
        except CatalogueError:
            return None  # one bad stored row never breaks the picture
    spec = actions.get(change.action)
    return spec.effect if spec else None


def latest_source(sources: Sequence[Source]) -> Source | None:
    """The source said last (by time, then the order given); None for no sources."""
    if not sources:
        return None
    return max(enumerate(sources), key=lambda p: (instant(p[1].at), p[0]))[1]


def _subject(
    effect: Effect, bindings: Mapping[str, Binding], change: Change, by_id: Mapping[str, Record]
) -> Record | None:
    if effect.subject == SPEAKER:
        named = bindings.get(SPEAKER)
        if (
            named and named.record_id
        ):  # the speaker is a binding of its own, so a later confirming message does not change it
            return by_id.get(named.record_id)
        latest = latest_source(change.sources)  # a row from before the binding: the latest source's speaker
        speaker = latest.speaker_id if latest else None
        return next((r for r in by_id.values() if speaker and speaker in r.chat_user_ids), None)
    binding = bindings.get(effect.subject)
    return by_id.get(binding.record_id) if binding and binding.record_id else None


def _text(binding: Binding, by_id: Mapping[str, Record]) -> str | None:
    """A slot's value as the picture shows it: a record's name, a date's resolved day, otherwise the text."""
    if binding.record_id:
        record = by_id.get(binding.record_id)
        return record.name if record else None
    return binding.date or binding.value


def picture(records: Sequence[Record], changes: Sequence[Change], actions: Mapping[str, ActionSpec]) -> dict[str, Any]:
    """The contract's ``Picture`` for ``records`` as ``changes`` leave them."""
    by_id = {r.id: r for r in records}
    entries: dict[str, dict[str, Any]] = {
        r.id: {"record": r.to_json(), "fields": {}, "lists": {}, "links": []} for r in records
    }
    for change in sorted((c for c in changes if c.status == "recorded"), key=_order):
        effect = _effect_of(change, actions)
        if effect is None:
            continue
        bindings = {b.slot: b for b in change.bindings}
        subject = _subject(effect, bindings, change, by_id)
        if subject is None:
            continue
        entry = entries[subject.id]
        stamp = {"change_id": change.id, "said_at": change.said_at}
        if effect.kind == "link":
            target = bindings.get(effect.slots[0])
            other = by_id.get(target.record_id) if target and target.record_id else None
            # one line per (rel, target): the earliest change stating it, since changes are visited in order
            if other is not None and not any(
                ln["rel"] == effect.name and ln["to"]["id"] == other.id for ln in entry["links"]
            ):
                entry["links"].append({"rel": effect.name, "to": other.to_json(), **stamp})
        elif effect.kind == "set":
            binding = bindings.get(effect.slots[0])
            value = _text(binding, by_id) if binding else None
            if value is not None:
                entry["fields"][effect.name] = {"value": value, **stamp}
        else:
            item = {
                slot: value
                for slot in effect.slots
                if (binding := bindings.get(slot)) is not None and (value := _text(binding, by_id)) is not None
            }
            entry["lists"].setdefault(effect.name, []).append({"item": item, **stamp})
    return {"records": list(entries.values())}
