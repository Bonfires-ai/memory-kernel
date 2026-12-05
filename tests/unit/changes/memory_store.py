"""An in-memory stand-in for ``ChangeStore``: the same methods and semantics, no Neo4j. ``nodes`` lists what a graph would
hold (``{"label": ..., **properties}``), so a test can see which labels were written. ``records_delay`` (seconds, 0 by
default) makes each read of the records return that much later, as it was when read: two calls that decide from the
records then overlap, as they would against a slow store."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

from memory_kernel.changes.declare import ActionSpec
from memory_kernel.changes.model import Change, Record
from memory_kernel.changes.store import ChangeStoreError, change_of, change_props, effect_text, normal_name, record_id


class MemoryChangeStore:
    def __init__(self, group: str = "g") -> None:
        self.group = group
        self._actions: dict[str, dict] = {}
        self._records: dict[str, Record] = {}
        self._changes: dict[str, dict] = {}
        self.records_delay = 0.0

    @property
    def nodes(self) -> list[dict]:
        return (
            [{"label": "Action", "group_id": self.group, "name": n, **a} for n, a in self._actions.items()]
            + [{"label": "Record", "group_id": self.group, **r.to_json()} for r in self._records.values()]
            + [{"label": "Change", **p} for p in self._changes.values()]
        )

    def sync_actions(self, specs: Mapping[str, ActionSpec]) -> None:
        for name, spec in specs.items():
            self._actions[name] = {"effect": effect_text(spec), "retired": False}
        for name, node in self._actions.items():
            if name not in specs:
                node["retired"] = True

    def actions(self) -> dict[str, bool]:
        return {n: a["retired"] for n, a in self._actions.items()}

    def records(self) -> list[Record]:
        out = sorted(self._records.values(), key=lambda r: (r.kind, r.name, r.id))
        if self.records_delay:
            time.sleep(self.records_delay)  # after the read: a write made meanwhile is not in what is returned
        return out

    def put_records(self, records: Sequence[Record]) -> list[Record]:
        known = {(r.kind, normal_name(r.name)): r.id for r in self._records.values()}
        out: list[Record] = []
        for rec in records:
            key = (rec.kind, normal_name(rec.name))
            rid = known.get(key) or rec.id or record_id(rec.kind, rec.name)
            known[key] = rid
            out.append(Record(rid, rec.kind, rec.name, tuple(rec.aliases), tuple(rec.chat_user_ids)))
        for rec in out:
            self._records[rec.id] = rec
        return out

    def add_alias(self, record_id: str, alias: str) -> None:
        rec = self._records.get(record_id)
        if rec is None:
            raise LookupError(f"{self.group!r} has no record {record_id!r}")
        if alias not in rec.aliases:
            self._records[record_id] = Record(rec.id, rec.kind, rec.name, (*rec.aliases, alias), rec.chat_user_ids)

    def get(self, change_id: str) -> Change | None:
        props = self._changes.get(change_id)
        return change_of(props) if props else None

    def _check(self, change: Change) -> None:
        missing = sorted({b.record_id for b in change.bindings if b.record_id and b.record_id not in self._records})
        if missing:
            raise ChangeStoreError(f"change {change.id!r} binds records the group does not hold: {', '.join(missing)}")

    def put(self, change: Change) -> None:
        self._check(change)
        # the action is made when absent, as the store's OF edge guarantees; a later sync owns it
        self._actions.setdefault(change.action, {"effect": change.effect, "retired": False})
        self._changes[change.id] = change_props(self.group, change)

    def replace(self, old_id: str, new: Change | None) -> None:
        if new is not None:
            self._check(new)
        self._changes.pop(old_id, None)
        if new is not None:
            self.put(new)

    def _ordered(self, props: list[dict]) -> list[Change]:
        # newest first, then by id: two stable sorts, the second key first
        props = sorted(props, key=lambda p: p["id"])
        props = sorted(props, key=lambda p: p["created_at"], reverse=True)
        return [change_of(p) for p in props]

    def listing(self, status: str | None, origin: str | None, since: str | None) -> list[Change]:
        return self._ordered(
            [
                p
                for p in self._changes.values()
                if (status is None or p["status"] == status)
                and (origin is None or origin in p["origin"])
                and (since is None or p["created_at"] >= since)
            ]
        )

    def by_message(self, source_key: str) -> list[Change]:
        return self._ordered([p for p in self._changes.values() if source_key in p["message_keys"]])
