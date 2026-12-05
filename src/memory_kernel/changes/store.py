"""The store of actions, records and changes: the serving process's SECOND write path (``NarrowWriter`` is the first).

``ChangeStore(driver, group)`` (a sync Neo4j driver; callers use ``asyncio.to_thread``) writes three labels and nothing
else, each carrying the bonfire's ``group_id`` and none of them ``Entity`` or ``Episodic``:

- ``Action``: one per catalogue action (``name``, ``effect``, ``retired``, ``updated_at``). An action that leaves the
  catalogue is marked ``retired`` and kept, so the changes that name it still have somewhere to point.
- ``Record``: a sponsor, a part of the event, a person (``id``, ``kind``, ``name``, ``aliases``, ``chat_user_ids``).
- ``Change``: one use of an action. Plain properties for what a query filters on (``status``, ``origin``, ``action``,
  ``said_at``, ``created_at``, ``resolved_at``, ``message_ids``) and the rest as JSON strings: what ``Change.to_json``
  gives (``internal=True``, so the ``effect`` the change was recorded with survives), read back by
  ``Change.from_json``.

Its three edge types are ``OF`` (change to action), ``BINDS {slot}`` (change to the record that filled a slot) and
``CITES`` (change to the ``Episodic`` node of a message it rests on: BEST EFFORT, linked only when the episode is already
in the graph, which it usually is not yet, since the build adds a message minutes after it is said; ``message_ids`` on
the Change node is the authority for joining a change to its messages, and nothing may rely on the edge. That node is
only ever MATCHed here, never created or labelled). ``put`` guarantees ``OF`` (it makes the Action node when absent) and
checks ``BINDS`` (a binding to a record the group lacks raises ``ChangeStoreError`` and writes nothing). ``WRITES`` lists
every statement that writes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from memory_kernel.changes.declare import ActionSpec
from memory_kernel.changes.model import Change, Record

SYNC_ACTIONS = (
    "UNWIND $rows AS r MERGE (a:Action {group_id: $g, name: r.name}) "
    "SET a.effect = r.effect, a.retired = false, a.updated_at = $now"
)
RETIRE_ACTIONS = (
    "MATCH (a:Action {group_id: $g}) WHERE NOT a.name IN $names AND coalesce(a.retired, false) = false "
    "SET a.retired = true, a.updated_at = $now"
)
PUT_RECORDS = (
    "UNWIND $rows AS r MERGE (n:Record {group_id: $g, id: r.id}) "
    "SET n.kind = r.kind, n.name = r.name, n.aliases = r.aliases, n.chat_user_ids = r.chat_user_ids"
)
ADD_ALIAS = (
    "MATCH (n:Record {group_id: $g, id: $id}) "
    "SET n.aliases = CASE WHEN $alias IN coalesce(n.aliases, []) THEN coalesce(n.aliases, []) "
    "ELSE coalesce(n.aliases, []) + [$alias] END RETURN n.id AS id"
)
UNLINK_CHANGE = "MATCH (c:Change {group_id: $g, id: $id})-[e:OF|BINDS|CITES]->() DELETE e"
PUT_CHANGE = "MERGE (c:Change {group_id: $g, id: $id}) SET c = $props"
# The build's ``read_group`` reads the nodes of ``NODE_KINDS`` only (these three labels stay out of it) and EVERY edge
# that carries a ``group_id`` property: so ``OF``, ``BINDS`` and ``CITES`` must never carry one, or the next build would
# read them as part of the knowledge graph and fail its contract. A test pins both.
#: ``OF`` is guaranteed: the Action node is made here when it is absent (a catalogue installed before this build has
#: none until it is PUT again); a later ``sync_actions`` owns it as usual
LINK_ACTION = (
    "MATCH (c:Change {group_id: $g, id: $id}) "
    "MERGE (a:Action {group_id: $g, name: $action}) "
    "ON CREATE SET a.retired = false, a.effect = $effect, a.updated_at = $now "
    "MERGE (c)-[:OF]->(a)"
)
#: one row back per record that exists, so ``put`` can tell a binding to a missing record
LINK_BINDS = (
    "UNWIND $rows AS b MATCH (c:Change {group_id: $g, id: $id}) MATCH (r:Record {group_id: $g, id: b.record_id}) "
    "MERGE (c)-[:BINDS {slot: b.slot}]->(r) RETURN b.slot AS slot, b.record_id AS record_id"
)
#: BEST EFFORT: a message is built into the graph minutes after it is said, so its ``Episodic`` node usually does not
#: exist yet when the change is put; the edge is linked only when the episode is already in the graph, and nothing may
#: rely on it. ``message_ids`` on the Change node is the authority for joining a change to its messages.
LINK_CITES = (
    "UNWIND $ids AS m MATCH (c:Change {group_id: $g, id: $id}) MATCH (e:Episodic {group_id: $g, message_id: m}) "
    "MERGE (c)-[:CITES]->(e)"
)
DELETE_CHANGE = "MATCH (c:Change {group_id: $g, id: $id}) DETACH DELETE c"
#: every statement the change store writes with
WRITES: tuple[str, ...] = (
    SYNC_ACTIONS,
    RETIRE_ACTIONS,
    PUT_RECORDS,
    ADD_ALIAS,
    UNLINK_CHANGE,
    PUT_CHANGE,
    LINK_ACTION,
    LINK_BINDS,
    LINK_CITES,
    DELETE_CHANGE,
)

READ_ACTIONS = "MATCH (a:Action {group_id: $g}) RETURN a.name AS name, coalesce(a.retired, false) AS retired"
READ_RECORDS = (
    "MATCH (n:Record {group_id: $g}) RETURN n.id AS id, n.kind AS kind, n.name AS name, "
    "coalesce(n.aliases, []) AS aliases, coalesce(n.chat_user_ids, []) AS chat_user_ids ORDER BY n.kind, n.name, n.id"
)
READ_CHANGE = "MATCH (c:Change {group_id: $g, id: $id}) RETURN properties(c) AS props"
LIST_CHANGES = (
    "MATCH (c:Change {group_id: $g}) WHERE ($status IS NULL OR c.status = $status) "
    "AND ($origin IS NULL OR $origin IN c.origin) AND ($since IS NULL OR c.created_at >= $since) "
    "RETURN properties(c) AS props ORDER BY c.created_at DESC, c.id"
)
CHANGES_BY_MESSAGE = (
    "MATCH (c:Change {group_id: $g}) WHERE $source_key IN c.message_keys "
    "RETURN properties(c) AS props ORDER BY c.created_at DESC, c.id"
)
READS: tuple[str, ...] = (READ_ACTIONS, READ_RECORDS, READ_CHANGE, LIST_CHANGES, CHANGES_BY_MESSAGE)

#: the persons and the lists a ``Change`` keeps as JSON strings on its node, under ``<key>_json``
_JSON_KEYS = ("needs", "bindings", "sources", "receipt", "asked_by", "resolved_by", "revoked_by")
#: the plain properties a query filters on or a reader shows without parsing
_PLAIN_KEYS = (
    "id",
    "action",
    "status",
    "origin",
    "sentence",
    "matched",
    "reason",
    "said_at",
    "created_at",
    "resolved_at",
    "revoked_at",
    "edited_after",
    "effect",
)


class ChangeStoreError(ValueError):
    """A change that cannot be stored as it stands (it binds a record the group does not hold); nothing was written."""


def normal_name(name: str) -> str:
    """A record's name as compared: lowercased, runs of whitespace one space."""
    return " ".join(name.lower().split())


def record_id(kind: str, name: str) -> str:
    """The id of a record put without one: ``rec_`` and 12 hex chars of the sha256 of its kind and normalised name."""
    return "rec_" + hashlib.sha256(f"{kind}\n{normal_name(name)}".encode()).hexdigest()[:12]


def change_props(group: str, change: Change) -> dict[str, Any]:
    """The properties of a ``Change`` node: the internal JSON, its lists and persons as strings."""
    data = change.to_json(internal=True)
    props: dict[str, Any] = {
        "group_id": group,
        "message_ids": [s.message_id for s in change.sources],
        "message_keys": [s.key for s in change.sources],
    }
    for key in _PLAIN_KEYS:
        if key == "origin":
            props[key] = list(data[key])
        elif data[key] is not None:
            props[key] = data[key]
    for key in _JSON_KEYS:
        props[f"{key}_json"] = json.dumps(data[key], ensure_ascii=False, sort_keys=True)
    return props


def change_of(props: Mapping[str, Any]) -> Change:
    """The ``Change`` a node's properties hold."""
    data: dict[str, Any] = {key: props[key] for key in _PLAIN_KEYS if props.get(key) is not None}
    for key in _JSON_KEYS:
        data[key] = json.loads(props[f"{key}_json"])
    return Change.from_json(data)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ChangeStore:
    """The bonfire's actions, records and changes on the graph: ``driver`` is a sync Neo4j driver."""

    def __init__(self, driver: Any, group: str) -> None:
        self.driver, self.group = driver, group

    def _read(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self.driver.session() as session:
            return [dict(r) for r in session.run(cypher, g=self.group, **params)]

    # -- actions ------------------------------------------------------------------------------------------------------

    def sync_actions(self, specs: Mapping[str, ActionSpec]) -> None:
        """Make the ``Action`` nodes the catalogue's actions: write each, un-retire it, and mark every other one
        ``retired`` (kept, never deleted). Twice with the same actions is the same graph."""
        rows = [{"name": n, "effect": effect_text(specs[n])} for n in sorted(specs)]
        names, now = [r["name"] for r in rows], _now()

        def tx_fn(tx: Any) -> None:
            if rows:
                tx.run(SYNC_ACTIONS, g=self.group, rows=rows, now=now).consume()
            tx.run(RETIRE_ACTIONS, g=self.group, names=names, now=now).consume()

        with self.driver.session() as session:
            session.execute_write(tx_fn)

    def actions(self) -> dict[str, bool]:
        """Every action ever installed, ``name -> retired``."""
        return {r["name"]: bool(r["retired"]) for r in self._read(READ_ACTIONS)}

    # -- records ------------------------------------------------------------------------------------------------------

    def records(self) -> list[Record]:
        return [_record(r) for r in self._read(READ_RECORDS)]

    def put_records(self, records: Sequence[Record]) -> list[Record]:
        """Write records and return them with their ids. A record with no id gets ``record_id(kind, name)``; one whose
        kind and normalised name a stored record already has updates that record (its aliases and chat user ids are
        replaced) and keeps its id."""
        if not records:
            return []

        def tx_fn(tx: Any) -> list[Record]:
            known = {
                (r["kind"], normal_name(r["name"])): r["id"]
                for r in (dict(x) for x in tx.run(READ_RECORDS, g=self.group))
            }
            out: list[Record] = []
            for rec in records:
                key = (rec.kind, normal_name(rec.name))
                rid = known.get(key) or rec.id or record_id(rec.kind, rec.name)
                known[key] = rid
                out.append(Record(rid, rec.kind, rec.name, tuple(rec.aliases), tuple(rec.chat_user_ids)))
            rows = [r.to_json() for r in out]
            tx.run(PUT_RECORDS, g=self.group, rows=rows).consume()
            return out

        with self.driver.session() as session:
            return session.execute_write(tx_fn)

    def add_alias(self, record_id: str, alias: str) -> None:
        """Add ``alias`` to a record's aliases once. ``LookupError`` when the group has no such record."""

        def tx_fn(tx: Any) -> int:
            return len(list(tx.run(ADD_ALIAS, g=self.group, id=record_id, alias=alias)))

        with self.driver.session() as session:
            if not session.execute_write(tx_fn):
                raise LookupError(f"{self.group!r} has no record {record_id!r}")

    # -- changes ------------------------------------------------------------------------------------------------------

    def get(self, change_id: str) -> Change | None:
        rows = self._read(READ_CHANGE, id=change_id)
        return change_of(rows[0]["props"]) if rows else None

    def _put(self, tx: Any, change: Change) -> None:
        g, cid = self.group, change.id
        tx.run(UNLINK_CHANGE, g=g, id=cid).consume()
        tx.run(PUT_CHANGE, g=g, id=cid, props=change_props(g, change)).consume()
        tx.run(LINK_ACTION, g=g, id=cid, action=change.action, effect=change.effect, now=_now()).consume()
        binds = [{"slot": b.slot, "record_id": b.record_id} for b in change.bindings if b.record_id]
        if binds:
            linked = {r["record_id"] for r in (dict(x) for x in tx.run(LINK_BINDS, g=g, id=cid, rows=binds))}
            missing = sorted({b["record_id"] for b in binds} - linked)
            if missing:  # raised inside the transaction: it rolls back and nothing of the change is written
                raise ChangeStoreError(f"change {cid!r} binds records the group does not hold: {', '.join(missing)}")
        ids = sorted({s.message_id for s in change.sources})
        if ids:
            tx.run(LINK_CITES, g=g, id=cid, ids=ids).consume()

    def put(self, change: Change) -> None:
        """Write a change, replacing the one with its id: the node, its ``OF`` edge, a ``BINDS {slot}`` edge per bound
        record and a ``CITES`` edge to each of its messages the graph already holds, in ONE transaction. ``ChangeStoreError``
        when a binding names a record the group does not hold: the transaction rolls back and nothing is written."""
        with self.driver.session() as session:
            session.execute_write(lambda tx: self._put(tx, change))

    def replace(self, old_id: str, new: Change | None) -> None:
        """Delete the change ``old_id`` with its edges and, unless ``new`` is None, put ``new``: ONE transaction."""

        def tx_fn(tx: Any) -> None:
            tx.run(DELETE_CHANGE, g=self.group, id=old_id).consume()
            if new is not None:
                self._put(tx, new)

        with self.driver.session() as session:
            session.execute_write(tx_fn)

    def listing(self, status: str | None, origin: str | None, since: str | None) -> list[Change]:
        """The changes with ``status``, whose origin holds ``origin`` and created at or after ``since`` (each filter
        only when given), newest first, then by id."""
        rows = self._read(LIST_CHANGES, status=status, origin=origin, since=since)
        return [change_of(r["props"]) for r in rows]

    def by_message(self, source_key: str) -> list[Change]:
        """The changes one of whose sources is the message with ``Source.key`` ``source_key``, newest first."""
        return [change_of(r["props"]) for r in self._read(CHANGES_BY_MESSAGE, source_key=source_key)]


def effect_text(spec: ActionSpec) -> str | None:
    e = spec.effect
    if e is None:
        return None
    if e.kind == "add":
        return f"add {e.subject} {e.name} {{{', '.join(e.slots)}}}"
    return f"{e.kind} {e.subject} {e.name} {e.slots[0]}"


def _record(row: Mapping[str, Any]) -> Record:
    return Record(row["id"], row["kind"], row["name"], tuple(row["aliases"]), tuple(row["chat_user_ids"]))


__all__ = [
    "READS",
    "WRITES",
    "ChangeStore",
    "ChangeStoreError",
    "change_of",
    "effect_text",
    "change_props",
    "normal_name",
    "record_id",
]
