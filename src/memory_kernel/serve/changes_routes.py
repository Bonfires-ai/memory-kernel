"""``mk serve``'s changes routes: what chat messages state about a bonfire's records, over HTTP (off unless
``MK_SERVE_CHANGES`` is set). The contract is the one the chat runtime builds to; the service is
``memory_kernel.changes.service.Changes``, and every shape on the wire is its model's own ``to_json``.

    POST /v1/bonfires/{id}/changes/examine        {"messages": [Source], "dry_run"?: bool}
        200 {"changes": [Change], "unexamined": [message_id]}   (a message the reader could not read now is unexamined)
    POST /v1/bonfires/{id}/changes                {"action", "slots": {slot: SlotIn}, "sources": [Source],
                                                   "asked_by": Person | null, "organiser": bool}
        200 {"outcome": "recorded" | "waiting" | "refused", "change": Change | null, "reason": str | null}
    POST /v1/bonfires/{id}/changes/{change}/resolve   {"decision": "record" | "dismiss", "by": Person, "slots"?: {...}}
        200 {"change": Change}   404 no such change   409 not waiting, or still needing a slot (the code is the reason)
        422 an answer that is no good (``unknown_slot:<slot>``, ``unknown_record:<slot>``, ``not_a_choice:<slot>``,
            ``not_in_messages:<slot>``)
    POST /v1/bonfires/{id}/changes/{change}/revoke    {"by": Person}
        200 {"change": Change}   404 no such change   409 ``not_recorded``
    GET  /v1/bonfires/{id}/changes?status=&origin=&since=      200 {"changes": [Change]}
    GET  /v1/bonfires/{id}/records                             200 {"records": [Record]}
    PUT  /v1/bonfires/{id}/records                {"records": [Record, with or without "id"]}   200 {"records": [Record]}
    GET  /v1/bonfires/{id}/picture                             200 Picture
    POST /v1/bonfires/{id}/reply                  {"text"}     200 {"reply": "yes" | "no" | null}

Every answer object carries all its keys, nulls included. A refusal (404, 409, 422, 503) is the serve refusal body
``{"engine", "degraded", "reason"}``; with the setting off every route is a 404 whose reason is ``OFF``, and nothing is
built. An unknown bonfire is a 404 and a malformed body a 422, as on the other runtime routes (``Request`` bodies are
strict: unknown fields, wrong types and strings that are not UTF-8 are refused).

**Writes are shielded.** ``examine``, ``propose``, ``resolve``, ``revoke`` and ``seed`` each run as a task of their own
that the request only awaits (``shielded``): a caller that hangs up, or a timeout, cancels the request and not the write,
so the bonfire's lock (held by the service from its first read to its last write) is never released while a store write
is still running in a thread.

**Logs** carry counts, ids and exception type names only: never a message's text, a speaker or record name, a change's
sentence or a key.

No ``from __future__ import annotations`` here: FastAPI resolves the route annotations at definition time.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import MAXYEAR, datetime
from typing import Any

from memory_kernel.changes.model import Person, Record, Source
from memory_kernel.changes.service import NotAllowed, Refused, Unknown
from memory_kernel.serve.runtime import MAX_ID, UNENCODABLE, refusal, unencodable, utc_seconds

OFF = "changes are off for this deployment"
STATUSES = ("waiting", "recorded", "dismissed", "ignored", "revoked")
ORIGINS = ("overheard", "requested")
#: request caps (a larger body is a 422): a message's text, the messages of one examine, the sources and the slots of
#: one proposal, the records of one seed, a record's aliases and chat user ids
MAX_MESSAGE = 20_000
MAX_MESSAGES = 500
MAX_SOURCES = 100
MAX_SLOTS = 64
MAX_RECORDS = 1000
MAX_ALIASES = 64
log = logging.getLogger("memory_kernel.serve.changes")

#: the tasks of writes in flight (a task nothing else references may be collected)
_running: set["asyncio.Future[Any]"] = set()


def _orphaned(task: "asyncio.Future[Any]") -> None:
    """Log (type name only) a failure nobody awaits any more; the service's own answers are not failures."""
    exc = None if task.cancelled() else task.exception()  # retrieved here: a hung-up caller never reads it
    if exc is not None and not isinstance(exc, Unknown | NotAllowed | Refused):
        log.error("changes: a write whose caller left failed: %s", type(exc).__name__)


async def shielded[T](call: Awaitable[T]) -> T:
    """Await ``call`` as a task of its own: when the awaiting request is cancelled the task still runs to its end. A
    caller that is still there gets the exception itself (and the route logs it once); only when the caller left is it
    logged here."""
    task = asyncio.ensure_future(call)
    _running.add(task)
    gone = False

    def finished(done: "asyncio.Future[Any]") -> None:
        _running.discard(done)
        if gone:
            _orphaned(done)
        elif not done.cancelled():
            done.exception()  # retrieved: the awaiting caller raises it

    task.add_done_callback(finished)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        gone = True
        raise


# -- request bodies ---------------------------------------------------------------------------------------------------


def _iso(text: str) -> bool:
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _text(value: Any, cap: int = MAX_ID, *, empty: bool = False) -> bool:
    return isinstance(value, str) and (empty or bool(value.strip())) and len(value) <= cap


def _keys(value: Any, allowed: set[str], required: set[str], where: str) -> str | None:
    """Why ``value`` is not an object with these keys (``required`` all there, nothing outside ``allowed``), or None."""
    if not isinstance(value, dict):
        return f"{where} must be a JSON object"
    unknown = sorted(set(value) - allowed)
    if unknown:
        return f"{where} has unknown fields {unknown}"
    missing = sorted(required - set(value))
    return f"{where} lacks {missing}" if missing else None


def parse_source(data: Any, where: str = "a message") -> Source | str:
    problem = _keys(data, set(Source.__dataclass_fields__), set(Source.__dataclass_fields__), where)
    if problem:
        return problem
    if not all(_text(data[k]) for k in ("message_id", "chat_id")):
        return f"{where}: message_id and chat_id must be non-empty strings of at most {MAX_ID} characters"
    if not (_text(data["speaker_id"], empty=True) and _text(data["speaker_name"], empty=True)):
        return f"{where}: speaker_id and speaker_name must be strings of at most {MAX_ID} characters"
    if not _text(data["text"], MAX_MESSAGE, empty=True):
        return f"{where}: text must be a string of at most {MAX_MESSAGE} characters"
    if not (_text(data["at"]) and _iso(data["at"])):
        return f"{where}: at must be an ISO 8601 timestamp"
    return Source(**{k: data[k] for k in Source.__dataclass_fields__})


def parse_person(data: Any, where: str) -> Person | str:
    problem = _keys(data, {"id", "name"}, {"id", "name"}, where)
    if problem:
        return problem
    if not (_text(data["id"]) and _text(data["name"], empty=True)):
        return f"{where}: id and name must be strings (the id not empty) of at most {MAX_ID} characters"
    return Person(data["id"], data["name"])


def parse_sources(data: Any) -> list[Source] | str:
    if not isinstance(data, list) or len(data) > MAX_SOURCES:
        return f'"sources" must be a list of at most {MAX_SOURCES} messages'
    out = []
    for item in data:
        source = parse_source(item, "a source")
        if isinstance(source, str):
            return source
        out.append(source)
    return out


def parse_slots(data: Any) -> dict[str, dict[str, str]] | str:
    """``{slot: {"record": id} | {"new": name} | {"value": text}}``."""
    if not isinstance(data, dict) or len(data) > MAX_SLOTS:
        return f'"slots" must be an object of at most {MAX_SLOTS} slots'
    for slot, fill in data.items():
        if not _text(slot):
            return '"slots" names must be non-empty strings'
        if not (isinstance(fill, dict) and len(fill) == 1 and set(fill) <= {"record", "new", "value"}):
            return f'slot "{slot}" must be {{"record": <id>}}, {{"new": <name>}} or {{"value": <text>}}'
        if not _text(next(iter(fill.values())), MAX_MESSAGE, empty=True):
            return f'slot "{slot}" holds a value that is not a string within {MAX_MESSAGE} characters'
    return {slot: dict(fill) for slot, fill in data.items()}


def _body(body: Any, allowed: set[str], required: set[str]) -> str | None:
    if unencodable(body):
        return UNENCODABLE
    return _keys(body, allowed, required, "the body")


def parse_examine(body: Any) -> tuple[list[Source], bool] | str:
    problem = _body(body, {"messages", "dry_run"}, {"messages"})
    if problem:
        return problem
    if not isinstance(body["messages"], list) or len(body["messages"]) > MAX_MESSAGES:
        return f'"messages" must be a list of at most {MAX_MESSAGES} messages'
    messages = []
    for item in body["messages"]:
        source = parse_source(item)
        if isinstance(source, str):
            return source
        messages.append(source)
    dry_run = body.get("dry_run", False)
    return (messages, dry_run) if isinstance(dry_run, bool) else '"dry_run" must be true or false'


def parse_propose(body: Any) -> tuple[str, dict[str, dict[str, str]], list[Source], Person | None, bool] | str:
    problem = _body(
        body, {"action", "slots", "sources", "asked_by", "organiser"}, {"action", "slots", "sources", "organiser"}
    )
    if problem:
        return problem
    if not _text(body["action"]):
        return '"action" must be a non-empty string'
    if not isinstance(body["organiser"], bool):
        return '"organiser" must be true or false'
    slots, sources = parse_slots(body["slots"]), parse_sources(body["sources"])
    asked = body.get("asked_by")
    by = None if asked is None else parse_person(asked, '"asked_by"')
    for part in (slots, sources, by):
        if isinstance(part, str):
            return part
    return body["action"], slots, sources, by, body["organiser"]  # type: ignore[return-value]


def parse_resolve(body: Any) -> tuple[str, Person, dict[str, dict[str, str]]] | str:
    problem = _body(body, {"decision", "by", "slots"}, {"decision", "by"})
    if problem:
        return problem
    if body["decision"] not in ("record", "dismiss"):
        return '"decision" must be "record" or "dismiss"'
    by, slots = parse_person(body["by"], '"by"'), parse_slots(body.get("slots", {}))
    for part in (by, slots):
        if isinstance(part, str):
            return part
    return body["decision"], by, slots  # type: ignore[return-value]


def parse_revoke(body: Any) -> Person | str:
    problem = _body(body, {"by"}, {"by"})
    return problem or parse_person(body["by"], '"by"')


def parse_reply(body: Any) -> tuple[str] | str:
    problem = _body(body, {"text"}, {"text"})
    if problem:
        return problem
    return (body["text"],) if _text(body["text"], MAX_MESSAGE, empty=True) else '"text" must be a string'


def parse_records(body: Any) -> list[Record] | str:
    problem = _body(body, {"records"}, {"records"})
    if problem:
        return problem
    rows = body["records"]
    if not isinstance(rows, list) or len(rows) > MAX_RECORDS:
        return f'"records" must be a list of at most {MAX_RECORDS} records'
    out = []
    for row in rows:
        problem = _keys(row, {"id", "kind", "name", "aliases", "chat_user_ids"}, {"kind", "name"}, "a record")
        if problem:
            return problem
        if not (_text(row["kind"]) and _text(row["name"])):
            return "a record's kind and name must be non-empty strings"
        if row.get("id") is not None and not _text(row["id"]):
            return "a record's id must be a non-empty string when given"
        lists = [row.get(k) or [] for k in ("aliases", "chat_user_ids")]
        if not all(isinstance(v, list) and len(v) <= MAX_ALIASES and all(_text(x) for x in v) for v in lists):
            return f"a record's aliases and chat_user_ids must be lists of at most {MAX_ALIASES} non-empty strings"
        out.append(Record(row.get("id") or "", row["kind"], row["name"], tuple(lists[0]), tuple(lists[1])))
    return out


#: a ``since`` past the calendar's end: it sorts after every time the store writes (``T24`` follows ``T23``)
_AFTER_ALL = "9999-12-31T24:00:00+00:00"


def parse_filters(query: Mapping[str, str]) -> tuple[str | None, str | None, str | None] | str:
    """``(status, origin, since)``. ``since`` comes back in the form the store writes ``created_at`` in (UTC, whole
    seconds, ``+00:00``; no offset is UTC), since the store compares the two as strings."""
    status, origin, since = query.get("status"), query.get("origin"), query.get("since")
    if status is not None and status not in STATUSES:
        return f'"status" must be one of {list(STATUSES)}'
    if origin is not None and origin not in ORIGINS:
        return f'"origin" must be one of {list(ORIGINS)}'
    if since is not None:
        try:
            moment = datetime.fromisoformat(since) if _text(since) else None
        except ValueError:
            moment = None
        if moment is None:
            return '"since" must be an ISO 8601 timestamp'
        try:
            since = utc_seconds(moment)
        except (
            OverflowError
        ):  # its UTC time is past the calendar's end (keeps no change) or before its start (keeps all)
            since = _AFTER_ALL if moment.year == MAXYEAR else None
    return status, origin, since


# -- the routes -------------------------------------------------------------------------------------------------------


def register_changes(
    app: Any, *, found: Callable[[str], Awaitable[Any]], runtimes: Any, json_body: Callable[[Any], Awaitable[Any]]
) -> None:
    """Add the nine changes routes to ``app``. ``found(bonfire_id)`` answers the bonfire's meta or the 404 / 503 to
    return, ``runtimes`` builds the service (``Runtimes.changes_for``), ``json_body(request)`` reads a JSON body (None when
    it is not JSON)."""
    from fastapi import Request
    from fastapi.responses import JSONResponse

    def reply(status: int, reason: str) -> JSONResponse:
        return JSONResponse(refusal(reason), status_code=status)

    async def gate(bonfire_id: str) -> Any:
        """The bonfire's meta, or the response to return: the off 404 first (nothing is looked up or built), then the
        bonfire's own 404 / 503."""
        if not runtimes.settings.changes:
            return reply(404, OFF)
        return await found(bonfire_id)

    async def attempt(op: str, bonfire_id: str, go: Callable[[], Awaitable[JSONResponse]]) -> JSONResponse:
        try:
            return await go()
        except Exception as exc:  # the store or the graph is down, the service does not build: never a traceback
            log.error("changes.%s_failed: bonfire %s: %s", op, bonfire_id, type(exc).__name__)
            return reply(503, f"changes: {type(exc).__name__}")

    @app.post("/v1/bonfires/{bonfire_id}/changes/examine")
    async def changes_examine(bonfire_id: str, request: Request) -> JSONResponse:
        since = runtimes.reloads(bonfire_id)  # before the meta is read: a catalogue reload after it stops the batch
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_examine(await json_body(request))
        if isinstance(parsed, str):
            return reply(422, parsed)
        messages, dry_run = parsed

        async def go() -> JSONResponse:
            changes, unexamined = await shielded(
                runtimes.changes_for(bonfire_id, fire, since).examine(messages, dry_run)
            )
            log.info(
                "changes.examine: bonfire %s: %d messages, %d changes, %d unexamined%s",
                bonfire_id, len(messages), len(changes), len(unexamined), " (dry run)" if dry_run else "",
            )  # fmt: skip
            return JSONResponse({"changes": [c.to_json() for c in changes], "unexamined": unexamined})

        return await attempt("examine", bonfire_id, go)

    @app.post("/v1/bonfires/{bonfire_id}/changes")
    async def changes_propose(bonfire_id: str, request: Request) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_propose(await json_body(request))
        if isinstance(parsed, str):
            return reply(422, parsed)
        action, slots, sources, asked_by, organiser = parsed

        async def go() -> JSONResponse:
            service = runtimes.changes_for(bonfire_id, fire)
            outcome, change, reason = await shielded(service.propose(action, slots, sources, asked_by, organiser))
            code = (reason or "").split(":", 1)[
                0
            ]  # the code only: ``unknown_slot:<slot>`` names a slot the agent chose
            log.info("changes.propose: bonfire %s: %s %s", bonfire_id, outcome, change.id if change else code)
            return JSONResponse({"outcome": outcome, "change": change.to_json() if change else None, "reason": reason})

        return await attempt("propose", bonfire_id, go)

    @app.post("/v1/bonfires/{bonfire_id}/changes/{change_id}/resolve")
    async def changes_resolve(bonfire_id: str, change_id: str, request: Request) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_resolve(await json_body(request))
        if isinstance(parsed, str):
            return reply(422, parsed)
        decision, by, slots = parsed

        async def go() -> JSONResponse:
            try:
                done = await shielded(runtimes.changes_for(bonfire_id, fire).resolve(change_id, decision, by, slots))
            except Unknown:
                return reply(404, f"unknown change {change_id!r}")
            except NotAllowed as exc:
                return reply(409, str(exc.args[0]))
            except Refused as exc:
                return reply(422, str(exc.args[0]))
            log.info("changes.resolve: bonfire %s: change %s %s", bonfire_id, change_id, done.status)
            return JSONResponse({"change": done.to_json()})

        return await attempt("resolve", bonfire_id, go)

    @app.post("/v1/bonfires/{bonfire_id}/changes/{change_id}/revoke")
    async def changes_revoke(bonfire_id: str, change_id: str, request: Request) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        by = parse_revoke(await json_body(request))
        if isinstance(by, str):
            return reply(422, by)

        async def go() -> JSONResponse:
            try:
                done = await shielded(runtimes.changes_for(bonfire_id, fire).revoke(change_id, by))
            except Unknown:
                return reply(404, f"unknown change {change_id!r}")
            except NotAllowed as exc:
                return reply(409, str(exc.args[0]))
            log.info("changes.revoke: bonfire %s: change %s %s", bonfire_id, change_id, done.status)
            return JSONResponse({"change": done.to_json()})

        return await attempt("revoke", bonfire_id, go)

    @app.get("/v1/bonfires/{bonfire_id}/changes")
    async def changes_listing(bonfire_id: str, request: Request) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_filters(request.query_params)
        if isinstance(parsed, str):
            return reply(422, parsed)

        async def go() -> JSONResponse:
            changes = await runtimes.changes_for(bonfire_id, fire).listing(*parsed)
            return JSONResponse({"changes": [c.to_json() for c in changes]})

        return await attempt("listing", bonfire_id, go)

    @app.get("/v1/bonfires/{bonfire_id}/records")
    async def records_listing(bonfire_id: str) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire

        async def go() -> JSONResponse:
            rows = await asyncio.to_thread(runtimes.change_store(bonfire_id).records)
            return JSONResponse({"records": [r.to_json() for r in rows]})

        return await attempt("records", bonfire_id, go)

    @app.put("/v1/bonfires/{bonfire_id}/records")
    async def records_seed(bonfire_id: str, request: Request) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_records(await json_body(request))
        if isinstance(parsed, str):
            return reply(422, parsed)

        async def go() -> JSONResponse:
            saved = await shielded(runtimes.changes_for(bonfire_id, fire).seed(parsed))
            log.info("changes.seed: bonfire %s: %d records", bonfire_id, len(saved))
            return JSONResponse({"records": [r.to_json() for r in saved]})

        return await attempt("seed", bonfire_id, go)

    @app.get("/v1/bonfires/{bonfire_id}/picture")
    async def changes_picture(bonfire_id: str) -> JSONResponse:
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire

        async def go() -> JSONResponse:
            return JSONResponse(await runtimes.changes_for(bonfire_id, fire).picture())

        return await attempt("picture", bonfire_id, go)

    @app.post("/v1/bonfires/{bonfire_id}/reply")
    async def changes_reply(bonfire_id: str, request: Request) -> JSONResponse:
        since = runtimes.reloads(bonfire_id)  # before the meta is read: a reload after it leaves the text unread
        fire = await gate(bonfire_id)
        if isinstance(fire, JSONResponse):
            return fire
        parsed = parse_reply(await json_body(request))
        if isinstance(parsed, str):
            return reply(422, parsed)

        async def go() -> JSONResponse:
            return JSONResponse({"reply": await runtimes.changes_for(bonfire_id, fire, since).reply(parsed[0])})

        return await attempt("reply", bonfire_id, go)


__all__ = ["OFF", "register_changes", "shielded"]
