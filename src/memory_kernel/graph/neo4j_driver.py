"""The options a Neo4j driver that stays open between requests is opened with: ``mk serve``'s readers (the registry,
each warm bonfire, the runtime) and the runtime's writer.

A managed Neo4j (and any proxy in front of one) drops a connection that sat idle, without a word. The driver's pool
does not notice until the next query is sent on it, and that query fails ("Failed to read from defunct connection":
``SessionExpired`` on a routed address, ``ServiceUnavailable`` on a direct one) although the database is up; the one
after it gets a new connection and works. ``liveness_check_timeout`` makes the pool test a connection that sat idle
longer than that (one RESET round trip) before handing it out, and replace it when the test fails.
"""

from __future__ import annotations

from typing import Any, Final

#: seconds a pooled connection may sit idle before the pool tests it ahead of use
IDLE_CHECK_S: Final = 30.0

LONG_LIVED_DRIVER_OPTIONS: Final[dict[str, Any]] = {
    "connection_timeout": 5,  # a hung Neo4j answers a fast 503, not a stalled request
    "connection_acquisition_timeout": 10,
    "liveness_check_timeout": IDLE_CHECK_S,
}

__all__ = ["IDLE_CHECK_S", "LONG_LIVED_DRIVER_OPTIONS"]
