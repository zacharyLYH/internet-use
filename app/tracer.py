import json
import logging
import os
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

DEFAULT_TRACE_DB_PATH = Path("data/traces.sqlite3")
TRACE_DB_PATH = Path(os.getenv("TRACE_DB_PATH", str(DEFAULT_TRACE_DB_PATH)))

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class TraceEvent:
    event_type: str
    details: dict[str, Any]


def trace_event(event_type: str, **details: object) -> TraceEvent:
    return TraceEvent(event_type, dict(details))


def stage_event(stage: str, phase: str, **details: object) -> TraceEvent:
    return trace_event(f"{stage}.{phase}", **details)


def request_event(phase: str, **details: object) -> TraceEvent:
    return trace_event(f"request.{phase}", **details)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    event_type TEXT NOT NULL,
    details_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS trace_events_request_order
    ON trace_events (request_id, created_at, id);
CREATE INDEX IF NOT EXISTS trace_events_created_at
    ON trace_events (created_at);
"""


class TraceError(RuntimeError):
    """Raised when a trace event cannot be written."""


trace_lock = threading.Lock()
trace_connection: sqlite3.Connection | None = None


def init_tracer(db_path: str | Path | None = None) -> None:
    global trace_connection
    with trace_lock:
        if trace_connection is not None:
            return
        resolved_db_path = Path(db_path or TRACE_DB_PATH)
        resolved_db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(resolved_db_path), timeout=5.0, check_same_thread=False
        )
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.executescript(_SCHEMA)
        connection.commit()
        try:
            resolved_db_path.chmod(0o600)
        except OSError:
            logger.debug("trace database chmod failed", exc_info=True)
        trace_connection = connection


def close_tracer() -> None:
    global trace_connection
    with trace_lock:
        connection, trace_connection = trace_connection, None
    if connection is not None:
        connection.close()


def write_events(
    request_id: UUID | str, events: Sequence[TraceEvent]
) -> None:
    """Append events in one transaction, so a stage costs a single commit."""
    if not events:
        return
    event_rows = [
        (
            str(request_id),
            event.event_type,
            json.dumps(event.details, separators=(",", ":"), ensure_ascii=False),
        )
        for event in events
    ]
    with trace_lock:
        connection = _require_connection()
        try:
            connection.executemany(
                "INSERT INTO trace_events (request_id, event_type, details_json)"
                " VALUES (?, ?, ?)",
                event_rows,
            )
            connection.commit()
        except sqlite3.Error as exc:
            raise TraceError("trace write failed") from exc


def write_event(
    event_type: str,
    request_id: UUID | str,
    event_details: Mapping[str, Any],
) -> None:
    write_events(request_id, (TraceEvent(event_type, dict(event_details)),))


def _require_connection() -> sqlite3.Connection:
    if trace_connection is None:
        raise TraceError("tracer is not initialized")
    return trace_connection
