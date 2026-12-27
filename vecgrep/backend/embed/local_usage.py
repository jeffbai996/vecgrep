"""Private reported embedding-token receipts in the local collector format.

Two tables in one local database:

- `usage`: one row per HTTP attempt that reported its tokens. Other local
  tools write this table with positional inserts, so its six columns are
  fixed.
- `embed_route`: one row per bulk batch attempt: which endpoint role was
  asked (`primary` or `overflow`), `ok` once its answer validated or
  `fallback` when it did not, and a short reason code for a fallback
  (`refused`, `timeout`, `unreachable`, `error`, `http_<code>`,
  `bad_response`, `bad_vectors`). An overflow fallback sends the batch to the
  primary; a primary fallback sends it to per-chunk requests. A deployment
  maps the roles to its own host names.

Neither table stores a prompt, an answer, a URL or a host address.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

# Route rows are an operational trace, not an account; a fortnight covers any
# question about when bulk embedding last switched endpoints.
ROUTE_RETENTION_S = 14 * 86400
_WRITE_LOCK = threading.Lock()
_INITIALIZED: set[tuple[Path, int, int]] = set()


def _database() -> Path:
    target = Path(os.environ.get("LOCAL_LLM_USAGE_DB") or
                  "~/.local/state/local-inference/usage.sqlite3").expanduser()
    try:
        st = target.stat()
        if (target, st.st_dev, st.st_ino) in _INITIALIZED and (st.st_mode & 0o777) == 0o600:
            return target
    except OSError:
        pass
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    os.close(fd)
    os.chmod(target, 0o600)
    return target


def _ensure_initialized(db: sqlite3.Connection, target: Path) -> None:
    st = target.stat()
    key = (target, st.st_dev, st.st_ino)
    if key in _INITIALIZED:
        return
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA busy_timeout=5000")
    db.execute("CREATE TABLE IF NOT EXISTS usage ("
               "request_id TEXT PRIMARY KEY, at REAL NOT NULL, host TEXT NOT NULL,"
               " model TEXT NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS embed_route ("
               "at REAL NOT NULL, route TEXT NOT NULL, outcome TEXT NOT NULL,"
               " reason TEXT NOT NULL DEFAULT '', request_id TEXT)")
    db.execute("CREATE INDEX IF NOT EXISTS embed_route_at ON embed_route(at)")
    # Match the shared reader's binary exclusions exactly. A constant key
    # keeps eligible rows in rowid order without duplicating receipt fields.
    db.execute("CREATE INDEX IF NOT EXISTS usage_non_embedding ON usage ((1)) "
               "WHERE model IS NULL OR model COLLATE BINARY NOT IN ('bge-m3','bge-m3:batch4k')")
    _INITIALIZED.add(key)


def _write_usage(db: sqlite3.Connection, model: str, tin: int, tout: int) -> str:
    request_id = "vecgrep:" + uuid.uuid4().hex
    # Each HTTP attempt owns one receipt, and streamed deltas never become
    # estimated tokens.
    db.execute("INSERT INTO usage VALUES (?,?,?,?,?,?)",
               (request_id, time.time(), "vecgrep", model, tin, tout))
    return request_id


def _write_route(db: sqlite3.Connection, route: str, outcome: str, reason: str,
                 request_id: str | None) -> None:
    now = time.time()
    db.execute("INSERT INTO embed_route VALUES (?,?,?,?,?)",
               (now, route, outcome, reason, request_id))
    db.execute("DELETE FROM embed_route WHERE at < ?", (now - ROUTE_RETENTION_S,))


def _tokens(data: dict, model: str) -> tuple[str, int, int] | None:
    tin = data.get("prompt_eval_count")
    tout = 0
    if not isinstance(tin, int) or isinstance(tin, bool) or not 0 <= tin <= 2**63 - 1:
        return None
    actual_model = data.get("model") or model
    if not isinstance(actual_model, str) or not actual_model:
        return None
    return actual_model, tin, tout


def record(data: dict, *, model: str, route: str | None = None,
           outcome: str = "ok", reason: str = "") -> None:
    """Record reported tokens, and the route of a bulk batch when `route` is
    given. An answer without a valid token count records only the route."""
    counted = _tokens(data, model) if isinstance(data, dict) else None
    if counted is None and route is None:
        return
    try:
        with _WRITE_LOCK:
            target = _database()
            with contextlib.closing(sqlite3.connect(target, timeout=5.0)) as db, db:
                _ensure_initialized(db, target)
                request_id = _write_usage(db, *counted) if counted else None
                if route is not None:
                    _write_route(db, route, outcome, reason, request_id)
    except (OSError, sqlite3.Error):
        log.warning("Local token usage could not be recorded")


def record_route(*, route: str, outcome: str, reason: str = "") -> None:
    """Record a bulk batch attempt that reported no tokens."""
    record({}, model="", route=route, outcome=outcome, reason=reason)
