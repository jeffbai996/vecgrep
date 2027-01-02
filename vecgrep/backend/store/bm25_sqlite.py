"""BM25 keyword index in SQLite, as an alternative to the pickled sidecar.

The pickle backend keeps a whole corpus resident: ids, tokenised docs, and the
full payload dicts, loaded in one go and held until evicted. That is fine for a
small corpus and expensive for a large one — and the cost is dominated by the
part that is not the keyword index at all. Measured on a real 2,619-chunk
corpus: payloads 3.52 MB, docs 1.06 MB, ids 0.10 MB, by_source 0.02 MB. Three
quarters of the sidecar is payload, because payloads carry the surrounding
context text.

So moving only the scoring to FTS5 would save a fifth. This moves the whole
thing: rows live on disk, SQLite memory-maps what it needs, and a bounded
cache retains only numeric candidate windows across calls. FTS5 provides BM25
ranking natively, and the same tokeniser feeds it, so ranking semantics are
preserved rather than approximated.

Nothing here is enabled by default. The pickle store remains the shipped
backend until an equivalence run says this one ranks identically.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path
from typing import Any

from vecgrep.backend.store.bm25_store import (
    _required_coverage,
    coverage_config,
    query_tokens,
    tokenize,
)

logger = logging.getLogger(__name__)

# Keep WAL growth bounded without blocking readers. SQLite's default automatic
# checkpoint is also 1,000 pages, but spelling it out makes the contract
# inspectable and lets operators tune unusual filesystems. The byte limit is
# applied when a checkpoint can reset the WAL; a busy reader may defer the
# shrink, never the committed data.
WAL_AUTOCHECKPOINT_PAGES = max(
    1, int(os.environ.get("VECGREP_BM25_WAL_AUTOCHECKPOINT_PAGES", "1000"))
)
WAL_JOURNAL_SIZE_LIMIT_BYTES = max(
    0,
    int(os.environ.get("VECGREP_BM25_WAL_LIMIT_MB", "64")) * 1024 * 1024,
)
BM25_MMAP_SIZE_BYTES = max(
    0,
    int(os.environ.get("VECGREP_BM25_MMAP_MB", "256")) * 1024 * 1024,
)
_DISK_CACHE_SIZE_PRAGMA = -8000
_MEMORY_CACHE_SIZE_PRAGMA = -2000
_MAX_IDLE_READERS = 8

# FTS5 ranks with bm25(), which returns a NEGATIVE number where more negative
# is a better match. Every caller here expects "higher is better", the same
# contract the pickle store exposes, so scores are negated on the way out.
#
# Candidates are over-fetched before coverage filtering: `_coverage_factor`
# can drop a row entirely, so asking FTS5 for exactly top_k would return fewer
# than top_k after filtering. The multiplier is generous because the filter is
# cheap and a short result list is the failure we are avoiding.
_OVERFETCH = 8
_MIN_CANDIDATES = 200

# Bound both the number of windows across all corpora and the rows per window.
_MAX_WINDOWS = 128
_MAX_WINDOW_ROWS = 1024
_WindowKey = tuple[sqlite3.Connection, int, int, int, int, bytes]
# Ranked (score, position) pairs, saturation flag, and unranked probe positions.
_Window = tuple[tuple[tuple[float, int], ...], bool, tuple[int, ...]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    pos       INTEGER PRIMARY KEY,
    cid       TEXT NOT NULL,
    source_id TEXT NOT NULL DEFAULT '',
    tokens    TEXT NOT NULL,
    payload   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source_id);
CREATE INDEX IF NOT EXISTS chunks_cid ON chunks(cid);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(tokens, content='chunks', content_rowid='pos', tokenize='unicode61');
"""

_META_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks_meta (
    pos           INTEGER PRIMARY KEY,
    source_id     TEXT NOT NULL DEFAULT '',
    doc_timestamp REAL,
    is_active     INTEGER NOT NULL DEFAULT 1,
    has_expiry    INTEGER NOT NULL DEFAULT 0,
    meta_json     TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS chunks_meta_source ON chunks_meta(source_id);
CREATE INDEX IF NOT EXISTS chunks_meta_ts ON chunks_meta(doc_timestamp);
CREATE INDEX IF NOT EXISTS chunks_meta_inactive ON chunks_meta(pos) WHERE is_active = 0;
CREATE INDEX IF NOT EXISTS chunks_meta_expiry ON chunks_meta(pos) WHERE has_expiry = 1;
"""
_META_COLS = frozenset({"pos", "source_id", "doc_timestamp", "is_active", "has_expiry", "meta_json"})
_SAFE_META_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")
_INT_LITERAL_RE = re.compile(r"^-?(?:0|[1-9]\d*)$")
_FLOAT_LIKE_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_SECONDS_IN_DAY = 86400.0
# All Unicode code points where str.isspace() is True, keeping SQLite TRIM()
# in exact parity with Python str.strip().
_SQL_UNICODE_WS = (
    "char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,"
    "8196,8197,8198,8199,8200,8201,8202,8232,8233,8239,8287,12288)"
)
# Matches any Unicode whitespace other than ASCII space (' '), keeping the
# padded-space token match in exact parity with Python str.split().
_NON_SPACE_WS_RE = re.compile(r"[^\S ]")
_VERSIONS_SQL = (
    "SELECT (SELECT * FROM pragma_data_version), "
    "(SELECT * FROM pragma_schema_version)"
)
# Reading chunk_total alongside the pragmas inside BEGIN pins SQLite's WAL read
# snapshot before any candidate-window cache lookup or payload hydration runs.
_SNAP_VERSIONS_SQL = (
    "SELECT (SELECT n FROM chunk_total), "
    "(SELECT * FROM pragma_data_version), "
    "(SELECT * FROM pragma_schema_version)"
)


@lru_cache(maxsize=256)
def _batch_insert_sql(n: int) -> tuple[str, str, str]:
    return (
        "INSERT INTO chunks(pos, cid, source_id, tokens, payload) VALUES "
        + ",".join(["(?,?,?,?,?)"] * n),
        "INSERT INTO chunks_meta(pos, source_id, doc_timestamp, is_active, has_expiry, meta_json) VALUES "
        + ",".join(["(?,?,?,?,?,?)"] * n),
        "INSERT INTO chunks_fts(rowid, tokens) VALUES "
        + ",".join(["(?,?)"] * n),
    )


@lru_cache(maxsize=512)
def _qmarks(n: int) -> str:
    return ",".join("?" * n)


def _json_set_expr(val: Any) -> tuple[str, tuple[Any, ...]]:
    """Return a SQL expression and bind params for json_set preserving JSON types."""
    if val is None:
        return "NULL", ()
    if isinstance(val, bool):
        return ("json('true')" if val else "json('false')"), ()
    if isinstance(val, int):
        return "?", (val,)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"unsupported non-finite float metadata value: {val!r}")
        return "?", (val,)
    if isinstance(val, str):
        return "?", (val,)
    if isinstance(val, (list, dict)):
        return "json(?)", (json.dumps(val, allow_nan=False),)
    raise ValueError(f"unsupported metadata patch value type: {type(val).__name__}")


def _fts_query(q_tokens: list[str]) -> str:
    """An FTS5 MATCH expression that ORs the query tokens.

    FTS5 defaults to AND between bare terms; BM25Okapi scores a document that
    contains ANY query term, so the two only agree if the OR is explicit. Each
    token is double-quoted so a token that happens to collide with FTS5 syntax
    (NEAR, OR, a bare digit run) is treated as a literal.
    """
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in q_tokens)


def _fts_and_query(q_tokens: list[str]) -> str:
    """An FTS5 MATCH expression that ANDs distinct query tokens."""
    unique = list(dict.fromkeys(q_tokens))
    return " AND ".join('"' + t.replace('"', '""') + '"' for t in unique)


def _without_source_text(payload: dict) -> dict:
    if "source_text" not in payload:
        return payload
    return {k: v for k, v in payload.items() if k != "source_text"}


def _coerce_doc_timestamp(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        try:
            f = float(stripped)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _extract_meta_fields(clean_payload: dict) -> tuple[float | None, int, int, str]:
    doc_ts = _coerce_doc_timestamp(clean_payload.get("doc_timestamp"))
    meta = clean_payload.get("metadata")
    if isinstance(meta, dict) and meta:
        is_active = 0 if ("status" in meta and str(meta["status"]) != "active") else 1
        expires_val = meta.get("expires_at")
        has_expiry = 1 if (expires_val is not None and expires_val != "") else 0
        meta_json = json.dumps(meta, separators=(",", ":"))
    else:
        is_active = 1
        has_expiry = 0
        meta_json = "{}"
    return doc_ts, is_active, has_expiry, meta_json


def _coerce_filter_timestamp(val: Any, *, now: float | None = None) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return None
        from vecgrep.backend.service import _parse_filter_time

        return _parse_filter_time(stripped, now=now)
    return None


def _meta_sql_clause(
    key: str,
    value: str,
    *,
    negated: bool,
    use_meta_table: bool = False,
) -> tuple[str, list[Any]] | None:
    """Translate `meta.KEY=VALUE` into an exact SQL predicate (never NULL)."""
    if not _SAFE_META_KEY_RE.match(key):
        return None
    if use_meta_table:
        col = "m.meta_json"
        path = f"$.{key}"
    else:
        col = "c.payload"
        path = f"$.metadata.{key}"
    jt = f"json_type({col}, '{path}')"
    je = f"json_extract({col}, '{path}')"
    params: list[Any] = []
    if value == "":
        pos_expr = f"(CASE WHEN {jt} IS NULL THEN 1 WHEN {jt} = 'text' AND {je} = '' THEN 1 ELSE 0 END)"
    elif value == "None":
        pos_expr = f"(CASE WHEN {jt} = 'null' THEN 1 WHEN {jt} = 'text' AND {je} = 'None' THEN 1 ELSE 0 END)"
    elif value == "True":
        pos_expr = f"(CASE WHEN {jt} = 'true' THEN 1 WHEN {jt} = 'text' AND {je} = 'True' THEN 1 ELSE 0 END)"
    elif value == "False":
        pos_expr = f"(CASE WHEN {jt} = 'false' THEN 1 WHEN {jt} = 'text' AND {je} = 'False' THEN 1 ELSE 0 END)"
    elif _INT_LITERAL_RE.match(value):
        pos_expr = (
            f"(CASE WHEN {jt} = 'text' AND {je} = ? THEN 1 "
            f"WHEN {jt} = 'integer' AND {je} = ? THEN 1 ELSE 0 END)"
        )
        params.extend([value, int(value)])
    elif value.startswith(("[", "{")) or _FLOAT_LIKE_RE.match(value):
        return None
    else:
        # In SQLite, non-text JSON values (NULL, 0, 1, int, real) never equal a
        # non-numeric text literal under `=`, so json_extract alone is exact.
        params.append(value)
        if negated:
            return f"(COALESCE({je} = ?, 0) = 0)", params
        return f"({je} = ?)", params
    return (f"({pos_expr} = 0)" if negated else f"({pos_expr} = 1)"), params


def _compile_sql_filter_clauses(
    source_ids: set[str] | list[str] | None = None,
    filter_clauses: list[Any] | None = None,
    clauses_list: list[Any] | None = None,
    *,
    default_active: bool = False,
    now: float | None = None,
    use_meta_table: bool = False,
    skip_default_active: bool = False,
    **kwargs: Any,
) -> tuple[list[str], list[Any], bool]:
    """Build SQL filter clauses and return `(clauses, params, all_pushed)`.

    `all_pushed` is True only when every clause in `filter_clauses` was
    translated with 100% exact fidelity (so no Python post-filter is needed for
    those clauses).
    """
    alias = "m" if use_meta_table else "c"
    ts_expr = (
        "m.doc_timestamp"
        if use_meta_table
        else "CAST(json_extract(c.payload, '$.doc_timestamp') AS REAL)"
    )
    ts_null_expr = (
        "m.doc_timestamp"
        if use_meta_table
        else "json_extract(c.payload, '$.doc_timestamp')"
    )
    clauses: list[str] = []
    params: list[Any] = []
    all_pushed = True
    if (
        source_ids is not None
        and not isinstance(source_ids, (set, frozenset))
        and isinstance(source_ids, list)
        and source_ids
        and not isinstance(source_ids[0], str)
        and hasattr(source_ids[0], "negated")
    ):
        filter_clauses = source_ids
        source_ids = None

    if source_ids is not None and len(source_ids) <= 200:
        sorted_ids = sorted(source_ids)
        if sorted_ids:
            placeholders = ",".join("?" for _ in sorted_ids)
            clauses.append(f"{alias}.source_id IN ({placeholders})")
            params.extend(sorted_ids)
        else:
            clauses.append("0 = 1")
    elif source_ids:
        clauses.append(f"{alias}.source_id IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(sorted(source_ids)))

    actual_filter_clauses = filter_clauses or clauses_list or kwargs.get("clauses")
    if actual_filter_clauses:
        for clause in actual_filter_clauses:
            if isinstance(clause, str):
                if default_active and clause == "meta.status=active":
                    if not skip_default_active:
                        if use_meta_table:
                            clauses.append("m.is_active = 1")
                        else:
                            clauses.append(
                                "(json_type(c.payload, '$.metadata.status') IS NULL "
                                "OR (json_type(c.payload, '$.metadata.status') = 'text' "
                                "AND json_extract(c.payload, '$.metadata.status') = 'active'))"
                            )
                    continue
                if ":" not in clause and "=" not in clause:
                    continue
                negated = clause.startswith("-")
                raw = clause[1:] if negated else clause
                if raw.startswith("meta."):
                    kv = raw[len("meta."):]
                    if "=" not in kv:
                        continue
                    key, val = kv.split("=", 1)
                    meta_sql = _meta_sql_clause(
                        key, val, negated=negated, use_meta_table=use_meta_table
                    )
                    if meta_sql is not None:
                        clauses.append(meta_sql[0])
                        params.extend(meta_sql[1])
                    else:
                        all_pushed = False
                    continue
                kind, sep, val = raw.partition(":")
                if not sep:
                    all_pushed = False
                    continue
            else:
                negated = getattr(clause, "negated", False)
                kind = getattr(clause, "kind", getattr(clause, "name", getattr(clause, "field", getattr(clause, "key", ""))))
                val = getattr(clause, "value", None)

            if kind in ("source", "source_path"):
                # Handled via `source_ids` when resolved; only mark pushed if source_ids was provided.
                if source_ids is None:
                    all_pushed = False
            elif kind == "corpus":
                # Handled at corpus-selection time in service.py.
                pass
            elif kind in ("after", "doc_timestamp_after", "before", "doc_timestamp_before"):
                ts = _coerce_filter_timestamp(val, now=now)
                if ts is None:
                    clauses.append("0 = 1")
                elif negated:
                    if kind in ("after", "doc_timestamp_after"):
                        clauses.append(f"({ts_null_expr} IS NULL OR {ts_expr} < ?)")
                        params.append(ts)
                    else:
                        clauses.append(f"({ts_null_expr} IS NULL OR {ts_expr} >= ?)")
                        params.append(ts)
                else:
                    if kind in ("after", "doc_timestamp_after"):
                        clauses.append(f"({ts_null_expr} IS NOT NULL AND {ts_expr} >= ?)")
                        params.append(ts)
                    else:
                        clauses.append(f"({ts_null_expr} IS NOT NULL AND {ts_expr} < ?)")
                        params.append(ts)
            elif kind == "date":
                from vecgrep.backend.service import _parse_filter_time

                day_start = (
                    _parse_filter_time(val.strip(), now=now)
                    if isinstance(val, str)
                    else None
                )
                if day_start is None:
                    clauses.append("0 = 1")
                elif negated:
                    clauses.append(
                        f"({ts_null_expr} IS NULL OR {ts_expr} < ? OR {ts_expr} >= ?)"
                    )
                    params.extend([day_start, day_start + _SECONDS_IN_DAY])
                else:
                    clauses.append(
                        f"({ts_null_expr} IS NOT NULL AND {ts_expr} >= ? AND {ts_expr} < ?)"
                    )
                    params.extend([day_start, day_start + _SECONDS_IN_DAY])
            elif kind == "channel" and isinstance(val, str):
                want = val.strip()
                if want and want not in ("None", "True", "False"):
                    col = "m.meta_json" if use_meta_table else "c.payload"
                    path = "$.channel" if use_meta_table else "$.metadata.channel"
                    jt = f"json_type({col}, '{path}')"
                    je = f"json_extract({col}, '{path}')"
                    if _INT_LITERAL_RE.match(want):
                        pos_expr = (
                            f"(CASE WHEN {jt} = 'text' "
                            f"AND TRIM(TRIM({je}, {_SQL_UNICODE_WS}), '\"''') = ? THEN 1 "
                            f"WHEN {jt} = 'integer' AND {je} = ? THEN 1 ELSE 0 END)"
                        )
                        clauses.append(f"({pos_expr} = 0)" if negated else f"({pos_expr} = 1)")
                        params.extend([want, int(want)])
                    elif _FLOAT_LIKE_RE.match(want):
                        all_pushed = False
                    else:
                        pos_expr = (
                            f"(CASE WHEN {jt} = 'text' "
                            f"AND TRIM(TRIM({je}, {_SQL_UNICODE_WS}), '\"''') = ? "
                            "THEN 1 ELSE 0 END)"
                        )
                        clauses.append(f"({pos_expr} = 0)" if negated else f"({pos_expr} = 1)")
                        params.append(want)
                else:
                    all_pushed = False
            else:
                all_pushed = False

    return clauses, params, all_pushed


class BM25SqliteStore:
    """The BM25Store interface, backed by one SQLite file per corpus."""

    def __init__(self, root: Path | None) -> None:
        # root=None mirrors the pickle store's ephemeral mode: an in-memory
        # database per corpus, discarded with the process.
        self.root = root
        self._conns: dict[str, sqlite3.Connection] = {}
        self._corpus_locks: dict[str, threading.RLock] = {}
        # (corpus, id(conn)) -> (disk_version, write_epoch, count, has_inactive, has_expiry)
        self._counts: dict[
            tuple[str, int],
            tuple[tuple[int, int, int, int, int, int] | None, int, int, bool, bool],
        ] = {}
        self._lock = threading.RLock()
        self._pool_cond = threading.Condition(self._lock)
        self._bulk: set[str] = set()
        self._bulk_owner: dict[str, int] = {}
        self._tx_owner: dict[str, int] = {}
        self._initialized: set[str] = set()
        self._readers_idle: dict[str, list[sqlite3.Connection]] = {}
        self._readers_in_use: dict[str, set[sqlite3.Connection]] = {}
        self._opening_readers: dict[str, int] = {}
        self._thread_readers: dict[tuple[str, int], list[sqlite3.Connection]] = {}
        self._active_udfs: dict[int, Callable[[str], int]] = {}
        self._closing_corpora: set[str] = set()
        self._close_epoch: dict[str, int] = {}
        self._write_epoch: dict[str, int] = {}
        self._windows: OrderedDict[_WindowKey, _Window] = OrderedDict()

    # ── connections ───────────────────────────────────────────────────────
    def _path(self, corpus: str) -> Path | None:
        return None if self.root is None else self.root / f"{corpus}.db"

    def _corpus_lock(self, corpus: str) -> threading.RLock:
        with self._lock:
            lock = self._corpus_locks.get(corpus)
            if lock is None:
                lock = threading.RLock()
                self._corpus_locks[corpus] = lock
            return lock

    def _clear_corpus_counts_locked(self, corpus: str) -> None:
        for key in [k for k in self._counts if k[0] == corpus]:
            del self._counts[key]

    def _purge_conn_windows_locked(self, conns: Iterable[sqlite3.Connection]) -> None:
        conn_ids = {id(c) for c in conns}
        if not conn_ids:
            return
        for key in [k for k in self._windows if id(k[0]) in conn_ids]:
            del self._windows[key]

    def _bump_write_epoch(self, corpus: str, *, in_flight: bool) -> None:
        with self._lock:
            cur = self._write_epoch.get(corpus, 0)
            if in_flight:
                self._write_epoch[corpus] = cur + 1 if (cur & 1) == 0 else cur
            else:
                self._write_epoch[corpus] = cur + 1 if (cur & 1) == 1 else cur + 2
            self._clear_corpus_counts_locked(corpus)

    def _open_reader(self, corpus: str) -> sqlite3.Connection:
        p = self._path(corpus)
        assert p is not None
        uri = f"{p.resolve().as_uri()}?mode=ro"
        c = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            c.execute("PRAGMA query_only=ON")
            c.execute("PRAGMA busy_timeout=10000")
            c.execute(f"PRAGMA mmap_size={BM25_MMAP_SIZE_BYTES}")
            c.execute(f"PRAGMA cache_size={_DISK_CACHE_SIZE_PRAGMA}")
            c.execute("PRAGMA temp_store=MEMORY")
        except BaseException:
            c.close()
            raise
        return c

    def _ensure_initialized_for_read(self, corpus: str) -> bool:
        with self._lock:
            if corpus in self._initialized and corpus not in self._closing_corpora:
                return True
        with self._corpus_lock(corpus):
            if not self.exists(corpus):
                return False
            self._conn(corpus)
            return True

    def _finish_opening_reader(
        self, corpus: str, conn_to_close: sqlite3.Connection | None
    ) -> None:
        if conn_to_close is not None:
            try:
                conn_to_close.close()
            except sqlite3.Error:
                pass
        with self._lock:
            remaining = self._opening_readers.get(corpus, 0) - 1
            if remaining > 0:
                self._opening_readers[corpus] = remaining
            else:
                self._opening_readers.pop(corpus, None)
            if (
                corpus in self._closing_corpora
                and not self._readers_in_use.get(corpus)
                and not self._opening_readers.get(corpus)
            ):
                self._pool_cond.notify_all()

    @contextmanager
    def _read_conn(self, corpus: str) -> Iterator[tuple[sqlite3.Connection | None, bool]]:
        """Yield `(conn, is_reader)` for concurrent read-only WAL access.

        Disk-backed corpora check out a dedicated `mode=ro` WAL connection from
        a bounded pool so concurrent searches and lookups overlap without
        contending on `_corpus_lock`, including while another thread holds an
        uncommitted `bulk()` write transaction. Only the thread owning an active
        write transaction (or an untracked raw transaction on the writer handle,
        or an `:memory:` store) uses the writer connection under `_corpus_lock`.
        Returns `(None, False)` if a disk-backed corpus does not exist or was
        concurrently dropped, never resurrecting a deleted `.db` file.
        """
        if self.root is None:
            with self._corpus_lock(corpus):
                yield self._conn(corpus), False
            return

        tid = threading.get_ident()
        with self._lock:
            borrowed = self._thread_readers.get((corpus, tid))
            if borrowed:
                # Re-entrant read on a thread that already holds a reader borrow
                # for this corpus (e.g. a payload_filter callback). Reusing the
                # borrowed handle avoids AB-BA deadlock if close() is draining.
                reuse_conn = borrowed[-1]
            else:
                reuse_conn = None
        if reuse_conn is not None:
            yield reuse_conn, True
            return

        if not self._ensure_initialized_for_read(corpus):
            yield None, False
            return

        conn: sqlite3.Connection | None = None
        close_epoch = 0
        use_writer = False
        opening_registered = False
        with self._lock:
            writer = self._conns.get(corpus)
            owner = self._bulk_owner.get(corpus) or self._tx_owner.get(corpus)
            writer_owned_by_me = owner == tid
            writer_tx_untracked = owner is None and writer is not None and writer.in_transaction
            if (
                writer_owned_by_me
                or writer_tx_untracked
                or corpus in self._closing_corpora
                or corpus not in self._initialized
                or writer is None
            ):
                use_writer = True
            else:
                close_epoch = self._close_epoch.get(corpus, 0)
                idle = self._readers_idle.get(corpus)
                if idle:
                    conn = idle.pop()
                    self._readers_in_use.setdefault(corpus, set()).add(conn)
                    self._thread_readers.setdefault((corpus, tid), []).append(conn)
                else:
                    self._opening_readers[corpus] = self._opening_readers.get(corpus, 0) + 1
                    opening_registered = True

        if use_writer:
            with self._corpus_lock(corpus):
                if not self.exists(corpus):
                    yield None, False
                    return
                yield self._conn(corpus), False
            return

        if conn is None:
            assert opening_registered
            new_conn: sqlite3.Connection | None = None
            try:
                new_conn = self._open_reader(corpus)
            except sqlite3.Error:
                self._finish_opening_reader(corpus, None)
                with self._corpus_lock(corpus):
                    if not self.exists(corpus):
                        yield None, False
                        return
                    yield self._conn(corpus), False
                return
            except BaseException:
                self._finish_opening_reader(corpus, new_conn)
                raise

            with self._lock:
                writer = self._conns.get(corpus)
                owner = self._bulk_owner.get(corpus) or self._tx_owner.get(corpus)
                writer_owned_by_me = owner == tid
                writer_tx_untracked = owner is None and writer is not None and writer.in_transaction
                if (
                    writer_owned_by_me
                    or writer_tx_untracked
                    or corpus in self._closing_corpora
                    or corpus not in self._initialized
                    or self._close_epoch.get(corpus, 0) != close_epoch
                ):
                    use_writer = True
                else:
                    conn = new_conn
                    self._readers_in_use.setdefault(corpus, set()).add(conn)
                    self._thread_readers.setdefault((corpus, tid), []).append(conn)
                    remaining = self._opening_readers.get(corpus, 0) - 1
                    if remaining > 0:
                        self._opening_readers[corpus] = remaining
                    else:
                        self._opening_readers.pop(corpus, None)
            if use_writer:
                self._finish_opening_reader(corpus, new_conn)
                with self._corpus_lock(corpus):
                    if not self.exists(corpus):
                        yield None, False
                        return
                    yield self._conn(corpus), False
                return

        assert conn is not None
        try:
            yield conn, True
        finally:
            if conn.in_transaction:
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
            discard = False
            with self._lock:
                stack = self._thread_readers.get((corpus, tid))
                if stack:
                    if stack[-1] is conn:
                        stack.pop()
                    elif conn in stack:
                        stack.remove(conn)
                    if not stack:
                        self._thread_readers.pop((corpus, tid), None)
                if (
                    corpus in self._closing_corpora
                    or corpus not in self._initialized
                    or self._close_epoch.get(corpus, 0) != close_epoch
                ):
                    discard = True
                else:
                    in_use = self._readers_in_use.get(corpus)
                    if in_use is not None:
                        in_use.discard(conn)
                    idle = self._readers_idle.setdefault(corpus, [])
                    if len(idle) < _MAX_IDLE_READERS:
                        idle.append(conn)
                    else:
                        discard = True
                        self._purge_conn_windows_locked((conn,))
                        self._counts.pop((corpus, id(conn)), None)
            if discard:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                with self._lock:
                    in_use = self._readers_in_use.get(corpus)
                    if in_use is not None:
                        in_use.discard(conn)
                    self._purge_conn_windows_locked((conn,))
                    self._counts.pop((corpus, id(conn)), None)
                    if (
                        corpus in self._closing_corpora
                        and not self._readers_in_use.get(corpus)
                        and not self._opening_readers.get(corpus)
                    ):
                        self._pool_cond.notify_all()

    def _disk_version(
        self,
        corpus: str,
        conn: sqlite3.Connection | None = None,
        *,
        data_ver: int | None = None,
    ) -> tuple[int, int, int, int, int, int] | None:
        p = self._path(corpus)
        if p is None:
            return None
        db_str = str(p)
        try:
            st = os.stat(db_str)
            try:
                wst = os.stat(f"{db_str}-wal")
                wal_mtime, wal_size = wst.st_mtime_ns, wst.st_size
            except OSError:
                wal_mtime, wal_size = 0, 0
            if data_ver is None:
                c = conn or self._conns.get(corpus)
                data_ver = (
                    int(c.execute("PRAGMA data_version").fetchone()[0])
                    if c is not None
                    else 0
                )
            return (st.st_ino, st.st_mtime_ns, st.st_size, wal_mtime, wal_size, data_ver)
        except OSError:
            return None

    def _conn(self, corpus: str) -> sqlite3.Connection:
        with self._lock:
            c = self._conns.get(corpus)
            if c is not None:
                return c
            p = self._path(corpus)
            if p is None:
                c = sqlite3.connect(":memory:", check_same_thread=False)
                cache_size = _MEMORY_CACHE_SIZE_PRAGMA
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                c = sqlite3.connect(str(p), check_same_thread=False)
                c.execute("PRAGMA journal_mode=WAL")
                c.execute("PRAGMA synchronous=NORMAL")
                c.execute(f"PRAGMA wal_autocheckpoint={WAL_AUTOCHECKPOINT_PAGES}")
                c.execute(f"PRAGMA journal_size_limit={WAL_JOURNAL_SIZE_LIMIT_BYTES}")
                c.execute(f"PRAGMA mmap_size={BM25_MMAP_SIZE_BYTES}")
                cache_size = _DISK_CACHE_SIZE_PRAGMA
            c.execute("PRAGMA busy_timeout=10000")
            # Keep SQLite's own page cache modest (8 MB on disk-backed DBs,
            # 2 MB for in-memory) so OS page cache via mmap carries the bulk.
            c.execute(f"PRAGMA cache_size={cache_size}")
            c.execute("PRAGMA temp_store=MEMORY")
            c.executescript(_SCHEMA)
            self._ensure_meta_table(c)
            self._ensure_chunk_count(c)
            c.commit()
            self._conns[corpus] = c
            self._initialized.add(corpus)
            return c

    @staticmethod
    def _ensure_chunk_count(conn: sqlite3.Connection) -> None:
        """Seed once, atomically with the triggers used even by older writers."""
        def ready() -> bool:
            objects = conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE name IN "
                "('chunk_total','chunk_inserted','chunk_deleted','chunk_conflict')"
            ).fetchone()[0]
            return objects == 4 and conn.execute("SELECT 1 FROM chunk_total").fetchone() is not None

        if ready():
            return
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if ready():
                return
            conn.execute("CREATE TABLE IF NOT EXISTS chunk_total (id INTEGER PRIMARY KEY CHECK(id=1), n INTEGER NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO chunk_total SELECT 1, count(*) FROM chunks")
            conn.execute("CREATE TRIGGER IF NOT EXISTS chunk_inserted AFTER INSERT ON chunks "
                         "BEGIN UPDATE chunk_total SET n=n+1; END")
            conn.execute("CREATE TRIGGER IF NOT EXISTS chunk_deleted AFTER DELETE ON chunks "
                         "BEGIN UPDATE chunk_total SET n=n-1; END")
            # Store writes delete then insert. A raw INSERT OR REPLACE can
            # silently skip DELETE triggers. Fall back to counting until reopen.
            conn.execute("CREATE TRIGGER IF NOT EXISTS chunk_conflict BEFORE INSERT ON chunks "
                         "WHEN EXISTS(SELECT 1 FROM chunks WHERE pos=NEW.pos) "
                         "BEGIN DELETE FROM chunk_total; END")

    def _ensure_meta_table(self, conn: sqlite3.Connection) -> None:
        """Atomically create and backfill compact `chunks_meta` side-table."""
        cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks_meta)")}
        if cols == _META_COLS:
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks_meta)")}
            if cols != _META_COLS:
                if cols:
                    conn.execute("DROP TABLE chunks_meta")
                for stmt in _META_SCHEMA.strip().split(";"):
                    stmt = stmt.strip()
                    if stmt:
                        conn.execute(stmt)
                meta_rows: list[tuple[int, str, float | None, int, int, str]] = []
                for pos, source_id, raw_payload in conn.execute(
                    "SELECT pos, source_id, payload FROM chunks ORDER BY pos"
                ):
                    try:
                        pl = json.loads(raw_payload)
                    except (ValueError, TypeError):
                        pl = {}
                    doc_ts, is_active, has_expiry, meta_json = _extract_meta_fields(
                        pl if isinstance(pl, dict) else {}
                    )
                    meta_rows.append((int(pos), str(source_id or ""), doc_ts, is_active, has_expiry, meta_json))
                    if len(meta_rows) >= 512:
                        conn.executemany(
                            "INSERT INTO chunks_meta(pos, source_id, doc_timestamp, is_active, has_expiry, meta_json) "
                            "VALUES (?,?,?,?,?,?)",
                            meta_rows,
                        )
                        meta_rows.clear()
                if meta_rows:
                    conn.executemany(
                        "INSERT INTO chunks_meta(pos, source_id, doc_timestamp, is_active, has_expiry, meta_json) "
                        "VALUES (?,?,?,?,?,?)",
                        meta_rows,
                    )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _checkpoint(self, corpus: str, conn: sqlite3.Connection) -> tuple[int, int, int] | None:
        """Best-effort passive checkpoint after a potentially large mutation.

        PASSIVE never waits for readers, so searches keep their existing
        latency and snapshot semantics. If a reader pins old WAL frames, a
        later mutation or clean connection close gets another chance.
        """
        try:
            row = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        except sqlite3.Error as exc:
            logger.warning("BM25 WAL checkpoint deferred for %s: %s", corpus, exc)
            return None
        if row is None:
            return None
        busy, log_frames, checkpointed = (int(row[0]), int(row[1]), int(row[2]))
        if busy:
            logger.info(
                "BM25 WAL checkpoint busy for %s frames=%d checkpointed=%d",
                corpus,
                log_frames,
                checkpointed,
            )
        self._truncate_oversized_wal(corpus, conn)
        return busy, log_frames, checkpointed

    def _truncate_oversized_wal(self, corpus: str, conn: sqlite3.Connection) -> None:
        """Reclaim a WAL that outgrew its limit and would otherwise stay big.

        journal_size_limit only truncates when a checkpoint RESETS the log. A
        bulk index whose writer then goes quiet leaves the full-sized WAL on
        disk indefinitely — repos.db-wal reached 239 MB, larger than its
        database, exactly this way (2026-09-08). PASSIVE checkpoints never
        reset past a reader, so escalate to TRUNCATE, but with a short busy
        timeout: a pinning reader defers the shrink (a later mutation retries)
        rather than stalling the mutation path behind it.
        """
        limit = WAL_JOURNAL_SIZE_LIMIT_BYTES
        path = self._path(corpus)
        if path is None or limit <= 0:
            return
        wal = Path(f"{path}-wal")
        try:
            if not wal.exists() or wal.stat().st_size <= limit:
                return
        except OSError:
            return
        conn.execute("PRAGMA busy_timeout=100")
        try:
            row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        except sqlite3.Error as exc:
            logger.warning("BM25 WAL truncate deferred for %s: %s", corpus, exc)
            return
        finally:
            conn.execute("PRAGMA busy_timeout=10000")
        if row is not None and int(row[0]):
            logger.info(
                "BM25 WAL truncate deferred for %s: reader pins the log", corpus
            )
        else:
            logger.info("BM25 WAL truncated for %s", corpus)

    def _close_locked(self, corpus: str) -> None:
        """Close writer and drain all pooled/active/opening readers.

        Caller MUST hold `self._corpus_lock(corpus)`.
        """
        to_close: list[sqlite3.Connection] = []
        with self._lock:
            self._closing_corpora.add(corpus)
            self._close_epoch[corpus] = self._close_epoch.get(corpus, 0) + 1
            to_close.extend(self._readers_idle.pop(corpus, []))
            c = self._conns.pop(corpus, None)
            if c is not None:
                to_close.append(c)
            self._initialized.discard(corpus)
            self._clear_corpus_counts_locked(corpus)
            self._purge_conn_windows_locked(to_close)
            while self._readers_in_use.get(corpus) or self._opening_readers.get(corpus):
                self._pool_cond.wait(timeout=0.05)
            self._readers_in_use.pop(corpus, None)
            self._opening_readers.pop(corpus, None)
            self._closing_corpora.discard(corpus)
        for conn in to_close:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def close(self, corpus: str) -> None:
        with self._corpus_lock(corpus):
            self._close_locked(corpus)

    def close_all(self) -> None:
        with self._lock:
            names = list(
                set(self._conns)
                | set(self._readers_idle)
                | set(self._readers_in_use)
                | set(self._opening_readers)
                | set(self._initialized)
            )
        for n in names:
            self.close(n)

    # `evict` exists so callers written against the pickle store keep working.
    # Closing the handle also releases its candidate windows.
    evict = close

    def dirty_corpora(self) -> list[str]:
        """SQLite transactions need no external crash-recovery marker."""
        return []

    def clear_dirty(self, corpus: str) -> None:
        """Compatibility no-op for the pickle store's marker protocol."""

    @contextmanager
    def bulk(self, corpus: str, *, checkpoint: bool = True):
        """Commit a multi-source update once, or roll it back as a unit."""
        with self._corpus_lock(corpus):
            conn = self._conn(corpus)
            if corpus in self._bulk:
                # A caller can catch a failed nested write and continue the
                # outer transaction. Discard all three tables' partial changes.
                conn.execute("SAVEPOINT bm25_batch")
                try:
                    yield
                except BaseException:
                    try:
                        conn.execute("ROLLBACK TO bm25_batch")
                        conn.execute("RELEASE bm25_batch")
                    except sqlite3.Error:
                        pass
                    with self._lock:
                        self._clear_corpus_counts_locked(corpus)
                    raise
                conn.execute("RELEASE bm25_batch")
                return
            with self._lock:
                self._bulk.add(corpus)
                self._bulk_owner[corpus] = threading.get_ident()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield
                self._bump_write_epoch(corpus, in_flight=True)
                conn.commit()
                self._bump_write_epoch(corpus, in_flight=False)
                if checkpoint:
                    self._checkpoint(corpus, conn)
            except BaseException:
                conn.rollback()
                self._bump_write_epoch(corpus, in_flight=False)
                raise
            finally:
                with self._lock:
                    self._bulk.discard(corpus)
                    self._bulk_owner.pop(corpus, None)

    # ── reads ─────────────────────────────────────────────────────────────
    def exists(self, corpus: str) -> bool:
        p = self._path(corpus)
        return corpus in self._conns if p is None else p.exists()

    def _corpus_stats_locked(
        self,
        corpus: str,
        conn: sqlite3.Connection,
        *,
        data_ver: int | None = None,
        in_read_snapshot: bool = False,
        write_epoch: int | None = None,
    ) -> tuple[int, bool, bool]:
        if write_epoch is None:
            with self._lock:
                write_epoch = self._write_epoch.get(corpus, 0)
        ver = self._disk_version(corpus, conn, data_ver=data_ver)
        cache_key = (corpus, id(conn))
        if (write_epoch & 1) == 0:
            with self._lock:
                cached = self._counts.get(cache_key)
                cur_epoch = self._write_epoch.get(corpus, 0)
            if (
                cached is not None
                and cur_epoch == write_epoch
                and cached[1] == write_epoch
                and (ver is None or cached[0] == ver)
                and (ver is not None or self._path(corpus) is None)
            ):
                # In-memory (:memory:) DBs have ver=None and are only mutated via this store,
                # which invalidates self._counts on every write.
                return cached[2], cached[3], cached[4]
        # All three values must describe the same snapshot. Never tag an old
        # observation with a newer writer's data_version.
        total, inactive, expiry = conn.execute(
            "SELECT (SELECT n FROM chunk_total), "
            "EXISTS(SELECT 1 FROM chunks_meta WHERE is_active = 0), "
            "EXISTS(SELECT 1 FROM chunks_meta WHERE has_expiry = 1)"
        ).fetchone()
        n = int(total if total is not None else conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        has_inactive, has_expiry = bool(inactive), bool(expiry)
        if (
            (write_epoch & 1) == 0
            and (in_read_snapshot or not conn.in_transaction)
            and ver == self._disk_version(corpus, conn)
        ):
            with self._lock:
                if self._write_epoch.get(corpus, 0) == write_epoch:
                    self._counts[cache_key] = (ver, write_epoch, n, has_inactive, has_expiry)
        return n, has_inactive, has_expiry

    def count(self, corpus: str) -> int:
        with self._read_conn(corpus) as (conn, _is_reader):
            if conn is None:
                return 0
            n, _, _ = self._corpus_stats_locked(corpus, conn)
            return n

    def get_by_id(self, corpus: str, cid: str) -> dict | None:
        with self._read_conn(corpus) as (conn, _is_reader):
            if conn is None:
                return None
            row = conn.execute(
                "SELECT payload FROM chunks WHERE cid = ? LIMIT 1", (cid,)
            ).fetchone()
            return None if row is None else json.loads(row[0])

    def iter_payloads(self, corpus: str) -> Iterator[dict]:
        """Every payload, streamed. The replacement for reaching into
        `_load(corpus).payloads`: rows arrive one at a time and are not
        retained, so a full scan costs one row of memory rather than a corpus."""
        last_pos: int | None = None
        batch_size = 512
        while True:
            with self._corpus_lock(corpus):
                conn = self._conn(corpus)
                if last_pos is None:
                    rows = conn.execute(
                        "SELECT pos, payload FROM chunks ORDER BY pos LIMIT ?",
                        (batch_size,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT pos, payload FROM chunks WHERE pos > ? ORDER BY pos LIMIT ?",
                        (last_pos, batch_size),
                    ).fetchall()
            if not rows:
                break
            for pos, raw in rows:
                last_pos = int(pos)
                yield json.loads(raw)

    def iter_sources(self, corpus: str) -> Iterator[tuple[str, dict, int]]:
        """(source_id, payload of its first chunk, chunk count) per source.

        Ordered by first appearance, which is what iterating the pickle
        store's `by_source` gave, so callers see the same sequence."""
        with self._corpus_lock(corpus):
            conn = self._conn(corpus)
            rows = conn.execute(
                "SELECT c.source_id, c.payload, g.n FROM chunks c "
                "JOIN (SELECT source_id, MIN(pos) AS first_pos, COUNT(*) AS n "
                "      FROM chunks GROUP BY source_id) g "
                "  ON g.first_pos = c.pos "
                "ORDER BY c.pos"
            ).fetchall()
        for sid, raw, n in rows:
            yield sid, json.loads(raw), int(n)

    def first_chunk_for_source(self, corpus: str, source_id: str) -> tuple[str, dict] | None:
        """(chunk id, payload) of a source's first chunk, or None."""
        with self._read_conn(corpus) as (conn, _is_reader):
            if conn is None:
                return None
            row = conn.execute(
                "SELECT cid, payload FROM chunks WHERE source_id = ? ORDER BY pos LIMIT 1",
                (source_id,),
            ).fetchone()
            return None if row is None else (row[0], json.loads(row[1]))

    def update_payloads(self, corpus: str, mutate) -> int:
        """Apply `mutate(payload)` to every payload, writing back the ones it
        changed. `mutate` edits in place and returns True when it changed
        something. Rows are streamed and written in one transaction."""
        with self._corpus_lock(corpus):
            conn = self._conn(corpus)
            changed: list[tuple[str, int]] = []
            meta_changed: list[tuple[str, float | None, int, int, str, int]] = []
            for pos, raw in conn.execute("SELECT pos, payload FROM chunks ORDER BY pos"):
                payload = json.loads(raw)
                if mutate(payload):
                    clean = _without_source_text(payload)
                    doc_ts, is_active, has_expiry, meta_json = _extract_meta_fields(clean)
                    changed.append((json.dumps(clean), pos))
                    meta_changed.append(
                        (
                            clean.get("source_id", "") or "",
                            doc_ts,
                            is_active,
                            has_expiry,
                            meta_json,
                            pos,
                        )
                    )
            if changed:
                in_bulk = corpus in self._bulk
                tid = threading.get_ident()
                if not in_bulk:
                    with self._lock:
                        self._tx_owner[corpus] = tid
                try:
                    conn.executemany("UPDATE chunks SET payload = ? WHERE pos = ?", changed)
                    conn.executemany(
                        "UPDATE chunks_meta SET source_id = ?, doc_timestamp = ?, is_active = ?, "
                        "has_expiry = ?, meta_json = ? WHERE pos = ?",
                        meta_changed,
                    )
                    if not in_bulk:
                        self._bump_write_epoch(corpus, in_flight=True)
                        try:
                            conn.commit()
                        finally:
                            self._bump_write_epoch(corpus, in_flight=False)
                        self._checkpoint(corpus, conn)
                    else:
                        with self._lock:
                            self._clear_corpus_counts_locked(corpus)
                except BaseException:
                    if not in_bulk and conn.in_transaction:
                        conn.rollback()
                    raise
                finally:
                    if not in_bulk:
                        with self._lock:
                            if self._tx_owner.get(corpus) == tid:
                                self._tx_owner.pop(corpus, None)
            return len(changed)

    def source_counts(self, corpus: str) -> dict[str, int]:
        with self._corpus_lock(corpus):
            return {
                sid: n
                for sid, n in self._conn(corpus).execute(
                    "SELECT source_id, COUNT(*) FROM chunks GROUP BY source_id"
                )
            }

    # ── writes ────────────────────────────────────────────────────────────
    def _next_pos(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COALESCE(MAX(pos), -1) + 1 FROM chunks").fetchone()
        return int(row[0])

    @staticmethod
    def _delete_matching(conn: sqlite3.Connection, predicate: str, params: list[str]) -> int:
        """Remove the same rows from all three tables inside a write transaction."""
        matches = f"FROM chunks WHERE {predicate}"
        # External-content FTS5 needs the original tokens. Feed them directly
        # from chunks before deleting the corresponding content rows. Visit
        # them in rowid order so FTS5 needn't flush on backwards rowid jumps
        # when the cid index returns matches in lexical order.
        conn.execute(
            "INSERT INTO chunks_fts(chunks_fts, rowid, tokens) "
            f"SELECT 'delete', pos, tokens {matches} ORDER BY pos",
            params,
        )
        conn.execute(f"DELETE FROM chunks_meta WHERE pos IN (SELECT pos {matches})", params)
        return conn.execute(f"DELETE {matches}", params).rowcount

    @staticmethod
    def _insert_records(
        conn: sqlite3.Connection, records: Iterable[tuple[int, str, str, dict]]
    ) -> int:
        """Write matching chunks, metadata and FTS postings in bounded batches."""
        iterator = iter(records)
        written = 0
        # Six parameters per metadata row keeps each statement below SQLite's
        # historical 999-variable limit, including on older databases.
        while batch := list(islice(iterator, 128)):
            chunk_params: list[Any] = []
            meta_params: list[Any] = []
            fts_rows: list[tuple[int, str]] = []
            for pos, cid, text, payload in batch:
                clean = _without_source_text(payload)
                sid = clean.get("source_id", "") or ""
                tokens = " ".join(tokenize(text))
                chunk_params.extend(
                    (pos, cid, sid, tokens, json.dumps(clean, separators=(",", ":")))
                )
                doc_ts, is_active, has_expiry, meta_json = _extract_meta_fields(clean)
                meta_params.extend((pos, sid, doc_ts, is_active, has_expiry, meta_json))
                fts_rows.append((pos, tokens))
            # Existing cids can be updated in arbitrary order. As on delete,
            # feed FTS5 increasing rowids without changing any positions.
            fts_rows.sort()
            chunk_sql, meta_sql, fts_sql = _batch_insert_sql(len(batch))
            conn.execute(chunk_sql, chunk_params)
            conn.execute(meta_sql, meta_params)
            conn.execute(fts_sql, tuple(chain.from_iterable(fts_rows)))
            written += len(batch)
        return written

    def upsert(self, corpus: str, ids: list[str], texts: list[str],
               payloads: list[dict]) -> None:
        if not ids:
            return
        # Routine source commits use SQLite's page-based WAL autocheckpoint.
        with self.bulk(corpus, checkpoint=False):
            conn = self._conn(corpus)
            pos = self._next_pos(conn)

            # Batch lookup of any existing positions for incoming cids.
            old_by_cid: dict[str, int] = {}
            unique_ids = list(dict.fromkeys(ids))
            lookup_ids = () if pos == 0 else unique_ids
            for i in range(0, len(lookup_ids), 500):
                batch = lookup_ids[i : i + 500]
                placeholders = _qmarks(len(batch))
                for cid_val, old_pos in conn.execute(
                    f"SELECT cid, MIN(pos) FROM chunks WHERE cid IN ({placeholders}) GROUP BY cid",
                    batch,
                ):
                    old_by_cid[cid_val] = int(old_pos)

            # If the same cid appears multiple times in one upsert call, keep the
            # last occurrence (matching sequential overwrite semantics).
            if len(unique_ids) < len(ids):
                deduped: dict[str, tuple[str, dict]] = {}
                for cid, text, payload in zip(ids, texts, payloads):
                    deduped[cid] = (text, payload)
                items: Iterable[tuple[str, str, dict]] = [
                    (cid, txt, pl) for cid, (txt, pl) in deduped.items()
                ]
            else:
                items = zip(ids, texts, payloads)

            old_cids = list(old_by_cid)
            for i in range(0, len(old_cids), 500):
                batch = old_cids[i : i + 500]
                placeholders = _qmarks(len(batch))
                self._delete_matching(conn, f"cid IN ({placeholders})", batch)

            def positioned_records() -> Iterator[tuple[int, str, str, dict]]:
                next_pos = pos
                for cid, text, payload in items:
                    target = old_by_cid.get(cid)
                    if target is None:
                        target = next_pos
                        next_pos += 1
                    yield target, cid, text, payload

            self._insert_records(conn, positioned_records())
            with self._lock:
                self._clear_corpus_counts_locked(corpus)

    def replace(self, corpus: str, records: Iterable[tuple[str, str, dict]]) -> int:
        """Atomically replace a corpus. Readers see the old contents or the
        whole new one, never a half-written index."""
        with self.bulk(corpus):
            conn = self._conn(corpus)
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('delete-all')")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunks_meta")
            n = self._insert_records(
                conn, ((pos, cid, text, pl) for pos, (cid, text, pl) in enumerate(records))
            )
            with self._lock:
                self._clear_corpus_counts_locked(corpus)
            return n

    def delete_by_source(self, corpus: str, source_id: str) -> None:
        with self.bulk(corpus, checkpoint=False):
            conn = self._conn(corpus)
            if conn.execute(
                "SELECT 1 FROM chunks WHERE source_id = ? LIMIT 1", (source_id,)
            ).fetchone() is None:
                return
            self._delete_matching(conn, "source_id = ?", [source_id])
            with self._lock:
                self._clear_corpus_counts_locked(corpus)

    def patch_payload(
        self,
        corpus: str,
        cids: list[str],
        *,
        has_doc_timestamp: bool = False,
        doc_timestamp: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Update doc-level payload fields in place without touching chunks_fts."""
        if not cids or (not has_doc_timestamp and not metadata):
            return 0
        meta_items = sorted(metadata.items()) if metadata else []
        for key, _val in meta_items:
            if not _SAFE_META_KEY_RE.fullmatch(key) or key in ("status", "expires_at"):
                raise ValueError(f"unsupported metadata patch key: {key!r}")

        payload_args: list[str] = []
        payload_vals: list[Any] = []
        if has_doc_timestamp:
            expr, expr_params = _json_set_expr(doc_timestamp)
            payload_args.append(f"'$.doc_timestamp', {expr}")
            payload_vals.extend(expr_params)
        for key, val in meta_items:
            expr, expr_params = _json_set_expr(val)
            payload_args.append(f"'$.metadata.{key}', {expr}")
            payload_vals.extend(expr_params)
        payload_target = (
            "CASE WHEN json_type(payload, '$.metadata') = 'object' "
            "THEN payload ELSE json_set(payload, '$.metadata', json('{}')) END"
            if meta_items
            else "payload"
        )
        payload_set_sql = f"json_set({payload_target}, {', '.join(payload_args)})"

        meta_clauses: list[str] = []
        meta_vals: list[Any] = []
        if has_doc_timestamp:
            meta_clauses.append("doc_timestamp = ?")
            meta_vals.append(_coerce_doc_timestamp(doc_timestamp))
        if meta_items:
            m_args: list[str] = []
            for key, val in meta_items:
                expr, expr_params = _json_set_expr(val)
                m_args.append(f"'$.{key}', {expr}")
                meta_vals.extend(expr_params)
            meta_clauses.append(
                "meta_json = json_set("
                "CASE WHEN json_type(meta_json) = 'object' THEN meta_json ELSE '{}' END, "
                f"{', '.join(m_args)})"
            )
        meta_set_sql = ", ".join(meta_clauses)

        unique_ids = list(dict.fromkeys(cids))
        updated = 0
        batch_size = 400
        with self.bulk(corpus, checkpoint=False):
            conn = self._conn(corpus)
            for start in range(0, len(unique_ids), batch_size):
                batch = unique_ids[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                cur = conn.execute(
                    f"UPDATE chunks SET payload = {payload_set_sql} "
                    f"WHERE cid IN ({placeholders})",
                    [*payload_vals, *batch],
                )
                if cur.rowcount and cur.rowcount > 0:
                    updated += cur.rowcount
                conn.execute(
                    f"UPDATE chunks_meta SET {meta_set_sql} "
                    f"WHERE pos IN (SELECT pos FROM chunks WHERE cid IN ({placeholders}))",
                    [*meta_vals, *batch],
                )
            if updated:
                with self._lock:
                    self._clear_corpus_counts_locked(corpus)
        return updated

    def delete_ids(self, corpus: str, cids: list[str]) -> None:
        if not cids:
            return
        cid_list = list(cids)
        with self._corpus_lock(corpus):
            conn = self._conn(corpus)
            deleted = 0
            with self.bulk(corpus, checkpoint=False):
                for i in range(0, len(cid_list), 500):
                    batch = cid_list[i : i + 500]
                    placeholders = ",".join("?" * len(batch))
                    deleted += self._delete_matching(conn, f"cid IN ({placeholders})", batch)
                with self._lock:
                    self._clear_corpus_counts_locked(corpus)
            if deleted and corpus not in self._bulk:
                self._checkpoint(corpus, conn)

    def drop(self, corpus: str) -> None:
        with self._corpus_lock(corpus):
            self._close_locked(corpus)
            p = self._path(corpus)
            if p is None:
                return
            # The .db, its sidecars, AND the legacy pickle this backend replaced.
            # convert() builds <corpus>.db from <corpus>.pkl, so a converted corpus
            # carries both on disk. Dropping only the .db stranded a pickle owning a
            # corpus that no longer existed: deleting three eval corpora freed 639 MB
            # of qdrant and left 298 MB of pickle behind (2026-08-30).
            for stale in (
                p,
                p.with_name(p.name + "-wal"),
                p.with_name(p.name + "-shm"),
                p.with_name(f"{corpus}.pkl"),
                p.with_name(f"{corpus}.pkl.dirty"),
            ):
                stale.unlink(missing_ok=True)

    # ── search ────────────────────────────────────────────────────────────
    @contextmanager
    def _search_snapshot(
        self, corpus: str, top_k: int, limit: int
    ) -> Iterator[tuple[sqlite3.Connection | None, bool, int]]:
        """Keep version checks, candidates and payloads on one SQLite snapshot."""
        with self._read_conn(corpus) as (conn, _is_reader):
            if conn is None:
                yield None, False, 0
                return
            with self._lock:
                write_epoch = self._write_epoch.get(corpus, 0)
            # An existing transaction can include changes that roll back, and an
            # odd write_epoch indicates a commit is currently in flight.
            if (
                conn.in_transaction
                or (write_epoch & 1) == 1
                or top_k <= 0
                or limit + top_k > _MAX_WINDOW_ROWS
            ):
                yield conn, False, write_epoch
                return
            conn.execute("BEGIN")
            try:
                yield conn, True, write_epoch
            finally:
                if conn.in_transaction:
                    conn.rollback()

    def search(
        self,
        corpus: str,
        query: str,
        top_k: int,
        *,
        source_ids: set[str] | None = None,
        payload_filter: Callable[[dict], bool] | None = None,
        filter_clauses: list[Any] | None = None,
        default_active: bool = False,
        now: float | None = None,
        filter_is_standard_eligible: bool = False,
        apply_coverage: bool = True,
        **kwargs: Any,
    ) -> list[tuple[str, float, dict]]:
        if source_ids is not None and not source_ids:
            return []
        if top_k <= 0:
            return []
        q_tokens = query_tokens(query)
        if not q_tokens:
            return []
        limit = max(_MIN_CANDIDATES, top_k * _OVERFETCH)
        with self._search_snapshot(corpus, top_k, limit) as (conn, cacheable, write_epoch):
            if conn is None:
                return []
            if cacheable:
                _, data_ver, schema_ver = conn.execute(_SNAP_VERSIONS_SQL).fetchone()
                with self._lock:
                    if self._write_epoch.get(corpus, 0) != write_epoch:
                        cacheable = False
            else:
                data_ver, schema_ver = conn.execute(_VERSIONS_SQL).fetchone()
            _, has_inactive, has_expiry = self._corpus_stats_locked(
                corpus,
                conn,
                data_ver=int(data_ver),
                in_read_snapshot=cacheable,
                write_epoch=write_epoch,
            )
            clauses, source_params, all_pushed = _compile_sql_filter_clauses(
                source_ids=source_ids,
                filter_clauses=filter_clauses,
                default_active=default_active,
                now=now,
                use_meta_table=True,
                skip_default_active=(default_active and not has_inactive),
            )
            if filter_is_standard_eligible and all_pushed and not has_expiry:
                payload_filter = None
            base_clause = (" AND " + " AND ".join(clauses)) if clauses else ""

            unique_tokens = list(dict.fromkeys(q_tokens))

            def _fetch_fts_candidates(
                sql_clause: str,
                params: list[Any] | None = None,
            ) -> tuple[dict[int, tuple[str, str, float]], bool]:
                by_pos: dict[int, tuple[str, str, float]] = {}
                saturated = False
                p = source_params if params is None else params
                if not sql_clause:
                    # Rank and cap inside the FTS5 virtual table via `bm25(chunks_fts)`
                    # (bounded Top-K VDBE heap, avoiding FTS5's full O(N log N)
                    # `ORDER BY rank` sort) before joining `chunks`: otherwise SQLite
                    # performs a B-tree lookup on `chunks` for every matching posting.
                    if apply_coverage and len(unique_tokens) >= 2:
                        and_rows = conn.execute(
                            "SELECT c.pos, c.cid, c.tokens, f.score "
                            "FROM (SELECT rowid, bm25(chunks_fts) AS score "
                            "      FROM chunks_fts WHERE chunks_fts MATCH ? "
                            "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
                            "JOIN chunks c ON c.pos = f.rowid",
                            (_fts_and_query(unique_tokens), top_k),
                        ).fetchall()
                        if len(and_rows) >= top_k:
                            saturated = True
                        for pos, cid, tokens, score in and_rows:
                            by_pos[pos] = (cid, tokens, score)

                    or_rows = conn.execute(
                        "SELECT c.pos, c.cid, c.tokens, f.score "
                        "FROM (SELECT rowid, bm25(chunks_fts) AS score "
                        "      FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
                        "JOIN chunks c ON c.pos = f.rowid",
                        (_fts_query(q_tokens), limit),
                    ).fetchall()
                    if len(or_rows) >= limit:
                        saturated = True
                    for pos, cid, tokens, score in or_rows:
                        by_pos[pos] = (cid, tokens, score)
                    return by_pos, saturated

                # Filter against the compact `chunks_meta` table first and keep
                # a bounded Top-K heap via `ORDER BY bm25(chunks_fts) LIMIT ?`
                # so selective filters (after:, source_id, channel:) prune rows
                # before ranking and wide `chunks` rows are only joined for the
                # top `limit` survivors.
                if apply_coverage and len(unique_tokens) >= 2:
                    and_rows = conn.execute(
                        "SELECT c.pos, c.cid, c.tokens, f.score "
                        "FROM (SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS score "
                        "      FROM chunks_fts JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
                        f"      WHERE chunks_fts MATCH ?{sql_clause} "
                        "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
                        "JOIN chunks c ON c.pos = f.rowid",
                        (_fts_and_query(unique_tokens), *p, top_k),
                    ).fetchall()
                    if len(and_rows) >= top_k:
                        saturated = True
                    for pos, cid, tokens, score in and_rows:
                        by_pos[pos] = (cid, tokens, score)

                or_rows = conn.execute(
                    "SELECT c.pos, c.cid, c.tokens, f.score "
                    "FROM (SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS score "
                    "      FROM chunks_fts JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
                    f"      WHERE chunks_fts MATCH ?{sql_clause} "
                    "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
                    "JOIN chunks c ON c.pos = f.rowid",
                    (_fts_query(q_tokens), *p, limit),
                ).fetchall()
                if len(or_rows) >= limit:
                    saturated = True
                for pos, cid, tokens, score in or_rows:
                    by_pos[pos] = (cid, tokens, score)
                return by_pos, saturated

            def _coverage_settings() -> tuple[str, float, bool, int]:
                if not apply_coverage:
                    return "", 1.0, True, 0
                mode, exp, disabled = coverage_config()
                needed = 0 if disabled or mode == "penalty" else _required_coverage(len(unique_tokens))
                return mode, exp, disabled, needed

            def _rank_candidates(
                by_pos: dict[int, tuple[str, str, float]],
                settings: tuple[str, float, bool, int],
            ) -> tuple[tuple[float, int], ...]:
                ranked: list[tuple[float, str, int]] = []
                mode, exp, disable_cov, needed = settings
                if disable_cov:
                    for pos, (cid, _tokens, score) in by_pos.items():
                        ranked.append((-float(score), cid, pos))
                else:
                    q_set = frozenset(q_tokens)
                    n_q = len(q_set)
                    padded_q = tuple(f" {t} " for t in q_set) if n_q <= 16 else ()
                    if mode == "penalty":
                        factors = [
                            1.0 if m == n_q else (m / n_q) ** exp
                            for m in range(n_q + 1)
                        ]
                        for pos, (cid, tokens, score) in by_pos.items():
                            if padded_q and _NON_SPACE_WS_RE.search(tokens) is None:
                                padded = f" {tokens} "
                                matched = sum(1 for qt in padded_q if qt in padded)
                            else:
                                matched = len(q_set.intersection(tokens.split()))
                            if matched == 0:
                                continue
                            ranked.append((-float(score) * factors[matched], cid, pos))
                    else:
                        for pos, (cid, tokens, score) in by_pos.items():
                            if padded_q and _NON_SPACE_WS_RE.search(tokens) is None:
                                padded = f" {tokens} "
                                matched = sum(1 for qt in padded_q if qt in padded)
                            else:
                                matched = len(q_set.intersection(tokens.split()))
                            if matched == 0 or matched < needed:
                                continue
                            ranked.append((-float(score), cid, pos))
                # Ties broken by cid so the same query returns the same order every
                # time. FTS5 would otherwise hand back rowid order, which is insertion
                # order, which changes when a corpus is rebuilt.
                ranked.sort(key=lambda r: (-r[0], r[1]))
                return tuple((score, pos) for score, _, pos in ranked)

            def _hydrate_winners(
                ranked: tuple[tuple[float, int], ...],
                *,
                apply_filter: bool,
            ) -> tuple[list[tuple[str, float, dict]], bool]:
                # Read IDs and payloads afresh even on a cache hit. Callers can
                # mutate the returned dicts and eligibility can change with time.
                check = payload_filter if apply_filter else None
                if check is None:
                    ranked = ranked[:top_k]
                out: list[tuple[str, float, dict]] = []
                any_rejected = False
                start = 0
                total_ranked = len(ranked)
                while start < total_ranked:
                    step = 500 if check is None else min(500, max(16, top_k - len(out)))
                    batch = ranked[start : start + step]
                    start += step
                    positions = [pos for _, pos in batch]
                    placeholders = _qmarks(len(positions))
                    # sqlite3 releases and reacquires the GIL on every row.
                    # Fetch one bounded batch per step and decode the whole JSON
                    # array in one C call instead of one json.loads() per row.
                    row = conn.execute(
                        "SELECT json_group_array(json_array(pos, cid)), "
                        "group_concat(payload, ',') "
                        f"FROM chunks WHERE pos IN ({placeholders})",
                        positions,
                    ).fetchone()
                    if row is None or row[1] is None:
                        continue
                    keys_json, payloads_csv = row
                    by_row = {
                        pos: (str(cid), payload)
                        for (pos, cid), payload in zip(
                            json.loads(keys_json),
                            json.loads(f"[{payloads_csv}]"),
                            strict=True,
                        )
                    }
                    for score, pos in batch:
                        if pos not in by_row:
                            continue
                        cid, payload = by_row[pos]
                        if check is not None:
                            if payload is None:
                                continue
                            if not check(payload):
                                any_rejected = True
                                continue
                        out.append((cid, score, payload))
                        if check is not None and len(out) >= top_k:
                            return out, any_rejected
                return out, any_rejected

            def _candidate_window() -> _Window:
                # data_version changes for commits by other connections only.
                # total_changes covers local writes and schema_version covers DDL.
                # Never reuse or publish a transaction's uncommitted view.
                key = None
                settings = None
                if cacheable:
                    try:
                        settings = _coverage_settings()
                    except (ValueError, OverflowError):
                        # As on an uncached search, a malformed coverage setting
                        # only matters if FTS actually finds rows to rank.
                        pass
                if settings is not None:
                    # Hash the actual SQL inputs (including resolved relative
                    # dates) so neither query text nor filter values are retained.
                    inputs = (q_tokens, base_clause, source_params, top_k, apply_coverage, settings)
                    digest = hashlib.sha256(
                        json.dumps(inputs, ensure_ascii=False, separators=(",", ":")).encode()
                    ).digest()
                    key = (
                        conn,
                        conn.total_changes,
                        data_ver,
                        schema_ver,
                        write_epoch,
                        digest,
                    )
                    with self._lock:
                        if self._write_epoch.get(corpus, 0) == write_epoch:
                            cached = self._windows.get(key)
                            if cached is not None:
                                self._windows.move_to_end(key)
                                return cached

                by_pos, saturated = _fetch_fts_candidates(base_clause)
                if not by_pos:
                    return (), False, ()
                ranked = _rank_candidates(by_pos, settings or _coverage_settings())
                probes: tuple[int, ...] = ()
                if saturated and len(ranked) < len(by_pos):
                    ranked_pos = {pos for _, pos in ranked}
                    probes = tuple(islice((pos for pos in by_pos if pos not in ranked_pos), 16))
                window = ranked, saturated, probes
                if key is not None and ranked:
                    with self._lock:
                        if self._write_epoch.get(corpus, 0) == write_epoch:
                            self._windows[key] = window
                            if len(self._windows) > _MAX_WINDOWS:
                                self._windows.popitem(last=False)
                return window

            # Fast two-stage path: evaluate FTS5 without the Python payload UDF
            # in WHERE so SQLite does not deserialize every matching row across
            # a 200k-chunk table before ORDER BY bm25(chunks_fts) LIMIT 400.
            ranked, saturated, probe_pos = _candidate_window()
            results, any_rejected = _hydrate_winners(ranked, apply_filter=True)
            if payload_filter is None or len(results) >= top_k or not saturated:
                return results

            # The 400-row FTS window was saturated and yielded < top_k results.
            # Pushing eligible_payload(c.payload) into SQL can only change the
            # 400-row window if at least one candidate in the unfiltered window
            # was rejected by payload_filter. If ranked had no rejections, probe
            # a small sample of unranked positions before paying for a full UDF scan.
            if not any_rejected and probe_pos:
                placeholders = ",".join("?" for _ in probe_pos)
                for (_pos, raw_payload) in conn.execute(
                    f"SELECT pos, payload FROM chunks WHERE pos IN ({placeholders})",
                    probe_pos,
                ).fetchall():
                    if not payload_filter(json.loads(raw_payload)):
                        any_rejected = True
                        break
            if not any_rejected:
                return results

            stage2_scan_limit = max(limit * 10, 4000)
            udf = lambda raw: int(payload_filter(json.loads(raw)))
            prev_udf = self._active_udfs.get(id(conn))
            self._active_udfs[id(conn)] = udf
            try:
                conn.create_function("eligible_payload", 1, udf)
                filtered_by_pos: dict[int, tuple[str, str, float]] = {}
                if not base_clause:
                    if apply_coverage and len(unique_tokens) >= 2:
                        and_rows = conn.execute(
                            "SELECT c.pos, c.cid, c.tokens, f.raw_score "
                            "FROM ("
                            "    SELECT rowid, bm25(chunks_fts) AS raw_score "
                            "    FROM chunks_fts "
                            "    WHERE chunks_fts MATCH ? "
                            "    ORDER BY raw_score "
                            "    LIMIT ?"
                            ") f "
                            "JOIN chunks c ON c.pos = f.rowid "
                            "WHERE eligible_payload(c.payload) "
                            "ORDER BY f.raw_score "
                            "LIMIT ?",
                            (_fts_and_query(unique_tokens), stage2_scan_limit, top_k),
                        ).fetchall()
                        for pos, cid, tokens, score in and_rows:
                            filtered_by_pos[int(pos)] = (str(cid), str(tokens), float(score))

                    or_rows = conn.execute(
                        "SELECT c.pos, c.cid, c.tokens, f.raw_score "
                        "FROM ("
                        "    SELECT rowid, bm25(chunks_fts) AS raw_score "
                        "    FROM chunks_fts "
                        "    WHERE chunks_fts MATCH ? "
                        "    ORDER BY raw_score "
                        "    LIMIT ?"
                        ") f "
                        "JOIN chunks c ON c.pos = f.rowid "
                        "WHERE eligible_payload(c.payload) "
                        "ORDER BY f.raw_score "
                        "LIMIT ?",
                        (_fts_query(q_tokens), stage2_scan_limit, limit),
                    ).fetchall()
                    for pos, cid, tokens, score in or_rows:
                        filtered_by_pos[int(pos)] = (str(cid), str(tokens), float(score))
                else:
                    if apply_coverage and len(unique_tokens) >= 2:
                        and_rows = conn.execute(
                            "SELECT c.pos, c.cid, c.tokens, f.raw_score "
                            "FROM ("
                            "    SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS raw_score "
                            "    FROM chunks_fts "
                            "    JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
                            f"    WHERE chunks_fts MATCH ?{base_clause} "
                            "    ORDER BY raw_score "
                            "    LIMIT ?"
                            ") f "
                            "JOIN chunks c ON c.pos = f.rowid "
                            "WHERE eligible_payload(c.payload) "
                            "ORDER BY f.raw_score "
                            "LIMIT ?",
                            (_fts_and_query(unique_tokens), *source_params, stage2_scan_limit, top_k),
                        ).fetchall()
                        for pos, cid, tokens, score in and_rows:
                            filtered_by_pos[int(pos)] = (str(cid), str(tokens), float(score))

                    or_rows = conn.execute(
                        "SELECT c.pos, c.cid, c.tokens, f.raw_score "
                        "FROM ("
                        "    SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS raw_score "
                        "    FROM chunks_fts "
                        "    JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
                        f"    WHERE chunks_fts MATCH ?{base_clause} "
                        "    ORDER BY raw_score "
                        "    LIMIT ?"
                        ") f "
                        "JOIN chunks c ON c.pos = f.rowid "
                        "WHERE eligible_payload(c.payload) "
                        "ORDER BY f.raw_score "
                        "LIMIT ?",
                        (_fts_query(q_tokens), *source_params, stage2_scan_limit, limit),
                    ).fetchall()
                    for pos, cid, tokens, score in or_rows:
                        filtered_by_pos[int(pos)] = (str(cid), str(tokens), float(score))

                if not filtered_by_pos:
                    return []
                filtered_ranked = _rank_candidates(filtered_by_pos, _coverage_settings())
                filtered_results, _ = _hydrate_winners(filtered_ranked, apply_filter=False)
                return filtered_results
            finally:
                if prev_udf is not None:
                    self._active_udfs[id(conn)] = prev_udf
                    conn.create_function("eligible_payload", 1, prev_udf)
                else:
                    self._active_udfs.pop(id(conn), None)
                    conn.create_function("eligible_payload", 1, None)


def migrate_from_pickle(root: Path, corpus: str, *, force: bool = False) -> int:
    """Build `<corpus>.db` from an existing `<corpus>.pkl`. Returns rows written.

    Switching backends without this is a silent downgrade: the SQLite store
    would start empty, every lexical query would return nothing, and hybrid
    search would quietly become vector-only — with no error anywhere, because
    an empty index is a legitimate state. Convert first, verify counts, then
    switch.

    Reads the pickle directly rather than going through BM25Store so the
    conversion does not depend on cache behaviour, and writes through
    `replace()` so the result is atomic.
    """
    import pickle

    src = root / f"{corpus}.pkl"
    if not src.exists():
        raise FileNotFoundError(src)
    dest = root / f"{corpus}.db"
    if dest.exists() and not force:
        raise FileExistsError(f"{dest} exists; pass force=True to rebuild it")

    idx = pickle.loads(src.read_bytes())
    store = BM25SqliteStore(root)
    try:
        # The pickle holds tokens, not the original text. `replace()` tokenises
        # what it is given, and tokenising already-split tokens is idempotent
        # for this tokeniser, so joining them back is lossless here.
        written = store.replace(
            corpus,
            (
                (cid, " ".join(doc), payload)
                for cid, doc, payload in zip(idx.ids, idx.docs, idx.payloads)
            ),
        )
    finally:
        store.close(corpus)
    return written


def migrate_all(root: Path, *, force: bool = False) -> dict[str, int]:
    """Convert every pickled sidecar under `root`. Returns corpus -> rows."""
    out: dict[str, int] = {}
    for src in sorted(root.glob("*.pkl")):
        out[src.stem] = migrate_from_pickle(root, src.stem, force=force)
    return out
