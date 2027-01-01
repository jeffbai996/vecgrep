"""Embedding cache.

Keyed on (backend.identity, sha256(text)). Hits skip the network call
entirely. Backed by sqlite at ~/.vecgrep/embed_cache.db so it survives
across processes — useful when re-indexing the same corpus with a new
chunker, or migrating between embedding models (the hash flips on the
new model, but unrelated corpora using the old model still hit cache).

Wrapped around any EmbedBackend via CachedBackend(backend, db_path).
The wrapper is transparent: same interface, identical results.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import struct
import sys
import threading
import time
from array import array
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path

from ..config import DEFAULT_EMBED_CACHE_MAX_ROWS
from .base import EmbedBackend, EmbedBackendError

logger = logging.getLogger(__name__)

# Warn while there is still time to act. The cap comment below documents the
# failure mode -- a cap below the corpus size turns a repair into a full
# re-embed -- but until 2026-09-08 nothing watched the approach: the cache was
# found at 83% of cap with the corpus still growing.
_CAP_WARN_FRACTION = 0.9

# How long a cache hit's last_used stamp may live in memory before reaching
# sqlite. The LRU column made every READ a write: an UPDATE plus COMMIT per
# lookup, and because last_used is indexed, each touched row dirties a table
# page AND an index page -- ~12 KB of WAL for a one-text lookup, 2.1 MB for a
# 500-text batch. On an always-on server that is gigabytes a day of SSD wear to
# maintain an eviction order that is only consulted when the cache is over cap.
# Buffering bounds the loss from an unclean exit to this interval's reads, which
# costs nothing worse than a slightly stale victim choice.
_TOUCH_FLUSH_SECONDS = float(os.environ.get("VECGREP_EMBED_CACHE_TOUCH_FLUSH_SECONDS", "300"))
_TOUCH_FLUSH_FRACTION = 0.8
_TOUCH_BUFFER_LIMIT_BELOW_THRESHOLD = 4096
EMBED_CACHE_MMAP_SIZE_BYTES = max(
    0,
    int(os.environ.get("VECGREP_EMBED_CACHE_MMAP_MB", "32")) * 1024 * 1024,
)
EMBED_CACHE_SIZE_KB = max(
    2000,
    int(os.environ.get("VECGREP_EMBED_CACHE_SIZE_KB", "8192")),
)
EMBED_CACHE_JOURNAL_SIZE_LIMIT_BYTES = max(
    0,
    int(os.environ.get("VECGREP_EMBED_CACHE_JOURNAL_SIZE_LIMIT_MB", "32")) * 1024 * 1024,
)
_SWEEP_COMMIT_EVERY = 5000
_SWEEP_BATCH = 500
_SWEEP_DELETE_MAX_BATCH = 998  # 1 identity + 998 shas <= SQLite's 999 limit.
_INSERT_BATCH = 249  # 4 params per row = 996 <= SQLite's 999 limit.


@lru_cache(maxsize=_INSERT_BATCH + 1)
def _insert_sql(size: int) -> str:
    # Pure qmark placeholders avoid Python 3.12+ named/positional warnings
    # (and Python 3.14 ProgrammingError) while preserving input order (the
    # LRU tie-breaker) below SQLite's 999-parameter limit.
    values = ",".join(["(?,?,?,?)"] * size)
    return (
        "INSERT OR REPLACE INTO embed_cache "
        f"(identity, last_used, text_sha, vector) VALUES {values}"
    )


@lru_cache(maxsize=64)
def _qmarks(size: int) -> str:
    return ",".join("?" * size)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS embed_cache (
    identity TEXT NOT NULL,
    text_sha TEXT NOT NULL,
    vector TEXT NOT NULL,
    last_used INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (identity, text_sha)
);
"""

# Created separately from _SCHEMA, never alongside it: on a pre-LRU database the
# CREATE TABLE above is a no-op and last_used does not exist yet, so building the
# index has to wait until the migration has actually added the column.
_LRU_INDEX = "CREATE INDEX IF NOT EXISTS idx_embed_cache_lru ON embed_cache (last_used)"

# Row cap so the cache can't grow without bound.
#
# This was 50k, chosen on the assumption that a live working set is "a few
# thousand chunks" and eviction would only shed stale orphans. That assumption
# does not survive contact with a real transcript corpus, which reaches
# hundreds of thousands of chunks. Once the cap is below the corpus size the
# cache stops being an optimisation and becomes a liability: a repair walk
# cannot fit the corpus, evicts entries it has not reached yet, and the next
# repair re-embeds all of it from scratch -- turning an hour into a night.
# No eviction policy rescues that; only a cap above the corpus does.
#
# Cost of the default: entries are JSON-encoded vectors, ~14 KB for a 1024-dim
# model, so 500k rows is roughly 7 GB on disk. That is a deliberate trade -- the
# cache exists to make a full re-index cheap, and a cache too small to hold the
# corpus buys nothing at all. Hosts short on disk should lower it explicitly via
# embed_cache_max_rows (config.json, or VECGREP_EMBED_CACHE_MAX_ROWS) rather than
# have a too-small default chosen for them. Set it <= 0 to disable the cap.
DEFAULT_MAX_ROWS = DEFAULT_EMBED_CACHE_MAX_ROWS


def _max_rows() -> int:
    try:
        return int(os.environ.get("VECGREP_EMBED_CACHE_MAX_ROWS", DEFAULT_MAX_ROWS))
    except ValueError:
        return DEFAULT_MAX_ROWS


# Vector storage format. Rows written before 2026-08-17 hold the vector as
# JSON text -- ~13.8 KB for a 1024-dim model, which is how a 292k-row cache
# came to weigh 4.0 GB, three times the qdrant store it was meant to make
# cheap to rebuild. New rows are packed little-endian float32 (4 KB at
# 1024-dim, 3.4x smaller); reads accept both so nothing has to be re-embedded,
# and compact() rewrites the legacy rows in place.

@lru_cache(maxsize=32)
def _vector_struct(dim: int) -> struct.Struct:
    return struct.Struct(f"{dim}f")


def _encode(vec: list[float]) -> bytes:
    if sys.byteorder == "little":
        # Pack directly into the final bytes using the native float cast,
        # matching array("f"). Each model reuses the same dimension.
        return _vector_struct(len(vec)).pack(*vec)
    a = array("f", vec)
    a.byteswap()
    return a.tobytes()


_FLOAT_TYPE = frozenset((float,))


def _is_finite_number(x: object) -> bool:
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _is_valid_vector(vec: object, dim: int | None) -> bool:
    if not isinstance(vec, list) or not vec:
        return False
    if dim is not None and len(vec) != dim:
        return False
    # Fast C-level check for the common exact-float path. Restricting to float
    # avoids exact-int cancellation hiding OverflowError values like
    # [10**400, -10**400] behind sum(vec) == 0.
    if set(map(type, vec)) == _FLOAT_TYPE:
        if math.isfinite(sum(vec)):
            return True
        return all(math.isfinite(x) for x in vec)
    return all(_is_finite_number(x) for x in vec)


def _decode(raw) -> list[float]:
    if isinstance(raw, (bytes, memoryview)):
        nbytes = raw.nbytes if isinstance(raw, memoryview) else len(raw)
        if sys.byteorder == "little" and (nbytes & 3) == 0:
            return list(_vector_struct(nbytes >> 2).unpack(raw))
        a = array("f")
        a.frombytes(raw)
        if sys.byteorder != "little":
            a.byteswap()
        return a.tolist()
    return json.loads(raw)


class EmbedCache:
    _HOT_MAX_ENTRIES = 1024

    def __init__(self, db_path: Path, *, read_only: bool = False,
                 max_rows: int | None = None) -> None:
        self._db_path = db_path
        self._read_only = read_only
        if read_only:
            # A repair needs the warm vectors, not cache bookkeeping. Opening
            # this connection as SQLite read-only prevents a large reindex from
            # competing with live serving/watchers for a write transaction.
            self._conn = sqlite3.connect(
                f"{db_path.resolve().as_uri()}?mode=ro",
                uri=True,
                check_same_thread=False,
            )
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute(f"PRAGMA cache_size=-{EMBED_CACHE_SIZE_KB}")
            self._conn.execute(f"PRAGMA mmap_size={EMBED_CACHE_MMAP_SIZE_BYTES}")
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            # check_same_thread=False because the FastAPI server may serve
            # concurrent requests; the lock below serializes writes.
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            # This file is shared by every vecgrep process on the box -- the serve
            # daemon, the watchers, and any one-shot reindex, all at once. In the
            # default rollback-journal mode a single writer takes an EXCLUSIVE lock
            # that blocks readers outright, so once get_many started touching
            # last_used (LRU), concurrent readers began failing with "database is
            # locked" and killed a long recovery run mid-flight. WAL lets readers
            # continue while one process writes; busy_timeout makes the writers
            # themselves queue instead of raising.
            self._conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA temp_store=MEMORY")
            self._conn.execute(f"PRAGMA cache_size=-{EMBED_CACHE_SIZE_KB}")
            self._conn.execute(f"PRAGMA mmap_size={EMBED_CACHE_MMAP_SIZE_BYTES}")
            self._conn.execute(
                f"PRAGMA journal_size_limit={EMBED_CACHE_JOURNAL_SIZE_LIMIT_BYTES}"
            )
            self._conn.executescript(_SCHEMA)
            self._migrate_last_used()
            self._conn.execute(_LRU_INDEX)
            self._conn.commit()
        self._lock = threading.Lock()
        # Resolved once per instance so tests can set the env before construction.
        # The service passes its settings value (config.json, env override).
        self._max_rows = _max_rows() if max_rows is None else int(max_rows)
        self._approx_rows: int | None = None
        self._cap_warned = False
        # Deferred LRU bookkeeping. See _TOUCH_FLUSH_SECONDS: hits accumulate
        # here and reach sqlite on a timer instead of one COMMIT per lookup.
        self._pending_touch: OrderedDict[tuple[str, str], int] = OrderedDict()
        self._last_flush = time.monotonic()
        # Bounded in-memory hot LRU keyed strictly by (identity, sha256_hex).
        # Never retains raw text; validated against SQLite (inode, data_version)
        # so cross-process writes/clears/replacements invalidate immediately.
        self._hot: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        # A first bulk read records only the key. Re-reading it admits the
        # decoded vector, so a one-pass index scan preserves hot query vectors.
        self._recent_bulk: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._hot_gen: tuple[int, int] | None = self._current_db_gen_locked()

    def _clear_hot_locked(self) -> None:
        self._hot.clear()
        self._recent_bulk.clear()
        self._hot_gen = None

    def _current_db_gen_locked(self) -> tuple[int, int] | None:
        try:
            st_ino = os.stat(self._db_path).st_ino
            row = self._conn.execute("PRAGMA data_version").fetchone()
            return (st_ino, int(row[0])) if row is not None else None
        except (OSError, sqlite3.Error):
            return None

    def _validate_hot_locked(self) -> bool:
        gen = self._current_db_gen_locked()
        if gen is None:
            self._clear_hot_locked()
            self._approx_rows = None
            return False
        if gen != self._hot_gen:
            self._hot.clear()
            self._recent_bulk.clear()
            self._hot_gen = gen
            self._approx_rows = None
        return True

    def _hot_put_locked(self, identity: str, sha: str, vec: list[float]) -> None:
        key = (identity, sha)
        self._hot[key] = list(vec)
        self._hot.move_to_end(key)
        while len(self._hot) > self._HOT_MAX_ENTRIES:
            self._hot.popitem(last=False)

    def _migrate_last_used(self) -> None:
        """Add the LRU column to a cache created before it existed.

        An established cache is worth real money in embedding calls, so this
        upgrades in place rather than dropping the table. ADD COLUMN with a
        constant default is metadata-only in sqlite, so it stays fast even on a
        multi-gigabyte file. Existing rows land at last_used=0, which correctly
        marks them as the coldest things in the cache until something reads them.
        """
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(embed_cache)")}
        if "last_used" not in cols:
            self._conn.execute(
                "ALTER TABLE embed_cache ADD COLUMN last_used INTEGER NOT NULL DEFAULT 0"
            )

    @staticmethod
    def _sha(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _now() -> int:
        # Wall clock in ns: it has to persist across processes, so a per-process
        # counter would not order correctly between runs.
        return time.time_ns()

    def get_many(
        self,
        identity: str,
        texts: list[str],
        *,
        hashes: list[str] | None = None,
    ) -> dict[str, list[float]]:
        """Return {sha: vector} for every cached text. Missing keys are absent."""
        if not texts:
            return {}
        shas = (
            hashes
            if hashes is not None and len(hashes) == len(texts)
            else [self._sha(t) for t in texts]
        )
        out: dict[str, list[float]] = {}
        unique_shas = list(dict.fromkeys(shas))
        # Chunk in groups of 500 to keep the SQL parameter count safe.
        with self._lock:
            hot_ok = self._validate_hot_locked()
            missing: list[str]
            if hot_ok and self._hot:
                missing = []
                for sha in unique_shas:
                    hk = (identity, sha)
                    cached_vec = self._hot.get(hk)
                    if cached_vec is not None:
                        self._hot.move_to_end(hk)
                        out[sha] = cached_vec.copy()
                    else:
                        missing.append(sha)
            else:
                missing = unique_shas
            if missing:
                # Admit reusable batches that fit. A larger sequential scan
                # can still use existing hits without displacing the hot set.
                cache_in_hot = hot_ok and len(shas) <= self._HOT_MAX_ENTRIES
                for i in range(0, len(missing), 500):
                    batch = missing[i : i + 500]
                    placeholders = _qmarks(len(batch))
                    cur = self._conn.execute(
                        f"SELECT text_sha, vector FROM embed_cache "
                        f"WHERE identity = ? AND text_sha IN ({placeholders})",
                        [identity, *batch],
                    )
                    for sha, raw in cur:
                        vec = _decode(raw)
                        out[sha] = vec
                        if cache_in_hot:
                            key = (identity, sha)
                            if len(shas) <= 16 or key in self._recent_bulk:
                                self._recent_bulk.pop(key, None)
                                self._hot_put_locked(identity, sha, vec)
                            else:
                                self._recent_bulk[key] = None
                                if len(self._recent_bulk) > self._HOT_MAX_ENTRIES:
                                    self._recent_bulk.popitem(last=False)
            if out and not self._read_only:
                # A read is what makes an entry worth keeping -- but recording
                # that must not cost a disk write. Buffer in memory and let the
                # timer below flush; see _TOUCH_FLUSH_SECONDS.
                now = self._now()
                for sha in out:
                    key = (identity, sha)
                    existed = key in self._pending_touch
                    self._pending_touch[key] = now
                    if existed:
                        self._pending_touch.move_to_end(key)
                self._maybe_flush_touches_locked()
        return out

    def _maybe_flush_touches_locked(self) -> None:
        now = time.monotonic()
        due = now - self._last_flush >= _TOUCH_FLUSH_SECONDS
        if due and self._max_rows > 0 and self._approx_rows is None:
            # A read-only workload can reach this point before its first put,
            # or after a different process invalidates the row estimate.
            try:
                self._approx_rows = self._count_rows_locked()
            except sqlite3.Error:
                pass
        if (self._max_rows > 0 and self._approx_rows is not None
                and self._approx_rows >= self._max_rows * _TOUCH_FLUSH_FRACTION):
            if due:
                self._flush_touches_locked()
            return

        # Keep recent hits for explicit flushes or a sudden jump to eviction.
        # Below the threshold the buffer otherwise has no periodic drain.
        while len(self._pending_touch) > _TOUCH_BUFFER_LIMIT_BELOW_THRESHOLD:
            self._pending_touch.popitem(last=False)
        if due:
            self._last_flush = now

    def _flush_touches_locked(
        self,
        *,
        in_transaction: bool = False,
        skip_keys: set[tuple[str, str]] | None = None,
    ) -> None:
        """Persist buffered last_used stamps. Caller must hold self._lock.

        BEST EFFORT, always. This is bookkeeping for the eviction order --
        losing it costs nothing but a slightly worse choice of victim later.
        Letting it raise costs a whole reindex, which is exactly what happened
        when contention on the shared cache first surfaced. A cache lookup must
        never be able to fail the embed it was supposed to make cheaper.
        When `in_transaction=True`, uses a SAVEPOINT so the caller's outer
        write transaction is never committed or rolled back early.
        """
        self._last_flush = time.monotonic()
        if not self._pending_touch or self._read_only:
            self._pending_touch.clear()
            return
        pending, self._pending_touch = self._pending_touch, OrderedDict()
        by_identity: dict[str, list[str]] = {}
        max_stamp: dict[str, int] = {}
        for (identity, sha), stamp in pending.items():
            if skip_keys and (identity, sha) in skip_keys:
                continue
            by_identity.setdefault(identity, []).append(sha)
            if identity not in max_stamp or stamp > max_stamp[identity]:
                max_stamp[identity] = stamp
        if not by_identity:
            return
        if in_transaction:
            try:
                self._conn.execute("SAVEPOINT embed_cache_touch_flush")
                try:
                    for identity, shas in by_identity.items():
                        self._touch_locked(identity, shas, now=max_stamp[identity])
                except sqlite3.Error:
                    try:
                        self._conn.execute("ROLLBACK TO SAVEPOINT embed_cache_touch_flush")
                        self._conn.execute("RELEASE SAVEPOINT embed_cache_touch_flush")
                    except sqlite3.Error:
                        pass
                    return
                self._conn.execute("RELEASE SAVEPOINT embed_cache_touch_flush")
            except sqlite3.Error:
                pass
            return
        try:
            for identity, shas in by_identity.items():
                self._touch_locked(identity, shas, now=max_stamp[identity])
            self._conn.commit()
        except sqlite3.Error:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass

    def flush_touches(self) -> None:
        """Persist buffered LRU stamps now (shutdown, or before a snapshot)."""
        with self._lock:
            self._flush_touches_locked()

    def close(self) -> None:
        """Flush deferred bookkeeping, then drop the connection."""
        with self._lock:
            self._clear_hot_locked()
            self._flush_touches_locked()
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def _touch_locked(self, identity: str, shas: list[str], *, now: int | None = None) -> None:
        """Mark rows as freshly used. Caller must hold self._lock."""
        now = self._now() if now is None else now
        for i in range(0, len(shas), 500):
            batch = shas[i : i + 500]
            placeholders = _qmarks(len(batch))
            self._conn.execute(
                f"UPDATE embed_cache SET last_used = ? "
                f"WHERE identity = ? AND text_sha IN ({placeholders})",
                [now, identity, *batch],
            )

    def _count_existing_locked(self, identity: str, unique_shas: list[str]) -> int:
        existing = 0
        for i in range(0, len(unique_shas), 500):
            batch = unique_shas[i : i + 500]
            placeholders = _qmarks(len(batch))
            row = self._conn.execute(
                f"SELECT COUNT(1) FROM embed_cache "
                f"WHERE identity = ? AND text_sha IN ({placeholders})",
                [identity, *batch],
            ).fetchone()
            existing += int(row[0]) if row is not None else 0
        return existing

    def put_many(
        self,
        identity: str,
        texts: list[str],
        vectors: list[list[float]],
        dim: int | None = None,
        *,
        hashes: list[str] | None = None,
    ) -> None:
        if not texts:
            return
        if self._read_only:
            return
        deduped: dict[str, list[float]] = {}
        if hashes is not None and len(hashes) == len(texts):
            pairs_iter = zip(hashes, vectors)
        else:
            sha_by_text: dict[str, str] = {}
            pairs_list: list[tuple[str, list[float]]] = []
            for t, v in zip(texts, vectors):
                sha = sha_by_text.get(t)
                if sha is None:
                    sha = self._sha(t)
                    sha_by_text[t] = sha
                pairs_list.append((sha, v))
            pairs_iter = pairs_list
        for h, v in pairs_iter:
            if _is_valid_vector(v, dim) and any(v):
                deduped.pop(h, None)
                deduped[h] = v
        if not deduped:
            return
        valid_pairs = list(deduped.items())
        now = self._now()
        # Keep the one-row statement for small puts. For bulk writes, bind
        # a flat batch at a time and pack all blobs before taking the lock.
        size = min(len(valid_pairs), _INSERT_BATCH) if len(valid_pairs) >= 8 else 1
        rows: list[tuple[str | int | bytes, ...]]
        if size == 1:
            rows = [(identity, now, h, _encode(v)) for h, v in valid_pairs]
        else:
            rows = []
            for i in range(0, len(valid_pairs), size):
                params: list[str | int | bytes] = []
                for h, v in valid_pairs[i : i + size]:
                    params.extend((identity, now, h, _encode(v)))
                rows.append(tuple(params))
        tail = len(valid_pairs) % size
        remainder = rows.pop() if tail else None
        unique_shas = list(deduped)
        skip_keys = {(identity, h) for h in unique_shas}
        with self._lock:
            # Flush deferred LRU stamps before opening the write transaction so
            # eviction never commits or rolls back an in-flight put_many().
            if (
                self._pending_touch
                and self._max_rows > 0
                and (
                    self._approx_rows is None
                    or self._approx_rows + len(unique_shas) > self._max_rows
                )
            ):
                self._flush_touches_locked(skip_keys=skip_keys)
            try:
                # Acquire the SQLite write lock BEFORE checking (inode, data_version)
                # so no external commit can interleave between validation and our
                # write. Same-connection commits never change PRAGMA data_version,
                # so we intentionally do NOT re-read _hot_gen after commit(); any
                # subsequent external commit will bump data_version and invalidate
                # _hot on the very next read.
                self._conn.execute("BEGIN IMMEDIATE")
                hot_ok = self._validate_hot_locked()
                inserted_new = len(unique_shas)
                if self._max_rows > 0 and self._approx_rows is not None:
                    existing = self._count_existing_locked(identity, unique_shas)
                    inserted_new = max(0, len(unique_shas) - existing)
                self._conn.executemany(_insert_sql(size), rows)
                if remainder is not None:
                    self._conn.execute(_insert_sql(tail), remainder)
                if self._approx_rows is not None:
                    self._approx_rows += inserted_new
                evicted = self._evict_over_cap_locked(
                    in_transaction=True,
                    skip_keys=skip_keys,
                )
                self._conn.commit()
                for key in skip_keys:
                    self._pending_touch.pop(key, None)
                if evicted > 0 or not hot_ok:
                    self._clear_hot_locked()
                elif len(valid_pairs) <= 16:
                    for h, v in valid_pairs:
                        self._hot_put_locked(identity, h, v)
                elif self._hot or self._recent_bulk:
                    # Bulk writes warm on demand from the stored float32s.
                    for h, _ in valid_pairs:
                        key = (identity, h)
                        self._hot.pop(key, None)
                        self._recent_bulk.pop(key, None)
            except sqlite3.OperationalError as exc:
                # The cache is shared by the API server and every indexer. A
                # long writer can outlive busy_timeout; the freshly computed
                # vectors are still valid, so cache persistence must remain a
                # best-effort optimisation rather than fail the search/index.
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                self._clear_hot_locked()
                self._approx_rows = None
                logger.warning("embed cache write skipped: %s", exc)
            except sqlite3.Error:
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    pass
                self._clear_hot_locked()
                self._approx_rows = None
                raise

    def _evict_over_cap_locked(
        self,
        *,
        in_transaction: bool = False,
        skip_keys: set[tuple[str, str]] | None = None,
    ) -> int:
        """Drop the coldest rows if over the cap. Caller must hold self._lock.

        Coldest = lowest last_used (LRU), ties broken by insertion order. This
        replaced eviction by rowid (FIFO), which discards an entry that is read
        every day purely because it was written first. Note that LRU does NOT
        rescue an undersized cache: it protects entries that have been read, and
        a one-pass repair has not read its pending entries yet. Sizing the cap
        above the corpus is what makes repair cheap; this only stops steady-state
        search traffic from evicting its own hot set.

        sqlite reuses the freed pages for subsequent inserts, so the file
        stabilizes near the cap instead of growing forever. No VACUUM needed.
        """
        if self._max_rows <= 0:
            return 0
        if self._approx_rows is None:
            self._approx_rows = self._count_rows_locked()

        threshold = self._max_rows * _CAP_WARN_FRACTION
        if self._approx_rows >= threshold:
            if not self._cap_warned:
                self._cap_warned = True
                logger.warning(
                    "embed cache at %d rows, %.0f%% of its cap of %d; a cap below the "
                    "corpus size turns a repair into a full re-embed -- raise "
                    "embed_cache_max_rows in config.json (or VECGREP_EMBED_CACHE_MAX_ROWS "
                    "in every vecgrep process) before it binds",
                    self._approx_rows,
                    100.0 * self._approx_rows / self._max_rows,
                    self._max_rows,
                )
        else:
            self._cap_warned = False

        if self._approx_rows <= self._max_rows:
            return 0

        # Buffered reads are what protect a hot row. Land them before choosing
        # a victim, or eviction ranks by a stale last_used and drops exactly
        # the entries the deferral was meant to keep.
        self._flush_touches_locked(
            in_transaction=in_transaction,
            skip_keys=skip_keys,
        )
        total = self._count_rows_locked()
        self._approx_rows = total
        if total <= self._max_rows:
            return 0

        overage = total - self._max_rows
        to_evict = overage if self._max_rows < 100 else max(overage, self._max_rows // 20)
        logger.warning(
            "embed cache over cap: evicting %d coldest of %d rows "
            "(embed_cache_max_rows / VECGREP_EMBED_CACHE_MAX_ROWS=%d)",
            to_evict,
            total,
            self._max_rows,
        )
        cur = self._conn.execute(
            "DELETE FROM embed_cache WHERE rowid IN "
            "(SELECT rowid FROM embed_cache ORDER BY last_used ASC, rowid ASC LIMIT ?)",
            (to_evict,),
        )
        deleted = cur.rowcount if cur.rowcount != -1 else to_evict
        self._approx_rows = total - deleted
        return deleted

    def _count_rows_locked(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM embed_cache").fetchone()[0])

    def stats(self) -> dict:
        with self._lock:
            cur = self._conn.execute(
                "SELECT identity, COUNT(*) FROM embed_cache GROUP BY identity"
            )
            return {row[0]: row[1] for row in cur.fetchall()}

    def stats_bytes(self) -> dict[str, dict]:
        """{identity: {rows, bytes}} -- bytes is the stored vector payload
        (JSON text or float32 blob), which is what actually fills the file."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT identity, COUNT(*), COALESCE(SUM(LENGTH(vector)), 0) "
                "FROM embed_cache GROUP BY identity"
            )
            return {row[0]: {"rows": row[1], "bytes": row[2]} for row in cur.fetchall()}

    def compact(self, *, vacuum: bool = True, batch: int = 2000) -> dict:
        """Rewrite legacy JSON rows as float32 blobs, then optionally VACUUM so
        the file actually shrinks (sqlite reuses freed pages but never returns
        them without a VACUUM; VACUUM needs up to 2x the file in free disk).
        Safe to run against a live cache: work is done in small committed
        batches under the busy timeout, so writers queue rather than fail."""
        if self._read_only:
            raise RuntimeError("embed cache is read-only")
        converted = already = 0
        while True:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT rowid, vector FROM embed_cache "
                    "WHERE typeof(vector) = 'text' LIMIT ?", (batch,)
                ).fetchall()
                if not rows:
                    break
                self._conn.executemany(
                    "UPDATE embed_cache SET vector = ? WHERE rowid = ?",
                    [(_encode(json.loads(raw)), rid) for rid, raw in rows],
                )
                self._conn.commit()
            converted += len(rows)
        with self._lock:
            (already,) = self._conn.execute(
                "SELECT COUNT(*) FROM embed_cache WHERE typeof(vector) = 'blob'"
            ).fetchone()
            already -= converted
            if vacuum:
                self._conn.execute("VACUUM")
                # In WAL mode VACUUM writes the rebuilt database INTO the WAL;
                # the main file only shrinks once that WAL is checkpointed,
                # which a long-lived reader (vecgrep-serve) can defer forever.
                # Best effort: if a reader pins it, the size settles on the
                # next restart instead.
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            if converted or vacuum:
                self._clear_hot_locked()
        return {"converted": converted, "already_blob": already, "vacuumed": vacuum}

    def sweep(
        self,
        keep: dict[str, set[str]],
        *,
        identities: list[str] | None = None,
        dry_run: bool = False,
        max_delete_fraction: float | None = None,
    ) -> dict[str, int]:
        """Delete every row whose (identity, sha) is not in `keep`.

        `keep` maps identity -> set of text shas some live corpus still holds.
        An identity absent from `keep` (a model no corpus uses any more) is
        entirely orphaned. `identities` restricts the sweep to those
        identities; default is every identity present. Returns
        {identity: rows deleted (or would be, under dry_run)}.

        `max_delete_fraction` is the rail for unattended runs: a keep-set built
        while a corpus is empty or mid-rebuild makes most of the cache look
        orphaned, and sweeping at that moment destroys exactly the vectors
        that make the rebuild cheap. When the scoped deletion would exceed the
        fraction, the sweep aborts loudly having deleted nothing. Dry runs are
        exempt -- they are how the damage gets investigated.
        """
        if self._read_only and not dry_run:
            raise RuntimeError("embed cache is read-only")
        out: dict[str, int] = {}
        victims_by_ident: dict[str, list[str] | None] = {}
        with self._lock:
            present = [r[0] for r in self._conn.execute(
                "SELECT DISTINCT identity FROM embed_cache").fetchall()]
            scoped_rows = 0
            for ident in present:
                if identities is not None and ident not in identities:
                    continue
                keep_shas = keep.get(ident, set())
                if not keep_shas:
                    out[ident] = self._conn.execute(
                        "SELECT COUNT(*) FROM embed_cache WHERE identity = ?", (ident,)
                    ).fetchone()[0]
                    if not dry_run:
                        scoped_rows += out[ident]
                        victims_by_ident[ident] = None
                    continue
                if dry_run:
                    cur = self._conn.execute(
                        "SELECT text_sha FROM embed_cache WHERE identity = ?", (ident,))
                    out[ident] = sum(
                        sum(1 for (sha,) in batch if sha not in keep_shas)
                        for batch in iter(lambda: cur.fetchmany(8192), [])
                    )
                    continue
                # The covering index already contains the rowid. Group nearby
                # victims in the same commit so we don't rewrite the same
                # vector pages in every batch. Delete by key, since a writer
                # can reuse a rowid between commits.
                cur = self._conn.execute(
                    "SELECT rowid, text_sha FROM embed_cache WHERE identity = ?", (ident,))
                # Bucket by row range instead of retaining and sorting one
                # (rowid, sha) pair per victim in a multi-million-row cache.
                groups: dict[int, list[str]] = defaultdict(list)
                while batch := cur.fetchmany(8192):
                    scoped_rows += len(batch)
                    for rowid, sha in batch:
                        if sha not in keep_shas:
                            groups[rowid // _SWEEP_BATCH].append(sha)
                victims = [sha for group in sorted(groups) for sha in groups[group]]
                groups.clear()
                out[ident] = len(victims)
                victims_by_ident[ident] = victims
            total_victims = sum(out.values())
            if (
                not dry_run
                and max_delete_fraction is not None
                and scoped_rows
                and total_victims / scoped_rows > max_delete_fraction
            ):
                raise RuntimeError(
                    f"sweep would delete {total_victims} of {scoped_rows} rows "
                    f"({total_victims / scoped_rows:.0%}), over the "
                    f"max delete fraction {max_delete_fraction:.0%}; refusing. "
                    "If the corpora really did shrink this much, re-run without "
                    "the limit after checking them."
                )
            if not dry_run:
                removed = 0
                commit_every = max(1, _SWEEP_COMMIT_EVERY)
                delete_batch = min(_SWEEP_DELETE_MAX_BATCH, commit_every)
                for ident, victims in victims_by_ident.items():
                    if victims is None:
                        remaining = out[ident]
                        while remaining > 0:
                            limit = min(commit_every, remaining)
                            cur = self._conn.execute(
                                "DELETE FROM embed_cache WHERE rowid IN ("
                                "SELECT rowid FROM embed_cache WHERE identity = ? LIMIT ?)",
                                (ident, limit),
                            )
                            n_del = max(0, cur.rowcount)
                            if not n_del:
                                break
                            self._conn.commit()
                            removed += n_del
                            remaining -= n_del
                            if n_del < limit:
                                break
                        continue
                    if not victims:
                        continue
                    since_commit = 0
                    for i in range(0, len(victims), delete_batch):
                        part = victims[i:i + delete_batch]
                        self._conn.execute(
                            f"DELETE FROM embed_cache WHERE identity = ? AND text_sha IN "
                            f"({_qmarks(len(part))})",
                            [ident, *part],
                        )
                        since_commit += len(part)
                        removed += len(part)
                        if since_commit >= commit_every:
                            self._conn.commit()
                            since_commit = 0
                    if since_commit:
                        self._conn.commit()
                if removed:
                    self._approx_rows = None
                self._clear_hot_locked()
        return {k: v for k, v in out.items() if v or dry_run}

    def clear(self, identity: str | None = None) -> int:
        if self._read_only:
            raise RuntimeError("embed cache is read-only")
        with self._lock:
            if identity:
                cur = self._conn.execute(
                    "DELETE FROM embed_cache WHERE identity = ?", (identity,)
                )
                self._approx_rows = None
            else:
                cur = self._conn.execute("DELETE FROM embed_cache")
                self._approx_rows = 0
            self._conn.commit()
            self._clear_hot_locked()
            return cur.rowcount


class CachedBackend(EmbedBackend):
    """Transparent caching wrapper around any EmbedBackend.

    Cache is keyed on the wrapped backend's `identity` so two backends with
    different models live in the same DB without collision.

    Set `bypass=True` on a per-call basis (e.g. during --force reindex) to
    skip the cache and overwrite stale entries with fresh embeddings.
    """

    def __init__(self, inner: EmbedBackend, cache: EmbedCache) -> None:
        self._inner = inner
        self._cache = cache
        self.name = inner.name
        self.model = inner.model
        self.dim = inner.dim
        self._identity = getattr(inner, "identity", f"{inner.name}:{inner.model}")
        self.bypass = False

    @property
    def identity(self) -> str:
        return self._identity

    def close(self) -> None:
        closer = getattr(self._inner, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001, S110 -- best-effort resource cleanup
                pass

    def embed_one(self, text: str) -> list[float]:
        # An ingestion fallback may have cached a zero vector. It is never a
        # valid query embedding, and must not suppress dependency failover.
        sha = EmbedCache._sha(text)
        cached = (
            self._cache.get_many(self._identity, [text], hashes=[sha])
            if not self.bypass
            else {}
        )
        vector = cached.get(sha)
        if not _is_valid_vector(vector, self.dim) or not any(vector):  # type: ignore[arg-type]
            vector = self._inner.embed_one(text)
            if not _is_valid_vector(vector, self.dim) or not any(vector):
                raise EmbedBackendError("Embedding backend could not produce a valid query vector.")
            self._cache.put_many(self._identity, [text], [vector], self.dim, hashes=[sha])
        return vector  # type: ignore[return-value]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        identity = self._identity
        sha_by_text: dict[str, str] = {}
        shas: list[str] = []
        for t in texts:
            sha = sha_by_text.get(t)
            if sha is None:
                sha = EmbedCache._sha(t)
                sha_by_text[t] = sha
            shas.append(sha)
        if self.bypass:
            # Refresh: re-embed everything, overwrite cache entries.
            vectors = self._inner.embed(texts)
            if len(vectors) != len(texts):
                raise EmbedBackendError(
                    f"Embedding backend returned {len(vectors)} vectors for {len(texts)} inputs."
                )
            self._cache.put_many(identity, texts, vectors, self.dim, hashes=shas)
            return vectors
        raw_cached = self._cache.get_many(identity, texts, hashes=shas)
        cached = {
            sha: vec for sha, vec in raw_cached.items()
            if _is_valid_vector(vec, self.dim)
        }
        # One entry per distinct missing text: a batch that repeats a text
        # embeds it once and every occurrence shares the result.
        missing: dict[str, str] = {}
        for sha, text in zip(shas, texts):
            if sha not in cached and sha not in missing:
                missing[sha] = text
        if missing:
            missing_shas = list(missing)
            missing_texts = list(missing.values())
            chunk_step = max(int(getattr(self._inner, "batch_size", 64) or 64) * 4, 256)
            for start in range(0, len(missing_texts), chunk_step):
                end = start + chunk_step
                sub_texts = missing_texts[start:end]
                sub_hashes = missing_shas[start:end]
                sub_vectors = self._inner.embed(sub_texts)
                if len(sub_vectors) != len(sub_texts):
                    raise EmbedBackendError(
                        f"Embedding backend returned {len(sub_vectors)} vectors "
                        f"for {len(sub_texts)} inputs."
                    )
                self._cache.put_many(
                    identity, sub_texts, sub_vectors, self.dim, hashes=sub_hashes
                )
                for sha, vec in zip(sub_hashes, sub_vectors):
                    cached[sha] = vec
        return [cached[s] for s in shas]
