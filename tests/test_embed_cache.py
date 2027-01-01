from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from vecgrep.backend.embed.base import EmbedBackend
from vecgrep.backend.embed.cache import DEFAULT_MAX_ROWS, CachedBackend, EmbedCache
from vecgrep.backend.store.corpora import Corpus, CorpusRegistry


class _Counting(EmbedBackend):
    name = "fake"
    model = "fake-1"
    dim = 4
    batch_size: int = 0

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(t) % 7), 0.0, 0.0, 0.0] for t in texts]


def test_cache_hits_skip_inner_calls(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    wrapped = CachedBackend(inner, cache)

    wrapped.embed(["hello", "world"])
    assert inner.calls == 1

    # Same texts: should hit cache, no new inner call.
    wrapped.embed(["hello", "world"])
    assert inner.calls == 1

    # New text: only the new one goes through.
    wrapped.embed(["hello", "world", "newbie"])
    assert inner.calls == 2


def test_cache_keys_per_identity(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")

    inner_a = _Counting()
    inner_a.name = "fake"
    inner_a.model = "model-a"
    a = CachedBackend(inner_a, cache)

    inner_b = _Counting()
    inner_b.name = "fake"
    inner_b.model = "model-b"
    b = CachedBackend(inner_b, cache)

    a.embed(["hello"])
    b.embed(["hello"])  # should NOT hit a's cache despite identical text
    assert inner_b.calls == 1


def test_cache_persists_across_instances(tmp_path):
    db = tmp_path / "embed.db"

    cache1 = EmbedCache(db)
    inner1 = _Counting()
    CachedBackend(inner1, cache1).embed(["persistent"])
    assert inner1.calls == 1

    # Fresh process-equivalent: new EmbedCache pointing at same db.
    cache2 = EmbedCache(db)
    inner2 = _Counting()
    CachedBackend(inner2, cache2).embed(["persistent"])
    assert inner2.calls == 0  # cache hit


def test_clear_drops_entries(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    wrapped = CachedBackend(inner, cache)
    wrapped.embed(["a", "b", "c"])
    assert sum(cache.stats().values()) == 3

    cache.clear()
    assert cache.stats() == {}


def test_cap_evicts_least_recently_used(tmp_path, monkeypatch):
    """Eviction is LRU, not insertion order.

    This used to assert FIFO (drop the lowest rowid). That policy is actively
    harmful: a sequential re-index walks a corpus in roughly insertion order,
    so evicting the oldest rows drops precisely the entries the walk is about
    to ask for. Reading an entry has to protect it.
    """
    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "10")
    cache = EmbedCache(tmp_path / "embed.db")

    first = [f"first-{i}" for i in range(5)]
    second = [f"second-{i}" for i in range(5)]
    cache.put_many("id", first, [[float(i + 1)] for i in range(5)])
    cache.put_many("id", second, [[float(i + 1)] for i in range(5)])
    assert sum(cache.stats().values()) == 10

    # Touch the OLDER batch. Under FIFO these are next to die; under LRU the
    # read makes them the freshest thing in the cache.
    assert len(cache.get_many("id", first)) == 5

    third = [f"third-{i}" for i in range(5)]
    cache.put_many("id", third, [[float(i + 1)] for i in range(5)])
    assert sum(cache.stats().values()) == 10

    assert len(cache.get_many("id", first)) == 5, "recently read rows must survive"
    assert cache.get_many("id", second) == {}, "untouched rows are the eviction target"
    assert len(cache.get_many("id", third)) == 5


def test_warm_corpus_reindexes_without_embedding(tmp_path, monkeypatch):
    """The whole point of the cache: repairing a corpus that is already warm
    must not call the embedding backend at all. Holds only while the cap is at
    least the corpus size -- see the thrash test below for what happens when it
    is not."""
    corpus = [f"chunk-{i:04d}" for i in range(60)]
    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", str(len(corpus)))
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    cache.put_many(
        inner.identity,
        corpus,
        [[float(i + 1), 0.0, 0.0, 0.0] for i in range(len(corpus))],
        dim=inner.dim,
    )

    wrapped = CachedBackend(inner, cache)
    for i in range(0, len(corpus), 10):
        wrapped.embed(corpus[i : i + 10])

    assert inner.calls == 0, "a warm corpus must re-index without any embedding"


def test_cap_below_corpus_size_thrashes_every_pass(tmp_path, monkeypatch):
    """Why the default cap must exceed a real corpus.

    A cap smaller than the corpus cannot hold it, so a one-pass walk evicts
    entries it has not reached yet and the next pass re-embeds everything. No
    eviction policy saves this -- LRU protects entries that have been *read*,
    and a repair walk has not read its pending entries yet. Sizing the cap is
    the fix; this test exists so nobody "optimises" the cap back down and
    quietly reintroduces a full re-embed on every repair.
    """
    corpus = [f"chunk-{i:04d}" for i in range(60)]
    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "20")  # a third of the corpus
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    wrapped = CachedBackend(inner, cache)

    for _ in range(2):
        for i in range(0, len(corpus), 10):
            wrapped.embed(corpus[i : i + 10])

    # 6 batches per pass; an adequately sized cache would make pass 2 free.
    assert inner.calls > 6, "undersized cache re-embeds on the second pass too"


def test_legacy_db_without_last_used_migrates(tmp_path):
    """An existing cache predates the LRU column and must not be thrown away."""
    db = tmp_path / "embed.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE embed_cache (identity TEXT NOT NULL, text_sha TEXT NOT NULL, "
        "vector TEXT NOT NULL, PRIMARY KEY (identity, text_sha))"
    )
    conn.execute(
        "INSERT INTO embed_cache (identity, text_sha, vector) VALUES (?, ?, ?)",
        ("fake:fake-1", EmbedCache._sha("legacy"), "[1.0, 0.0, 0.0, 0.0]"),
    )
    conn.commit()
    conn.close()

    cache = EmbedCache(db)
    cols = {r[1] for r in cache._conn.execute("PRAGMA table_info(embed_cache)")}
    assert "last_used" in cols
    # The pre-existing row survives the migration and still serves a hit.
    inner = _Counting()
    assert CachedBackend(inner, cache).embed(["legacy"]) == [[1.0, 0.0, 0.0, 0.0]]
    assert inner.calls == 0


def test_default_cap_fits_a_large_corpus():
    """Guard the constant. A cap below a real corpus makes the cache worse than
    useless: the walk evicts its own pending hits and every repair re-embeds
    from scratch. Transcript corpora reach hundreds of thousands of chunks."""
    assert DEFAULT_MAX_ROWS >= 500_000


def _service_cap(vg_home, monkeypatch, config: dict) -> int:
    import json

    from vecgrep.backend import config as cfg_mod
    from vecgrep.backend.service import VecgrepService

    vg_home.mkdir(parents=True, exist_ok=True)
    (vg_home / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(cfg_mod, "_settings", None)
    svc = VecgrepService(ephemeral=False)
    try:
        assert svc._embed_cache is not None
        return svc._embed_cache._max_rows
    finally:
        svc.store.client.close()


def test_service_cache_cap_comes_from_config_json(vg_home, monkeypatch):
    # Every process reads config.json; an env var reaches only the processes
    # whose environment carries it, and any process left on the default evicts
    # a shared cache back down to that default on its next write.
    assert _service_cap(vg_home, monkeypatch, {"embed_cache_max_rows": 1_234_567}) == 1_234_567


def test_env_cache_cap_overrides_config_json(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "42")
    assert _service_cap(vg_home, monkeypatch, {"embed_cache_max_rows": 1_234_567}) == 42


# ─────────── concurrency (added 2026-08-07, after a live failure) ───────────
# The cache file is shared by every vecgrep process on a host: the serve
# daemon, the watchers, and any one-shot reindex. When get_many started
# touching last_used for LRU it turned every READER into a WRITER, and in
# sqlite's default rollback-journal mode one writer takes an EXCLUSIVE lock
# that shuts readers out. A long corpus recovery died mid-run on
# "sqlite3.OperationalError: database is locked" raised from a plain SELECT.

def test_reader_survives_a_concurrent_writer_holding_a_transaction(tmp_path):
    db = tmp_path / "embed.db"
    reader = EmbedCache(db)
    reader.put_many("id", ["a", "b"], [[1.0], [2.0]])

    # A second process mid-write, holding the lock.
    other = sqlite3.connect(str(db))
    other.execute("PRAGMA busy_timeout=10000")
    other.execute("BEGIN IMMEDIATE")
    other.execute(
        "INSERT OR REPLACE INTO embed_cache (identity, text_sha, vector, last_used) "
        "VALUES (?, ?, ?, ?)",
        ("id", EmbedCache._sha("c"), "[3.0]", 1),
    )
    try:
        # Must still serve the hit rather than raising.
        got = reader.get_many("id", ["a", "b"])
        assert len(got) == 2
    finally:
        other.rollback()
        other.close()


def test_cache_uses_wal_so_readers_do_not_block(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    mode = cache._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_touch_failure_never_breaks_a_lookup(tmp_path, monkeypatch):
    """Eviction bookkeeping is optional; the vector it returns is not."""
    cache = EmbedCache(tmp_path / "embed.db")
    cache.put_many("id", ["a"], [[9.0]])

    def boom(*_a, **_k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cache, "_touch_locked", boom)
    assert cache.get_many("id", ["a"]) == {EmbedCache._sha("a"): [9.0]}


def test_cache_write_contention_never_discards_fresh_vectors(tmp_path, monkeypatch):
    """Persistence is optional; a computed embedding is the real result."""
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    backend = CachedBackend(inner, cache)

    class LockedConnection:
        def __init__(self, inner):
            self.inner = inner

        def execute(self, *args, **kwargs):
            return self.inner.execute(*args, **kwargs)

        def executemany(self, *_a, **_k):
            raise sqlite3.OperationalError("database is locked")

        def rollback(self):
            return self.inner.rollback()

    monkeypatch.setattr(cache, "_conn", LockedConnection(cache._conn))
    assert backend.embed(["fresh"]) == [[5.0, 0.0, 0.0, 0.0]]
    assert inner.calls == 1


def test_read_only_cache_serves_hits_without_any_mutation(tmp_path):
    """Recovery may read a shared warm cache but must never contend on it."""
    db = tmp_path / "embed.db"
    writer = EmbedCache(db)
    writer.put_many("id", ["warm"], [[3.0]])
    before = writer._conn.execute(
        "SELECT last_used FROM embed_cache WHERE identity = ? AND text_sha = ?",
        ("id", EmbedCache._sha("warm")),
    ).fetchone()[0]

    reader = EmbedCache(db, read_only=True)
    assert reader.get_many("id", ["warm"]) == {EmbedCache._sha("warm"): [3.0]}
    reader.put_many("id", ["cold"], [[4.0]])

    after = writer._conn.execute(
        "SELECT last_used FROM embed_cache WHERE identity = ? AND text_sha = ?",
        ("id", EmbedCache._sha("warm")),
    ).fetchone()[0]
    cold = writer._conn.execute(
        "SELECT 1 FROM embed_cache WHERE identity = ? AND text_sha = ?",
        ("id", EmbedCache._sha("cold")),
    ).fetchone()
    assert after == before
    assert cold is None


# ── storage format + housekeeping (M4, 2026-08-17) ───────────────────────────
#
# The live cache reached 4.0 GB for 292k rows because every vector was a JSON
# text of ~13.8 KB. Rows are now float32 blobs (4 KB at 1024-dim); legacy JSON
# rows still read; `compact()` rewrites them; `sweep()` deletes rows no live
# corpus references so the cache stops being append-only.

def _raw_rows(db):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT identity, text_sha, vector FROM embed_cache").fetchall()
    finally:
        conn.close()


def test_new_rows_are_float32_blobs_that_round_trip(tmp_path):
    db = tmp_path / "embed.db"
    cache = EmbedCache(db)
    vec = [0.1234567, -0.75, 1e-3, 2.5]
    cache.put_many("id", ["t"], [vec])
    rows = _raw_rows(db)
    assert len(rows) == 1 and isinstance(rows[0][2], bytes)
    assert len(rows[0][2]) == 4 * len(vec)          # float32, not JSON text
    got = cache.get_many("id", ["t"])[EmbedCache._sha("t")]
    assert len(got) == 4
    for a, b in zip(got, vec):
        assert abs(a - b) < 1e-6                     # float32 precision


def test_legacy_json_rows_still_read_and_compact_converts_them(tmp_path):
    db = tmp_path / "embed.db"
    cache = EmbedCache(db)
    sha = EmbedCache._sha("old")
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO embed_cache (identity, text_sha, vector, last_used) VALUES (?,?,?,0)",
                 ("id", sha, "[1.0, 2.0, 3.0]"))
    conn.commit(); conn.close()
    assert cache.get_many("id", ["old"])[sha] == [1.0, 2.0, 3.0]
    cache.put_many("id", ["new"], [[4.0, 5.0, 6.0]])
    rep = cache.compact(vacuum=False)
    assert rep["converted"] == 1 and rep["already_blob"] == 1
    rows = {r[1]: r[2] for r in _raw_rows(db)}
    assert isinstance(rows[sha], bytes) and len(rows[sha]) == 12
    assert cache.get_many("id", ["old"])[sha] == [1.0, 2.0, 3.0]
    # idempotent
    assert cache.compact(vacuum=False)["converted"] == 0


def test_sweep_deletes_only_rows_outside_the_keep_set(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    live = ["a", "b"]
    dead = ["c", "d", "e"]
    cache.put_many("id", live + dead, [[1.0]] * 5)
    cache.put_many("other", ["x"], [[1.0]])
    keep = {"id": {EmbedCache._sha(t) for t in live}}
    dry = cache.sweep(keep, dry_run=True)
    assert dry == {"id": 3, "other": 1}
    assert sum(cache.stats().values()) == 6, "dry run must not delete"
    real = cache.sweep(keep)
    assert real == {"id": 3, "other": 1}
    assert cache.stats() == {"id": 2}
    assert len(cache.get_many("id", live)) == 2


def test_sweep_can_be_scoped_to_one_identity(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    cache.put_many("id", ["a", "dead"], [[1.0]] * 2)
    cache.put_many("other", ["x"], [[1.0]])
    got = cache.sweep({"id": {EmbedCache._sha("a")}}, identities=["id"])
    assert got == {"id": 1}
    assert cache.stats() == {"id": 1, "other": 1}, "identities outside the scope are untouched"


def test_stats_bytes_reports_per_identity_size(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    cache.put_many("id", ["a", "b"], [[1.0] * 8] * 2)
    s = cache.stats_bytes()
    assert s["id"]["rows"] == 2 and s["id"]["bytes"] == 2 * 8 * 4


# ── cap headroom warning ────────────────────────────────────────────────────
# The cap comment documents the failure mode (a cap below the corpus size
# turns a repair into a full overnight re-embed) but nothing watched for the
# approach. Found 2026-09-08 with the cache at 83% of cap and growing.

def _vecs(n: int) -> tuple[list[str], list[list[float]]]:
    return [f"t{i}" for i in range(n)], [[1.0, 0.0, 0.0, 0.0]] * n


@pytest.mark.parametrize("cap, rows, warns", [
    pytest.param(10, 9, True, id="near-cap-warns"),        # 90% of the cap
    pytest.param(10, 8, False, id="below-threshold-silent"),
    pytest.param(0, 50, False, id="cap-disabled-silent"),  # 0 means no cap, so no eviction either
])
def test_cap_warning_follows_headroom(tmp_path, caplog, monkeypatch, cap, rows, warns):
    import logging

    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", str(cap))
    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(rows)
    with caplog.at_level(logging.WARNING, logger="vecgrep.backend.embed.cache"):
        cache.put_many("id", texts, vecs)
    assert cache.stats() == {"id": rows}
    assert ("VECGREP_EMBED_CACHE_MAX_ROWS" in caplog.text) is warns, (
        "operator must be told which knob to raise before the cap binds"
    )


def test_cap_warning_fires_once_not_per_put(tmp_path, caplog, monkeypatch):
    import logging

    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "10")
    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(9)
    with caplog.at_level(logging.WARNING, logger="vecgrep.backend.embed.cache"):
        cache.put_many("id", texts, vecs)
        cache.put_many("id", *_vecs(9))  # same rows again, still at 90%
    warnings = [r for r in caplog.records if "VECGREP_EMBED_CACHE_MAX_ROWS" in r.message]
    assert len(warnings) == 1


def test_eviction_is_logged_when_cap_binds(tmp_path, caplog, monkeypatch):
    import logging

    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "5")
    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(8)
    with caplog.at_level(logging.WARNING, logger="vecgrep.backend.embed.cache"):
        cache.put_many("id", texts, vecs)
    assert cache.stats() == {"id": 5}
    assert any("evict" in r.message.lower() for r in caplog.records), (
        "the cap binding is the documented danger state; it must be visible"
    )


# ── sweep delete-fraction guard ─────────────────────────────────────────────
# An unattended sweep that runs while a corpus is empty or mid-rebuild would
# delete exactly the vectors that make the rebuild cheap. The guard makes a
# grossly lopsided sweep abort loudly instead of proceeding.

def test_sweep_guard_aborts_on_excessive_deletion(tmp_path):
    import pytest

    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(10)
    cache.put_many("id", texts, vecs)
    keep = {"id": {EmbedCache._sha(t) for t in texts[:2]}}  # would delete 8/10

    with pytest.raises(RuntimeError, match="fraction"):
        cache.sweep(keep, max_delete_fraction=0.5)
    assert cache.stats() == {"id": 10}, "an aborted sweep must delete nothing"


def test_sweep_guard_allows_within_fraction(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(10)
    cache.put_many("id", texts, vecs)
    keep = {"id": {EmbedCache._sha(t) for t in texts[:8]}}  # deletes 2/10

    got = cache.sweep(keep, max_delete_fraction=0.5)
    assert got == {"id": 2}
    assert cache.stats() == {"id": 8}


def test_sweep_guard_not_applied_to_dry_run(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    texts, vecs = _vecs(10)
    cache.put_many("id", texts, vecs)
    keep = {"id": set()}  # would delete everything

    got = cache.sweep(keep, dry_run=True, max_delete_fraction=0.5)
    assert got == {"id": 10}, "dry run reports the damage instead of refusing"
    assert cache.stats() == {"id": 10}


# --- steady-state write churn -------------------------------------------------
#
# The LRU bookkeeping turned every cache HIT into an UPDATE + COMMIT. With an
# index on last_used each touched row dirties a table page and an index page,
# measured at ~12 KB of WAL for a single-text lookup and 2.1 MB for a 500-text
# batch -- write amplification on a pure read path, on the SSD, forever. The
# fix buffers the timestamps in memory and flushes them on a timer, at
# shutdown, and before eviction needs them to pick a victim.

def _wal_size(cache) -> int:
    from pathlib import Path
    p = Path(cache._conn.execute("PRAGMA database_list").fetchone()[2] + "-wal")
    return p.stat().st_size if p.exists() else 0


def test_cache_hit_writes_nothing_to_disk(tmp_path):
    """A read must not cost a write. This is the whole point of the change."""
    cache = EmbedCache(tmp_path / "embed.db")
    cache.put_many("id", [f"t{i}" for i in range(200)], [[1.0]] * 200)
    cache._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = _wal_size(cache)

    for _ in range(5):
        cache.get_many("id", [f"t{i}" for i in range(200)])

    assert _wal_size(cache) == before


def test_buffered_touches_flush_on_close(tmp_path):
    """Deferred is not discarded: a clean shutdown persists the LRU order."""
    db = tmp_path / "embed.db"
    cache = EmbedCache(db)
    cache.put_many("id", ["warm"], [[1.0]])
    sha = EmbedCache._sha("warm")
    cache._conn.execute("UPDATE embed_cache SET last_used = 0")
    cache._conn.commit()

    cache.get_many("id", ["warm"])
    cache.close()

    conn = sqlite3.connect(str(db))
    (stored,) = conn.execute(
        "SELECT last_used FROM embed_cache WHERE text_sha = ?", (sha,)
    ).fetchone()
    assert stored > 0


def test_eviction_sees_pending_touches(tmp_path, monkeypatch):
    """A buffered read must still protect its row from being evicted."""
    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "3")
    cache = EmbedCache(tmp_path / "embed.db")
    cache.put_many("id", ["a", "b", "c"], [[1.0], [2.0], [3.0]])
    cache._conn.execute("UPDATE embed_cache SET last_used = 0")
    cache._conn.commit()

    # "a" is read (hot, buffered only), then a new row pushes us over the cap.
    cache.get_many("id", ["a"])
    cache.put_many("id", ["d"], [[4.0]])

    assert cache.get_many("id", ["a"]) == {EmbedCache._sha("a"): [1.0]}


@pytest.mark.parametrize("clock_start", [0.0, 5.0, 1_000_000.0])
def test_touches_flush_once_the_interval_elapses(tmp_path, monkeypatch, clock_start):
    """Flush at the elapsed-time boundary, regardless of monotonic origin."""
    import vecgrep.backend.embed.cache as cache_module

    now = clock_start
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now)
    monkeypatch.setattr(cache_module, "_TOUCH_FLUSH_SECONDS", 300.0)
    cache = EmbedCache(tmp_path / "embed.db", max_rows=5)
    cache.put_many("id", ["warm", "a", "b", "c"], [[1.0]] * 4)
    cache._conn.execute("UPDATE embed_cache SET last_used = 0 WHERE text_sha = ?",
                        (EmbedCache._sha("warm"),))
    cache._conn.commit()

    cache.get_many("id", ["warm"])
    def stamp():
        return cache._conn.execute("SELECT last_used FROM embed_cache WHERE text_sha = ?",
                                   (EmbedCache._sha("warm"),)).fetchone()[0]

    stored = stamp()
    assert stored == 0  # still buffered

    now = clock_start + 299.0
    cache.get_many("id", ["warm"])
    stored = stamp()
    assert stored == 0  # do not flush before the interval

    now = clock_start + 300.0
    cache.get_many("id", ["warm"])

    stored = stamp()
    assert stored > 0


def test_periodic_touches_skip_low_capacity_after_reopen(tmp_path, monkeypatch):
    from vecgrep.backend.embed import cache as cache_module

    db = tmp_path / "embed.db"
    writer = EmbedCache(db, max_rows=5)
    writer.put_many("id", ["warm", "a", "b"], [[1.0]] * 3)
    writer._conn.execute("UPDATE embed_cache SET last_used = 0")
    writer._conn.commit()
    now = 0.0
    monkeypatch.setattr(cache_module.time, "monotonic", lambda: now)
    monkeypatch.setattr(cache_module, "_TOUCH_FLUSH_SECONDS", 300.0)
    cache = EmbedCache(db, max_rows=5)
    statements = []
    cache._conn.set_trace_callback(statements.append)
    try:
        now = 300.0
        assert cache.get_many("id", ["warm"])
        assert cache._approx_rows == 3
        assert not any("UPDATE embed_cache" in sql for sql in statements)

        writer.put_many("id", ["c"], [[1.0]])
        now = 600.0
        assert cache.get_many("id", ["warm"])
        assert cache._approx_rows == 4
        assert any("UPDATE embed_cache" in sql for sql in statements)
    finally:
        cache.close()
        writer.close()


def test_put_many_refuses_all_zero_vectors(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    texts = ["good", "zero", "good2", "empty"]
    vectors = [
        [1.0, 2.0, 3.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [],
    ]
    cache.put_many("id", texts, vectors)

    assert cache.stats() == {"id": 2}
    hits = cache.get_many("id", texts)
    assert EmbedCache._sha("good") in hits
    assert EmbedCache._sha("good2") in hits
    assert EmbedCache._sha("zero") not in hits
    assert EmbedCache._sha("empty") not in hits

    # Entire batch of zeros/empty returns early and writes nothing
    cache.put_many("other", ["all_zero"], [[0.0, 0.0]])
    assert "other" not in cache.stats()


def test_flush_touches_coalesces_across_multiple_get_many_calls(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    texts_batch1 = [f"t{i}" for i in range(10)]
    texts_batch2 = [f"t{i}" for i in range(10, 25)]
    all_texts = texts_batch1 + texts_batch2
    cache.put_many("id", all_texts, [[float(i + 1)] for i in range(len(all_texts))])

    # First get_many sets pending touches for batch 1
    cache.get_many("id", texts_batch1)
    # Second get_many sets pending touches for batch 2
    cache.get_many("id", texts_batch2)

    class SpyingConnection:
        def __init__(self, inner):
            self.inner = inner
            self.updates = []

        def execute(self, sql, *args, **kwargs):
            if isinstance(sql, str) and "UPDATE embed_cache SET last_used" in sql:
                self.updates.append((sql, args, kwargs))
            return self.inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    spy_conn = SpyingConnection(cache._conn)
    cache._conn = cast(Any, spy_conn)
    cache.flush_touches()

    # Coalescing by identity produces exactly 1 UPDATE statement for < 500 keys
    assert len(spy_conn.updates) == 1, f"Expected 1 coalesced UPDATE, got {len(spy_conn.updates)}"
    _, params, _ = spy_conn.updates[0]
    assert len(params[0]) == 27  # [now, identity, *25_shas]

    # Verify per-500-keys chunking: 600 keys across 2 calls coalesce into 2 UPDATEs
    texts_600_a = [f"k{i}" for i in range(300)]
    texts_600_b = [f"k{i}" for i in range(300, 600)]
    cache.put_many("bulk", texts_600_a + texts_600_b, [[1.0]] * 600)
    cache.get_many("bulk", texts_600_a)
    cache.get_many("bulk", texts_600_b)

    spy_conn.updates.clear()
    cache.flush_touches()

    assert len(spy_conn.updates) == 2  # ceil(600 / 500) = 2


def test_corpus_registry_stat_cache_and_include_sources(tmp_path, monkeypatch):
    import json
    path = tmp_path / "corpora.json"
    reg = CorpusRegistry(path)

    c = Corpus(
        name="test_c",
        embed_backend="ollama",
        embed_model="bge-m3",
        dim=1024,
        sources=["/path/to/src1.txt", "/path/to/src2.txt"],
        source_hashes={"/path/to/src1.txt": "sha1", "/path/to/src2.txt": "sha2"},
    )
    reg.upsert(c)
    assert path.exists()

    loads_count = 0
    orig_loads = json.loads

    def counting_loads(*args, **kwargs):
        nonlocal loads_count
        loads_count += 1
        return orig_loads(*args, **kwargs)

    monkeypatch.setattr(json, "loads", counting_loads)

    c1 = reg.get("test_c")
    assert c1.name == "test_c"
    assert c1.sources == ["/path/to/src1.txt", "/path/to/src2.txt"]
    assert c1.source_hashes == {"/path/to/src1.txt": "sha1", "/path/to/src2.txt": "sha2"}

    all_c = reg.list()
    assert len(all_c) == 1
    assert all_c[0].sources == ["/path/to/src1.txt", "/path/to/src2.txt"]

    # Multiple repeated get() and list() calls without disk modification
    for _ in range(5):
        reg.get("test_c")
        reg.list()

    # File stat did not change, json.loads was never called
    assert loads_count == 0, f"Expected 0 json.loads calls, got {loads_count}"

    # Verify include_sources=False omits sources and source_hashes
    light_get = reg.get("test_c", include_sources=False)
    assert light_get.sources == []
    assert light_get.source_hashes == {}
    assert light_get.name == "test_c"
    assert light_get.dim == 1024

    light_list = reg.list(include_sources=False)
    assert len(light_list) == 1
    assert light_list[0].sources == []
    assert light_list[0].source_hashes == {}
    assert light_list[0].name == "test_c"

    # Original corpus in registry retains full sources
    full_c = reg.get("test_c")
    assert full_c.sources == ["/path/to/src1.txt", "/path/to/src2.txt"]
    assert full_c.source_hashes == {"/path/to/src1.txt": "sha1", "/path/to/src2.txt": "sha2"}

    # Modifying the file externally causes stat mismatch and triggers reload
    raw = orig_loads(path.read_text())
    raw["test_c"]["doc_count"] = 42
    path.write_text(json.dumps(raw))

    reloaded = reg.get("test_c")
    assert reloaded.doc_count == 42
    assert loads_count == 1


def test_approx_rows_avoids_count_query(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db", max_rows=100)
    cache.put_many("id", ["a", "b", "c"], [[1.0], [2.0], [3.0]])
    assert cache._approx_rows == 3

    # Add more rows, below cap
    cache.put_many("id", ["d", "e"], [[4.0], [5.0]])
    assert cache._approx_rows == 5

    real_conn = cache._conn
    class ConnProxy:
        def __getattr__(self, name):
            return getattr(real_conn, name)
        def execute(self, sql, *args, **kwargs):
            if "COUNT(*)" in sql.upper():
                raise AssertionError("Unexpected COUNT(*) query executed!")
            return real_conn.execute(sql, *args, **kwargs)

    cache._conn = cast(Any, ConnProxy())
    try:
        # Eviction check should use fast-path because _approx_rows (5) <= max_rows (100)
        cache.put_many("id", ["f"], [[6.0]])
        assert cache._approx_rows == 6
    finally:
        cache._conn = real_conn


def test_cached_backend_embed_chunks_missing_texts(tmp_path):
    cache = EmbedCache(tmp_path / "embed.db")
    inner = _Counting()
    inner.batch_size = 32
    backend = CachedBackend(inner, cache)

    # 300 missing texts with batch_size=32 -> chunk_step = max(32*4, 256) = 256
    # So 300 texts should be split into 256 + 44 = 2 calls
    texts = [f"missing-{i}" for i in range(300)]
    vecs = backend.embed(texts)
    assert len(vecs) == 300
    assert inner.calls == 2
    # Verify everything is now in cache
    assert len(cache.get_many(backend.identity, texts)) == 300

# ── test_cache_sweep_service ──

def _seed(tmp_path: Path) -> Path:
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.md").write_text("alpha beta gamma. delta epsilon zeta.\n", encoding="utf-8")
    (root / "b.md").write_text("one two three. four five six.\n", encoding="utf-8")
    return root


def test_cache_sweep_keeps_every_live_chunk_and_drops_the_rest(persistent_svc, tmp_path: Path) -> None:
    root = _seed(tmp_path)
    persistent_svc.index(str(root), "docs")
    cache: EmbedCache = persistent_svc._embed_cache
    identity = persistent_svc._backend_cache["auto"]._inner.identity
    before = sum(cache.stats().values())
    assert before > 0
    # an orphan under the live identity and a whole identity no corpus uses
    cache.put_many(identity, ["orphaned chunk text"], [[1.0] * 16])
    cache.put_many("ollama:retired-model", ["anything"], [[1.0] * 16])
    plan = persistent_svc.cache_sweep(dry_run=True)
    assert plan["deleted"] == {identity: 1, "ollama:retired-model": 1}
    assert plan["kept"][identity] == before
    assert sum(cache.stats().values()) == before + 2, "dry run deletes nothing"
    done = persistent_svc.cache_sweep()
    assert done["deleted"] == {identity: 1, "ollama:retired-model": 1}
    assert cache.stats() == {identity: before}
    # every live chunk text is still a hit
    texts = [pl["text"] for _pid, pl in persistent_svc.store.iter_payloads("vecgrep__docs", include_payload_fields={"text"})]
    assert texts and len(cache.get_many(identity, texts)) == len(set(texts))

# ── test_embed_cache_shutdown_flush ──

def test_service_flush_persists_pending_touches(tmp_path, monkeypatch):
    from vecgrep.backend.service import VecgrepService

    monkeypatch.setenv("VECGREP_HOME", str(tmp_path))
    svc = VecgrepService()
    cache = svc._embed_cache
    assert cache is not None

    cache.put_many("id", ["warm"], [[1.0]])
    cache._conn.execute("UPDATE embed_cache SET last_used = 0")
    cache._conn.commit()
    cache.get_many("id", ["warm"])

    (buffered,) = cache._conn.execute("SELECT last_used FROM embed_cache").fetchone()
    assert buffered == 0

    svc.flush_embed_cache()

    (stored,) = cache._conn.execute("SELECT last_used FROM embed_cache").fetchone()
    assert stored > 0


def test_flush_is_safe_without_a_cache(tmp_path, monkeypatch):
    """Ephemeral services have no cache; shutdown must not raise."""
    from vecgrep.backend.service import VecgrepService

    monkeypatch.setenv("VECGREP_HOME", str(tmp_path))
    svc = VecgrepService(ephemeral=True)
    assert svc._embed_cache is None
    svc.flush_embed_cache()  # must not raise


def test_embed_cache_two_touch_bulk_admission_and_cross_process_invalidation(tmp_path):
    db_path = tmp_path / "embed_cache.db"
    cache = EmbedCache(db_path, max_rows=50)
    other = EmbedCache(db_path, max_rows=50)
    try:
        identity = "ollama:test"
        cache.put_many(identity, ["hot_q"], [[1.0, 2.0, 3.0, 4.0]])
        bulk_texts = [f"bulk_{i}" for i in range(25)]
        bulk_vecs = [[float(i + 1), 0.5, 0.25, 0.125] for i in range(25)]
        cache.put_many(identity, bulk_texts, bulk_vecs)

        # First bulk read warms the hot query without displacing it, and only
        # marks bulk keys as seen once.
        hot_sha = EmbedCache._sha("hot_q")
        bulk0_sha = EmbedCache._sha("bulk_0")
        assert (identity, hot_sha) in cache._hot
        res1 = cache.get_many(identity, bulk_texts)
        assert len(res1) == 25
        assert (identity, hot_sha) in cache._hot
        assert (identity, bulk0_sha) not in cache._hot
        assert (identity, bulk0_sha) in cache._recent_bulk

        # Second read of the same bulk batch promotes keys into _hot.
        res2 = cache.get_many(identity, bulk_texts)
        assert len(res2) == 25
        assert (identity, bulk0_sha) in cache._hot
        assert (identity, bulk0_sha) not in cache._recent_bulk

        # External connection write must invalidate _hot, _recent_bulk, and
        # _approx_rows so stale vectors and stale row counts are never kept.
        other.put_many(identity, ["bulk_0"], [[9.0, 8.0, 7.0, 6.0]])
        refreshed = cache.get_many(identity, ["bulk_0"])
        assert refreshed[bulk0_sha] == pytest.approx([9.0, 8.0, 7.0, 6.0])
        assert cache._approx_rows is None
    finally:
        other.close()
        cache.close()


def test_embed_cache_enables_mmap_and_cache_size(tmp_path):
    db_path = tmp_path / "embed_cache.db"
    rw = EmbedCache(db_path)
    ro = EmbedCache(db_path, read_only=True)
    try:
        for conn in (rw._conn, ro._conn):
            assert int(conn.execute("PRAGMA mmap_size").fetchone()[0]) == 32 * 1024 * 1024
            assert int(conn.execute("PRAGMA cache_size").fetchone()[0]) == -8192
        assert int(rw._conn.execute("PRAGMA journal_size_limit").fetchone()[0]) == 32 * 1024 * 1024
        assert int(rw._conn.execute("PRAGMA auto_vacuum").fetchone()[0]) == 2
    finally:
        ro.close()
        rw.close()


def test_embed_cache_sweep_commits_in_batches_and_clears_approx_rows(tmp_path, monkeypatch):
    from vecgrep.backend.embed import cache as cache_mod

    db_path = tmp_path / "sweep.db"
    cache = EmbedCache(db_path)
    try:
        ident = "fake:m"
        texts = [f"item-{i}" for i in range(1200)]
        vecs = [[float(i % 5 + 1), 0.0, 0.0, 0.0] for i in range(1200)]
        cache.put_many(ident, texts, vecs)
        cache._approx_rows = 1200

        commits = 0
        real_conn = cache._conn

        class _ConnProxy:
            def commit(self):
                nonlocal commits
                commits += 1
                return real_conn.commit()

            def __getattr__(self, name):
                return getattr(real_conn, name)

        monkeypatch.setattr(cache_mod, "_SWEEP_COMMIT_EVERY", 500)
        monkeypatch.setattr(cache, "_conn", _ConnProxy())
        keep = {ident: {EmbedCache._sha("item-0")}}
        deleted = cache.sweep(keep)
        assert deleted == {ident: 1199}
        assert commits >= 3
        assert cache._approx_rows is None
        assert cache.stats() == {ident: 1}
    finally:
        cache.close()


def test_sqlite_mmap_and_embed_cache_size_environment_overrides(tmp_path):
    script = """
import sys
from pathlib import Path
from vecgrep.backend.embed.cache import EmbedCache
from vecgrep.backend.store.bm25_sqlite import BM25SqliteStore

root = Path(sys.argv[1])
cache = EmbedCache(root / 'embed.db')
bm25 = BM25SqliteStore(root / 'bm25')
assert cache._conn.execute('PRAGMA mmap_size').fetchone()[0] == 0
assert cache._conn.execute('PRAGMA cache_size').fetchone()[0] == -4096
assert bm25._conn('c').execute('PRAGMA mmap_size').fetchone()[0] == 4 * 1024 * 1024
cache.close()
bm25.close_all()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        env={**os.environ, "VECGREP_EMBED_CACHE_MMAP_MB": "0", "VECGREP_EMBED_CACHE_SIZE_KB": "4096",
             "VECGREP_BM25_MMAP_MB": "4"},
        check=True,
    )


def test_cached_backend_deduplicates_repeated_missing_texts(tmp_path):
    """CachedBackend.embed embeds each distinct missing text only once per batch."""
    from vecgrep.backend.embed.base import EmbedBackend
    from vecgrep.backend.embed.cache import CachedBackend

    calls: list[list[str]] = []

    class _CountingBackend(EmbedBackend):
        name = "counting"
        model = "test-model"
        dim = 4

        def embed(self, texts: list[str]) -> list[list[float]]:
            calls.append(list(texts))
            return [[float(len(t)), 1.0, 2.0, 3.0] for t in texts]

    cache = EmbedCache(tmp_path / "dedup.db")
    try:
        cb = CachedBackend(_CountingBackend(), cache)
        vecs = cb.embed(["alpha", "beta", "alpha", "gamma", "beta", "alpha"])
        assert len(vecs) == 6
        assert calls == [["alpha", "beta", "gamma"]]
        assert vecs[0] == vecs[2] == vecs[5]
        assert vecs[1] == vecs[4]
    finally:
        cache.close()


def test_put_many_atomic_when_eviction_flushes_touches_and_ignores_duplicates(
    tmp_path, monkeypatch
) -> None:
    import sqlite3

    monkeypatch.setenv("VECGREP_EMBED_CACHE_MAX_ROWS", "4")
    cache = EmbedCache(tmp_path / "atomic.db")
    try:
        cache.put_many("id", ["a", "b"], [[1.0], [2.0]])
        sha_a = EmbedCache._sha("a")
        # Queue an older pending touch for 'a' and trigger eviction during put_many.
        cache._pending_touch[("id", sha_a)] = 100
        old_ts_before = cache._conn.execute(
            "SELECT last_used FROM embed_cache WHERE identity = 'id' AND text_sha = ?",
            (sha_a,),
        ).fetchone()[0]
        # Force a failure during touch UPDATE inside eviction: put_many MUST
        # still commit its fresh inserts atomically without rolling them back.
        def failing_touch(*_a, **_k):
            raise sqlite3.OperationalError("simulated lock during touch flush")

        cache._pending_touch[("id", EmbedCache._sha("b"))] = 100
        monkeypatch.setattr(cache, "_touch_locked", failing_touch)
        cache.put_many("id", ["c", "d", "e"], [[3.0], [4.0], [5.0]])
        rows = cache._conn.execute("SELECT text_sha FROM embed_cache").fetchall()
        assert len(rows) == 4
        assert EmbedCache._sha("e") in {r[0] for r in rows}

        # Overwrites/duplicates in put_many must not inflate _approx_rows.
        monkeypatch.undo()
        cache._approx_rows = cache._count_rows_locked()
        before_approx = cache._approx_rows
        cache.put_many("id", ["e", "e", "e"], [[5.0], [5.0], [5.0]])
        assert cache._approx_rows == before_approx

        # An older pending touch must never overwrite put_many's fresh last_used.
        cache._pending_touch[("id", EmbedCache._sha("a"))] = 1
        cache.put_many("id", ["a"], [[9.0]])
        fresh_ts = cache._conn.execute(
            "SELECT last_used FROM embed_cache WHERE identity = 'id' AND text_sha = ?",
            (sha_a,),
        ).fetchone()[0]
        assert fresh_ts >= old_ts_before
        assert fresh_ts > 1
        cache.put_many("id", ["f", "g"], [[6.0], [7.0]])
        after_ts = cache._conn.execute(
            "SELECT last_used FROM embed_cache WHERE identity = 'id' AND text_sha = ?",
            (sha_a,),
        ).fetchone()[0]
        assert after_ts >= fresh_ts
    finally:
        cache.close()


def test_put_many_and_cached_backend_enforce_dim_finiteness_count_and_close(tmp_path):
    from vecgrep.backend.embed.base import EmbedBackendError

    cache = EmbedCache(tmp_path / "embed.db")
    try:
        cache.put_many(
            "fake:fake-1",
            ["good", "wrong_dim", "nan_vec", "inf_vec"],
            [
                [1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0],
                [float("nan"), 1.0, 2.0, 3.0],
                [float("inf"), 1.0, 2.0, 3.0],
            ],
            dim=4,
        )
        assert list(cache.get_many("fake:fake-1", ["good", "wrong_dim", "nan_vec", "inf_vec"])) == [
            EmbedCache._sha("good")
        ]

        # Seed a corrupted wrong-dim row and NaN row directly; CachedBackend must re-embed them.
        cache.put_many("fake:fake-1", ["bad_dim_cached"], [[9.0, 9.0]], dim=None)
        closed_inner = []

        class _ClosableCounting(_Counting):
            def close(self):
                closed_inner.append(True)

        inner = _ClosableCounting()
        wrapped = CachedBackend(inner, cache)
        out = wrapped.embed(["good", "bad_dim_cached"])
        assert inner.calls == 1
        assert len(out[0]) == 4 and out[0] == [1.0, 2.0, 3.0, 4.0]
        assert len(out[1]) == 4

        class _ShortBackend(_Counting):
            def embed(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 2.0, 3.0, 4.0]] * (len(texts) - 1)

        with pytest.raises(EmbedBackendError, match="vectors"):
            CachedBackend(_ShortBackend(), cache).embed(["m1", "m2"])

        wrapped.close()
        assert closed_inner == [True]
        # Shared cache remains usable after CachedBackend.close().
        assert cache.get_many("fake:fake-1", ["good"])
    finally:
        cache.close()


def test_rsi_c40af4_regressions_qmark_vectors_and_sweep_budget(tmp_path, monkeypatch):
    import warnings
    from array import array

    from vecgrep.backend.embed import cache as cache_mod

    # 1. Pure qmark placeholders: no Python 3.12+ named-param DeprecationWarning,
    #    within SQLite's 999 parameter limit, and preserving duplicate last-winner
    #    and LRU rowid order across batch boundaries.
    assert cache_mod._INSERT_BATCH * 4 <= 999
    cache = EmbedCache(tmp_path / "qmark.db")
    try:
        n = cache_mod._INSERT_BATCH + 12
        texts = [f"t-{i}" for i in range(n)]
        vecs = [[float(i + 1), 0.5, 0.25, 0.125] for i in range(n)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DeprecationWarning)
            cache.put_many("m:1", texts, vecs, dim=4)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert cache.stats() == {"m:1": n}
        # Verify duplicate last-winner order (h0 overwritten after h1 -> rowid(h1) < rowid(h0)).
        cache.put_many(
            "m:dup",
            ["k0", "k1", "k0"],
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
            dim=2,
        )
        rows = cache._conn.execute(
            "SELECT text_sha, vector FROM embed_cache WHERE identity = 'm:dup' ORDER BY rowid"
        ).fetchall()
        assert [r[0] for r in rows] == [EmbedCache._sha("k1"), EmbedCache._sha("k0")]
        assert cache_mod._decode(rows[1][1]) == [3.0, 0.0]
        # Typed memoryview decodes using nbytes rather than element length.
        mv = memoryview(array("f", [1.5, -2.5, 3.0, 4.25]))
        assert cache_mod._decode(mv) == pytest.approx([1.5, -2.5, 3.0, 4.25])
    finally:
        cache.close()

    # 2. _is_valid_vector rejects huge ints that cancel in sum() and avoids OverflowError.
    assert cache_mod._is_valid_vector([10**400, -10**400], 2) is False
    assert cache_mod._is_valid_vector([10**400, 1.0], 2) is False
    assert cache_mod._is_valid_vector([10**400], 1) is False
    assert cache_mod._is_valid_vector([True, 1.0], 2) is False
    assert cache_mod._is_valid_vector([float("nan"), 1.0], 2) is False
    assert cache_mod._is_valid_vector([float("inf"), -float("inf")], 2) is False
    assert cache_mod._is_valid_vector([1e308, 1e308], 2) is True
    assert cache_mod._is_valid_vector([1e308, -1e308], 2) is True
    assert cache_mod._is_valid_vector([1, 2.0], 2) is True

    # 3. CachedBackend.embed hashes each distinct text only once.
    sha_calls: list[str] = []
    real_sha = EmbedCache._sha

    def _counting_sha(text: str) -> str:
        sha_calls.append(text)
        return real_sha(text)

    cache2 = EmbedCache(tmp_path / "sha_dedup.db")
    try:
        monkeypatch.setattr(EmbedCache, "_sha", staticmethod(_counting_sha))
        cb = CachedBackend(_Counting(), cache2)
        out = cb.embed(["dup", "uniq", "dup", "dup"])
        assert len(out) == 4
        assert sha_calls == ["dup", "uniq"]
    finally:
        cache2.close()

    # 4. sweep() with empty keep set deletes at most the snapshot count even if
    #    another connection inserts rows concurrently between scan and delete.
    db_path = tmp_path / "sweep_budget.db"
    cache3 = EmbedCache(db_path)
    other = EmbedCache(db_path)
    try:
        ident = "orphan:1"
        cache3.put_many(ident, [f"r-{i}" for i in range(6)], [[float(i + 1), 0.0] for i in range(6)])
        real_conn = cache3._conn
        injected = False

        class _InjectOnceProxy:
            def commit(self):
                nonlocal injected
                real_conn.commit()
                if not injected:
                    injected = True
                    other.put_many(ident, ["late-0", "late-1"], [[9.0, 0.0], [10.0, 0.0]])

            def __getattr__(self, name):
                return getattr(real_conn, name)

        monkeypatch.setattr(cache_mod, "_SWEEP_COMMIT_EVERY", 2)
        monkeypatch.setattr(cache3, "_conn", _InjectOnceProxy())
        deleted = cache3.sweep({}, identities=[ident])
        assert deleted == {ident: 6}
        # Only the 6 budgeted rows were deleted; the 2 concurrent late rows survived.
        assert cache3.stats() == {ident: 2}
    finally:
        other.close()
        cache3.close()
