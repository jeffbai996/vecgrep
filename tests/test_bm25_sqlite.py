from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

import pytest

from vecgrep.backend.config import Settings
from vecgrep.backend.service import CorpusError, VecgrepService
from vecgrep.backend.store.bm25_sqlite import BM25SqliteStore
from vecgrep.backend.store.bm25_store import BM25Store

# ── test_bm25_sqlite_equivalence ──

DOCS = [
    ("a1", "the quick brown fox jumps over the lazy dog", "/animals"),
    ("a2", "a quick brown hare outruns the fox", "/animals"),
    ("a3", "lazy afternoon sunlight on the dog bed", "/animals"),
    ("b1", "memory pressure on the host forced a reclaim", "/ops"),
    ("b2", "the ingest ceiling was raised after five timeouts", "/ops"),
    ("b3", "swap exhaustion and page cache reclaim under pressure", "/ops"),
    ("c1", "getUserName and sharpe_ratio are identifiers", "/code"),
    ("c2", "the bm25 index is pickled next to the qdrant store", "/code"),
]


def _payload(source_id: str, i: int) -> dict:
    return {"source_id": source_id, "chunk_index": i, "metadata": {"n": i}}


def _both(tmp_path):
    pickled = BM25Store(tmp_path / "pkl")
    lite = BM25SqliteStore(tmp_path / "db")
    ids = [d[0] for d in DOCS]
    texts = [d[1] for d in DOCS]
    payloads = [_payload(d[2], i) for i, d in enumerate(DOCS)]
    pickled.upsert("c", ids, texts, payloads)
    lite.upsert("c", ids, texts, payloads)
    return pickled, lite


QUERIES = [
    "quick brown fox",
    "lazy dog",
    "memory pressure",
    "reclaim",
    "ingest ceiling timeouts",
    "getUserName",
    "sharpe_ratio",
    "bm25 qdrant",
    "nothing matches this phrase at all",
]
# "the" is deliberately NOT in this list. It appears in every document, so no
# ranking is defined: FTS5 scores the whole corpus at exactly 0 and the pickle
# store emits small distinct values off its IDF floor. Truncating a six-way tie
# to top_k=5 then yields different SETS, which says nothing about retrieval
# quality. That behaviour is pinned separately below.


def _tie_groups(hits) -> list[set[str]]:
    """The ranking as a sequence of equal-scoring groups.

    Two BM25 implementations agree on which documents beat which, but not on
    how to order documents they score identically — and they need not, because
    everything above this fuses by rank. Comparing raw lists would fail on
    ties that carry no information: "reclaim" hits two documents with the same
    score in BOTH backends, and each returns them in its own insertion order.
    """
    groups: list[set[str]] = []
    last = None
    for cid, score, _payload in hits:
        key = round(float(score), 6)
        if key != last:
            groups.append(set())
            last = key
        groups[-1].add(cid)
    return groups


@pytest.mark.parametrize("query", QUERIES)
def test_the_two_backends_return_the_same_ranking(tmp_path, query):
    pickled, lite = _both(tmp_path)
    a, b = pickled.search("c", query, top_k=5), lite.search("c", query, top_k=5)
    assert {c for c, _s, _p in a} == {c for c, _s, _p in b}, (
        f"{query!r}: different documents, not just a different order")
    assert _tie_groups(a) == _tie_groups(b), (
        f"{query!r}: pickle={[ (c, round(s,4)) for c,s,_ in a ]} "
        f"sqlite={[ (c, round(s,4)) for c,s,_ in b ]}")


def test_a_term_in_every_document_ranks_by_nothing(tmp_path):
    """FTS5 scores a term present in every document at exactly 0; BM25Okapi's
    IDF has a floor and emits a small positive value instead. Both are
    defensible and neither carries information — the term discriminates
    nothing — so this pins the behaviour rather than pretending they match."""
    _pickled, lite = _both(tmp_path)
    hits = lite.search("c", "the", top_k=8)
    assert len(hits) == 6
    assert len({round(s, 6) for _c, s, _p in hits}) == 1


@pytest.mark.parametrize("query", QUERIES)
def test_scores_are_higher_is_better_in_both(tmp_path, query):
    _pickled, lite = _both(tmp_path)
    scores = [s for _cid, s, _p in lite.search("c", query, top_k=5)]
    assert scores == sorted(scores, reverse=True), scores
    assert all(s > 0 for s in scores), scores


def test_payloads_round_trip_intact(tmp_path):
    pickled, lite = _both(tmp_path)
    a = pickled.search("c", "memory pressure", top_k=3)
    b = lite.search("c", "memory pressure", top_k=3)
    assert [p for _c, _s, p in a] == [p for _c, _s, p in b]


def test_delete_by_source_matches(tmp_path):
    pickled, lite = _both(tmp_path)
    pickled.delete_by_source("c", "/ops")
    lite.delete_by_source("c", "/ops")
    assert pickled.count("c") == lite.count("c")
    a = [cid for cid, _s, _p in pickled.search("c", "memory pressure reclaim", top_k=5)]
    b = [cid for cid, _s, _p in lite.search("c", "memory pressure reclaim", top_k=5)]
    assert a == b == []


def test_get_by_id_matches(tmp_path):
    pickled, lite = _both(tmp_path)
    assert pickled.get_by_id("c", "b2") == lite.get_by_id("c", "b2")
    assert pickled.get_by_id("c", "nope") is lite.get_by_id("c", "nope") is None


def test_replace_matches(tmp_path):
    pickled, lite = _both(tmp_path)
    records = [("z1", "entirely new content about turbines", {"source_id": "/new"})]
    assert pickled.replace("c", list(records)) == lite.replace("c", list(records)) == 1
    assert pickled.count("c") == lite.count("c") == 1
    a = [cid for cid, _s, _p in pickled.search("c", "turbines", top_k=3)]
    b = [cid for cid, _s, _p in lite.search("c", "turbines", top_k=3)]
    assert a == b == ["z1"]


def test_the_corpus_queries_agree_across_backends(tmp_path):
    """These are what service.py now calls instead of reaching into
    `_load(corpus).by_source` / `.payloads`, which is what actually kept a
    corpus resident. Both backends must answer identically, or migrating the
    call sites changed behaviour."""
    pickled, lite = _both(tmp_path)

    assert list(pickled.iter_payloads("c")) == list(lite.iter_payloads("c"))
    assert list(pickled.iter_sources("c")) == list(lite.iter_sources("c"))
    assert [(sid, n) for sid, _p, n in lite.iter_sources("c")] == [
        ("/animals", 3), ("/ops", 3), ("/code", 2)]

    for sid in ("/animals", "/ops", "/code", "/missing"):
        assert pickled.first_chunk_for_source("c", sid) == lite.first_chunk_for_source("c", sid)
    ops_chunk = lite.first_chunk_for_source("c", "/ops")
    assert ops_chunk is not None
    assert ops_chunk[1]["chunk_index"] == 3
    assert dict(lite.source_counts("c")) == {"/animals": 3, "/ops": 3, "/code": 2}


def test_update_payloads_matches_across_backends(tmp_path):
    """The corpus-rename path mutates every payload in place. Both backends
    must change the same rows and persist them."""
    pickled, lite = _both(tmp_path)

    def stamp(payload: dict) -> bool:
        if payload.get("corpus") == "renamed":
            return False
        payload["corpus"] = "renamed"
        return True

    assert pickled.update_payloads("c", stamp) == lite.update_payloads("c", stamp) == 8
    # second pass changes nothing, in both
    assert pickled.update_payloads("c", stamp) == lite.update_payloads("c", stamp) == 0
    assert all(p["corpus"] == "renamed" for p in lite.iter_payloads("c"))
    assert list(pickled.iter_payloads("c")) == list(lite.iter_payloads("c"))


def test_cjk_and_camelcase_tokenisation_survives(tmp_path):
    # The custom tokeniser is fed to FTS5 as pre-split text precisely so these
    # keep working; FTS5's own tokenisers do neither.
    pickled = BM25Store(tmp_path / "pkl")
    lite = BM25SqliteStore(tmp_path / "db")
    ids, texts = ["k1", "k2"], ["getUserName parses fine", "今天天气很好"]
    payloads = [{"source_id": "/x"}, {"source_id": "/x"}]
    pickled.upsert("c", ids, texts, payloads)
    lite.upsert("c", ids, texts, payloads)
    for q in ("getUserName", "user", "今天"):
        a = [c for c, _s, _p in pickled.search("c", q, top_k=3)]
        b = [c for c, _s, _p in lite.search("c", q, top_k=3)]
        assert a == b, f"{q!r}: pickle={a} sqlite={b}"


def test_migration_from_pickle_preserves_search_and_payloads(tmp_path):
    """Switching backends without migrating is a SILENT downgrade: the SQLite
    store starts empty, lexical queries return nothing, and hybrid search
    quietly becomes vector-only with no error anywhere, because an empty index
    is a legitimate state. This pins that a migrated corpus answers the same."""
    from vecgrep.backend.store.bm25_sqlite import migrate_from_pickle

    root = tmp_path / "bm25"
    pickled = BM25Store(root)
    ids = [d[0] for d in DOCS]
    texts = [d[1] for d in DOCS]
    payloads = [_payload(d[2], i) for i, d in enumerate(DOCS)]
    pickled.upsert("c", ids, texts, payloads)

    assert migrate_from_pickle(root, "c") == len(DOCS)
    assert (root / "c.db").exists()

    lite = BM25SqliteStore(root)
    assert lite.count("c") == pickled.count("c")
    assert list(lite.iter_payloads("c")) == list(pickled.iter_payloads("c"))
    assert list(lite.iter_sources("c")) == list(pickled.iter_sources("c"))
    for q in ("quick brown fox", "memory pressure", "getUserName"):
        a = _tie_groups(pickled.search("c", q, top_k=5))
        b = _tie_groups(lite.search("c", q, top_k=5))
        assert a == b, q


def test_migration_refuses_to_clobber_without_force(tmp_path):
    from vecgrep.backend.store.bm25_sqlite import migrate_from_pickle

    root = tmp_path / "bm25"
    pickled = BM25Store(root)
    pickled.upsert("c", ["a"], ["alpha"], [{"source_id": "/a"}])
    migrate_from_pickle(root, "c")
    with pytest.raises(FileExistsError):
        migrate_from_pickle(root, "c")
    assert migrate_from_pickle(root, "c", force=True) == 1


def test_migrate_all_converts_every_corpus(tmp_path):
    from vecgrep.backend.store.bm25_sqlite import migrate_all

    root = tmp_path / "bm25"
    pickled = BM25Store(root)
    pickled.upsert("one", ["a"], ["alpha beta"], [{"source_id": "/a"}])
    pickled.upsert("two", ["b", "c"], ["gamma", "delta"],
                   [{"source_id": "/b"}, {"source_id": "/c"}])
    assert migrate_all(root) == {"one": 1, "two": 2}


def test_migration_of_a_missing_corpus_is_an_error_not_an_empty_index(tmp_path):
    from vecgrep.backend.store.bm25_sqlite import migrate_from_pickle

    with pytest.raises(FileNotFoundError):
        migrate_from_pickle(tmp_path, "nope")


def test_sqlite_bulk_is_one_atomic_transaction(tmp_path):
    lite = BM25SqliteStore(tmp_path / "db")
    with lite.bulk("c"):
        lite.upsert("c", ["a"], ["alpha"], [{"source_id": "/a"}])
        lite.upsert("c", ["b"], ["beta"], [{"source_id": "/b"}])
    assert lite.count("c") == 2

    with pytest.raises(RuntimeError), lite.bulk("c"):
        lite.upsert("c", ["z"], ["zeta"], [{"source_id": "/z"}])
        raise RuntimeError("abort")
    assert lite.get_by_id("c", "z") is None
    assert lite.dirty_corpora() == []


def test_counts_after_external_changes_do_not_walk_chunks(tmp_path):
    _, writer = _both(tmp_path)
    reader = BM25SqliteStore(tmp_path / "db")
    assert reader.count("c") == len(DOCS)
    trace = []
    reader._conn("c").set_trace_callback(trace.append)
    with pytest.raises(RuntimeError), writer.bulk("c"):
        writer.delete_by_source("c", "/code")
        assert reader.count("c") == len(DOCS)
        raise RuntimeError("rollback")
    writer.upsert("c", ["c1", "new"], ["replacement", "novel"], [
        _payload("/code", 7), _payload("/new", 8),
    ])
    assert reader.count("c") == len(DOCS) + 1
    assert reader.search("c", "novel", 2)[0][0] == "new"
    writer.delete_by_source("c", "/code")
    assert reader.count("c") == len(DOCS) - 1
    writer.replace("c", [("only", "single", _payload("/one", 1))])
    assert reader.count("c") == 1
    assert not any("COUNT(*) FROM CHUNKS" in sql.upper() for sql in trace)


def test_count_migrates_sparse_legacy_rows_and_tracks_existing_connections(tmp_path):
    from vecgrep.backend.store.bm25_sqlite import _SCHEMA

    reader = BM25SqliteStore(tmp_path)
    with sqlite3.connect(reader._path("c")) as old:
        old.executescript(_SCHEMA)
        old.execute("INSERT INTO chunks VALUES (9,'a','s','alpha','{}')")
        old.commit()
        assert reader.count("c") == 1
        old.execute("INSERT INTO chunks VALUES (99,'b','s','beta','{}')")
        old.commit()
        assert reader.count("c") == 2
        old.execute("DELETE FROM chunks WHERE pos=9")
        old.rollback()
        assert reader.count("c") == 2
        old.execute("DELETE FROM chunks WHERE pos=9")
        old.commit()
        assert reader.count("c") == 1
        old.execute("INSERT OR REPLACE INTO chunks VALUES (99,'b','s','gamma','{}')")
        old.commit()
        assert reader.count("c") == 1
        assert BM25SqliteStore(tmp_path).count("c") == 1


def test_sqlite_connection_sets_explicit_wal_bounds(tmp_path):
    from vecgrep.backend.store import bm25_sqlite as module

    lite = BM25SqliteStore(tmp_path / "db")
    conn = lite._conn("c")

    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == (
        module.WAL_AUTOCHECKPOINT_PAGES
    )
    assert conn.execute("PRAGMA journal_size_limit").fetchone()[0] == (
        module.WAL_JOURNAL_SIZE_LIMIT_BYTES
    )


def test_large_sqlite_mutations_checkpoint_without_changing_ranking(
    tmp_path, monkeypatch
):
    lite = BM25SqliteStore(tmp_path / "db")
    checkpoints = []
    real = BM25SqliteStore._checkpoint

    def recording(self, corpus, conn):
        checkpoints.append(corpus)
        return real(self, corpus, conn)

    monkeypatch.setattr(BM25SqliteStore, "_checkpoint", recording)
    records = [
        (cid, text, _payload(source, i))
        for i, (cid, text, source) in enumerate(DOCS)
    ]
    lite.replace("c", records)
    before = [cid for cid, _score, _payload in lite.search("c", "memory pressure", 5)]

    with lite.bulk("c"):
        lite.upsert("c", ["d1"], ["memory pressure circuit breaker"], [_payload("/ops", 9)])
    before_checkpoint = lite.search("c", "memory pressure", 5)
    real(lite, "c", lite._conn("c"))
    after_checkpoint = lite.search("c", "memory pressure", 5)

    assert checkpoints == ["c", "c"]
    assert before
    assert after_checkpoint == before_checkpoint


def test_single_source_writes_use_autocheckpoint(tmp_path, monkeypatch):
    lite = BM25SqliteStore(tmp_path)
    checkpoint = []
    monkeypatch.setattr(lite, "_checkpoint", lambda corpus, conn: checkpoint.append(corpus))
    try:
        lite.upsert("c", ["a"], ["alpha token"], [{"source_id": "/a"}])
        lite.upsert("c", ["b"], ["beta token"], [{"source_id": "/b"}])
        lite.delete_by_source("c", "/a")

        with sqlite3.connect(tmp_path / "c.db") as reader:
            assert reader.execute("SELECT cid FROM chunks").fetchall() == [("b",)]
        assert checkpoint == []
    finally:
        lite.close_all()


def test_sqlite_search_filter_clauses_handles_iso_and_numeric_timestamps(tmp_path):
    lite = BM25SqliteStore(tmp_path / "db")
    lite.upsert(
        "c",
        ["old", "new", "undated"],
        ["needle alpha", "needle beta", "needle gamma"],
        [
            {"source_id": "/old", "doc_timestamp": 1704067200.0},  # 2024-01-01T00:00:00Z
            {"source_id": "/new", "doc_timestamp": 1768435200.0},  # 2026-01-15T00:00:00Z
            {"source_id": "/undated", "doc_timestamp": None},
        ],
    )
    hits_iso = lite.search("c", "needle", 5, filter_clauses=["after:2026-01-01"])
    assert [cid for cid, _s, _p in hits_iso] == ["new"]

    hits_num = lite.search("c", "needle", 5, filter_clauses=["after:1760000000"])
    assert hits_num == []
    assert lite.search("c", "needle", 5, filter_clauses=["-after:1760000000"]) == []

    hits_neg = lite.search("c", "needle", 5, filter_clauses=["-after:2026-01-01"])
    assert {cid for cid, _s, _p in hits_neg} == {"old", "undated"}

    hits_invalid = lite.search("c", "needle", 5, filter_clauses=["after:not-a-date"])
    assert hits_invalid == []

# ── test_bm25_backend_selection ──

def _close(service: VecgrepService) -> None:
    service.store.client.close()
    close_all = getattr(service.bm25, "close_all", None)
    if close_all:
        close_all()


def test_service_uses_pickle_bm25_by_default(vg_home, monkeypatch):
    monkeypatch.delenv("VECGREP_BM25_BACKEND", raising=False)
    service = VecgrepService(ephemeral=False)
    try:
        assert isinstance(service.bm25, BM25Store)
    finally:
        _close(service)


def test_service_uses_sqlite_bm25_when_requested(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_BM25_BACKEND", "sqlite")
    service = VecgrepService(ephemeral=False)
    try:
        assert isinstance(service.bm25, BM25SqliteStore)
    finally:
        _close(service)


def test_sqlite_backend_refuses_unmigrated_pickle_indexes(vg_home, monkeypatch):
    bm25 = vg_home / "bm25"
    bm25.mkdir(parents=True)
    (bm25 / "important.pkl").write_bytes(b"not migrated")
    monkeypatch.setenv("VECGREP_BM25_BACKEND", "sqlite")

    with pytest.raises(RuntimeError, match="important.*migrate"):
        VecgrepService(ephemeral=False)


def test_sqlite_backend_refuses_a_database_older_than_its_pickle(vg_home, monkeypatch):
    bm25 = vg_home / "bm25"
    bm25.mkdir(parents=True)
    database = bm25 / "important.db"
    pickle = bm25 / "important.pkl"
    database.write_bytes(b"old database")
    pickle.write_bytes(b"new pickle")
    os.utime(database, ns=(1, 1))
    os.utime(pickle, ns=(2, 2))
    monkeypatch.setenv("VECGREP_BM25_BACKEND", "sqlite")

    with pytest.raises(RuntimeError, match="important.*migrate"):
        VecgrepService(ephemeral=False)

# ── test_bm25_sqlite_drop ──

def _seed(store: BM25SqliteStore, corpus: str, text: str) -> None:
    store.upsert(corpus, ["c1"], [text],
                 [{"source_id": f"/{corpus}", "chunk_index": 0, "metadata": {}}])


def test_dropping_a_corpus_leaves_none_of_its_bytes_behind(tmp_path):
    root = tmp_path / "bm25"
    store = BM25SqliteStore(root)
    _seed(store, "gone", "the quick brown fox jumps over the lazy dog")
    # A converted corpus keeps the pickle it was built from, plus the dirty
    # marker the pickle backend writes beside it.
    (root / "gone.pkl").write_bytes(b"legacy inverted index")
    (root / "gone.pkl.dirty").write_bytes(b"")

    store.drop("gone")

    survivors = sorted(p.name for p in root.iterdir() if p.name.startswith("gone"))
    assert survivors == [], f"drop left bytes behind: {survivors}"


def test_dropping_one_corpus_does_not_touch_its_neighbour(tmp_path):
    """The new deletion builds paths from the corpus name, so a prefix collision
    or a stray glob would take a live corpus with it."""
    root = tmp_path / "bm25"
    store = BM25SqliteStore(root)
    _seed(store, "gone", "the quick brown fox")
    _seed(store, "gone-too", "memory pressure on the host forced a reclaim")
    (root / "gone.pkl").write_bytes(b"legacy")
    (root / "gone-too.pkl").write_bytes(b"legacy")

    store.drop("gone")

    assert (root / "gone-too.db").exists()
    assert (root / "gone-too.pkl").exists(), "a name that merely starts the same"
    assert store.search("gone-too", "memory pressure", 3), "neighbour still ranks"


def test_dropping_a_corpus_that_was_never_converted_is_not_an_error(tmp_path):
    """Most corpora have no .pkl at all. missing_ok covers them."""
    root = tmp_path / "bm25"
    store = BM25SqliteStore(root)
    _seed(store, "fresh", "swap exhaustion and page cache reclaim")

    store.drop("fresh")
    store.drop("never-existed")

    assert sorted(p.name for p in root.iterdir()) == []

# ── test_bm25_runtime_integrity ──

@pytest.fixture
def sqlite_svc(vg_home, stub_backend):
    from vecgrep.backend.embed.cache import CachedBackend

    settings = Settings(home=vg_home, bm25_backend="sqlite")
    service = VecgrepService(settings=settings)
    assert service._embed_cache is not None
    service._backend_cache["auto"] = CachedBackend(stub_backend, service._embed_cache)
    yield service
    assert isinstance(service.bm25, BM25SqliteStore)
    service.bm25.close_all()
    service.store.client.close()


@pytest.mark.parametrize("empty", [False, True])
def test_missing_or_empty_sidecar_rejects_search_and_can_be_repaired(
    sqlite_svc, make_doc, empty
):
    sqlite_svc.index(str(make_doc("sample.txt", "Unique error E1234 occurred.")), "notes")
    sqlite_svc.bm25.drop("notes")
    if empty:
        sqlite_svc.bm25.count("notes")
    with pytest.raises(CorpusError, match="BM25.*rebuild"):
        sqlite_svc.search("E1234", corpus_name="notes", mode="hybrid")
    assert sqlite_svc.rebuild_bm25("notes") > 0
    assert sqlite_svc.search("E1234", corpus_name="notes", mode="hybrid")


def test_sqlite_operational_failure_is_not_an_empty_result(tmp_path):
    store = BM25SqliteStore(tmp_path)
    store.upsert("notes", ["a"], ["E1234"], [{"source_id": "sample"}])
    store._conn("notes").execute("DROP TABLE chunks_fts")
    with pytest.raises(sqlite3.OperationalError):
        store.search("notes", "E1234", 5)
    store.close_all()


def test_source_intent_retires_only_after_sqlite_is_committed(sqlite_svc, tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Unique error E1234 occurred.")
    (docs / "b.txt").write_text("A second source says E5678.")
    observer = BM25SqliteStore(sqlite_svc.settings.home / "bm25")
    finish = sqlite_svc.mutations.finish
    observed = []

    def checked_finish(corpus):
        expected = sqlite_svc.registry.get(corpus).chunk_count
        assert observer.count(corpus) == expected
        observed.append(expected)
        return finish(corpus)

    monkeypatch.setattr(sqlite_svc.mutations, "finish", checked_finish)
    try:
        sqlite_svc.index(str(docs), "notes")
        assert len(observed) == 2
    finally:
        observer.close_all()

# ── test_bm25_wal_maintenance ──

def _wal_path(root: Path, corpus: str) -> Path:
    return root / f"{corpus}.db-wal"


def _fill(lite: BM25SqliteStore, corpus: str, rows: int = 400) -> None:
    ids = [f"id{i}" for i in range(rows)]
    texts = [f"alpha beta gamma delta epsilon token{i} " * 8 for i in range(rows)]
    payloads = [{"source_id": f"/src/{i % 7}", "text": texts[i]} for i in range(rows)]
    with lite.bulk(corpus):
        lite.upsert(corpus, ids, texts, payloads)


def test_bulk_exceeding_limit_truncates_wal(tmp_path, monkeypatch):
    from vecgrep.backend.store import bm25_sqlite as module

    limit = 8192
    monkeypatch.setattr(module, "WAL_JOURNAL_SIZE_LIMIT_BYTES", limit)
    root = tmp_path / "db"
    lite = BM25SqliteStore(root)

    _fill(lite, "c")

    wal = _wal_path(root, "c")
    # With no reader pinning frames, the post-bulk checkpoint must bring the
    # WAL back under its configured limit rather than stranding it at bulk
    # size until some future writer happens to reset the log.
    assert wal.stat().st_size <= limit


def test_reader_defers_truncation_then_next_mutation_reclaims(tmp_path, monkeypatch):
    from vecgrep.backend.store import bm25_sqlite as module

    limit = 8192
    monkeypatch.setattr(module, "WAL_JOURNAL_SIZE_LIMIT_BYTES", limit)
    root = tmp_path / "db"
    lite = BM25SqliteStore(root)
    _fill(lite, "c", rows=50)  # create the database file first

    # A reader holding an open snapshot pins WAL frames; escalation must give
    # up quickly instead of blocking the mutation path behind it.
    reader = sqlite3.connect(str(root / "c.db"))
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM chunks").fetchone()
    try:
        _fill(lite, "c")
        # Deferred, not raised: the bulk completed even though the WAL could
        # not be truncated past the reader.
        assert _wal_path(root, "c").stat().st_size > limit
    finally:
        reader.rollback()
        reader.close()

    # Reader gone: the next mutation's checkpoint reclaims the file.
    with lite.bulk("c"):
        lite.upsert("c", ["late"], ["omega token"], [{"source_id": "/late"}])
    assert _wal_path(root, "c").stat().st_size <= limit


def test_small_writes_do_not_escalate(tmp_path, caplog):
    root = tmp_path / "db"
    lite = BM25SqliteStore(root)

    with caplog.at_level(logging.INFO, logger="vecgrep.backend.store.bm25_sqlite"), lite.bulk("c"):
        lite.upsert("c", ["a"], ["alpha token"], [{"source_id": "/a"}])

    # A WAL already inside its limit needs no TRUNCATE attempt.
    assert "truncate" not in caplog.text.lower()


def test_sqlite_meta_pushdown_handles_zero_expiry_and_numeric_channel(tmp_path):
    lite = BM25SqliteStore(tmp_path / "db")
    lite.upsert(
        "c",
        ["exp0", "intch", "strch"],
        ["needle alpha", "needle beta", "needle gamma"],
        [
            {"source_id": "/a", "metadata": {"expires_at": 0}},
            {"source_id": "/b", "metadata": {"channel": 1576992289970987058}},
            {"source_id": "/c", "metadata": {"channel": "1576992289970987058"}},
        ],
    )
    # Numeric expires_at=0 must flip has_expiry=True so Python payload_filter still runs
    # instead of being skipped as a standard-eligible corpus with no expiring documents.
    seen_ids: list[str] = []

    def drop_expired(payload: dict) -> bool:
        seen_ids.append(payload.get("source_id", ""))
        return payload.get("metadata", {}).get("expires_at") != 0

    filtered = lite.search(
        "c",
        "needle",
        10,
        payload_filter=drop_expired,
        filter_clauses=["meta.status=active"],
        default_active=True,
        filter_is_standard_eligible=True,
    )
    assert "/a" in seen_ids
    assert {cid for cid, _s, _p in filtered} == {"intch", "strch"}

    # channel:<digits> SQL pushdown must match both integer and text JSON channel IDs.
    hits = lite.search("c", "needle", 10, filter_clauses=["channel:1576992289970987058"])
    assert {cid for cid, _s, _p in hits} == {"intch", "strch"}

    neg_hits = lite.search("c", "needle", 10, filter_clauses=["-channel:1576992289970987058"])
    assert {cid for cid, _s, _p in neg_hits} == {"exp0"}


def test_sqlite_nested_bulk_savepoint_and_multi_batch_upsert_integrity(tmp_path):
    lite = BM25SqliteStore(tmp_path / "db")
    # Exceed the 128-row multi-row INSERT batch boundary and overwrite a subset.
    ids = [f"c{i}" for i in range(160)]
    texts = [f"alpha token_{i} CamelCase{i}" for i in range(160)]
    payloads = [{"source_id": f"/s/{i % 5}"} for i in range(160)]
    lite.upsert("c", ids, texts, payloads)
    assert lite.count("c") == 160

    lite.upsert(
        "c",
        ["c0", "c10", "c160"],
        ["replaced zero", "replaced ten", "brand new"],
        [{"source_id": "/s/0"}, {"source_id": "/s/0"}, {"source_id": "/s/9"}],
    )
    assert lite.count("c") == 161
    hits = lite.search("c", "replaced zero", 5)
    assert hits and hits[0][0] == "c0"
    assert "c0" not in {cid for cid, _s, _p in lite.search("c", "token_0", 5)}

    # Nested bulk savepoint rollback preserves the outer transaction, and
    # update_payloads inside bulk does not commit early.
    with lite.bulk("c"):
        lite.upsert("c", ["outer_ok"], ["outer survived"], [{"source_id": "/outer"}])
        with pytest.raises(RuntimeError, match="abort nested"), lite.bulk("c"):
            lite.upsert("c", ["inner_bad"], ["inner reverted"], [{"source_id": "/inner"}])
            raise RuntimeError("abort nested")
        assert lite.get_by_id("c", "inner_bad") is None
        assert lite.get_by_id("c", "outer_ok") is not None

    assert lite.get_by_id("c", "outer_ok") is not None
    assert lite.get_by_id("c", "inner_bad") is None

    # Aborting outer bulk rolls back update_payloads done inside it.
    with pytest.raises(RuntimeError, match="abort outer"), lite.bulk("c"):
        changed = lite.update_payloads(
            "c",
            lambda pl: (pl.update({"tag": "mutated"}) or True)
            if pl.get("source_id") == "/outer"
            else False,
        )
        assert changed == 1
        raise RuntimeError("abort outer")
    assert (lite.get_by_id("c", "outer_ok") or {}).get("tag") is None

    # FTS5 external-content integrity must remain intact after batch deletes/inserts.
    conn = lite._conn("c")
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")


def test_bm25_sqlite_enables_mmap_on_disk(tmp_path):
    lite = BM25SqliteStore(tmp_path)
    mem = BM25SqliteStore(None)
    try:
        conn = lite._conn("c")
        assert int(conn.execute("PRAGMA mmap_size").fetchone()[0]) == 256 * 1024 * 1024
        assert int(conn.execute("PRAGMA cache_size").fetchone()[0]) == -8000
        with lite._read_conn("c") as (rconn, is_reader):
            assert is_reader is True
            assert int(rconn.execute("PRAGMA mmap_size").fetchone()[0]) == 256 * 1024 * 1024
            assert int(rconn.execute("PRAGMA cache_size").fetchone()[0]) == -8000
            assert int(rconn.execute("PRAGMA query_only").fetchone()[0]) == 1
        mconn = mem._conn("c")
        assert int(mconn.execute("PRAGMA cache_size").fetchone()[0]) == -2000
    finally:
        lite.close_all()
        mem.close_all()


def test_stale_registry_chunk_count_does_not_brick_consistent_sqlite_bm25_or_rebuild(
    sqlite_svc, make_doc
):
    """When Qdrant and SQLite BM25 agree on the live count, stale chunk_count
    drift in corpora.json must not make hybrid/BM25 search or bm25 rebuild
    permanently fail; dropping BM25 still fails until rebuilt."""
    sqlite_svc.index(str(make_doc("a.txt", "Unique token ALABASTER in doc one.")), "notes")
    sqlite_svc.index(str(make_doc("b.txt", "Unique token MALACHITE in doc two.")), "notes")
    corpus = sqlite_svc.registry.get("notes")
    assert corpus.chunk_count >= 2

    # Inject stale chunk_count in corpora.json while Qdrant and SQLite BM25 agree.
    corpus.chunk_count = 1
    sqlite_svc.registry.upsert(corpus)

    hits = sqlite_svc.search("MALACHITE", corpus_name="notes", mode="hybrid")
    assert hits
    bm25_hits = sqlite_svc.search("MALACHITE", corpus_name="notes", mode="bm25")
    assert bm25_hits

    # Dropping BM25 still raises CorpusError, and rebuild_bm25() actually clears it.
    sqlite_svc.bm25.drop("notes")
    with pytest.raises(CorpusError, match="BM25.*rebuild"):
        sqlite_svc.search("MALACHITE", corpus_name="notes", mode="hybrid")
    assert sqlite_svc.rebuild_bm25("notes") >= 2
    assert sqlite_svc.search("MALACHITE", corpus_name="notes", mode="hybrid")


def test_patch_payload_preserves_booleans_and_rolls_back_atomically(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    records = [
        (f"c-{i}", f"alpha token {i}", {"source_id": f"s-{i}", "metadata": {"flag": False}})
        for i in range(450)
    ]
    lite.replace("c", records)

    updated = lite.patch_payload(
        "c",
        ["c-0", "c-1"],
        metadata={"flag": True, "off": False, "nested": {"ok": True}},
    )
    assert updated == 2
    conn = lite._conn("c")
    row_type, meta_type = conn.execute(
        "SELECT json_type(c.payload, '$.metadata.flag'), "
        "json_type(m.meta_json, '$.flag') "
        "FROM chunks c JOIN chunks_meta m ON m.pos = c.pos WHERE c.cid = 'c-0'"
    ).fetchone()
    assert row_type == "true"
    assert meta_type == "true"
    off_type = conn.execute(
        "SELECT json_type(payload, '$.metadata.off') FROM chunks WHERE cid = 'c-0'"
    ).fetchone()[0]
    assert off_type == "false"
    payload = lite.get_by_id("c", "c-0")
    assert payload["metadata"]["flag"] is True
    assert payload["metadata"]["off"] is False
    assert payload["metadata"]["nested"] == {"ok": True}

    # Force a mid-batch failure on batch 2 (>400 IDs): batch 1 must roll back
    # cleanly and leave conn.in_transaction False.
    conn.execute(
        "CREATE TRIGGER fail_meta_patch BEFORE UPDATE ON chunks_meta "
        "WHEN NEW.pos = 410 BEGIN SELECT RAISE(ABORT, 'injected patch failure'); END"
    )
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="injected patch failure"):
        lite.patch_payload(
            "c",
            [f"c-{i}" for i in range(450)],
            metadata={"tag": "mutated"},
        )
    assert conn.in_transaction is False
    assert lite.get_by_id("c", "c-0")["metadata"].get("tag") is None


def test_list_source_ids_with_dash_or_colon_are_not_reinterpreted_as_filters(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    lite.replace("c", [
        ("id-1", "shared ledger note", {"source_id": "-draft.md", "metadata": {}}),
        ("id-2", "shared ledger note", {"source_id": "https://example.test/doc", "metadata": {}}),
        ("id-3", "shared ledger note", {"source_id": "other.md", "metadata": {}}),
    ])
    hits_dash = lite.search("c", "shared ledger", 10, source_ids=["-draft.md"])
    assert [cid for cid, _, _ in hits_dash] == ["id-1"]
    hits_url = lite.search("c", "shared ledger", 10, source_ids=["https://example.test/doc"])
    assert [cid for cid, _, _ in hits_url] == ["id-2"]


def test_numeric_time_filter_strings_fail_closed_in_sql_pushdown(tmp_path) -> None:
    from vecgrep.backend.store.bm25_sqlite import _compile_sql_filter_clauses

    lite = BM25SqliteStore(tmp_path)
    lite.replace("c", [
        ("id-1", "quarterly report", {"source_id": "a.md", "doc_timestamp": 1_800_000_000.0, "metadata": {}}),
    ])
    for bad in ("after:1700000000", "after:1e9", "before:1_000_000_000", "-after:1700000000"):
        clauses, _params, all_pushed = _compile_sql_filter_clauses(filter_clauses=[bad])
        assert all_pushed is True
        assert "0 = 1" in clauses
        assert lite.search("c", "quarterly report", 10, filter_clauses=[bad]) == []


def test_channel_sql_pushdown_matches_python_strip_semantics(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    lite.replace("c", [
        ("id-ws", "deploy checklist", {"source_id": "a.md", "metadata": {"channel": "\t\n cl-1 \r\n"}}),
        ("id-nbsp", "deploy checklist", {"source_id": "b.md", "metadata": {"channel": "\u00a0cl-1\u00a0"}}),
        ("id-other", "deploy checklist", {"source_id": "c.md", "metadata": {"channel": "cl-2"}}),
    ])
    pos = lite.search("c", "deploy checklist", 10, filter_clauses=["channel:cl-1"])
    assert {cid for cid, _, _ in pos} == {"id-ws", "id-nbsp"}
    neg = lite.search("c", "deploy checklist", 10, filter_clauses=["-channel:cl-1"])
    assert {cid for cid, _, _ in neg} == {"id-other"}


def test_search_non_positive_top_k_returns_empty(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    lite.replace("c", [
        ("id-1", "deploy checklist", {"source_id": "a.md", "metadata": {}}),
    ])
    assert lite.search("c", "deploy checklist", 0) == []
    assert lite.search("c", "deploy checklist", -5) == []


def test_patch_payload_coerces_non_object_metadata_before_setting_nested_keys(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    lite.replace("c", [
        ("id-null", "alpha", {"source_id": "a.md", "metadata": None}),
        ("id-missing", "beta", {"source_id": "b.md"}),
    ])
    updated = lite.patch_payload("c", ["id-null", "id-missing"], metadata={"author": "jeff"})
    assert updated == 2
    assert lite.get_by_id("c", "id-null")["metadata"] == {"author": "jeff"}
    assert lite.get_by_id("c", "id-missing")["metadata"] == {"author": "jeff"}


def test_bm25_sqlite_batch_json_decode_and_noop_delete(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    # Empty-corpus upsert + punctuation-heavy JSON payload + no-op delete of absent source.
    lite.upsert(
        "c",
        ["id-1", "id-2"],
        ["alpha\u00a0beta\tgamma delta", "alpha beta epsilon"],
        [
            {"source_id": "s1", "metadata": {"status": "active", "raw": 'a,"b":[1,2],{3}'}},
            {"source_id": "s2", "metadata": {"status": "active", "tags": ["x,y", "z"]}},
        ],
    )
    lite.delete_by_source("c", "does-not-exist")
    hits = lite.search("c", "alpha beta", 10)
    by_id = {cid: payload for cid, _, payload in hits}
    assert set(by_id) == {"id-1", "id-2"}
    assert by_id["id-1"]["metadata"]["raw"] == 'a,"b":[1,2],{3}'
    assert by_id["id-2"]["metadata"]["tags"] == ["x,y", "z"]
    lite.delete_by_source("c", "s1")
    assert {cid for cid, _, _ in lite.search("c", "alpha beta", 10)} == {"id-2"}


def test_fts_bm25_query_plan_and_score_parity(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    try:
        records = [
            (
                f"doc-{i}",
                f"shared memory cache pressure event {i} " + ("memory " * ((i % 4) + 1)),
                {
                    "source_id": f"/src/{i % 10}.md",
                    "metadata": {"status": "active" if i % 5 != 0 else "superseded", "channel": f"cl-{i % 3}"},
                },
            )
            for i in range(120)
        ]
        lite.replace("c", records)
        conn = lite._conn("c")

        # Verify EXPLAIN QUERY PLAN uses INDEX 0:M1 (bounded Top-K heap via
        # bm25(chunks_fts), NOT FTS5's full O(N log N) INDEX 32: sort) and
        # probes chunks_meta before sorting in both Stage 1 and bounded Stage 2.
        unfiltered_sql = (
            "SELECT c.pos, c.cid, c.tokens, f.score "
            "FROM (SELECT rowid, bm25(chunks_fts) AS score "
            "      FROM chunks_fts WHERE chunks_fts MATCH ? "
            "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
            "JOIN chunks c ON c.pos = f.rowid"
        )
        filtered_sql = (
            "SELECT c.pos, c.cid, c.tokens, f.score "
            "FROM (SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS score "
            "      FROM chunks_fts JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
            "      WHERE chunks_fts MATCH ? AND m.is_active = 1 "
            "      ORDER BY bm25(chunks_fts) LIMIT ?) f "
            "JOIN chunks c ON c.pos = f.rowid"
        )
        stage2_filtered_sql = (
            "SELECT c.pos, c.cid, c.tokens, f.raw_score "
            "FROM (SELECT chunks_fts.rowid AS rowid, bm25(chunks_fts) AS raw_score "
            "      FROM chunks_fts JOIN chunks_meta m ON m.pos = chunks_fts.rowid "
            "      WHERE chunks_fts MATCH ? AND m.is_active = 1 "
            "      ORDER BY raw_score LIMIT ?) f "
            "JOIN chunks c ON c.pos = f.rowid "
            "ORDER BY f.raw_score LIMIT ?"
        )
        for sql, params in (
            (unfiltered_sql, ('"memory" OR "cache"', 20)),
            (filtered_sql, ('"memory" OR "cache"', 20)),
            (stage2_filtered_sql, ('"memory" OR "cache"', 100, 20)),
        ):
            plan_lines = [r[3] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params)]
            assert any("INDEX 0:" in line for line in plan_lines), plan_lines
            assert not any("INDEX 32:" in line for line in plan_lines), plan_lines

        # Verify exact score parity with chunks_fts.rank on the same filtered query.
        rank_filtered_sql = filtered_sql.replace("bm25(chunks_fts)", "chunks_fts.rank")
        bm25_rows = conn.execute(filtered_sql, ('"memory" OR "cache"', 50)).fetchall()
        rank_rows = conn.execute(rank_filtered_sql, ('"memory" OR "cache"', 50)).fetchall()
        assert len(bm25_rows) == len(rank_rows) == 50
        for (p1, c1, _, s1), (p2, c2, _, s2) in zip(bm25_rows, rank_rows, strict=True):
            assert (p1, c1) == (p2, c2)
            assert abs(float(s1) - float(s2)) == 0.0
    finally:
        lite.close_all()


def test_stage2_filtered_scan_is_bounded_by_scan_limit(tmp_path) -> None:
    lite = BM25SqliteStore(tmp_path)
    try:
        # 5,200 rows all matching FTS + pushed SQL filter (channel:ops).
        # Stage 1 fetches limit=200; Stage 2 caps at stage2_scan_limit=4000.
        n_rows = 5200
        records = [
            (
                f"r-{i}",
                f"commonword alpha filler {i}",
                {
                    "source_id": f"/src/{i % 20}.md",
                    "metadata": {"channel": "ops", "keep": i == 450},
                },
            )
            for i in range(n_rows)
        ]
        lite.replace("c", records)

        # Case 1: pathological filter rejects every row — Stage 2 must stay bounded
        # by stage2_scan_limit instead of calling payload_filter on all 5,200 rows.
        reject_calls = 0

        def reject_all(_payload: dict) -> bool:
            nonlocal reject_calls
            reject_calls += 1
            return False

        empty = lite.search(
            "c",
            "commonword",
            top_k=5,
            filter_clauses=["channel:ops"],
            payload_filter=reject_all,
        )
        assert empty == []
        # Stage 1 checks up to 200 (+ up to 16 probes) + Stage 2 checks at most 4,000.
        assert reject_calls <= 4250, f"unbounded Stage 2 scan called filter {reject_calls} times"

        # Case 2: one survivor sits past Stage 1 (rank > 200) but inside Stage 2's cap.
        hits = lite.search(
            "c",
            "commonword",
            top_k=5,
            filter_clauses=["channel:ops"],
            payload_filter=lambda pl: bool((pl.get("metadata") or {}).get("keep")),
        )
        assert [cid for cid, _, _ in hits] == ["r-450"]
    finally:
        lite.close_all()


def test_concurrent_wal_readers_overlap_see_fresh_writes_and_close_cleanly(tmp_path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lite = BM25SqliteStore(tmp_path)
    try:
        records = [
            (f"c-{i}", f"parallel query token_{i} shared_anchor", {"source_id": f"/s/{i % 4}.md", "idx": i})
            for i in range(40)
        ]
        lite.replace("c", records)

        # Prove 4 concurrent search() calls genuinely overlap on separate WAL readers:
        # if serialized on _corpus_lock, this barrier would deadlock and raise BrokenBarrierError.
        barrier = threading.Barrier(4, timeout=3.0)
        entered_once = threading.local()

        def sync_filter(_payload: dict) -> bool:
            if not getattr(entered_once, "hit", False):
                entered_once.hit = True
                barrier.wait()
            return True

        def run_reader(i: int):
            hits = lite.search("c", "shared_anchor", top_k=5, payload_filter=sync_filter)
            cnt = lite.count("c")
            one = lite.get_by_id("c", f"c-{i}")
            first = lite.first_chunk_for_source("c", f"/s/{i % 4}.md")
            return len(hits), cnt, one is not None, first is not None

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run_reader, range(4)))
        assert all(r == (5, 40, True, True) for r in results)

        # Fresh commits must immediately invalidate reader caches (both _windows and _counts).
        lite.upsert("c", ["c-new"], ["unique_post_write_marker shared_anchor"], [{"source_id": "/s/new.md"}])
        assert lite.count("c") == 41
        assert [cid for cid, _, _ in lite.search("c", "unique_post_write_marker", top_k=5)] == ["c-new"]

        lite.delete_by_source("c", "/s/new.md")
        assert lite.count("c") == 40
        assert lite.search("c", "unique_post_write_marker", top_k=5) == []

        # close() while a reader is mid-search must drain cleanly without raising
        # on the active reader and must leave zero open handles behind.
        in_read = threading.Event()
        release_read = threading.Event()

        def slow_filter(_payload: dict) -> bool:
            in_read.set()
            release_read.wait(3.0)
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            read_fut = pool.submit(lite.search, "c", "shared_anchor", 5, payload_filter=slow_filter)
            assert in_read.wait(3.0)
            close_fut = pool.submit(lite.close, "c")
            release_read.set()
            assert len(read_fut.result(timeout=3.0)) == 5
            close_fut.result(timeout=3.0)

        assert "c" not in lite._conns
        assert "c" not in lite._readers_idle
        assert "c" not in lite._readers_in_use
        assert "c" not in lite._initialized
        assert not lite._windows
        assert not lite._counts

        # Reopen via search and verify drop() removes all files cleanly.
        assert len(lite.search("c", "shared_anchor", 3)) == 3
        lite.drop("c")
        assert list(tmp_path.iterdir()) == []
        # Reads against a dropped/absent disk corpus return empty without resurrecting files.
        assert lite.count("c") == 0
        assert lite.search("c", "shared_anchor", 3) == []
        assert lite.get_by_id("c", "c-0") is None
        assert lite.first_chunk_for_source("c", "/s/0.md") is None
        assert list(tmp_path.iterdir()) == []
        assert "c" not in lite._conns
    finally:
        lite.close_all()


def test_drop_racing_with_open_reader_never_resurrects_db_files(tmp_path, monkeypatch) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lite = BM25SqliteStore(tmp_path)
    try:
        lite.upsert("c", ["a"], ["alpha beta"], [{"source_id": "/a.md"}])
        assert lite.exists("c")

        in_open = threading.Event()
        allow_finish = threading.Event()
        real_open = lite._open_reader

        def paused_open(corpus: str):
            conn = real_open(corpus)
            in_open.set()
            assert allow_finish.wait(3.0)
            return conn

        monkeypatch.setattr(lite, "_open_reader", paused_open)

        with ThreadPoolExecutor(max_workers=2) as pool:
            # Reader begins opening a mode=ro connection, then pauses before returning.
            read_fut = pool.submit(lite.search, "c", "alpha", 5)
            assert in_open.wait(3.0)
            # drop() starts while _open_reader is in flight and waits for it to drain.
            drop_fut = pool.submit(lite.drop, "c")
            # Wait briefly so drop() enters _close_locked and marks closing.
            deadline = threading.Event()
            for _ in range(100):
                with lite._lock:
                    if "c" in lite._closing_corpora:
                        break
                deadline.wait(0.01)
            allow_finish.set()
            assert read_fut.result(timeout=3.0) == []
            drop_fut.result(timeout=3.0)

        assert list(tmp_path.iterdir()) == []
        assert "c" not in lite._conns
        assert "c" not in lite._initialized
        assert not lite._readers_idle
        assert not lite._readers_in_use
        assert not lite._opening_readers
    finally:
        lite.close_all()


def test_concurrent_readers_overlap_bulk_and_reentrant_filter_during_close(tmp_path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lite = BM25SqliteStore(tmp_path)
    try:
        lite.upsert("c", ["base"], ["committed anchor token"], [{"source_id": "/base.md"}])

        # 1. While writer thread holds an uncommitted bulk() transaction, the writer
        # thread sees its uncommitted rows, while another thread reads the committed
        # WAL snapshot concurrently without blocking on _corpus_lock.
        writer_in_bulk = threading.Event()
        release_writer = threading.Event()
        writer_seen: dict[str, object] = {}

        def writer_job() -> None:
            with lite.bulk("c"):
                lite.upsert("c", ["uncommitted"], ["draft anchor token"], [{"source_id": "/draft.md"}])
                writer_seen["count"] = lite.count("c")
                writer_seen["draft"] = lite.get_by_id("c", "uncommitted") is not None
                writer_in_bulk.set()
                assert release_writer.wait(3.0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            w_fut = pool.submit(writer_job)
            assert writer_in_bulk.wait(3.0)
            # Reader on main thread must complete immediately without waiting for release_writer.
            assert lite.count("c") == 1
            assert lite.get_by_id("c", "uncommitted") is None
            hits = lite.search("c", "anchor", 5)
            assert [cid for cid, _, _ in hits] == ["base"]
            release_writer.set()
            w_fut.result(timeout=3.0)

        assert writer_seen == {"count": 2, "draft": True}
        assert lite.count("c") == 2
        assert {cid for cid, _, _ in lite.search("c", "anchor", 5)} == {"base", "uncommitted"}

        # 2. Re-entrant read inside payload_filter while close() is draining must not deadlock.
        in_filter = threading.Event()
        close_waiting = threading.Event()
        reentrant_results: dict[str, object] = {}

        def reentrant_filter(_payload: dict) -> bool:
            if not in_filter.is_set():
                in_filter.set()
                assert close_waiting.wait(3.0)
                reentrant_results["count"] = lite.count("c")
                reentrant_results["row"] = lite.get_by_id("c", "base") is not None
                reentrant_results["first"] = lite.first_chunk_for_source("c", "/base.md") is not None
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            r_fut = pool.submit(lite.search, "c", "anchor", 5, payload_filter=reentrant_filter)
            assert in_filter.wait(3.0)
            c_fut = pool.submit(lite.close, "c")
            deadline = threading.Event()
            for _ in range(100):
                with lite._lock:
                    if "c" in lite._closing_corpora:
                        break
                deadline.wait(0.01)
            close_waiting.set()
            assert len(r_fut.result(timeout=3.0)) == 2
            c_fut.result(timeout=3.0)

        assert reentrant_results == {"count": 2, "row": True, "first": True}
        assert not lite._thread_readers
        assert not lite._readers_in_use
    finally:
        lite.close_all()

