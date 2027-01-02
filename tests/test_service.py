from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests import eval_harness as eh
from tests.conftest import StubEmbed
from vecgrep.backend.embed.base import EmbedBackend
from vecgrep.backend.embed.cache import CachedBackend
from vecgrep.backend.service import VecgrepService, _collection_for


def test_index_then_search_round_trip(svc, make_doc):
    p = make_doc(
        "doc.md",
        "Cats and dogs and fish. Birds in the sky. The cat is on the mat.",
    )
    docs, chunks, skipped = svc.index(str(p), "test")
    assert docs == 1
    assert chunks > 0
    assert skipped == 0

    hits = svc.search("cats", "test", top_k=2)
    assert hits, "search returned nothing"
    assert all(h.corpus == "test" for h in hits)
    assert all(h.source_id == str(p.resolve()) for h in hits)


def test_reindex_unchanged_is_idempotent(svc, make_doc):
    """Chunk count stays accurate when the same source is indexed twice."""
    p = make_doc("doc.md", "First sentence. Second sentence. Third sentence.")

    svc.index(str(p), "test")
    c1 = svc.list_corpora()[0].chunk_count

    docs, _, skipped = svc.index(str(p), "test")
    c2 = svc.list_corpora()[0].chunk_count

    assert docs == 0, "unchanged source should not be indexed again"
    assert skipped == 1
    assert c1 == c2, f"chunk_count drifted on reindex: {c1} -> {c2}"


def test_reindex_after_content_change(svc, make_doc):
    p = make_doc("doc.md", "Original content. Two sentences.")
    svc.index(str(p), "test")
    before = svc.list_corpora()[0].chunk_count

    p.write_text(
        "Replaced content. Different sentences. Now a third one. And a fourth."
    )
    docs, _, skipped = svc.index(str(p), "test")
    after = svc.list_corpora()[0].chunk_count

    assert docs == 1, "modified source should re-index"
    assert skipped == 0
    # Stronger or weaker depending on chunker, but it MUST update.
    assert after >= before  # new content has at least as many sentences


def test_force_reindexes_unchanged(svc, make_doc):
    p = make_doc("doc.md", "Same content. Same sentences.")
    svc.index(str(p), "test")
    pre = StubEmbed.calls
    docs, _, skipped = svc.index(str(p), "test", force=True)
    assert docs == 1, "--force should re-embed"
    assert skipped == 0
    assert StubEmbed.calls > pre


def test_chunk_count_self_heals_after_collection_wiped(svc, make_doc):
    """chunk_count is recounted from the vector store, so a collection wiped
    out-of-band (the real Qdrant-flap-on-reboot scenario) doesn't leave a
    permanently inflated count. Regression for the delta-accumulator bug."""
    from vecgrep.backend.service import _collection_for

    p = make_doc("doc.md", "First sentence. Second sentence. Third sentence.")
    svc.index(str(p), "test")
    coll = _collection_for("test")
    live = svc.store.count(coll)
    assert svc.list_corpora()[0].chunk_count == live

    # Simulate the flap: the vector collection vanishes but the registry keeps
    # its (now stale) chunk_count. The old delta math would compound this error.
    svc.store.drop_collection(coll)
    assert svc.store.count(coll) == 0

    # Re-index the still-present source. chunk_count must reflect reality, not
    # old_count - freed + added.
    docs, _, _ = svc.index(str(p), "test", force=True)
    assert docs == 1
    assert svc.list_corpora()[0].chunk_count == svc.store.count(coll)
    assert svc.list_corpora()[0].chunk_count > 0


def test_diagnose_flags_wiped_collection_and_reconcile_rebuilds(persistent_svc, make_doc):
    """diagnose() surfaces a corpus whose collection was wiped out-of-band, and
    reconcile(reindex=True) rebuilds it from the recorded source. This is the
    prevention path for the Qdrant-flap data loss."""
    from vecgrep.backend.service import _collection_for

    p = make_doc("doc.md", "Alpha sentence. Beta sentence. Gamma sentence.")
    persistent_svc.index(str(p), "test")
    assert persistent_svc.diagnose() == []  # healthy right after index

    # Wipe the collection but keep the registry row (the flap).
    persistent_svc.store.drop_collection(_collection_for("test"))
    issues = persistent_svc.diagnose()
    kinds = {i["kind"] for i in issues}
    assert "missing_collection" in kinds
    miss = next(i for i in issues if i["kind"] == "missing_collection")
    assert miss["fixable"] is True  # the source file still exists

    # Repair rebuilds from source; the corpus is searchable + reconciled again.
    persistent_svc.reconcile(reindex=True)
    assert persistent_svc.diagnose() == []
    assert persistent_svc.list_corpora()[0].chunk_count == persistent_svc.store.count(_collection_for("test"))
    assert persistent_svc.search("beta", "test", top_k=3)


def test_diagnose_flags_count_drift_and_reconcile_recounts(persistent_svc, make_doc):
    """A registry chunk_count that diverges from Qdrant is flagged and recounted
    without needing a re-embed."""
    p = make_doc("doc.md", "One. Two. Three. Four.")
    persistent_svc.index(str(p), "test")
    c = persistent_svc.list_corpora()[0]
    # Corrupt the registry count to simulate historical drift.
    c.chunk_count = 999
    persistent_svc.registry.upsert(c)

    issues = persistent_svc.diagnose()
    assert any(i["kind"] == "count_drift" for i in issues)

    persistent_svc.reconcile()  # recount only, no reindex flag needed
    from vecgrep.backend.service import _collection_for
    assert persistent_svc.list_corpora()[0].chunk_count == persistent_svc.store.count(_collection_for("test"))
    assert persistent_svc.diagnose() == []


def test_reconcile_rebuilds_missing_bm25_from_qdrant(persistent_svc, make_doc):
    """A vector-only recovery must restore exact-keyword retrieval too.

    Qdrant stores each chunk's text and payload, so rebuilding BM25 from those
    live points must not re-embed or re-ingest the original source files.
    """
    p = make_doc("doc.md", "Quartzite is the exact keyword this corpus needs.")
    persistent_svc.index(str(p), "test")
    persistent_svc.bm25.drop("test")

    assert any(i["kind"] == "missing_bm25" for i in persistent_svc.diagnose())

    actions = persistent_svc.reconcile()

    assert actions == [{"corpus": "test", "kind": "missing_bm25", "action": "rebuilt_bm25"}]
    assert persistent_svc.diagnose() == []
    hits = persistent_svc.search("quartzite", "test", top_k=3, mode="bm25")
    assert hits
    assert hits[0].matched_by == ["bm25"]
    # The redundant full source stays in Qdrant, not duplicated into every
    # rebuilt BM25 chunk; source expansion still fetches the canonical copy.
    assert "source_text" not in next(persistent_svc.bm25.iter_payloads("test"))
    source = persistent_svc.get_source("test", str(p.resolve()))
    assert source is not None
    assert source["text"] == p.read_text()


def test_reconcile_rebuilds_bm25_count_drift_from_qdrant(persistent_svc, make_doc):
    first = make_doc("first.md", "Quartzite belongs in the first document.")
    second = make_doc("second.md", "Feldspar belongs in the second document.")
    persistent_svc.index(str(first), "test")
    persistent_svc.index(str(second), "test")
    expected = persistent_svc.list_corpora()[0].chunk_count
    assert expected > 1

    payload = next(persistent_svc.bm25.iter_payloads("test"))
    cid, payload = persistent_svc.bm25.first_chunk_for_source("test", payload["source_id"])
    persistent_svc.bm25.replace("test", [
        (cid, payload["text"], payload),
    ])

    issue = next(i for i in persistent_svc.diagnose() if i["kind"] == "bm25_count_drift")
    assert issue["fixable"] is True
    assert issue["detail"] == f"vector store {expected} vs BM25 1"

    actions = persistent_svc.reconcile()
    assert actions == [{
        "corpus": "test",
        "kind": "bm25_count_drift",
        "action": "rebuilt_bm25",
    }]
    assert persistent_svc.bm25.count("test") == expected
    assert persistent_svc.diagnose() == []


def test_reconcile_can_be_scoped_to_one_corpus(persistent_svc, make_doc):
    """A targeted recovery must not repair unrelated live corpora.

    A broad doctor run once chose the active chats corpus before the broken CLI
    corpus.  The selection belongs in the service layer so every caller gets
    the same hard boundary, not merely a CLI-level filter.
    """
    from vecgrep.backend.service import _collection_for

    first = make_doc("first.md", "First corpus sentence. Another first sentence.")
    second = make_doc("second.md", "Second corpus sentence. Another second sentence.")
    persistent_svc.index(str(first), "first")
    persistent_svc.index(str(second), "second")

    for name in ("first", "second"):
        corpus = persistent_svc.registry.get(name)
        corpus.chunk_count = 999
        persistent_svc.registry.upsert(corpus)

    issues = persistent_svc.diagnose(corpora={"first"})
    assert [issue["corpus"] for issue in issues] == ["first"]

    persistent_svc.reconcile(corpora={"first"})
    assert persistent_svc.registry.get("first").chunk_count == persistent_svc.store.count(_collection_for("first"))
    assert persistent_svc.registry.get("second").chunk_count == 999


def test_recovery_reuses_partial_points_without_source_delete(persistent_svc, make_doc, monkeypatch):
    """A partial rebuild resumes by deterministic IDs, not repeated full scans.

    `source_id` is not indexed in Qdrant.  Deleting by that field before every
    recovered source turns a 2k-source repair into thousands of collection
    scans, even though the deterministic point IDs make a same-snapshot upsert
    idempotent already.
    """
    from vecgrep.backend.service import _collection_for

    first = make_doc("first.md", "First corpus sentence. Another first sentence.")
    second = make_doc("second.md", "Second corpus sentence. Another second sentence.")
    persistent_svc.index(str(first), "test")
    persistent_svc.index(str(second), "test")
    persistent_svc.store.delete_by_source(_collection_for("test"), str(second.resolve()))

    def source_delete_would_scan(*_args, **_kwargs):
        raise AssertionError("partial recovery must not delete by source")

    monkeypatch.setattr(persistent_svc.store, "delete_by_source", source_delete_would_scan)
    actions = persistent_svc.reconcile(reindex=True, corpora={"test"})

    assert actions == [{"corpus": "test", "kind": "count_drift", "action": "reindexed"}]
    assert persistent_svc.diagnose(corpora={"test"}) == []


def test_recovery_skips_a_complete_source_already_in_qdrant(persistent_svc, make_doc, monkeypatch):
    """Resume only source files whose deterministic points are incomplete."""
    from vecgrep.backend.service import _collection_for

    first = make_doc("first.md", "First corpus sentence. Another first sentence.")
    second = make_doc("second.md", "Second corpus sentence. Another second sentence.")
    persistent_svc.index(str(first), "test")
    persistent_svc.index(str(second), "test")
    persistent_svc.store.delete_by_source(_collection_for("test"), str(second.resolve()))

    upserted_sources = []
    original_upsert = persistent_svc.store.upsert

    def record_upsert(collection, ids, vectors, payloads):
        upserted_sources.extend(payload["source_id"] for payload in payloads)
        return original_upsert(collection, ids, vectors, payloads)

    monkeypatch.setattr(persistent_svc.store, "upsert", record_upsert)
    persistent_svc.reconcile(reindex=True, corpora={"test"})

    assert str(first.resolve()) not in upserted_sources
    assert str(second.resolve()) in upserted_sources


def test_recovery_persists_completed_progress(persistent_svc, make_doc, vg_home):
    """A watchdog can distinguish real recovery work from a stuck process."""
    from vecgrep.backend.service import _collection_for

    doc = make_doc("doc.md", "Recovery progress must be durable.")
    persistent_svc.index(str(doc), "test")
    persistent_svc.store.drop_collection(_collection_for("test"))

    persistent_svc.reconcile(reindex=True, corpora={"test"})

    progress = json.loads((vg_home / "recovery-progress.json").read_text())
    assert progress["corpus"] == "test"
    assert progress["source_done"] == progress["sources_total"] == 1
    assert progress["chunks_done"] == persistent_svc.store.count(_collection_for("test"))
    assert progress["active"] is False
    assert progress["last_progress_at"] > 0


def test_hybrid_search_includes_both_retrievers(svc, make_doc):
    p = make_doc(
        "doc.md",
        "The CPI inflation print was 2.8 percent. Federal Reserve held rates steady. "
        "Bonds rallied on the dovish surprise. Tech stocks responded.",
    )
    svc.index(str(p), "test")

    hits = svc.search("CPI inflation", "test", top_k=5, mode="hybrid")
    matched_sets = [set(h.matched_by) for h in hits]
    # At least one hit should have both retrievers; CPI is rare enough
    # that BM25 finds it precisely while the vector model also catches it.
    assert any({"vector", "bm25"} <= s for s in matched_sets), matched_sets


def test_hybrid_floats_keyword_match_above_vector_noise(svc, make_doc):
    """Regression for the "jackson problem":

    nomic-embed-text floors at ~70-75% similarity for any English query, so
    the vector retriever returns 50 noisy near-ties even when nothing
    matches semantically. With unweighted RRF, a genuine literal-keyword
    hit (BM25 rank 1) tied with vector noise (also rank 1) — and vector's
    larger candidate pool dominated.

    Fix: BM25_WEIGHT > 1 in fused RRF. The doc that actually contains the
    rare query token must rank #1 even when vector noise is loud.
    """
    rare = make_doc("rare.md", "Quartzite formations are rare in this region.")
    other = make_doc(
        "other.md",
        "Generic content about rocks, minerals, sediment, and geology in general.",
    )
    svc.index(str(rare), "test")
    svc.index(str(other), "test")

    hits = svc.search("quartzite", "test", top_k=5, mode="hybrid")
    assert hits, "no hits at all"
    top = hits[0]
    assert "rare.md" in top.source_id, (
        f"expected the doc containing 'quartzite' to rank #1, got "
        f"{top.source_id} matched_by={top.matched_by}"
    )
    # And the BM25-only hit should display as confident, not 1.6%-noise.
    assert top.similarity_pct >= 50.0, (
        f"BM25-only hit should display in 'real result' band, got {top.similarity_pct}%"
    )


def test_vector_only_mode_excludes_bm25(svc, make_doc):
    p = make_doc("doc.md", "Cats and dogs. Birds and fish. The end.")
    svc.index(str(p), "test")
    hits = svc.search("cats", "test", top_k=3, mode="vector")
    assert hits
    for h in hits:
        assert h.matched_by == ["vector"]


def test_bm25_only_mode_excludes_vector(svc, make_doc):
    p = make_doc("doc.md", "Quartzite formations rare. Sediment layers shift.")
    svc.index(str(p), "test")
    # Term must be present verbatim for BM25.
    hits = svc.search("quartzite", "test", top_k=3, mode="bm25")
    assert hits
    for h in hits:
        assert h.matched_by == ["bm25"]


def test_filter_source_glob(svc, make_doc):
    a = make_doc("aaa.md", "Apple banana cherry. Date eggplant fennel.")
    b = make_doc("bbb.md", "Apple banana grape. Different content here.")
    svc.index(str(a), "test")
    svc.index(str(b), "test")

    no_filter = svc.search("apple", "test", top_k=5)
    only_a = svc.search("apple", "test", top_k=5, filters=["source:*aaa.md"])

    assert len(no_filter) >= 2
    assert all("aaa.md" in h.source_id for h in only_a)


def test_filter_corpus_name(svc, make_doc):
    p = make_doc("doc.md", "Some content. More content here.")
    svc.index(str(p), "test")

    matched = svc.search("content", filters=["corpus:test"])
    not_matched = svc.search("content", filters=["corpus:nope"])
    assert matched
    assert not not_matched


def test_explain_populates_score_breakdown(svc, make_doc):
    p = make_doc("doc.md", "Federal Reserve holds rates. Inflation cools. Bonds rally.")
    svc.index(str(p), "test")

    hits = svc.search("inflation", "test", top_k=2, mode="hybrid", explain=True)
    assert hits
    for h in hits:
        assert "rrf" in h.explain
        # At least one of vector/bm25 must have placed it.
        assert "vector_cosine" in h.explain or "bm25_score" in h.explain


def test_delete_corpus_removes_all_state(persistent_svc, make_doc):
    p = make_doc("doc.md", "Some sentences. More sentences here.")
    persistent_svc.index(str(p), "test")
    assert persistent_svc.list_corpora()

    persistent_svc.delete_corpus("test")
    assert not persistent_svc.list_corpora()
    # BM25 pickle gone too
    assert not (persistent_svc.settings.home / "bm25" / "test.pkl").exists()


def test_delete_source_removes_only_that_source(persistent_svc, make_doc):
    a = make_doc("a.md", "Cats sit on mats. Cats are nice.")
    b = make_doc("b.md", "Dogs run in parks. Dogs bark loudly.")
    persistent_svc.index(str(a), "test")
    persistent_svc.index(str(b), "test")

    corpus = persistent_svc.list_corpora()[0]
    assert str(a.resolve()) in corpus.sources
    assert str(b.resolve()) in corpus.sources
    chunks_before = corpus.chunk_count

    persistent_svc.delete_source("test", str(a.resolve()))

    corpus = persistent_svc.list_corpora()[0]
    assert str(a.resolve()) not in corpus.sources
    assert str(b.resolve()) in corpus.sources
    assert corpus.doc_count == 1
    assert corpus.chunk_count < chunks_before
    # B is still searchable
    hits = persistent_svc.search("dogs", "test", top_k=2)
    assert hits and all(h.source_id == str(b.resolve()) for h in hits)
    # A is not
    hits = persistent_svc.search("cats", "test", top_k=2)
    assert not hits or all(h.source_id != str(a.resolve()) for h in hits)


# ============================================================================
# Cosine-to-percentage calibration tests
#
# The sigmoid-calibrated _cosine_to_pct should:
#   - put unrelated content (cos ~0.5) well below 30% (so users can ignore it)
#   - put genuine matches (cos ~0.75) well above 60%
#   - put strong matches (cos ~0.85+) above 85%
# ============================================================================


def test_cosine_to_pct_noise_below_30():
    from vecgrep.backend.service import _cosine_to_pct
    # Empirical: nomic-embed-text gives cos=0.50 for unrelated queries.
    assert _cosine_to_pct(0.50) < 30.0
    assert _cosine_to_pct(0.45) < 20.0
    # And outright nothing reads as basically zero.
    assert _cosine_to_pct(0.0) < 1.0


def test_cosine_to_pct_strong_match_above_85():
    from vecgrep.backend.service import _cosine_to_pct
    assert _cosine_to_pct(0.85) > 85.0
    assert _cosine_to_pct(0.92) > 95.0


def test_cosine_to_pct_signal_band_meaningful():
    """Display % should monotonically increase with cosine in the band users
    actually inspect. The old (cos+1)/2 mapping crushed signal into 70-90%;
    the new mapping spreads it across 30-95%."""
    from vecgrep.backend.service import _cosine_to_pct
    weak = _cosine_to_pct(0.65)
    mid = _cosine_to_pct(0.75)
    strong = _cosine_to_pct(0.85)
    assert weak < mid < strong
    # And the spread between weak and strong is at least 30 points
    # (vs the old map, where 0.65→82% and 0.85→92%, a 10-point spread).
    assert strong - weak > 30, f"expected wide spread, got {strong - weak:.1f}"


def test_cosine_to_pct_overrides_apply():
    """Allow per-call center/slope overrides for the tuning UI."""
    from vecgrep.backend.service import _cosine_to_pct
    # Lower the center to 0.5 — now cos=0.5 reads as 50%.
    assert abs(_cosine_to_pct(0.5, center=0.5) - 50.0) < 0.1
    # Steeper slope makes the mapping sharper.
    flat = _cosine_to_pct(0.70, slope=4)
    steep = _cosine_to_pct(0.70, slope=20)
    assert steep > flat, "steeper slope should rise faster past the center"


# ============================================================================
# Chunk-window expansion (powers the click-to-expand UI)
# ============================================================================


def test_get_chunk_window_returns_expanded_context(svc, make_doc):
    body = "Header. " + ("Filler sentence. " * 200) + "Target sentence here. " + ("Tail. " * 200)
    p = make_doc("expand.md", body)
    svc.index(str(p), "test")

    hits = svc.search("Target sentence here", "test", top_k=1, mode="bm25")
    assert hits, "search returned nothing"
    cid = hits[0].chunk_id
    assert cid, "search hit should carry a chunk_id"

    # Default window slice — should be wider than the 400-char sidewindow
    # baked into _payload_to_result.
    wide = svc.get_chunk_window("test", cid, window=2000)
    assert wide is not None
    assert len(wide["before"]) + len(wide["after"]) > 800
    assert "Target sentence here" in wide["chunk"]
    assert wide["source_length"] == len(body)


def test_get_chunk_window_full_returns_whole_source(svc, make_doc):
    body = "Alpha. " * 50 + "TARGET. " + "Omega. " * 50
    p = make_doc("full.md", body)
    svc.index(str(p), "test")

    hits = svc.search("TARGET", "test", top_k=1)
    cid = hits[0].chunk_id
    full = svc.get_chunk_window("test", cid, window=-1)
    assert full is not None
    # The whole document should be reconstructible from before + chunk + after
    assert full["before"] + full["chunk"] + full["after"] == body


def test_get_chunk_window_missing_chunk_returns_none(svc, make_doc):
    p = make_doc("doc.md", "Just some content.")
    svc.index(str(p), "test")
    result = svc.get_chunk_window("test", "nonexistent-chunk-id", window=500)
    assert result is None


def test_unchanged_source_skips_chunker(svc, make_doc, monkeypatch):
    p = make_doc('unchanged.md', 'Existing evidence. Another sentence.')
    svc.index(str(p), 'test')

    class UnreachableChunker:
        def chunk_doc(self, doc):
            raise AssertionError('unchanged source reached chunker')

    monkeypatch.setattr(svc, 'chunker', lambda name: UnreachableChunker())
    assert svc.index(str(p), 'test') == (0, 0, 1)


def test_recovery_count_mismatch_is_not_skipped_by_matching_hash(persistent_svc, make_doc):
    p = make_doc('incomplete.md', 'Existing evidence. Another sentence.')
    _, count, _ = persistent_svc.index(str(p), 'test')
    docs, chunks, skipped = persistent_svc.index(str(p), 'test',
        resume_source_counts={str(p.resolve()): max(0, count - 1)})
    assert docs == 1 and chunks == count and skipped == 0

# ── test_tools_v12 ──

def _built(svc):
    eh.build_eval_corpus(svc)
    return svc


# ── related ──────────────────────────────────────────────────────────────────

def test_related_excludes_self_and_bounds(svc) -> None:
    svc = _built(svc)
    seed = svc.search("relay-service", "evalchat", top_k=1)[0]
    rel = svc.related(seed.chunk_id, "evalchat", top_k=5)
    assert rel, "neighbours exist in a 55-chunk corpus"
    assert len(rel) <= 5
    assert all(r.chunk_id != seed.chunk_id for r in rel)
    assert all(r.corpus == "evalchat" for r in rel)


def test_related_unknown_chunk_raises(svc) -> None:
    svc = _built(svc)
    import pytest

    from vecgrep.backend.service import CorpusError
    with pytest.raises(CorpusError):
        svc.related("nope-not-a-chunk", "evalchat")


# ── compare ──────────────────────────────────────────────────────────────────

def test_compare_two_windows(svc) -> None:
    """Fixtures span 2026-01-08 and 2026-01-15 — split the windows between
    them and both sides populate, with per-side source sets and the delta."""
    svc = _built(svc)
    out = svc.compare(
        "relay-service", "evalchat",
        a_after="2026-01-01", a_before="2026-01-12",
        b_after="2026-01-12", b_before="2026-01-31",
        top_k=8,
    )
    assert out["a"]["results"] and out["b"]["results"]
    a_srcs = set(out["a"]["sources"])
    b_srcs = set(out["b"]["sources"])
    assert a_srcs and b_srcs and a_srcs.isdisjoint(b_srcs)
    assert set(out["only_in_b"]) == b_srcs - a_srcs
    assert out["windows"]["a"]["after"] == "2026-01-01"


def test_compare_empty_window_is_explicit(svc) -> None:
    svc = _built(svc)
    out = svc.compare(
        "relay-service", "evalchat",
        a_after="2020-01-01", a_before="2020-02-01",   # nothing there
        b_after="2026-01-01", b_before="2026-01-31",
    )
    assert out["a"]["results"] == []
    assert out["b"]["results"]


# ── corpus_stats ─────────────────────────────────────────────────────────────

def test_corpus_stats_counts_and_span(svc) -> None:
    svc = _built(svc)
    st = svc.corpus_stats("evalchat")
    assert st["corpus"] == "evalchat"
    assert st["chunks"] == 55
    assert st["docs"] == 4
    assert st["date_span"]["first"].startswith("2026-01-")
    assert st["date_span"]["last"].startswith("2026-01-")
    # fixtures are 01-08 and 01-15 per channel — the days between are gaps
    assert st["gap_days"] >= 1
    assert st["sources"]  # per-source chunk counts present


def test_corpus_stats_unknown_corpus_raises(svc) -> None:
    import pytest

    from vecgrep.backend.service import CorpusError
    with pytest.raises(CorpusError):
        svc.corpus_stats("nope")


# ── summarize_corpus ─────────────────────────────────────────────────────────

def test_summarize_corpus_rollup(svc) -> None:
    svc = _built(svc)
    out = svc.summarize_corpus("evalchat", sample=10)
    assert out["corpus"] == "evalchat"
    assert out["chunks"] == 55
    # enrichment-powered speaker tally (fixtures have alice/bob/ops-bot)
    speakers = dict(out["top_speakers"])
    assert "alice" in speakers
    assert out["date_span"]["first"]
    # sampling is explicit, never silent
    assert out["sampled"] is True
    assert len(out["sample_chunks"]) == 10
    assert all(isinstance(c, dict) and c.get("text") for c in out["sample_chunks"])


def test_summarize_corpus_window_filters(svc) -> None:
    svc = _built(svc)
    out = svc.summarize_corpus("evalchat", after="2026-01-12", sample=10)
    # only the 01-15 docs → fewer chunks than the whole corpus
    assert 0 < out["chunks"] < 55

# ── test_orphaned_source ──

def _index(svc: VecgrepService, path: Path, corpus: str) -> None:
    svc.index(str(path), corpus)


def test_diagnose_reports_a_source_whose_file_is_gone(svc, make_doc):
    live = make_doc("live.md", "the fund GPs are Alice and Bob")
    dead = make_doc("dead.md", "the fund GPs are Carol and Dave")
    _index(svc, live, "fixture")
    _index(svc, dead, "fixture")

    dead.unlink()

    issues = svc.diagnose(corpora={"fixture"})
    orphans = [i for i in issues if i["kind"] == "orphaned_source"]
    assert len(orphans) == 1, f"expected the deleted source to be reported, got {issues}"
    assert orphans[0]["source_id"] == str(dead)
    assert orphans[0]["fixable"] is True


def test_reconcile_purges_the_orphan_from_both_backends(persistent_svc, make_doc):
    live = make_doc("live.md", "the fund GPs are Alice and Bob")
    dead = make_doc("dead.md", "the fund GPs are Carol and Dave")
    _index(persistent_svc, live, "fixture")
    _index(persistent_svc, dead, "fixture")
    dead.unlink()

    persistent_svc.reconcile(corpora={"fixture"})

    # Vector side: no points left for the dead source.
    collection = "vecgrep__fixture"
    assert persistent_svc.store.source_counts(collection).get(str(dead), 0) == 0

    # BM25 side: this is the half-purge trap. A keyword query that the dead
    # doc would answer must not return it.
    hits = persistent_svc.bm25.search("fixture", "Carol Dave fund GPs", 10)
    dead_hits = [h for h in hits if h[2].get("source_id") == str(dead)]
    assert not dead_hits, f"BM25 still serves the deleted source: {dead_hits}"

    # The living source is untouched — a purge must not be a corpus wipe.
    assert persistent_svc.store.source_counts(collection).get(str(live), 0) > 0


def test_reconcile_leaves_a_present_source_alone(svc, make_doc):
    keep = make_doc("keep.md", "the fund GPs are Alice and Bob")
    _index(svc, keep, "fixture")

    svc.reconcile(corpora={"fixture"})

    collection = "vecgrep__fixture"
    assert svc.store.source_counts(collection).get(str(keep), 0) > 0
    corpus = svc.registry.get("fixture")
    assert str(keep) in corpus.sources


def test_doctor_refuses_mass_loss_before_recount_or_bm25_repair(persistent_svc, make_doc):
    svc = persistent_svc
    root = make_doc("archive/retired.md", "---\nstatus: retired\n---\nPrivate record.").parent
    for i in range(50):
        make_doc(f"archive/{i}.md", f"Searchable archive record {i}.")
    svc.index(str(root), "notes")
    before = svc.registry.get("notes")
    assert len(before.sources) == 51
    root.rename(root.with_name("offline"))
    root.mkdir()
    svc.store.delete_by_source(_collection_for("notes"), before.sources[0])

    actions = svc.reconcile(reindex=True, corpora={"notes"})
    assert svc.registry.get("notes") == before
    assert svc.bm25.count("notes") == 51
    assert svc.store.count(_collection_for("notes")) == 50
    assert actions == [{"corpus": "notes", "kind": "source_loss_guard",
                        "action": "purge_refused", "refused": 51}]
    issues = svc.diagnose(corpora={"notes"})
    assert any(i["kind"] == "source_loss_guard" and not i["fixable"] for i in issues)
    assert str(root) not in repr((issues, actions))


@pytest.mark.parametrize("change", ["unmount", "missing", "stat", "restored", "deleted"])
def test_doctor_rechecks_under_write_lock(persistent_svc, make_doc, monkeypatch, change):
    svc = persistent_svc
    dead = make_doc("docs/dead.md", "Original evidence should survive uncertainty.")
    make_doc("docs/live.md", "This document remains registered.")
    svc.index(str(dead.parent), "notes")
    dead.unlink()
    diagnose = svc.diagnose

    def stale_diagnosis(**kwargs):
        issues = diagnose(**kwargs)
        assert [issue["kind"] for issue in issues] == ["orphaned_source"]
        if change in {"unmount", "missing"}:
            dead.parent.rename(dead.parent.with_name("offline"))
            if change == "unmount":
                dead.parent.mkdir()
        elif change == "stat":
            stat = Path.stat

            def denied(path, *args, **kw):
                if path == dead:
                    raise PermissionError("access denied")
                return stat(path, *args, **kw)

            monkeypatch.setattr(Path, "stat", denied)
        elif change == "restored":
            dead.write_text("Restored evidence.")
        else:
            svc.delete_source("notes", str(dead))
        return issues

    monkeypatch.setattr(svc, "diagnose", stale_diagnosis)
    actions = svc.reconcile(reindex=True)
    assert not any(a["action"] == "purged" for a in actions)
    expected = 1 if change == "deleted" else 2
    assert len(svc.registry.get("notes").sources) == expected
    assert svc.bm25.count("notes") == svc.store.count(_collection_for("notes")) == expected
    if change in {"unmount", "missing", "stat"}:
        assert actions[0]["action"] == "purge_refused"


@pytest.mark.parametrize("doctor", [False, True])
def test_verified_last_file_removal_from_same_directory(svc, make_doc, doctor):
    file = make_doc("folder/only.md", "The only document in this directory.")
    svc.index(str(file), "notes")
    file.unlink()
    if doctor:
        assert svc.reconcile(reindex=True) == [
            {"corpus": "notes", "kind": "orphaned_source", "action": "purged",
             "source_id": str(file)}
        ]
    else:
        failed = []
        svc.index(str(file.parent), "notes", failed=failed)
        assert not failed
    assert not svc.registry.get("notes").sources
    assert svc.bm25.count("notes") == svc.store.count(_collection_for("notes")) == 0


def test_url_sources_are_never_treated_as_orphans(svc, make_doc):
    """A URL can't be stat'd; treating an unreachable one as deleted would
    purge real data on a network blip."""
    doc = make_doc("page.md", "the fund GPs are Alice and Bob")
    _index(svc, doc, "fixture")
    corpus = svc.registry.get("fixture")
    corpus.sources.append("https://example.com/gone")
    svc.registry.upsert(corpus)

    issues = svc.diagnose(corpora={"fixture"})
    orphans = [i for i in issues if i["kind"] == "orphaned_source"]
    assert not orphans, f"a URL source must never be reported as orphaned: {orphans}"

# ── test_migrate ──

class _M1(EmbedBackend):
    name = "stub"
    model = "m1"
    dim = 8

    def embed(self, texts):
        return [[(len(t) % 7 + i) / 10 for i in range(self.dim)] for t in texts]


class _M2(EmbedBackend):
    name = "ollama"
    model = "m2"
    dim = 8

    def embed(self, texts):
        return [[(len(t) % 5 + i) / 10 for i in range(self.dim)] for t in texts]


@pytest.mark.parametrize("lexical_backend", ["pickle", "sqlite"])
def test_migrate_swaps_backend_and_keeps_data(persistent_svc, make_doc, monkeypatch, lexical_backend):
    if lexical_backend == "sqlite":
        from vecgrep.backend.store.bm25_sqlite import BM25SqliteStore

        persistent_svc.bm25 = BM25SqliteStore(persistent_svc.settings.home / "bm25")
    p = make_doc("doc.md", "Cats and dogs and fish. Three sentences here.")
    persistent_svc.index(str(p), "test")
    pre_hits = persistent_svc.search("cats", "test", top_k=5)
    assert pre_hits

    # Patch the factory so migrate() resolves to M2 regardless of env.
    import vecgrep.backend.service as s_mod

    monkeypatch.setattr(s_mod, "get_embed_backend", lambda settings, prefer=None: _M2())

    out = persistent_svc.migrate_corpus("test", to_backend="ollama", to_model="m2")
    assert out.embed_backend == "ollama"
    assert out.embed_model == "m2"
    assert out.dim == 8

    # Force the search backend to M2 (cache cleared because the old M1 entry
    # is now stale for this corpus).
    persistent_svc._backend_cache.clear()
    persistent_svc._backend_cache["auto"] = CachedBackend(_M2(), persistent_svc._embed_cache)
    persistent_svc._backend_cache["ollama"] = persistent_svc._backend_cache["auto"]

    post_hits = persistent_svc.search("cats", "test", top_k=5)
    assert post_hits, "search after migrate should still return hits"
    # Payload's `corpus` field must be the final name, not the temp.
    for h in post_hits:
        assert h.corpus == "test"


def test_migrate_no_op_raises(svc, make_doc):
    p = make_doc("doc.md", "noop test content here")
    svc.index(str(p), "test")
    import pytest

    from vecgrep.backend.store import CorpusError

    # Asking to migrate to the same backend+model the corpus is already on
    # should refuse rather than silently churn.
    corpus = svc.list_corpora()[0]
    with pytest.raises(CorpusError):
        svc.migrate_corpus(
            "test",
            to_backend=corpus.embed_backend,
            to_model=corpus.embed_model,
        )

# ── test_corpus_datatype ──

def _dt(svc, name: str) -> str:
    info = svc.store.client.get_collection(_collection_for(name))
    return str(info.config.params.vectors.datatype).lower()


def test_new_corpus_defaults_to_float32(svc, make_doc):
    svc.index(str(make_doc("a.md", "hello world")), "c1")
    assert svc.registry.get("c1").datatype == "float32"


def test_migrate_converts_the_collection_and_persists_the_choice(persistent_svc, make_doc):
    persistent_svc.index(str(make_doc("a.md", "alpha beta gamma")), "c1")
    before = persistent_svc.store.client.count(_collection_for("c1"), exact=True).count
    assert before > 0

    persistent_svc.migrate_datatype("c1", "float16")

    assert persistent_svc.registry.get("c1").datatype == "float16"
    assert "float16" in _dt(persistent_svc, "c1")
    assert persistent_svc.store.client.count(_collection_for("c1"), exact=True).count == before


def test_a_reindex_after_migrating_keeps_float16(persistent_svc, make_doc):
    """The whole point. An index that recreates the collection must not
    quietly hand the corpus back to float32."""
    persistent_svc.index(str(make_doc("a.md", "alpha beta gamma")), "c1")
    persistent_svc.migrate_datatype("c1", "float16")
    persistent_svc.index(str(make_doc("b.md", "delta epsilon")), "c1")
    assert persistent_svc.registry.get("c1").datatype == "float16"
    assert "float16" in _dt(persistent_svc, "c1")


def test_migrating_to_the_current_datatype_is_a_no_op(svc, make_doc):
    svc.index(str(make_doc("a.md", "alpha")), "c1")
    n = svc.store.client.count(_collection_for("c1"), exact=True).count
    svc.migrate_datatype("c1", "float32")
    assert svc.store.client.count(_collection_for("c1"), exact=True).count == n


def test_an_unknown_datatype_is_refused(svc, make_doc):
    import pytest

    svc.index(str(make_doc("a.md", "alpha")), "c1")
    with pytest.raises(ValueError):
        svc.migrate_datatype("c1", "bfloat16")
    assert svc.registry.get("c1").datatype == "float32"


def test_quantization_persists_across_datatype_migration_and_reindex(
    persistent_svc, make_doc, monkeypatch
):
    from qdrant_client import models as qm

    persistent_svc.index(str(make_doc("a.md", "alpha beta gamma")), "c1")
    updated = persistent_svc.set_quantization("c1", "int8")
    assert updated.quantization == "int8"
    assert persistent_svc.registry.get("c1").quantization == "int8"

    created_quant: dict[str, object] = {}
    orig_create = persistent_svc.store.client.create_collection

    def spy_create(collection_name: str, **kwargs):
        created_quant[collection_name] = kwargs.get("quantization_config")
        return orig_create(collection_name=collection_name, **kwargs)

    monkeypatch.setattr(persistent_svc.store.client, "create_collection", spy_create)
    persistent_svc.migrate_datatype("c1", "float16")
    live_col = _collection_for("c1")
    info = persistent_svc.store.client.get_collection(live_col)
    assert info.config.params.vectors.datatype == qm.Datatype.FLOAT16
    qcfg = created_quant.get(live_col)
    assert isinstance(qcfg, qm.ScalarQuantization)
    assert qcfg.scalar.always_ram is True
    assert persistent_svc.registry.get("c1").quantization == "int8"

    persistent_svc.index(str(make_doc("b.md", "delta epsilon")), "c1")
    assert persistent_svc.registry.get("c1").quantization == "int8"


def test_diagnose_waits_for_active_writer_instead_of_observing_deferred_save_drift(
    persistent_svc, tmp_path, monkeypatch
):
    """diagnose() takes a corpus read lock so it waits out an active multi-file
    index's deferred_saves window instead of observing transient count_drift."""
    import threading
    import time

    docs = tmp_path / "docs"
    docs.mkdir()
    first = docs / "01_first.md"
    first.write_text("First stable document about porphyry copper.")
    persistent_svc.index(str(first), "notes")

    second = docs / "02_second.md"
    second.write_text("Second document about chalcopyrite ore.")
    third = docs / "03_third.md"
    third.write_text("Third document about bornite veins.")

    paused = threading.Event()
    release = threading.Event()
    real_finish = persistent_svc.mutations.finish
    finish_calls = 0

    def pause_mid_batch(corpus_name: str) -> None:
        nonlocal finish_calls
        real_finish(corpus_name)
        finish_calls += 1
        if finish_calls == 1:
            paused.set()
            assert release.wait(5)

    monkeypatch.setattr(persistent_svc.mutations, "finish", pause_mid_batch)
    writer_errors: list[BaseException] = []

    def writer() -> None:
        try:
            persistent_svc.index(str(docs), "notes")
        except BaseException as exc:  # noqa: BLE001
            writer_errors.append(exc)

    w = threading.Thread(target=writer, daemon=True)
    w.start()
    assert paused.wait(5)

    diag_done = threading.Event()
    observed_issues: list[dict] = []

    def run_diagnose() -> None:
        observed_issues.extend(persistent_svc.diagnose(corpora={"notes"}))
        diag_done.set()

    d = threading.Thread(target=run_diagnose, daemon=True)
    d.start()
    time.sleep(0.15)
    assert not diag_done.is_set(), "diagnose() crossed an active writer holding deferred_saves"
    release.set()
    w.join(5)
    d.join(5)
    assert not writer_errors
    assert diag_done.is_set()
    assert observed_issues == []


def test_reconcile_bm25_rebuild_serializes_against_concurrent_indexer(
    persistent_svc, tmp_path, monkeypatch
):
    """reconcile() and _rebuild_bm25_from_store() hold the corpus write lock so
    a concurrent indexer cannot mutate Qdrant mid-scroll and trigger bm25.drop."""
    import threading
    import time

    first = tmp_path / "first.md"
    first.write_text("Quartzite anchor document for concurrent rebuild test.")
    second = tmp_path / "second.md"
    second.write_text("Serpentine concurrent document added during reconcile.")
    persistent_svc.index(str(first), "notes")
    persistent_svc.bm25.drop("notes")

    in_scroll = threading.Event()
    release_scroll = threading.Event()
    real_iter = persistent_svc.store.iter_payloads

    def paused_iter(*args, **kwargs):
        in_scroll.set()
        assert release_scroll.wait(5)
        yield from real_iter(*args, **kwargs)

    monkeypatch.setattr(persistent_svc.store, "iter_payloads", paused_iter)

    reconcile_out: list[dict] = []
    reconcile_errors: list[BaseException] = []

    def do_reconcile() -> None:
        try:
            reconcile_out.extend(persistent_svc.reconcile(corpora={"notes"}))
        except BaseException as exc:  # noqa: BLE001
            reconcile_errors.append(exc)

    r_thread = threading.Thread(target=do_reconcile, daemon=True)
    r_thread.start()
    assert in_scroll.wait(5)

    writer_done = threading.Event()
    writer_errors: list[BaseException] = []

    def do_write() -> None:
        try:
            persistent_svc.index(str(second), "notes")
        except BaseException as exc:  # noqa: BLE001
            writer_errors.append(exc)
        finally:
            writer_done.set()

    w_thread = threading.Thread(target=do_write, daemon=True)
    w_thread.start()
    time.sleep(0.15)
    assert not writer_done.is_set(), "concurrent indexer mutated Qdrant during BM25 rebuild"

    release_scroll.set()
    r_thread.join(5)
    w_thread.join(5)
    assert not reconcile_errors
    assert not writer_errors
    assert reconcile_out == [{"corpus": "notes", "kind": "missing_bm25", "action": "rebuilt_bm25"}]
    assert persistent_svc.bm25.exists("notes")
    assert persistent_svc.diagnose(corpora={"notes"}) == []
    assert persistent_svc.search("quartzite", "notes", mode="bm25")
    assert persistent_svc.search("serpentine", "notes", mode="bm25")


@pytest.mark.parametrize(
    "chunker_name, filename, content, query",
    [
        (
            "markdown_section",
            "guide.md",
            "# Heading One\n\nRhyolite domes form from viscous magma.\n\n# Heading Two\n\nPumice floats on water.\n",
            "rhyolite domes",
        ),
        (
            "turn_window",
            "chat.md",
            "**Alice** · 10:00\nDid we confirm the rhyolite sample coordinates?\n\n**Bob** · 10:01\nYes, north ridge marker four.\n",
            "rhyolite sample",
        ),
    ],
)
def test_reconcile_reindex_preserves_non_default_chunker_name(
    persistent_svc, make_doc, vg_home, chunker_name, filename, content, query
):
    """reconcile(reindex=True) must pass corpus.chunker into self.index() so
    non-sentence_window corpora rebuild cleanly instead of raising CorpusError."""
    doc = make_doc(filename, content)
    persistent_svc.index(str(doc), "custom", chunker_name=chunker_name)
    persistent_svc.store.drop_collection(_collection_for("custom"))

    actions = persistent_svc.reconcile(reindex=True, corpora={"custom"})

    assert any(a["action"] == "reindexed" for a in actions)
    assert persistent_svc.registry.get("custom").chunker == chunker_name
    assert persistent_svc.diagnose(corpora={"custom"}) == []
    progress = json.loads((vg_home / "recovery-progress.json").read_text())
    assert progress["corpus"] == "custom"
    assert progress["active"] is False
    assert persistent_svc.search(query, "custom", top_k=3)


def test_reconcile_reindex_failure_clears_recovery_progress_active_flag(
    persistent_svc, make_doc, vg_home, monkeypatch
):
    """If rebuild_qdrant_only() fails mid-recovery, recovery-progress.json must
    still be updated to active=False via try/finally."""
    doc = make_doc("doc.md", "Andesite strata exposed along the canyon wall.")
    persistent_svc.index(str(doc), "failing")
    persistent_svc.store.drop_collection(_collection_for("failing"))

    def fail_upsert(*_args, **_kwargs):
        raise RuntimeError("simulated qdrant outage during reindex")

    monkeypatch.setattr(persistent_svc.store, "upsert", fail_upsert)
    with pytest.raises(RuntimeError, match="simulated qdrant outage"):
        persistent_svc.reconcile(reindex=True, corpora={"failing"})

    progress = json.loads((vg_home / "recovery-progress.json").read_text())
    assert progress["corpus"] == "failing"
    assert progress["active"] is False


def test_recover_corpus_locked_does_not_drop_collection_on_transient_count_error(
    persistent_svc, make_doc, monkeypatch
):
    doc = make_doc("keep.md", "Durable content that must survive transient qdrant outage.")
    persistent_svc.index(str(doc), "keep")
    persistent_svc.registry._mark_dirty(persistent_svc.registry.get("keep"))

    def boom(_name):
        raise ConnectionError("qdrant unavailable")

    monkeypatch.setattr(persistent_svc.store, "count", boom)
    with pytest.raises(ConnectionError, match="qdrant unavailable"):
        with persistent_svc.locks.write("keep"):
            persistent_svc._recover_corpus_locked("keep")
    assert persistent_svc.registry.has("keep")
    assert persistent_svc.bm25.exists("keep")


def test_recover_corpus_locked_no_journal_empty_cleanup_does_not_delete_concurrent_restore(
    persistent_svc, monkeypatch
):
    from vecgrep.backend.store.corpora import Corpus

    restored = Corpus(
        name="restored",
        embed_backend="stub",
        embed_model="stub-1",
        dim=16,
        doc_count=1,
        chunk_count=2,
    )
    persistent_svc.registry._mark_dirty(restored)
    assert not persistent_svc.registry.has("restored")
    assert persistent_svc.mutations.read("restored") is None

    orig_drop = persistent_svc.store.drop_collection

    def drop_and_concurrently_register(collection_name: str) -> None:
        orig_drop(collection_name)
        persistent_svc.registry.upsert(restored)

    monkeypatch.setattr(
        persistent_svc.store, "drop_collection", drop_and_concurrently_register
    )
    with persistent_svc.locks.write("restored"):
        assert persistent_svc._recover_corpus_locked("restored") is True

    assert persistent_svc.registry.has("restored") is True
    assert persistent_svc.registry.get("restored").doc_count == 1
    assert not persistent_svc.registry.is_dirty("restored")


def test_migrate_corpus_preserves_sources_hashes_and_settings(
    persistent_svc, make_doc, monkeypatch
):
    import vecgrep.backend.service as svc_mod

    doc = make_doc("guide.md", "# Guide\n\nMigration preserves settings and source hashes.\n")
    persistent_svc.index(str(doc), "notes")
    corpus = persistent_svc.registry.get("notes")
    corpus.decay_half_life_days = 30.0
    corpus.rank_weight = 1.7
    corpus.bm25_weight = 0.45
    corpus.datatype = "float16"
    corpus.quantization = "int8"
    corpus.description = "Pinned notes"
    corpus.use_for = ["runbooks"]
    corpus.avoid_for = ["raw logs"]
    persistent_svc.registry.upsert(corpus)
    old_sources = list(corpus.sources)
    old_hashes = dict(corpus.source_hashes)

    ensured_kwargs: list[dict] = []
    orig_ensure = persistent_svc.store.ensure_collection

    def tracking_ensure(name, dim, *, datatype="float32", quantization=None):
        ensured_kwargs.append({"name": name, "datatype": datatype, "quantization": quantization})
        return orig_ensure(name, dim, datatype=datatype, quantization=quantization)

    monkeypatch.setattr(persistent_svc.store, "ensure_collection", tracking_ensure)
    replacement = _M2()
    monkeypatch.setattr(svc_mod, "get_embed_backend", lambda *a, **kw: replacement)

    migrated = persistent_svc.migrate_corpus("notes", to_backend="ollama", to_model="m2")
    assert migrated.sources == old_sources
    assert migrated.source_hashes == old_hashes
    assert migrated.decay_half_life_days == 30.0
    assert migrated.rank_weight == 1.7
    assert migrated.bm25_weight == 0.45
    assert migrated.datatype == "float16"
    assert migrated.quantization == "int8"
    assert migrated.description == "Pinned notes"
    assert migrated.use_for == ["runbooks"]
    assert migrated.avoid_for == ["raw logs"]
    assert any(
        k["name"] == _collection_for("__migrate__notes__")
        and k["datatype"] == "float16"
        and k["quantization"] == "int8"
        for k in ensured_kwargs
    )
    assert persistent_svc.diagnose(corpora={"notes"}) == []


def test_bm25_dirty_marker_recovers_in_process_after_bulk_failure(
    persistent_svc, make_doc
):
    from vecgrep.backend.store.bm25_store import BM25Store

    if not isinstance(persistent_svc.bm25, BM25Store):
        pytest.skip("pickle BM25Store-only dirty marker contract")
    doc = make_doc("item.md", "In-process dirty marker recovery token ZIRCONIUM.")
    persistent_svc.index(str(doc), "notes")
    with pytest.raises(RuntimeError, match="bulk aborted"):
        with persistent_svc.bm25.bulk("notes"):
            raise RuntimeError("bulk aborted")

    assert "notes" in persistent_svc.bm25.dirty_corpora()
    assert persistent_svc._has_pending_recovery("notes") is True
    hits = persistent_svc.search("ZIRCONIUM", "notes", mode="bm25")
    assert hits
    assert "notes" not in persistent_svc.bm25.dirty_corpora()


def test_reconcile_reindex_symlink_source_keeps_registry_and_stores_in_sync(
    persistent_svc, tmp_path
):
    real = tmp_path / "real.md"
    real.write_text("Symlinked source content with token TOURMALINE.", encoding="utf-8")
    link = tmp_path / "link.md"
    link.symlink_to(real)
    persistent_svc.index(str(link), "linked")
    corpus = persistent_svc.registry.get("linked")
    # Simulate an older registry spelling referencing the symlink while Qdrant lost its points.
    corpus.sources = [str(link)]
    corpus.source_hashes = {str(link): next(iter(corpus.source_hashes.values()))}
    persistent_svc.registry.upsert(corpus)
    persistent_svc.store.drop_collection(_collection_for("linked"))

    persistent_svc.reconcile(reindex=True, corpora={"linked"})
    after = persistent_svc.registry.get("linked")
    qdrant_sids = set(persistent_svc.store.source_counts(_collection_for("linked")))
    assert set(after.sources) == qdrant_sids == {str(real.resolve())}
    assert set(after.source_hashes) == {str(real.resolve())}
    assert persistent_svc.diagnose(corpora={"linked"}) == []


def test_search_non_positive_top_k_returns_empty(svc, make_doc):
    svc.index(str(make_doc("a.md", "Alpha beta gamma.")), "notes")
    assert svc.search("alpha", "notes", top_k=0) == []
    assert svc.search("alpha", "notes", top_k=-3) == []
    assert svc.search_with_diagnostics("alpha", "notes", top_k=0).results == []


def test_service_close_closes_caches_stores_and_backends(persistent_svc):
    closed: list[str] = []

    class _ClosableBackend:
        name = "stub"
        model = "stub-1"
        dim = 16

        def close(self):
            closed.append("backend")

    persistent_svc._backend_cache["stub:stub-1"] = _ClosableBackend()
    persistent_svc._backend_cache["auto"] = persistent_svc._backend_cache["stub:stub-1"]
    orig_exp = persistent_svc.explorer_store.close
    persistent_svc.explorer_store.close = lambda: (closed.append("explorer"), orig_exp())  # type: ignore[method-assign]
    orig_cache = persistent_svc._embed_cache.close
    persistent_svc._embed_cache.close = lambda: (closed.append("cache"), orig_cache())  # type: ignore[method-assign]
    persistent_svc.close()
    assert closed == ["backend", "cache", "explorer"]
    assert persistent_svc._embed_cache is None
    assert persistent_svc._backend_cache == {}


def test_failover_closes_evicted_backend(vg_home, monkeypatch):
    from vecgrep.backend.embed.base import EmbedBackend, EmbedBackendError

    closed: list[str] = []

    class _Dead(EmbedBackend):
        name = "dead"
        model = "m"
        dim = 16

        def embed(self, texts):
            raise EmbedBackendError("down")

        def close(self):
            closed.append("dead")

    class _Good(EmbedBackend):
        name = "good"
        model = "m"
        dim = 16

        def embed(self, texts):
            return [[0.5] * 16 for _ in texts]

    svc = VecgrepService(ephemeral=False)
    try:
        svc._backend_cache["auto"] = _Dead()
        monkeypatch.setattr(
            "vecgrep.backend.service.get_embed_backend", lambda *_a, **_k: _Good()
        )
        assert svc._embed_query_with_failover(None, "hi") == [0.5] * 16
        assert closed == ["dead"]
    finally:
        svc.close()


def test_index_validates_corpus_name_and_skips_prewarm_for_visual_key(svc, make_doc, monkeypatch):
    from vecgrep.backend.store import CorpusError

    doc = make_doc("a.md", "alpha beta")
    for bad in ("__migrate__tmp", "../escape"):
        with pytest.raises(CorpusError, match="Invalid corpus name"):
            svc.index(str(doc), bad)

    prewarmed = []
    monkeypatch.setattr(
        svc, "_prewarm_index_embeddings", lambda *a, **k: (prewarmed.append(True), ({}, {}))[1]
    )
    with pytest.raises(CorpusError, match="Visual delivery"):
        svc.index(str(doc), "notes", visual_key="dead-key")
    assert prewarmed == []


def test_readonly_embed_cache_missing_db_sets_none_and_rebuild_drops_explorer(vg_home, make_doc):
    svc = VecgrepService(ephemeral=False, embed_cache_read_only=True)
    try:
        assert svc._embed_cache is None
        svc._backend_cache["auto"] = __import__(
            "tests.conftest", fromlist=["StubEmbed"]
        ).StubEmbed(dim=16)
        svc.index(str(make_doc("a.md", "alpha beta gamma")), "notes")
        svc.explore("notes")
        assert "notes" in svc._explorer_cache
        svc.rebuild_bm25("notes")
        assert "notes" not in svc._explorer_cache
    finally:
        svc.close()


def test_nonfinite_weight_and_decay_raise_value_error(svc, make_doc):
    svc.index(str(make_doc("a.md", "alpha beta")), "notes")
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            svc.set_decay("notes", bad)
        with pytest.raises(ValueError):
            svc.set_rank_weight("notes", bad)
        with pytest.raises(ValueError):
            svc.set_bm25_weight("notes", bad)


def test_discovery_corpus_counts_and_expiry_gates_hide_unseen_docs(svc, make_doc):
    from datetime import datetime, timedelta, timezone

    from vecgrep.backend.privacy import audience
    from vecgrep.backend.store import CorpusError

    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    soon = (datetime.now(timezone.utc) + timedelta(seconds=0.3)).isoformat()
    pub = make_doc("pub.md", "public visible document content")
    priv = make_doc(
        "priv.md",
        "---\ntags: [opt-in-only]\n---\n\nsecret private document content",
    )
    exp = make_doc(
        "exp.md",
        f"---\nexpires_at: {past}\n---\n\nalready expired content",
    )
    soon_doc = make_doc(
        "soon.md",
        f"---\nexpires_at: {soon}\n---\n\nexpiring very soon content",
    )
    svc.index(str(pub), "mixed")
    svc.index(str(priv), "mixed")
    svc.index(str(exp), "mixed")
    svc.index(str(soon_doc), "mixed")

    with audience(private=False):
        dc = svc.discovery_corpus("mixed")
        assert dc.doc_count == 2
        assert str(priv) not in dc.sources
        assert str(exp) not in dc.sources
        assert svc.get_source("mixed", str(exp)) is None
        assert svc.browse("mixed", source_path="*exp*") == []
        from vecgrep.backend.service import _chunk_id
        exp_cid = _chunk_id("mixed", str(exp), 0)
        assert svc.get_chunk_window("mixed", exp_cid, 100) is None
        with pytest.raises(CorpusError):
            svc.related(exp_cid, "mixed")
        rollup = svc.summarize_corpus("mixed")
        assert all(s["source_id"] != str(exp) for s in rollup["sample_chunks"])

        import time as _t
        _t.sleep(0.35)
        dc_after = svc.discovery_corpus("mixed")
        assert dc_after.doc_count == 1
        assert str(soon_doc) not in dc_after.sources


def test_export_corpus_refuses_qdrant_server_mode(svc, make_doc, tmp_path):
    from vecgrep.backend.store import CorpusError

    svc.index(str(make_doc("a.md", "alpha beta")), "notes")
    svc.ephemeral = False
    svc.settings.qdrant_url = "http://127.0.0.1:6333"
    try:
        with pytest.raises(CorpusError, match="server mode"):
            svc.export_corpus("notes", tmp_path / "out.tar.gz")
    finally:
        svc.ephemeral = True
        svc.settings.qdrant_url = None


def test_prefetch_skipped_for_remote_store_url_and_bm25_replace_is_atomic(
    svc, make_doc, monkeypatch
):
    from vecgrep.backend.service import _speaker_header_spans
    from vecgrep.backend.store.bm25_sqlite import BM25SqliteStore

    # _speaker_header_spans fast-skip preserves output.
    assert _speaker_header_spans("plain text with no headers") == []
    assert _speaker_header_spans("**Alice** · 09:15\n> hi\n") == [(0, "Alice")]

    # Prefetch must not call iter_payloads() when store._url indicates remote mode,
    # even if settings.qdrant_url is None.
    d1 = make_doc("d1.md", "first doc alpha beta")
    d2 = make_doc("d2.md", "second doc gamma delta")
    svc.index(str(d1.parent), "notes")
    iter_calls = 0
    orig_iter = svc.store.iter_payloads

    def _counting_iter(*args, **kwargs):
        nonlocal iter_calls
        iter_calls += 1
        return orig_iter(*args, **kwargs)

    monkeypatch.setattr(svc.store, "iter_payloads", _counting_iter)
    svc.store._url = "http://127.0.0.1:6333"
    try:
        svc.index(str(d1.parent), "notes", refresh=True)
        assert iter_calls == 0
    finally:
        svc.store._url = None

    # Local mode with two dirty docs prefetches once via iter_payloads().
    svc.index(str(d1.parent), "notes", refresh=True)
    assert iter_calls == 1

    # Replacing a source with BM25SqliteStore rolls back delete_by_source when upsert fails.
    sqlite_bm25 = BM25SqliteStore(None)
    orig_bm25 = svc.bm25
    svc.bm25 = sqlite_bm25
    try:
        svc.index(str(d1), "sqlite_c")
        before = sqlite_bm25.count("sqlite_c")
        assert before >= 1
        d1.write_text("completely different replacement body text for rollback test", encoding="utf-8")

        def _boom(*_args, **_kwargs):
            raise RuntimeError("simulated bm25 upsert failure")

        monkeypatch.setattr(sqlite_bm25, "upsert", _boom)
        with pytest.raises(RuntimeError, match="simulated bm25 upsert failure"):
            svc.index(str(d1), "sqlite_c", force=True)
        assert sqlite_bm25.count("sqlite_c") == before
    finally:
        sqlite_bm25.close_all()
        svc.bm25 = orig_bm25


def test_service_overrides_propagate_across_carved_backend_modules(
    svc, make_doc, monkeypatch
):
    from types import SimpleNamespace

    from vecgrep.backend import service as service_mod

    # 1. _MODEL_CALIBRATION override keeps _is_calibrated_model and _calibration_for in sync.
    monkeypatch.setattr(
        service_mod,
        "_MODEL_CALIBRATION",
        {**service_mod._MODEL_CALIBRATION, "custom-stub-v1": (0.42, 15.0)},
    )
    assert service_mod._is_calibrated_model("custom-stub-v1") is True
    assert service_mod._is_calibrated_model("custom-stub-v1:fast") is True
    assert service_mod._calibration_for("custom-stub-v1") == (0.42, 15.0)

    # 2. CONTEXT_CHARS override drives both _chunk_context_fields and legacy _payload_to_result.
    monkeypatch.setattr(service_mod, "CONTEXT_CHARS", 4)
    ctx = service_mod._chunk_context_fields("0123456789ABCDEF", 6, 10)
    assert ctx["context_before"] == "2345"
    assert ctx["context_after"] == "ABCD"
    legacy_res = service_mod._payload_to_result(
        {
            "source_text": "0123456789ABCDEF",
            "text": "6789",
            "chunk_start": 6,
            "chunk_end": 10,
            "corpus": "notes",
            "source_id": "doc.md",
            "chunk_index": 0,
        },
        score=0.5,
        pct=50.0,
        matched_by=["vector"],
    )
    assert legacy_res.context_before == "2345"
    assert legacy_res.context_after == "ABCD"

    # 3. time, logger, is_withheld, _hybrid_rrf_score, and BM25_DISPLAY_* overrides propagate.
    fake_now = [1_700_000_123.0]
    fake_clock = SimpleNamespace(
        time=lambda: fake_now[0],
        monotonic=lambda: fake_now[0],
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(service_mod, "time", fake_clock)
    d1 = make_doc("alpha.md", "xylophone zebra quantum orchard notes")
    svc.index(str(d1), "notes")
    corpus = svc.registry.get("notes")
    assert corpus.created_at == 1_700_000_123.0
    assert corpus.updated_at == 1_700_000_123.0

    # Logger override receives warning emitted from carved indexing/read/maintenance mixins.
    warned: list[str] = []
    fake_logger = SimpleNamespace(
        warning=lambda msg, *a: warned.append(msg % a if a else msg),
        info=lambda *_a, **_kw: None,
        debug=lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(service_mod, "logger", fake_logger)
    monkeypatch.setattr(
        svc.explorer_store,
        "drop",
        lambda _name: (_ for _ in ()).throw(RuntimeError("drop boom")),
    )
    svc._drop_explorer_catalog("notes")
    assert any("explorer catalog drop failed" in m for m in warned)

    # _hybrid_rrf_score and BM25_DISPLAY_* overrides affect single-corpus hybrid search.
    rrf_calls: list[dict] = []

    def _spy_rrf(**kwargs):
        rrf_calls.append(kwargs)
        return 0.777

    monkeypatch.setattr(service_mod, "_hybrid_rrf_score", _spy_rrf)
    monkeypatch.setattr(service_mod, "BM25_DISPLAY_FLOOR", 11.0)
    monkeypatch.setattr(service_mod, "BM25_DISPLAY_TOP", 33.0)
    monkeypatch.setattr(svc.store, "search", lambda *_a, **_kw: [])
    hits = svc.search("xylophone", "notes", mode="hybrid")
    assert hits and rrf_calls
    assert hits[0].similarity_pct == 33.0

    # is_withheld override hides documents across service_read helpers.
    monkeypatch.setattr(service_mod, "is_withheld", lambda *_a, **_kw: True)
    assert svc.get_source("notes", str(d1)) is None
    assert svc.browse("notes", source_path="*alpha*") == []
    assert svc.summarize_corpus("notes")["chunks"] == 0

    # time override drives explorer cache expiry in service_read and delete_source updated_at in service_maintenance.
    monkeypatch.setattr(service_mod, "is_withheld", lambda *_a, **_kw: False)
    fake_now[0] = 1_700_000_500.0
    _ = svc._explorer_catalog_for("notes")
    svc.delete_source("notes", str(d1))
    assert svc.registry.get("notes").updated_at == 1_700_000_500.0

    # 4. _parse_filter_time override propagates across query_filters and service_read.
    d2 = make_doc("beta.md", "beta doc content")
    svc.index(str(d2), "notes")
    parse_calls: list[str] = []

    def _custom_parse_time(value: str, now: float | None = None) -> float | None:
        parse_calls.append(value)
        if value == "custom-epoch":
            return 1_700_000_000.0
        return None

    monkeypatch.setattr(service_mod, "_parse_filter_time", _custom_parse_time)
    qdrant_filter, _ = service_mod._build_qdrant_filter(["after:custom-epoch"])
    assert qdrant_filter is not None and qdrant_filter.must
    assert qdrant_filter.must[0].range.gte == 1_700_000_000.0
    compiled = service_mod._compile_payload_filter(["after:custom-epoch"])
    assert compiled({"doc_timestamp": 1_700_000_000.0}) is True
    assert compiled({"doc_timestamp": 1_699_999_999.0}) is False
    stub = service_mod._payload_to_filter_stub({"doc_timestamp": 1_700_000_000.0})
    assert service_mod._passes_filters(stub, ["after:custom-epoch"]) is True
    assert len(svc.browse("notes", since="custom-epoch")) == 1
    assert svc.browse("notes", until="custom-epoch") == []
    assert svc.summarize_corpus("notes", after="custom-epoch")["chunks"] >= 1
    assert svc.summarize_corpus("notes", before="custom-epoch")["chunks"] == 0
    assert parse_calls.count("custom-epoch") >= 7

    # 5. SEARCH_MODES override propagates to _validate_search_mode.
    monkeypatch.setattr(service_mod, "SEARCH_MODES", frozenset({"custom_mode"}))
    service_mod._validate_search_mode("custom_mode")
    with pytest.raises(service_mod.CorpusError, match="custom_mode"):
        service_mod._validate_search_mode("hybrid")

    # 6. _PATCH_UNSAFE_META_KEYS override propagates to _compute_metadata_patch.
    base_pl = {
        "text": "same",
        "search_text": "same",
        "chunk_index": 0,
        "chunk_start": 0,
        "chunk_end": 4,
        "context_before": "",
        "context_after": "",
        "line_start": 1,
        "line_end": 1,
        "doc_timestamp": 100.0,
        "metadata": {"tag": "old"},
    }
    updated_pl = {**base_pl, "metadata": {"tag": "new"}}
    assert service_mod._compute_metadata_patch(base_pl, updated_pl) is not None
    monkeypatch.setattr(
        service_mod, "_PATCH_UNSAFE_META_KEYS", frozenset({"status", "expires_at", "tag"})
    )
    assert service_mod._compute_metadata_patch(base_pl, updated_pl) is None

