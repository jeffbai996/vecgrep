"""Audit reproduction tests for Area 3: Retrieval."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from vecgrep.backend.config import Settings
from vecgrep.backend.embed.base import EmbedBackend, EmbedBackendError
from vecgrep.backend.embed.ollama import OllamaBackend
from vecgrep.backend.service import VecgrepService


class _DeterministicEmbedder(EmbedBackend):
    name = "ollama"
    model = "nomic-embed-text"
    dim = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            # Make vectors containing "target_keyword" identical so cosine == 1.0
            key = "target_keyword" if "target_keyword" in t.lower() else t
            h = hashlib.sha256(key.encode("utf-8")).digest()
            vec = [(b / 127.5) - 1.0 for b in h[: self.dim]]
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


def _make_service(tmp_path: Path) -> VecgrepService:
    settings = Settings(home=tmp_path / "vg_home", qdrant_url=None)
    svc = VecgrepService(settings=settings, ephemeral=False)
    svc._backend_cache["auto"] = _DeterministicEmbedder()
    return svc


def _small_candidate_pool(svc, monkeypatch, pool: int = 3) -> list[tuple[int, object]]:
    """Shrink the vector candidate pool so a handful of docs can starve it.

    Starvation needs more non-matching chunks than the pool holds, so patching
    the pool down proves what indexing hundreds of docs did. The returned list
    records (top_k, query_filter) of every vector search: a filter that is
    pushed down to Qdrant arrives non-None with the fetch left at pool size,
    while one evaluated in Python after the fetch widens it.
    """
    import vecgrep.backend.service as svc_mod

    monkeypatch.setattr(svc_mod, "CANDIDATE_POOL", pool)
    calls: list[tuple[int, object]] = []
    real_search = svc.store.search

    def spy(collection, query_vector, top_k, **kwargs):
        calls.append((top_k, kwargs.get("query_filter")))
        return real_search(collection, query_vector, top_k, **kwargs)

    monkeypatch.setattr(svc.store, "search", spy)
    return calls


def test_f_retr_01a_qdrant_store_search_swallows_backend_failure_as_empty_results(tmp_path: Path):
    """F-RETR-01a: QdrantStore.search has bare `except Exception: return []`, turning a closed
    or broken Qdrant connection into a silent 0-hit result with no warning or error."""
    svc = _make_service(tmp_path)
    doc = tmp_path / "doc.md"
    doc.write_text("# Target\n\nThis document contains target_keyword for vector search.\n", encoding="utf-8")
    svc.index(str(doc), "notes")

    # Simulate Qdrant client failure / closed client during search
    svc.store.client.close()

    # BUG: Instead of raising an error or emitting a SearchWarning, vector search silently returns []!
    from vecgrep.backend.store.qdrant_store import SearchBackendError
    with pytest.raises(SearchBackendError, match="unavailable"):
        svc.search_with_diagnostics("target_keyword", "notes", mode="vector")


def test_f_retr_01b_ollama_5xx_returns_zero_vector_for_query_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch,
):
    """F-RETR-01b: OllamaBackend.embed_one returns [0.0]*dim on HTTP 500/503 instead of raising
    EmbedBackendError, preventing failover and silently zeroing out query vector similarity."""
    backend = OllamaBackend(base_url="http://127.0.0.1:9", model="nomic-embed-text")

    def _mock_post(url: str, json: dict):
        return httpx.Response(503, text="model runner crashed / overloaded")

    monkeypatch.setattr(backend._client, "post", _mock_post)

    # BUG: embed_one("search query") returns [0.0] * 768 instead of raising EmbedBackendError!
    with pytest.raises(EmbedBackendError):
        backend.embed_one("search query")


def test_f_retr_01c_ollama_unknown_model_probe_5xx_raises_attribute_error(
    monkeypatch: pytest.MonkeyPatch,
):
    """F-RETR-01c: When probing dim for an unknown model in OllamaBackend.__init__, a 5xx response
    reaches `return [0.0] * self.dim` before `self.dim` is assigned, raising AttributeError."""
    orig_make = OllamaBackend._make_client

    def _failing_client(connect: float = 2.0, read: float = 60.0):
        client = orig_make(connect=connect, read=read)
        monkeypatch.setattr(
            client, "post", lambda url, json: httpx.Response(500, text="internal server error"))
        return client

    monkeypatch.setattr(OllamaBackend, "_make_client", staticmethod(_failing_client))
    # Should raise EmbedBackendError, not AttributeError: 'OllamaBackend' object has no attribute 'dim'
    with pytest.raises(EmbedBackendError):
        OllamaBackend(base_url="http://127.0.0.1:9", model="custom-unknown-embed-model")


def test_f_retr_02_superseded_chunks_starve_active_results_without_qdrant_pushdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-RETR-02: Default `meta.status=active` filter is not passed to _build_qdrant_filter (which
    only receives user_filters and doesn't push down meta.* anyway). When more superseded docs than
    the candidate pool hold have matching vectors, the pool fills with superseded docs and
    post-filtering drops all of them, returning 0 results even though an active matching doc
    exists in the corpus!"""
    svc = _make_service(tmp_path)
    pool = 3
    calls = _small_candidate_pool(svc, monkeypatch, pool)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # More superseded docs than the pool, and 1 active doc, all matching "target_keyword"
    for i in range(pool + 2):
        (docs_dir / f"old_{i:02d}.md").write_text(
            f"---\nstatus: superseded\n---\n\nSuperseded note {i} with target_keyword in body.\n",
            encoding="utf-8",
        )
    (docs_dir / "active_doc.md").write_text(
        "---\nstatus: active\n---\n\nActive current truth document with target_keyword in body.\n",
        encoding="utf-8",
    )

    svc.index(str(docs_dir), "notes")
    hits = svc.search("target_keyword", "notes", top_k=2, mode="vector")
    assert len(hits) == 1
    assert "active_doc.md" in hits[0].source_id
    # the status filter reached Qdrant instead of being applied to a full pool
    assert calls and all(flt is not None and k <= pool for k, flt in calls)


def test_f_retr_03_rank_weight_ignored_in_vector_and_bm25_modes(tmp_path: Path):
    """F-RETR-03: corpus.rank_weight is applied in hybrid mode but completely ignored in vector and bm25 modes."""
    svc = _make_service(tmp_path)
    d1 = tmp_path / "low.md"
    d2 = tmp_path / "high.md"
    d1.write_text("# Doc\n\nShared target_keyword content for ranking test.\n", encoding="utf-8")
    d2.write_text("# Doc\n\nShared target_keyword content for ranking test.\n", encoding="utf-8")

    svc.index(str(d1), "low_corpus")
    svc.index(str(d2), "high_corpus")
    svc.set_rank_weight("low_corpus", 0.1)
    svc.set_rank_weight("high_corpus", 10.0)

    vec_hits = svc.search("target_keyword", corpus_names=["low_corpus", "high_corpus"], mode="vector")
    by_corpus = {h.corpus: h.score for h in vec_hits}
    # BUG: In vector mode, r.score is raw cosine (1.0 for both), ignoring rank_weight (10.0 vs 0.1)!
    assert by_corpus["high_corpus"] > by_corpus["low_corpus"]


def test_f_retr_04_incident_time_range_inverted_on_single_digit_hour(tmp_path: Path):
    """F-RETR-04: incident() computes time_range start/end via lexicographical min/max on 'YYYY-MM-DD H:MM',
    where '2026-10-01 9:05' > '2026-10-01 10:15', inverting start and end."""
    svc = _make_service(tmp_path)
    chat = tmp_path / "2026-10-01-general.md"
    chat.write_text(
        "**alice** · 9:05\n"
        "> Outage started on the primary target_keyword database cluster.\n\n"
        "**bob** · 10:15\n"
        "> Failover complete and target_keyword database cluster recovered.\n",
        encoding="utf-8",
    )
    svc.index(str(chat), "chats")

    inc = svc.incident("target_keyword", "chats")
    assert inc is not None
    # Chronologically, 9:05 is the start and 10:15 is the end.
    # BUG: min(["2026-10-01 9:05", "2026-10-01 10:15"]) == "2026-10-01 10:15"!
    assert inc["time_range"]["start"] == "2026-10-01 9:05" or inc["time_range"]["start"] == "2026-10-01 09:05"
    assert inc["time_range"]["end"] == "2026-10-01 10:15"


def test_f_retr_05_related_returns_superseded_and_expired_chunks(tmp_path: Path):
    """F-RETR-05: related() does not filter out superseded (status=superseded) or expired (expires_at) chunks."""
    svc = _make_service(tmp_path)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    seed = docs_dir / "seed.md"
    superseded = docs_dir / "superseded.md"
    expired = docs_dir / "expired.md"

    seed.write_text("---\nstatus: active\n---\n\nSeed note with target_keyword.\n", encoding="utf-8")
    superseded.write_text("---\nstatus: superseded\n---\n\nSuperseded note with target_keyword.\n", encoding="utf-8")
    expired.write_text(
        "---\nstatus: active\nexpires_at: 2020-01-01T00:00:00+00:00\n---\n\nExpired note with target_keyword.\n",
        encoding="utf-8",
    )
    svc.index(str(docs_dir), "notes")

    seed_hits = svc.search("target_keyword", "notes")
    assert len(seed_hits) == 1  # search() properly filters out superseded and expired
    seed_cid = seed_hits[0].chunk_id

    # BUG: related() returns both the superseded and expired chunks!
    neighbours = svc.related(seed_cid, "notes", top_k=5)
    assert neighbours == []


def test_f_retr_02_explicit_meta_filter_pushed_to_qdrant_not_starved_by_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-RETR-02b: Explicit `meta.<key>=<value>` filters must be pushed down to Qdrant so
    that more non-matching chunks than the candidate pool holds do not starve matching
    chunks in vector mode."""
    svc = _make_service(tmp_path)
    pool = 3
    calls = _small_candidate_pool(svc, monkeypatch, pool)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    for i in range(pool + 3):
        (docs_dir / f"other_{i:03d}.md").write_text(
            f"---\nproject: beta\n---\n\nBeta note {i} with target_keyword in body.\n",
            encoding="utf-8",
        )
    (docs_dir / "alpha_target.md").write_text(
        "---\nproject: alpha\n---\n\nAlpha note with target_keyword in body.\n",
        encoding="utf-8",
    )

    svc.index(str(docs_dir), "notes")
    hits = svc.search(
        "target_keyword",
        "notes",
        top_k=2,
        mode="vector",
        filters=["meta.project=alpha"],
    )
    assert len(hits) == 1
    assert "alpha_target.md" in hits[0].source_id
    # pushed down: a filter went to Qdrant and the fetch was not widened to
    # compensate for evaluating it in Python afterwards
    assert calls and all(flt is not None and k <= pool for k, flt in calls)


def test_f_retr_03_recency_decay_applied_in_vector_and_bm25_modes(tmp_path: Path):
    """F-RETR-03b: corpus.decay_half_life_days must be applied in vector and bm25 modes,
    not only in hybrid mode."""
    svc = _make_service(tmp_path)
    old_doc = tmp_path / "2020-01-01-old.md"
    recent_date = datetime.now(timezone.utc).date() - timedelta(days=1)
    new_doc = tmp_path / f"{recent_date.isoformat()}-new.md"
    old_doc.write_text("# Doc\n\nShared target_keyword content for decay test.\n", encoding="utf-8")
    new_doc.write_text("# Doc\n\nShared target_keyword content for decay test.\n", encoding="utf-8")

    svc.index(str(old_doc), "notes")
    svc.index(str(new_doc), "notes")
    svc.set_decay("notes", 30.0)

    for mode in ("vector", "bm25"):
        hits = svc.search("target_keyword", "notes", mode=mode)
        assert len(hits) == 2
        assert new_doc.name in hits[0].source_id
        assert hits[0].score > hits[1].score


def test_f_retr_04_parse_events_normalizes_time_and_incident_uses_rerank_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-RETR-04b: parse_events() must normalize single-digit hours to HH:MM, and
    incident()/build_timeline() must select primary_source and rank groups by rerank_score
    when reranking is active."""
    from vecgrep.backend.timeline import parse_events

    evs = parse_events("**alice** · 9:05\n> Morning check-in.\n")
    assert len(evs) == 1
    assert evs[0].time == "09:05"

    svc = _make_service(tmp_path)
    f_low = tmp_path / "2026-10-01-alpha.md"
    f_high = tmp_path / "2026-10-02-beta.md"
    f_low.write_text("**alice** · 10:00\n> Mentioned target_keyword briefly.\n", encoding="utf-8")
    f_high.write_text("**bob** · 11:00\n> Detailed root cause for target_keyword outage.\n", encoding="utf-8")
    svc.index(str(f_low), "chats")
    svc.index(str(f_high), "chats")

    # Give f_low a higher pre-rerank vector score by weighting or mocking rerank
    import vecgrep.backend.rerank as rerank_mod

    monkeypatch.setattr(svc, "_rerank_ready", lambda model=None: True)

    def _fake_rerank(query, pairs, model_name):
        scored = []
        for _text, cand in pairs:
            if "alpha.md" in cand.source_id:
                cand.score = 0.99  # high pre-rerank score
                scored.append((0.10, cand))  # low cross-encoder rerank score
            else:
                cand.score = 0.50  # lower pre-rerank score
                scored.append((0.95, cand))  # high cross-encoder rerank score
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    monkeypatch.setattr(rerank_mod, "rerank", _fake_rerank)
    inc = svc.incident("target_keyword", "chats", rerank=True)
    assert inc is not None
    assert "2026-10-02-beta.md" in inc["primary_source"]


def test_f_retr_05_read_helpers_acquire_corpus_read_lock(tmp_path: Path):
    """F-RETR-05b: Read helpers (related, get_source, browse, corpus_stats, summarize_corpus,
    get_chunk_window) must acquire locks.read(corpus_name)."""
    from vecgrep.backend.mutation import LockTimeout

    svc = _make_service(tmp_path)
    doc = tmp_path / "2026-10-01-notes.md"
    doc.write_text("**alice** · 10:00\n> Lock test with target_keyword.\n", encoding="utf-8")
    svc.index(str(doc), "notes")
    hits = svc.search("target_keyword", "notes")
    cid = hits[0].chunk_id
    sid = hits[0].source_id

    svc.settings.search_lock_timeout_s = 0.05
    import threading

    ready = threading.Event()
    release = threading.Event()

    def _hold_write_lock():
        with svc.locks.write("notes"):
            ready.set()
            release.wait(timeout=5.0)

    t = threading.Thread(target=_hold_write_lock)
    t.start()
    assert ready.wait(timeout=2.0)
    try:
        with pytest.raises(LockTimeout):
            svc.related(cid, "notes")
        with pytest.raises(LockTimeout):
            svc.get_source("notes", sid)
        with pytest.raises(LockTimeout):
            svc.browse("notes", date="2026-10-01")
        with pytest.raises(LockTimeout):
            svc.corpus_stats("notes")
        with pytest.raises(LockTimeout):
            svc.summarize_corpus("notes")
        with pytest.raises(LockTimeout):
            svc.get_chunk_window("notes", cid, window=200)
    finally:
        release.set()
        t.join(timeout=2.0)


def test_merge_morph_hits_default_branch_preserves_morphological_rescue():
    """Calling merge_morph_hits without coverage_fn must retain allow_morph=True."""
    from vecgrep.backend.lexical import merge_morph_hits

    exact_hits: list[tuple[str, float, dict]] = []
    morph_hits = [
        ("c1", 4.0, {"text": "cached query latency"}),
        ("c2", 3.0, {"text": "unrelated entry"}),
    ]
    unique_q = ["caching", "latency"]

    def _doc_words(_cid: str, payload: dict) -> list[str]:
        return payload["text"].lower().split()

    merged = merge_morph_hits(
        exact_hits, morph_hits, unique_q, _doc_words, penalty_exp=1.5
    )
    assert [cid for cid, _, _ in merged] == ["c1"]
    assert merged[0][1] > 0.0


def test_lexical_literal_matchers_do_not_retain_query_literals_across_calls():
    """Code and quoted-phrase pattern builders must not cache raw query text across requests."""
    from vecgrep.backend import lexical

    code = "sk_live_a1b2c3d4"
    secret_query = f'password="hunter2_secret" and {code}'
    codes = lexical.extract_structured_codes(secret_query)
    phrases = lexical.extract_quoted_phrases(secret_query)
    assert code in codes
    assert "hunter2_secret" in phrases

    assert not hasattr(lexical._bounded_code_pattern, "cache_info")
    assert not hasattr(lexical._bounded_phrase_pattern, "cache_info")
    # Also ensure calling exact_literal_match_boost / proximity_boost works without caching
    assert lexical.exact_literal_match_boost(codes, phrases, f"prefix {code} hunter2_secret suffix") > 1.0


def test_quoted_phrase_unicode_boundaries_reject_accented_substrings():
    """Quoted ASCII phrases must not falsely match inside accented Unicode words."""
    from vecgrep.backend.lexical import exact_literal_match_boost, has_quoted_phrase

    assert not has_quoted_phrase(("sum",), "submitted a résumé for review")
    assert exact_literal_match_boost((), ("sum",), "submitted a résumé for review") == 1.0
    assert has_quoted_phrase(("sum",), "computed the sum of values")
    assert exact_literal_match_boost((), ("sum",), "computed the sum of values") > 1.0
    assert not has_quoted_phrase(("café",), "several cafés opened nearby")
    assert has_quoted_phrase(("café",), "visited the café downtown")


def test_extract_quoted_phrases_does_not_mispair_after_short_quotes():
    """Short or empty quoted spans must never mispair subsequent quotes."""
    from vecgrep.backend.lexical import extract_quoted_phrases

    assert extract_quoted_phrases('"id" versus "timeout"') == ("id", "timeout")
    assert extract_quoted_phrases('"" versus "timeout"') == ("timeout",)
    assert extract_quoted_phrases('"x" versus "timeout"') == ("timeout",)
    assert extract_quoted_phrases('`a` vs `retry_budget`') == ("retry_budget",)


def test_cross_corpus_hybrid_refusion_beats_irrelevant_corpus_local_trap():
    """Global cross-corpus re-fusion uses canonical _hybrid_rrf_score so an irrelevant corpus's local rank-1 trap cannot outrank a stronger semantic hit."""
    from vecgrep.backend.service import (
        SearchResult,
        _hybrid_rrf_score,
        _refuse_cross_corpus_hybrid,
    )

    trap = SearchResult(
        chunk_id="trap-1",
        corpus="notes_noise",
        source_id="noise.md",
        chunk="keyword trap",
        chunk_start=0,
        chunk_end=12,
        context_before="",
        context_after="",
        metadata={},
        score=0.05,
        similarity_pct=45.0,
        matched_by=["vector", "bm25"],
        explain={"rrf": 0.05, "decay": 1.0},
    )
    answer = SearchResult(
        chunk_id="ans-1",
        corpus="notes_real",
        source_id="real.md",
        chunk="true semantic answer",
        chunk_start=0,
        chunk_end=20,
        context_before="",
        context_after="",
        metadata={},
        score=0.04,
        similarity_pct=92.0,
        matched_by=["vector"],
        explain={"rrf": 0.04, "decay": 1.0},
    )
    fusion_meta = {
        ("notes_noise", "trap-1"): {
            "vec_pct": 45.0,
            "vec_logit": -0.2,
            "vec_cos": 0.54,
            "bm25_score": 8.0,
            "eff_cov": 1.0,
            "bm25_w": 1.0,
            "prox": 1.3,
            "lit_boost": 1.0,
            "gate_lexical": True,
            "decay": 1.0,
            "weight": 1.0,
            "def_boost": 1.0,
        },
        ("notes_real", "ans-1"): {
            "vec_pct": 92.0,
            "vec_logit": 2.44,
            "vec_cos": 0.65,
            "bm25_score": None,
            "eff_cov": 0.0,
            "bm25_w": 1.0,
            "prox": 1.0,
            "lit_boost": 1.0,
            "gate_lexical": True,
            "decay": 1.0,
            "weight": 1.0,
            "def_boost": 1.0,
        },
    }
    _refuse_cross_corpus_hybrid([trap, answer], fusion_meta)
    assert answer.score > trap.score
    # Canonical formula parity: answer's score matches direct _hybrid_rrf_score call.
    expected = _hybrid_rrf_score(
        vec_pct=92.0,
        vec_logit=2.44,
        vec_rank=0,
        ref_max_logit=2.44,
        bm25_score=None,
        bm25_rank=None,
        ref_max_bm25=8.0,
        eff_cov=0.0,
        bm25_w=1.0,
        prox=1.0,
        lit_boost=1.0,
        gate_lexical=True,
    )
    assert answer.score == pytest.approx(expected)


def test_privacy_guards_invoked_directly_without_key_shadow_bypass(tmp_path, monkeypatch):
    """Privacy guards (opt_in_withheld, is_retired, is_expired) must be invoked directly even on empty/unusual metadata."""
    from vecgrep.backend import service as service_mod

    svc = _make_service(tmp_path)
    doc = tmp_path / "plain.md"
    doc.write_text("ordinary searchable prose about consensus protocols\n", encoding="utf-8")
    svc.index(str(doc), "notes")

    called = {"opt_in": 0, "retired": 0, "expired": 0}
    orig_opt_in = service_mod.opt_in_withheld
    orig_retired = service_mod.is_retired
    orig_expired = service_mod.is_expired

    def _opt_in(meta):
        called["opt_in"] += 1
        return orig_opt_in(meta)

    def _retired(meta):
        called["retired"] += 1
        return orig_retired(meta)

    def _expired(meta):
        called["expired"] += 1
        return orig_expired(meta)

    monkeypatch.setattr(service_mod, "opt_in_withheld", _opt_in)
    monkeypatch.setattr(service_mod, "is_retired", _retired)
    monkeypatch.setattr(service_mod, "is_expired", _expired)

    hits = svc.search("consensus protocols", "notes")
    assert len(hits) == 1
    assert called["opt_in"] > 0
    assert called["retired"] > 0
    assert called["expired"] > 0


def test_cjk_min_should_match_collapses_overlapping_bigrams() -> None:
    from vecgrep.backend.lexical import min_should_match
    from vecgrep.backend.store.bm25_store import query_tokens

    short_cjk = query_tokens("人工智能技术发展")
    assert len(short_cjk) == 7
    assert min_should_match(len(short_cjk), short_cjk) == 0
    longer_cjk = query_tokens("人工智能技术发展路线总结报告")
    assert min_should_match(len(longer_cjk), longer_cjk) == 2
    disjoint = query_tokens("北京 天气 预报 系统 故障")
    assert min_should_match(len(disjoint), disjoint) == 2


def test_borderline_vector_only_hit_satisfies_joint_evidence_and_preserves_search_text(
    svc, make_doc, monkeypatch
) -> None:
    from vecgrep.backend import service as svc_mod
    from vecgrep.backend.store.qdrant_store import StoredHit

    p = make_doc("doc.md", "plain body without identifier")
    svc.index(str(p), "notes")
    corpus = svc.registry.get("notes")
    corpus.embed_model = "bge-m3"
    svc.registry.upsert(corpus)

    # Return a borderline dense hit (~45% calibrated cosine) whose payload matches
    # the lexical minimum even though BM25 returned nothing.
    cal_center, cal_slope = svc_mod._calibration_for("bge-m3")
    import math
    borderline_cos = cal_center + math.log(0.45 / 0.55) / cal_slope
    sid = corpus.sources[0]
    hit = StoredHit(
        score=borderline_cos,
        chunk_text="alpha beta gamma delta epsilon",
        source_id=sid,
        source_text="",
        chunk_start=0,
        chunk_end=30,
        chunk_index=0,
        metadata={},
        corpus="notes",
        context_before="",
        context_after="",
    )
    monkeypatch.setattr(svc, "_embed_query_singleflight", lambda *a, **kw: [1.0] * corpus.dim)
    monkeypatch.setattr(svc.store, "search", lambda *a, **kw: [hit])
    monkeypatch.setattr(svc.bm25, "search", lambda *a, **kw: [])
    res = svc.search("alpha beta gamma delta epsilon", "notes", mode="hybrid", top_k=3)
    assert res
    assert res[0].source_id == sid

    # When both vector and BM25 match a contextualized chunk, BM25's search_text
    # must survive so exact literal boosts fire on the merged payload.
    bm25_pl = {
        "corpus": "notes",
        "source_id": sid,
        "chunk_index": 0,
        "chunk_start": 0,
        "chunk_end": 30,
        "text": "plain body without identifier",
        "search_text": "ERR-9042 contextual header plain body without identifier",
        "metadata": {},
        "context_before": "",
        "context_after": "",
    }
    monkeypatch.setattr(svc.bm25, "search", lambda *a, **kw: [(svc_mod._chunk_id("notes", sid, 0), 5.0, bm25_pl)])
    lit = svc.search("ERR-9042", "notes", mode="hybrid", explain=True, top_k=3)
    assert lit
    assert lit[0].explain["rrf"] > 0
    # Verify exact literal boost (>1.0) actually fired via search_text.
    plain_pl = {**bm25_pl, "search_text": ""}
    monkeypatch.setattr(svc.bm25, "search", lambda *a, **kw: [(svc_mod._chunk_id("notes", sid, 0), 5.0, plain_pl)])
    no_lit = svc.search("ERR-9042", "notes", mode="hybrid", explain=True, top_k=3)
    assert lit[0].score > no_lit[0].score


def test_max_bm25_and_ranks_are_computed_after_min_should_match_filtering(
    svc, make_doc, monkeypatch
) -> None:
    from vecgrep.backend import service as svc_mod

    p = make_doc("doc.md", "alpha beta gamma delta epsilon zeta eta theta")
    svc.index(str(p), "notes")
    corpus = svc.registry.get("notes")
    sid = corpus.sources[0]
    noise_pl = {
        "corpus": "notes", "source_id": sid, "chunk_index": 0,
        "chunk_start": 0, "chunk_end": 10, "text": "alpha only", "metadata": {},
        "context_before": "", "context_after": "",
    }
    keep_pl = {
        "corpus": "notes", "source_id": sid, "chunk_index": 1,
        "chunk_start": 11, "chunk_end": 40, "text": "alpha beta gamma delta", "metadata": {},
        "context_before": "", "context_after": "",
    }
    cid_noise = svc_mod._chunk_id("notes", sid, 0)
    cid_keep = svc_mod._chunk_id("notes", sid, 1)
    monkeypatch.setattr(svc.store, "search", lambda *a, **kw: [])
    monkeypatch.setattr(
        svc.bm25,
        "search",
        lambda *a, **kw: [(cid_noise, 100.0, noise_pl), (cid_keep, 5.0, keep_pl)],
    )
    res = svc.search(
        "alpha beta gamma delta epsilon zeta eta theta",
        "notes",
        mode="hybrid",
        explain=True,
        top_k=5,
    )
    assert len(res) == 1
    assert res[0].chunk_id == cid_keep
    assert res[0].explain["bm25_rank"] == 1
    assert res[0].explain["bm25_max"] == 5.0

