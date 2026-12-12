from __future__ import annotations

from typing import Any, cast

from vecgrep.backend import service as svc_mod
from vecgrep.backend.service import (
    _bm25_to_result,
    _calibration_for,
    _cosine_to_pct,
    _rerank_to_pct,
)


def test_cosine_calibration_is_model_aware() -> None:
    # bge-m3 cosines run lower; its center must be below nomic's so real bge-m3
    # hits (~0.60-0.66) don't all read under 50%.
    nomic_c, _ = _calibration_for("nomic-embed-text")
    bge_c, _ = _calibration_for("bge-m3")
    assert bge_c < nomic_c
    # Unknown model falls back to the module defaults (nomic-ish).
    assert _calibration_for("some-future-model") == _calibration_for("nomic-embed-text")


def test_bge_m3_cosine_reads_sensibly() -> None:
    # A genuine bge-m3 hit at cos~0.62 should read clearly-relevant (>70%),
    # whereas under the old nomic center (0.66) it read ~30%.
    assert _cosine_to_pct(0.62, model="bge-m3") > 70
    # bge-m3 noise floor (~0.52) should read low.
    assert _cosine_to_pct(0.52, model="bge-m3") < 35
    # The same cosine reads LOWER under nomic calibration (sanity: models differ).
    assert _cosine_to_pct(0.62, model="bge-m3") > _cosine_to_pct(0.62, model="nomic-embed-text")


def test_explicit_center_slope_override_wins() -> None:
    # The web-UI tuning page passes explicit center/slope; those beat the model.
    assert _cosine_to_pct(0.5, center=0.5, slope=10, model="bge-m3") == 50.0


def test_rerank_pct_calibration_shape() -> None:
    # Noise floor (~0.51) reads well below 30%.
    assert _rerank_to_pct(0.51) < 30
    # Uncertain boundary at the center maps to 50%.
    assert abs(_rerank_to_pct(0.57) - 50.0) < 0.01
    # Strong hits (>=0.66) read above 70%.
    assert _rerank_to_pct(0.66) > 70
    # Monotonic.
    vals = [_rerank_to_pct(p) for p in (0.40, 0.50, 0.57, 0.65, 0.75)]
    assert vals == sorted(vals)
    # Bounded.
    assert _rerank_to_pct(0.0) >= 0.0
    assert _rerank_to_pct(1.0) <= 100.0


def test_rerank_sets_unified_display_pct(svc, make_doc, monkeypatch) -> None:
    """With rerank on, similarity_pct is derived from the rerank score via the
    one calibration — not the per-retriever cosine/BM25 mix."""
    p = make_doc(
        "d.md",
        "Alpha topic sentence. Beta topic sentence. Gamma topic sentence.",
    )
    svc.index(str(p), "c")

    # Stub the cross-encoder: assign a high score to the first candidate, low
    # to the rest, so we can predict the resulting display pcts exactly.
    def fake_rerank(query, candidates, model_name):
        scored = []
        for i, (_text, payload) in enumerate(candidates):
            score = 0.70 if i == 0 else 0.50
            scored.append((score, payload))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    monkeypatch.setattr(svc_mod, "rerank", fake_rerank, raising=False)
    # _apply_rerank imports rerank lazily from .rerank; patch there too.
    import vecgrep.backend.rerank as rr_mod
    monkeypatch.setattr(rr_mod, "rerank", fake_rerank, raising=False)
    # Stubbing the scorer is no longer enough: search() gates on the model
    # being LOADED before it reranks at all, so a cold cross-encoder cannot
    # hold a threadpool slot open (2026-08-18). The stub bypasses the loader,
    # so the gate would otherwise report not-ready and skip reranking here.
    monkeypatch.setattr(rr_mod, "wait_ready", lambda *a, **k: True)

    hits = svc.search("alpha beta gamma", "c", top_k=5, rerank=True)
    assert hits
    top = hits[0]
    # 0.70 -> well above 70%; the display pct must match the rerank calibration,
    # not a cosine-derived number.
    assert abs(top.similarity_pct - _rerank_to_pct(0.70)) < 0.01
    assert top.similarity_pct > 70
    assert "rerank" in top.matched_by
    assert "rerank_score" in top.explain


# --- Service.calibration(): the per-corpus calibration the web UI seeds from ---
def test_service_calibration_emits_model_values_and_bm25_bounds() -> None:
    # The method only touches self.registry.get(name).embed_model, so a tiny
    # stub stands in for a full Service (no qdrant/home needed).
    from types import SimpleNamespace

    from vecgrep.backend.service import (
        BM25_DISPLAY_FLOOR,
        BM25_DISPLAY_TOP,
        VecgrepService,
        _calibration_for,
    )

    fake = SimpleNamespace(
        registry=SimpleNamespace(get=lambda _n: SimpleNamespace(embed_model="bge-m3"))
    )
    cal = VecgrepService.calibration(cast(Any, fake), "some-corpus")
    center, slope = _calibration_for("bge-m3")
    assert cal == {
        "cosine_center": center,
        "cosine_slope": slope,
        "bm25_top": BM25_DISPLAY_TOP,
        "bm25_floor": BM25_DISPLAY_FLOOR,
    }
    # bge-m3 calibration must differ from the old hardcoded nomic client default.
    assert (cal["cosine_center"], cal["cosine_slope"]) != (0.66, 12.0)


def test_service_calibration_falls_back_when_corpus_missing() -> None:
    from types import SimpleNamespace

    from vecgrep.backend.service import CorpusError, VecgrepService, _calibration_for

    def _raise(_n: str):
        raise CorpusError("absent")

    fake = SimpleNamespace(registry=SimpleNamespace(get=_raise))
    cal = VecgrepService.calibration(cast(Any, fake), "missing")
    center, slope = _calibration_for(None)  # module fallback
    assert cal["cosine_center"] == center and cal["cosine_slope"] == slope


def test_service_calibration_handles_none_corpus() -> None:
    from types import SimpleNamespace

    from vecgrep.backend.service import VecgrepService, _calibration_for

    fake = SimpleNamespace(registry=SimpleNamespace(get=lambda _n: None))
    cal = VecgrepService.calibration(cast(Any, fake), None)
    center, slope = _calibration_for(None)
    assert cal["cosine_center"] == center and cal["cosine_slope"] == slope


# ── tagged model refs resolve to their base model's calibration ──────────────
#
# Regression: corpora are indexed under an Ollama ref like `bge-m3:batch4k`,
# where the tag selects runtime batch options, not a different model. The
# calibration table is keyed by model name, so the exact-match lookup missed
# and every tagged corpus silently fell back to the nomic-ish defaults —
# whose 0.66 center sits ABOVE almost every bge-m3 cosine. That mis-set both
# the display sigmoid and `_cosine_floor`, which pushed the pre-fusion floor
# to 0.56 and discarded nearly the whole dense channel.

def test_tagged_model_ref_uses_base_model_calibration() -> None:
    assert _calibration_for("bge-m3:batch4k") == _calibration_for("bge-m3")
    assert _calibration_for("mxbai-embed-large:latest") == _calibration_for(
        "mxbai-embed-large"
    )
    assert _calibration_for("nomic-embed-text:v1.5") == _calibration_for(
        "nomic-embed-text"
    )


def test_tagged_ref_does_not_fall_back_to_module_defaults() -> None:
    from vecgrep.backend.service import CALIBRATION_CENTER, CALIBRATION_SLOPE

    assert _calibration_for("bge-m3:batch4k") != (CALIBRATION_CENTER, CALIBRATION_SLOPE)


def test_exact_ref_wins_over_base_name() -> None:
    """A deliberately pinned tagged ref must not be overridden by its base."""
    saved = dict(svc_mod._MODEL_CALIBRATION)
    try:
        svc_mod._MODEL_CALIBRATION["bge-m3:batch4k"] = (0.71, 9.0)
        assert _calibration_for("bge-m3:batch4k") == (0.71, 9.0)
    finally:
        svc_mod._MODEL_CALIBRATION.clear()
        svc_mod._MODEL_CALIBRATION.update(saved)


def test_unknown_model_still_falls_back() -> None:
    from vecgrep.backend.service import CALIBRATION_CENTER, CALIBRATION_SLOPE

    for ref in ("who-knows", "who-knows:v2", "", None):
        assert _calibration_for(ref) == (CALIBRATION_CENTER, CALIBRATION_SLOPE)


def test_tagged_ref_lowers_the_pre_fusion_cosine_floor() -> None:
    """The floor a real deployed corpus gets must match its base model's."""
    from vecgrep.backend.service import _cosine_floor

    assert _cosine_floor("bge-m3:batch4k") == _cosine_floor("bge-m3")
    # And it must sit below bge-m3's real hit band, not above it.
    assert _cosine_floor("bge-m3:batch4k") < 0.52

# ── test_lexical_confidence_cap ──

def test_best_lexical_hit_cannot_claim_strong_semantic_confidence():
    for score in (0.001, 1.0, 100.0):
        hit = _bm25_to_result('notes', 'chunk', score, {'corpus':'notes','source_id':'example.md','text':'example'}, ['bm25'], max_score=score)
        assert hit.similarity_pct < 40
        assert hit.relevance_label == 'lexical-only'


def test_service_lexical_hits_are_bounded_and_negative_query_stays_empty(svc, make_doc):
    svc.index(str(make_doc('one.md', 'Cobalt river crossing. Unique orange bridge.')), 'notes')
    svc.index(str(make_doc('two.md', 'Violet mountain hiking.')), 'notes')
    hits = svc.search('cobalt', 'notes', mode='bm25', rerank=False)
    assert hits and all(hit.similarity_pct < 40 for hit in hits)
    assert not svc.search('zzzzmissingterm', 'notes', mode='bm25', rerank=False)


def test_cosine_floor_scales_margin_by_calibration_slope(monkeypatch) -> None:
    """Steeper-slope models like bge-m3 enforce the same calibrated noise floor % as defaults."""
    from vecgrep.backend.service import _cosine_floor, _cosine_to_pct

    monkeypatch.setattr(svc_mod, "COSINE_FLOOR_MARGIN", 0.10)
    bge_floor = _cosine_floor("bge-m3")
    nomic_floor = _cosine_floor("nomic-embed-text")
    bge_pct = _cosine_to_pct(bge_floor, model="bge-m3")
    nomic_pct = _cosine_to_pct(nomic_floor, model="nomic-embed-text")
    assert abs(bge_pct - nomic_pct) < 0.2

    monkeypatch.setattr(svc_mod, "COSINE_FLOOR_MARGIN", 1.0)
    assert _cosine_floor("bge-m3") == 0.0


def test_min_should_match_and_query_code_guard() -> None:
    from vecgrep.backend.lexical import min_should_match
    from vecgrep.backend.service import _has_query_code

    assert [min_should_match(n) for n in (1, 2, 4, 5, 8, 9)] == [0, 0, 0, 2, 2, 3]
    assert _has_query_code(("in-0142",), {"text": "Resolved IN-0142 outage"})
    assert not _has_query_code(("in-0142",), {"text": "Unrelated summary"})
    assert not _has_query_code((), {"text": "anything"})

