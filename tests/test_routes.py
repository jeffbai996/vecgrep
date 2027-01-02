from __future__ import annotations

import logging
import threading
from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from vecgrep.backend.api import routes
from vecgrep.backend.api.schemas import BrowseRequest, IncidentRequest, SearchRequest

# ── test_api_background_recovery ──

def test_api_service_does_not_block_first_request_on_recovery(monkeypatch):
    entered = threading.Event()
    release = threading.Event()

    class FakeService:
        def __init__(self, *, recover_pending):
            assert recover_pending is False

        def recover_pending_mutations(self):
            entered.set()
            assert release.wait(2)
            return ["busy-corpus"]

    monkeypatch.setattr(routes, "VecgrepService", FakeService)
    monkeypatch.setattr(routes, "_SERVICE", None)
    try:
        service = routes._service()
        assert isinstance(service, FakeService)
        assert entered.wait(1)
    finally:
        release.set()
        routes._SERVICE = None

# ── test_bearer_token ──

class _Settings:
    def __init__(self, token):
        self.api_token = token


def test_trailing_newline_in_configured_token_still_authenticates(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _Settings("s3cr3t-token\n"))
    # Must NOT raise — the configured token's trailing newline is stripped.
    routes.require_token("Bearer s3cr3t-token")


def test_wrong_token_is_rejected(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _Settings("s3cr3t-token"))
    with pytest.raises(HTTPException) as ei:
        routes.require_token("Bearer not-the-token")
    assert ei.value.status_code == 403


def test_missing_token_is_401(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _Settings("s3cr3t-token"))
    with pytest.raises(HTTPException) as ei:
        routes.require_token(None)
    assert ei.value.status_code == 401


def test_no_configured_token_is_noop(monkeypatch):
    monkeypatch.setattr(routes, "get_settings", lambda: _Settings(None))
    routes.require_token(None)  # gate disabled → no-op

# ── test_search_stage_timings ──

STAGES = {"admit", "embed", "vector", "bm25", "retrieve", "total"}


def _index(svc, make_doc, name, corpus):
    svc.index(str(make_doc(name, "alpha beta gamma delta. epsilon zeta eta theta.")), corpus)


def test_a_hybrid_search_reports_every_retrieval_stage(svc, make_doc) -> None:
    _index(svc, make_doc, "a.md", "notes")
    outcome = svc.search_with_diagnostics("alpha beta", corpus_name="notes")
    t = outcome.timings_ms
    assert STAGES <= set(t)
    assert all(v >= 0 for v in t.values())
    assert t["total"] >= t["retrieve"]


def test_search_log_distinguishes_retrieval_and_reranker_work_without_text(
    svc, make_doc, monkeypatch, caplog
) -> None:
    monkeypatch.delenv("VECGREP_SEARCH_TIMING_LOG", raising=False)
    monkeypatch.delenv("VECGREP_SLOW_SEARCH_MS", raising=False)
    _index(svc, make_doc, "a.md", "notes")
    _index(svc, make_doc, "b.md", "docs")
    with caplog.at_level(logging.DEBUG, logger="vecgrep.backend.service"):
        svc.search_with_diagnostics("alpha beta", mode="bm25")
    records = [r for r in caplog.records if "cross-corpus search" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    line = records[0].getMessage()
    assert "retrieve_ms=" in line and "rerank_wait_ms=" in line and "rerank_ms=" in line
    assert "prefetch_ms=" in line
    for stage in ("corpus_queue", "admit", "embed", "vector", "bm25_queue", "bm25"):
        assert f"{stage}_max_ms=" in line
    assert "alpha beta" not in line


def test_cross_corpus_search_log_promotes_slow_failed_and_opted_in_queries(
    svc, make_doc, monkeypatch, caplog
) -> None:
    from vecgrep.backend import service as service_module

    monkeypatch.delenv("VECGREP_SEARCH_TIMING_LOG", raising=False)
    monkeypatch.delenv("VECGREP_SLOW_SEARCH_MS", raising=False)

    # Empty-corpora fast search stays quiet at INFO and logs at DEBUG.
    with caplog.at_level(logging.DEBUG, logger="vecgrep.backend.service"):
        svc.search_with_diagnostics("alpha beta", mode="bm25")
    empty_recs = [r for r in caplog.records if "cross-corpus search" in r.getMessage()]
    assert [r.levelno for r in empty_recs] == [logging.DEBUG]

    _index(svc, make_doc, "a.md", "notes")
    _index(svc, make_doc, "b.md", "docs")

    def _run_and_levels(*, capture_level: int = logging.DEBUG) -> list[int]:
        caplog.clear()
        with caplog.at_level(capture_level, logger="vecgrep.backend.service"):
            svc.search_with_diagnostics("alpha beta", mode="bm25")
        return [
            r.levelno for r in caplog.records if "cross-corpus search" in r.getMessage()
        ]

    # Routine fast query with zero failures is suppressed at INFO, present at DEBUG.
    assert _run_and_levels(capture_level=logging.INFO) == []
    assert _run_and_levels(capture_level=logging.DEBUG) == [logging.DEBUG]

    # Explicit truthy toggle forces INFO; falsy values keep DEBUG.
    for truthy in ("1", "true", "TRUE", "yes", "on", " on "):
        monkeypatch.setenv("VECGREP_SEARCH_TIMING_LOG", truthy)
        assert _run_and_levels(capture_level=logging.INFO) == [logging.INFO]
    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("VECGREP_SEARCH_TIMING_LOG", falsy)
        assert _run_and_levels(capture_level=logging.DEBUG) == [logging.DEBUG]
    monkeypatch.delenv("VECGREP_SEARCH_TIMING_LOG", raising=False)

    # Slow search threshold: check boundary math and safe fallback on invalid values.
    assert service_module._cross_corpus_search_logger(elapsed_ms=1999.9, has_failures=False) == service_module.logger.debug
    assert service_module._cross_corpus_search_logger(elapsed_ms=2000.0, has_failures=False) == service_module.logger.info

    monkeypatch.setenv("VECGREP_SLOW_SEARCH_MS", "50.5")
    assert service_module._cross_corpus_search_logger(elapsed_ms=50.4, has_failures=False) == service_module.logger.debug
    assert service_module._cross_corpus_search_logger(elapsed_ms=50.5, has_failures=False) == service_module.logger.info

    # Invalid/negative/non-finite threshold safely falls back to 2000ms.
    for bad in ("not-a-number", "", "-10", "nan", "inf"):
        monkeypatch.setenv("VECGREP_SLOW_SEARCH_MS", bad)
        assert service_module._cross_corpus_search_logger(elapsed_ms=1500.0, has_failures=False) == service_module.logger.debug
        assert service_module._cross_corpus_search_logger(elapsed_ms=2000.0, has_failures=False) == service_module.logger.info

    # End-to-end slow threshold trigger (0ms threshold promotes every cross-corpus search).
    monkeypatch.setenv("VECGREP_SLOW_SEARCH_MS", "0")
    assert _run_and_levels(capture_level=logging.INFO) == [logging.INFO]
    monkeypatch.delenv("VECGREP_SLOW_SEARCH_MS", raising=False)

    # Partial failure always logs at INFO even when fast and opt-in is unset.
    original = svc._search_one

    def fail_docs(corpus, *args, **kwargs):
        if corpus.name == "docs":
            raise RuntimeError("transient read error")
        return original(corpus, *args, **kwargs)

    monkeypatch.setattr(svc, "_search_one", fail_docs)
    assert _run_and_levels(capture_level=logging.INFO) == [logging.INFO]


def test_stage_times_sum_across_corpora_in_an_unscoped_search(svc, make_doc) -> None:
    _index(svc, make_doc, "a.md", "notes")
    _index(svc, make_doc, "b.md", "chats")
    t = svc.search_with_diagnostics("alpha beta").timings_ms
    assert STAGES <= set(t)
    assert t["corpora"] == 2
    assert 0 <= t["prefetch"] <= t["retrieve"]
    assert "prefetch" not in svc.search_with_diagnostics("alpha beta", mode="bm25").timings_ms
    for stage in ("corpus_queue", "admit", "embed", "vector", "bm25_queue", "bm25"):
        assert 0 <= t[f"{stage}_max"] <= t[stage]


def test_search_records_slowest_operation_separately_from_total_work() -> None:
    from vecgrep.backend.service import _StageTimer

    timer = _StageTimer()
    for seconds in (0.002, 0.007, 0.003):
        timer.add("bm25", seconds)
    t = timer.as_ms(total_s=0.009, corpora=2)
    assert t["bm25"] == 12
    assert t["bm25_max"] == 7
    assert t["bm25_queue_max"] == 0
    assert t["total"] == 9


def test_rerank_time_is_reported_only_when_the_reranker_ran(svc, make_doc, monkeypatch) -> None:
    _index(svc, make_doc, "a.md", "notes")
    assert "rerank" not in svc.search_with_diagnostics("alpha", corpus_name="notes").timings_ms

    monkeypatch.setattr(svc, "_rerank_ready", lambda model=None: True)
    monkeypatch.setattr(
        "vecgrep.backend.rerank.rerank",
        lambda q, pairs, model: [(0.9, p[1]) for p in pairs],
    )
    t = svc.search_with_diagnostics("alpha", corpus_name="notes", rerank=True).timings_ms
    assert t["rerank"] >= 0


def test_waiting_for_the_reranker_is_its_own_stage(svc, make_doc, monkeypatch) -> None:
    """After a restart the readiness wait can take up to RERANK_WAIT_S; it must
    show up as a stage rather than as unexplained time inside `total`."""
    import time

    _index(svc, make_doc, "a.md", "notes")
    assert "rerank_wait" not in svc.search_with_diagnostics("alpha", corpus_name="notes").timings_ms

    def slow_not_ready(model=None):
        time.sleep(0.05)
        return False

    monkeypatch.setattr(svc, "_rerank_ready", slow_not_ready)
    t = svc.search_with_diagnostics("alpha", corpus_name="notes", rerank=True).timings_ms
    assert t["rerank_wait"] >= 40
    assert "rerank" not in t
    assert t["total"] >= t["rerank_wait"]


def test_the_rest_search_response_carries_the_timings(svc, make_doc, monkeypatch) -> None:
    from vecgrep.backend.api import routes
    from vecgrep.backend.api.schemas import SearchRequest

    _index(svc, make_doc, "a.md", "notes")
    monkeypatch.setattr(routes, "_service", lambda: svc)
    body = routes.search(
        SearchRequest(
            query="alpha",
            corpus="notes",
            top_k=None,
            full_k=8,
            max_total=100,
            token_ceiling=4000,
        )
    )
    assert STAGES <= set(body.timings_ms)


def test_a_search_can_bound_how_many_candidates_the_reranker_scores(
        svc, make_doc, monkeypatch) -> None:
    for i in range(4):
        svc.index(str(make_doc(f"n{i}.md", f"alpha beta gamma number {i}. delta epsilon.")), "notes")
    scored: list[int] = []

    def fake_rerank(query, pairs, model):
        scored.append(len(pairs))
        return [(0.9, p[1]) for p in pairs]

    monkeypatch.setattr(svc, "_rerank_ready", lambda model=None: True)
    monkeypatch.setattr("vecgrep.backend.rerank.rerank", fake_rerank)

    svc.search("alpha beta", corpus_name="notes", rerank=True)
    svc.search("alpha beta", corpus_name="notes", rerank=True, rerank_pool=2)
    assert scored[0] > 2
    assert scored[1] == 2


def test_the_search_route_passes_the_rerank_pool_only_when_asked(monkeypatch) -> None:
    calls: list[dict] = []

    class FakeService:
        def search_with_diagnostics(self, query, corpus, top_k, **kwargs):
            calls.append(kwargs)
            return type("Outcome", (), {"results": [], "warnings": [], "timings_ms": {}})()

        def calibration(self, corpus):
            return {"cosine_center": 0.5, "cosine_slope": 10.0, "bm25_top": 5.0, "bm25_floor": 0.0}

    monkeypatch.setattr(routes, "_SERVICE", FakeService())
    routes.search(SearchRequest(query="needle", corpus="notes", rerank=True, rerank_pool=16))
    routes.search(SearchRequest(query="needle", corpus="notes", rerank=True))
    assert calls[0]["rerank_pool"] == 16
    assert "rerank_pool" not in calls[1]


def test_a_rerank_pool_must_be_a_positive_count() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="needle", rerank_pool=0)


def test_per_request_http_client_logging_is_quiet() -> None:
    """httpx logs every qdrant call at INFO: ~18k journal lines per 6 h."""
    from vecgrep.backend import main  # noqa: F401 -- importing applies the level
    assert logging.getLogger("httpx").level >= logging.WARNING


def test_time_queued_behind_a_write_lock_is_reported_as_admit(svc, make_doc, monkeypatch) -> None:
    import contextlib
    import time as _time
    _index(svc, make_doc, "a.md", "notes")
    real_read = svc.locks.read

    @contextlib.contextmanager
    def slow_read(name, timeout=None):
        _time.sleep(0.05)
        with real_read(name, timeout=timeout):
            yield

    monkeypatch.setattr(svc.locks, "read", slow_read)
    t = svc.search_with_diagnostics("alpha", corpus_name="notes").timings_ms
    assert t["admit"] >= 50

# ── test_web_workspace ──

FRONTEND = Path(__file__).parent.parent / "vecgrep" / "frontend" / "src"


def test_search_request_supports_bounded_budget_breadth() -> None:
    req = SearchRequest(
        query="needle",
        budget=True,
        full_k=8,
        max_total=40,
        top_k=None,
        token_ceiling=4000,
    )
    assert req.budget is True
    assert req.full_k == 8
    assert req.max_total == 40

    with pytest.raises(ValidationError):
        SearchRequest(
            query="needle",
            max_total=101,
            top_k=None,
            full_k=8,
            token_ceiling=4000,
        )
    with pytest.raises(ValidationError):
        SearchRequest(
            query="needle",
            full_k=41,
            max_total=40,
            top_k=None,
            token_ceiling=4000,
        )


def test_search_route_passes_budget_limit_to_service(monkeypatch) -> None:
    seen: dict = {}

    class FakeService:
        def search_budgeted(self, query, corpus, **kwargs):
            seen.update(query=query, corpus=corpus, **kwargs)
            return [], []

        def calibration(self, corpus):
            return {
                "cosine_center": 0.5,
                "cosine_slope": 10.0,
                "bm25_top": 5.0,
                "bm25_floor": 0.0,
            }

    monkeypatch.setattr(routes, "_SERVICE", FakeService())
    routes.search(
        SearchRequest(
            query="needle",
            corpus="notes",
            budget=True,
            full_k=6,
            max_total=40,
            explain=True,
            top_k=None,
            token_ceiling=4000,
        )
    )
    assert seen["full_k"] == 6
    assert seen["max_total"] == 40
    assert seen["explain"] is True


def test_browse_and_incident_routes_expose_service_tools(monkeypatch) -> None:
    seen: list[tuple[str, dict]] = []

    class FakeService:
        def browse(self, corpus, **kwargs):
            seen.append(("browse", {"corpus": corpus, **kwargs}))
            return []

        def incident(self, query, corpus, **kwargs):
            seen.append(("incident", {"query": query, "corpus": corpus, **kwargs}))
            return {"title": query, "confidence": "strong"}

    monkeypatch.setattr(routes, "_SERVICE", FakeService())

    assert routes.browse(
        BrowseRequest(corpus="cli", channel="discord", since="7d", tail=50)
    ) == []
    incident = routes.incident(
        IncidentRequest(query="what broke", corpus="cli", filters=["after:7d"])
    )
    assert incident is not None
    assert incident["confidence"] == "strong"
    assert seen[0][1]["tail"] == 50
    assert seen[1][1]["filters"] == ["after:7d"]


def test_explorer_routes_expose_paginated_catalog_and_source_preview(monkeypatch) -> None:
    seen: list[tuple[str, dict]] = []

    class FakeService:
        def explore(self, corpus, **kwargs):
            seen.append(("explore", {"corpus": corpus, **kwargs}))
            return {"corpus": corpus, "folders": [], "documents": []}

        def explorer_source(self, corpus, source_id, *, max_chars):
            seen.append(
                (
                    "source",
                    {"corpus": corpus, "source_id": source_id, "max_chars": max_chars},
                )
            )
            return {"corpus": corpus, "source_id": source_id, "text": "hello"}

    monkeypatch.setattr(routes, "_SERVICE", FakeService())

    listing = routes.explore_corpus(
        "notes", path=["Memories"], q="launch", sort="newest", offset=10, limit=25
    )
    preview = routes.explorer_source("notes", source_id="memory-1", max_chars=5000)
    assert listing["documents"] == []
    assert preview["text"] == "hello"
    assert seen == [
        (
            "explore",
            {
                "corpus": "notes",
                "path": ["Memories"],
                "query": "launch",
                "sort": "newest",
                "offset": 10,
                "limit": 25,
            },
        ),
        (
            "source",
            {"corpus": "notes", "source_id": "memory-1", "max_chars": 5000},
        ),
    ]


def test_browse_request_requires_a_bounded_tail() -> None:
    assert BrowseRequest(corpus="cli", channel="discord").tail == 100

    with pytest.raises(ValidationError):
        BrowseRequest.model_validate(
            {"corpus": "cli", "source_path": "*", "tail": None}
        )


















def test_committed_web_bundle_has_no_private_companion_url() -> None:
    dist = FRONTEND.parent / "dist"
    # Text only: dist also carries the raster icons, and a PNG is not UTF-8.
    built = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in dist.rglob("*")
        if path.is_file() and path.suffix not in {".png", ".ico", ".woff", ".woff2"}
    )

    assert ".ts.net" not in built














def test_the_ico_really_carries_more_than_one_size() -> None:
    """PIL derives each ICO entry from the base image it is handed, so building
    the file from a 16px render clamped all three entries to 16x16 and a 32px
    tab bar got an upscaled blur (found 2026-09-09). Render large once, then
    let it step down.

    The header is read directly rather than through PIL: this suite must not
    grow an image dependency to check a 674-byte file. An ICO is a 6-byte
    header, then one 16-byte directory entry per image whose first two bytes
    are width and height, with 0 meaning 256.
    """
    import struct

    raw = (FRONTEND.parent / "public" / "favicon.ico").read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", raw, 0)
    assert (reserved, kind) == (0, 1), "not an icon file"
    sizes = sorted((raw[6 + i * 16] or 256, raw[7 + i * 16] or 256)
                   for i in range(count))
    assert (32, 32) in sizes, f"only {sizes} in the ico"
    assert len(sizes) >= 2


def test_the_svg_carries_explicit_dimensions() -> None:
    """A viewBox alone is enough for most renderers and not all of them."""
    svg = (FRONTEND.parent / "public" / "favicon.svg").read_text(encoding="utf-8")
    assert 'width="512"' in svg and 'height="512"' in svg






def test_the_icon_links_carry_a_version() -> None:
    """A browser that once asked for /favicon.ico and was handed the SPA's
    index.html caches that miss, and it keeps caching it after the file is
    real: the icon shipped at 03:22 and the tab was still blank at 07:25
    (the bytes were on the wire the whole time). A version on the
    href is a different URL, so the stale entry cannot answer for it."""
    import re

    head = (FRONTEND.parent / "index.html").read_text(encoding="utf-8")
    hrefs = re.findall(r'<link[^>]*rel="(?:icon|apple-touch-icon)"[^>]*'
                       r'href="([^"]+)"', head)
    assert len(hrefs) == 3, f"expected three icon links, found {hrefs}"
    for href in hrefs:
        assert re.search(r"\?v=\d+$", href), f"{href} is not versioned"
    # The query is not part of the route, so the backend still serves these
    # by plain name — bumping the version must never need a server change.
    assert len({h.split("?")[1] for h in hrefs}) == 1, \
        "bump every icon together or the browser refetches only some"


def test_health_endpoints_auth_and_avoid_stats_walk(svc, make_doc, monkeypatch) -> None:
    import urllib.error
    import urllib.request

    from fastapi.testclient import TestClient

    from vecgrep.backend import config as cfg_mod
    from vecgrep.backend.main import create_app

    svc.index(str(make_doc("health.md", "health check marker")), "notes")

    def fail_stats(*_args, **_kwargs):
        raise AssertionError("instance_health must not call corpus_stats")

    def fail_urlopen(*_args, **_kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(svc, "corpus_stats", fail_stats)
    monkeypatch.setattr(urllib.request, "urlopen", fail_urlopen)
    monkeypatch.setattr(routes, "_SERVICE", svc)
    monkeypatch.setenv("VECGREP_API_TOKEN", "test-tok" + "en-health")
    monkeypatch.setenv("VECGREP_QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setattr(cfg_mod, "_settings", None)

    client = TestClient(create_app(), base_url="http://127.0.0.1")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health/detail").status_code == 401
    resp = client.get(
        "/api/health/detail",
        headers={"Authorization": "Bearer test-tok" + "en-health"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    for key in ("checks", "corpora", "cache", "process"):
        assert key in payload
    check_names = {c["name"] for c in payload["checks"]}
    for expected in ("embedding model", "embed cache", "vector store", "search"):
        assert expected in check_names


def test_search_reports_its_own_wall_time(monkeypatch) -> None:
    class FakeService:
        def search_with_diagnostics(self, *_args, **_kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(results=[], warnings=[], timings_ms={})

        def search_budgeted(self, *_args, **_kwargs):
            return [], []

        def calibration(self, _corpus):
            return {"cosine_center": 0.5, "cosine_slope": 10.0, "bm25_top": 5.0, "bm25_floor": 0.0}

    monkeypatch.setattr(routes, "_SERVICE", FakeService())
    normal = routes.search(SearchRequest.model_validate({"query": "needle"}))
    budgeted = routes.search(
        SearchRequest(query="needle", corpus="notes", budget=True, full_k=5, max_total=20, top_k=None, token_ceiling=2000)
    )
    assert normal.took_ms is not None and normal.took_ms >= 0
    assert budgeted.took_ms is not None and budgeted.took_ms >= 0


def test_every_icon_a_browser_asks_for_is_served() -> None:
    from fastapi.testclient import TestClient

    from vecgrep.backend.main import create_app

    public = FRONTEND.parent / "public"
    dist = FRONTEND.parent / "dist"
    for name in ("favicon.svg", "favicon.ico", "apple-touch-icon.png"):
        assert (public / name).is_file(), f"{name} missing from public/"
        assert (dist / name).is_file(), f"{name} did not reach dist/"

    head = (FRONTEND.parent / "index.html").read_text(encoding="utf-8")
    assert 'href="/favicon.ico' in head
    assert 'rel="apple-touch-icon"' in head and "apple-touch-icon.png" in head

    client = TestClient(create_app())
    for name, expected_type in (
        ("favicon.svg", "image/svg+xml"),
        ("favicon.ico", "image/x-icon"),
        ("apple-touch-icon.png", "image/png"),
    ):
        res = client.get(f"/{name}")
        assert res.status_code == 200
        assert expected_type in res.headers["content-type"]
    assert "text/html" in client.get("/not-an-icon.png").headers["content-type"]


def test_listing_corpora_while_one_is_busy_answers_unavailable(monkeypatch):
    from vecgrep.backend.mutation import LockTimeout

    class Svc:
        def list_corpora(self):
            raise LockTimeout("timed out waiting to read")

    monkeypatch.setattr(routes, "_service", lambda: Svc())
    with pytest.raises(HTTPException) as caught:
        routes.list_corpora()
    assert caught.value.status_code == 503
    assert caught.value.detail["error"] == "search_unavailable"


def test_route_and_schema_validation_bounds_and_status_codes(monkeypatch):
    from fastapi.testclient import TestClient

    from vecgrep.backend.api.schemas import (
        Bm25WeightRequest,
        CompareRequest,
        DecayRequest,
        IndexRequest,
        TimelineRequest,
        WeightRequest,
    )
    from vecgrep.backend.main import create_app
    from vecgrep.backend.store import CorpusError

    with pytest.raises(ValidationError):
        IndexRequest(source="/tmp/x", corpus="../escape")
    with pytest.raises(ValidationError):
        WeightRequest(weight=float("nan"))
    with pytest.raises(ValidationError):
        WeightRequest(weight=0.0)
    with pytest.raises(ValidationError):
        Bm25WeightRequest(weight=float("inf"))
    with pytest.raises(ValidationError):
        Bm25WeightRequest(weight=-0.1)
    with pytest.raises(ValidationError):
        DecayRequest(half_life_days=float("nan"))
    with pytest.raises(ValidationError):
        SearchRequest(query="q", top_k=501)
    with pytest.raises(ValidationError):
        TimelineRequest(query="q", top_k=101)
    with pytest.raises(ValidationError):
        CompareRequest(query="q", corpus="c", top_k=101)

    class _ErrSvc:
        def set_decay(self, name, val):
            if name == "missing":
                raise CorpusError("No such corpus: missing")
            raise ValueError("non-finite")

        def set_rank_weight(self, name, val):
            if name == "missing":
                raise CorpusError("No such corpus: missing")
            raise CorpusError("rank weight must be positive")

        def set_bm25_weight(self, name, val):
            raise CorpusError("No such corpus: missing")

        def set_corpus_context(self, name, *_a):
            raise CorpusError("No such corpus: missing")

        def delete_source(self, name, source_id):
            return {"deleted": source_id}

    monkeypatch.setattr(routes, "_service", lambda: _ErrSvc())
    monkeypatch.setenv("VECGREP_API_TOKEN", "test-tok")
    from vecgrep.backend import config as cfg_mod

    monkeypatch.setattr(cfg_mod, "_settings", None)
    monkeypatch.setattr(routes, "get_settings", lambda: _Settings("test-tok"))
    client = TestClient(create_app(), base_url="http://127.0.0.1")
    h = {"Authorization": "Bearer test-tok"}

    assert client.post("/api/corpora/missing/decay", json={"half_life_days": 10}, headers=h).status_code == 404
    assert client.post("/api/corpora/missing/weight", json={"weight": 1.5}, headers=h).status_code == 404
    assert client.post("/api/corpora/missing/bm25-weight", json={"weight": 0.0}, headers=h).status_code == 404
    assert client.post("/api/corpora/missing/context", json={"description": "hi"}, headers=h).status_code == 404
    assert client.post("/api/corpora/c/weight", json={"weight": -1.0}, headers=h).status_code == 422
    assert client.post("/api/corpora/c/decay", json={"half_life_days": 0}, headers=h).status_code == 422
    assert client.get("/api/related/c/id?top_k=101", headers=h).status_code == 422
    assert client.get("/api/summarize/c?sample=501", headers=h).status_code == 422
    assert client.post("/api/compare", json={"query": "q", "corpus": "c", "mode": "bogus"}, headers=h).status_code == 400
    assert client.delete("/api/corpora/c/source/a%2Fb%20c.md", headers=h).status_code == 200


def test_service_init_error_returns_500_without_leaking_registry_path(
    vg_home, monkeypatch
):
    from fastapi.testclient import TestClient

    from vecgrep.backend import config as cfg_mod
    from vecgrep.backend.main import create_app

    vg_home.mkdir(parents=True, exist_ok=True)
    (vg_home / "corpora.json").write_text("{broken-json", encoding="utf-8")
    monkeypatch.setattr(routes, "_SERVICE", None)
    monkeypatch.setenv("VECGREP_API_TOKEN", "test-tok")
    monkeypatch.setattr(cfg_mod, "_settings", None)

    client = TestClient(
        create_app(), base_url="http://127.0.0.1", raise_server_exceptions=False
    )
    h = {"Authorization": "Bearer test-tok"}
    requests = [
        ("DELETE", "/api/corpora/notes", None),
        ("GET", "/api/corpora/notes/filters", None),
        ("DELETE", "/api/corpora/notes/source/doc.md", None),
        ("POST", "/api/timeline", {"query": "q", "corpus": "notes"}),
        ("POST", "/api/incident", {"query": "q", "corpus": "notes"}),
        ("POST", "/api/browse", {"corpus": "notes", "channel": "general"}),
        ("GET", "/api/explorer/notes", None),
        ("GET", "/api/explorer/notes/source?source_id=doc.md", None),
        ("GET", "/api/related/notes/chunk-1", None),
        ("POST", "/api/compare", {"query": "q", "corpus": "notes"}),
        ("GET", "/api/stats/notes", None),
        ("GET", "/api/summarize/notes", None),
        ("GET", "/api/chunk/notes/chunk-1", None),
    ]
    for method, url, payload in requests:
        resp = client.request(method, url, json=payload, headers=h)
        assert resp.status_code == 500, (
            f"{method} {url} returned {resp.status_code}: {resp.text}"
        )
        assert str(vg_home) not in resp.text, f"{method} {url} leaked registry path"
        assert "corpora.json" not in resp.text, f"{method} {url} leaked registry filename"


def test_list_corpora_include_sources_query_param(svc, make_doc, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from vecgrep.backend import config as cfg_mod
    from vecgrep.backend import service as svc_mod
    from vecgrep.backend.main import create_app

    svc.index(str(make_doc("a.md", "alpha beta gamma")), "notes")
    svc.index(str(make_doc("b.md", "delta epsilon zeta")), "notes")
    monkeypatch.setattr(routes, "_SERVICE", svc)
    monkeypatch.delenv("VECGREP_API_TOKEN", raising=False)
    monkeypatch.setattr(cfg_mod, "_settings", None)

    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")

    # Default include_sources=true preserves full sources list.
    full = client.get("/api/corpora")
    assert full.status_code == 200
    full_body = full.json()
    assert len(full_body) == 1
    assert len(full_body[0]["sources"]) == 2
    assert full_body[0]["doc_count"] == 2

    # include_sources=false omits sources and never loads source sidecars.
    seen_include_sources: list[bool] = []
    orig_get = svc.registry.get

    def spy_get(name, *, include_sources=True):
        seen_include_sources.append(include_sources)
        return orig_get(name, include_sources=include_sources)

    # Shared audience (default HTTP without private header): still skips source
    # sidecars while keeping audience-filtered doc/chunk counts via explorer.
    with monkeypatch.context() as mp:
        mp.setattr(svc.registry, "get", spy_get)
        pub_slim = client.get("/api/corpora?include_sources=false")
    assert pub_slim.status_code == 200
    pub_body = pub_slim.json()
    assert len(pub_body) == 1
    assert pub_body[0]["sources"] == []
    assert pub_body[0]["doc_count"] == 2
    assert pub_body[0]["chunk_count"] == full_body[0]["chunk_count"]
    assert seen_include_sources == [False, False]  # discovery_corpus + explorer_catalog_for

    # Private audience with include_sources=false skips BOTH source sidecars AND explorer.
    seen_include_sources.clear()
    with monkeypatch.context() as mp:
        mp.setattr(svc_mod, "private_audience", lambda: True)
        mp.setattr(svc.registry, "get", spy_get)
        mp.setattr(
            svc,
            "_explorer_catalog_for",
            lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("private include_sources=false should not build explorer catalog")
            ),
        )
        priv_slim = client.get("/api/corpora?include_sources=false")
    assert priv_slim.status_code == 200
    priv_body = priv_slim.json()
    assert len(priv_body) == 1
    assert priv_body[0]["sources"] == []
    assert priv_body[0]["doc_count"] == 2
    assert priv_body[0]["chunk_count"] == full_body[0]["chunk_count"]
    assert seen_include_sources == [False]
