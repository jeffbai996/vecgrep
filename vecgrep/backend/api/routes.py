from __future__ import annotations

import hmac
import logging
import threading
import time as _time
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from ..config import get_settings
from ..embed import EmbedBackendError
from ..ingestion.adapters import AdapterError
from ..mutation import LockTimeout
from ..rerank import RerankerError
from ..service import VecgrepService
from ..store import CorpusError
from ..store.qdrant_store import SearchBackendError
from .schemas import (
    Bm25WeightRequest,
    BrowseRequest,
    Calibration,
    ChunkWindow,
    CompareRequest,
    ConfigOut,
    CorpusContextRequest,
    CorpusOut,
    DecayRequest,
    IncidentRequest,
    IndexRequest,
    IndexResponse,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SearchStub,
    SearchWarningOut,
    TimelineGroup,
    TimelineRequest,
    WeightRequest,
)

# Server-side caps on chunk-window expansion. Keeps a leaked unauthed endpoint
# from being abused to dump entire huge sources via repeated calls.
_DEFAULT_CHUNK_WINDOW = 2000
_MAX_CHUNK_WINDOW = 20000
_SEARCH_UNAVAILABLE_ERRORS = (EmbedBackendError, SearchBackendError, LockTimeout)
logger = logging.getLogger(__name__)

def require_token(authorization: str | None = Header(default=None)) -> None:
    """Bearer-token gate. No-op when settings.api_token is unset."""
    expected = get_settings().api_token
    if not expected:
        return
    # Strip the CONFIGURED token too, not just the client's. A trailing newline
    # from an env or file read (extremely common) otherwise mismatches every
    # valid request — locking you out of your own server with a 403 that's hard
    # to diagnose. compare_digest keeps the check constant-time.
    expected = expected.strip()
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    provided = authorization[len("Bearer ") :].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Invalid bearer token")


# Health is intentionally public — load balancers and watchdogs need it
# without credentials. Everything else gets the gate via Depends.
public_router = APIRouter(prefix="/api")
router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])


_SERVICE: VecgrepService | None = None
_SERVICE_LOCK = threading.Lock()


def _recover_service(service: VecgrepService) -> None:
    try:
        recovered = service.recover_pending_mutations()
        if recovered:
            logger.info("background corpus recovery completed: %s", recovered)
    except Exception:
        logger.exception("background corpus recovery failed")


def _service() -> VecgrepService:
    global _SERVICE
    if _SERVICE is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                # Recovery takes per-corpus write locks and can legitimately
                # spend minutes rebuilding a large lexical sidecar. Running it
                # in the first request made every unrelated corpus unavailable
                # behind a health endpoint that still reported OK. Construct
                # the service now; corpus locks keep affected searches safe
                # while recovery proceeds in the background.
                service = VecgrepService(recover_pending=False)
                _SERVICE = service
                threading.Thread(
                    target=_recover_service,
                    args=(service,),
                    name="vecgrep-recovery",
                    daemon=True,
                ).start()
    return _SERVICE


def flush_embed_cache_if_started() -> None:
    """Shutdown hook. Never constructs a service just to flush nothing."""
    if _SERVICE is not None:
        _SERVICE.flush_embed_cache()


@public_router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.get("/config", response_model=ConfigOut)
def get_config() -> ConfigOut:
    s = get_settings()
    return ConfigOut(
        home=str(s.home),
        ollama_url=s.ollama_url,
        embed_model=s.embed_model,
        openai_configured=bool(s.openai_api_key),
        api_host=s.api_host,
        api_port=s.api_port,
        default_top_k=s.default_top_k,
    )


@router.get("/corpora", response_model=list[CorpusOut])
def list_corpora(include_hidden: bool = False) -> list[CorpusOut]:
    # An eval-* build is a side-by-side copy of a live corpus, so listing it
    # shadows every real corpus with a near-identical name. Hidden by default,
    # available on request for the harness that built it.
    svc = _service()
    try:
        corpora = svc.list_corpora()
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    return [CorpusOut(**asdict(c)) for c in corpora
            if include_hidden or not svc.is_hidden_corpus(c.name)]


@router.delete("/corpora/{name}")
def delete_corpus(name: str) -> dict:
    svc = _service()
    try:
        svc.delete_corpus(name)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    return {"deleted": name}


@router.get("/corpora/{name}/filters")
def corpus_filters(name: str) -> dict:
    """Describe the filter expressions available for this corpus."""
    svc = _service()
    try:
        return svc.filterable_fields(name)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


def _corpus_error_status(exc: CorpusError) -> int:
    return 404 if str(exc).startswith("No such corpus:") else 400


@router.post("/corpora/{name}/decay", response_model=CorpusOut)
def set_decay(name: str, req: DecayRequest) -> CorpusOut:
    svc = _service()
    try:
        corpus = svc.set_decay(name, req.half_life_days)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=_corpus_error_status(e), detail=str(e))
    return CorpusOut(**asdict(svc.discovery_corpus(corpus.name)))


@router.post("/corpora/{name}/weight", response_model=CorpusOut)
def set_rank_weight(name: str, req: WeightRequest) -> CorpusOut:
    svc = _service()
    try:
        corpus = svc.set_rank_weight(name, req.weight)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=_corpus_error_status(e), detail=str(e))
    return CorpusOut(**asdict(svc.discovery_corpus(corpus.name)))


@router.post("/corpora/{name}/bm25-weight", response_model=CorpusOut)
def set_bm25_weight(name: str, req: Bm25WeightRequest) -> CorpusOut:
    svc = _service()
    try:
        corpus = svc.set_bm25_weight(name, req.weight)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=_corpus_error_status(e), detail=str(e))
    return CorpusOut(**asdict(svc.discovery_corpus(corpus.name)))


@router.post("/corpora/{name}/context", response_model=CorpusOut)
def set_corpus_context(name: str, req: CorpusContextRequest) -> CorpusOut:
    svc = _service()
    try:
        corpus = svc.set_corpus_context(
            name, req.description, req.use_for, req.avoid_for
        )
    except CorpusError as e:
        raise HTTPException(status_code=_corpus_error_status(e), detail=str(e))
    return CorpusOut(**asdict(svc.discovery_corpus(corpus.name)))


@router.delete("/corpora/{name}/source/{id:path}")
def delete_source(name: str, id: str) -> dict:
    svc = _service()
    try:
        svc.delete_source(name, id)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    return {"deleted": id}


_PROXY_TRANSIT_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-forwarded-host", "forwarded")


@router.post("/index", response_model=IndexResponse)
def index(req: IndexRequest, request: Request) -> IndexResponse:
    settings = get_settings()
    if not (settings.api_token or "").strip():
        peer = request.client.host if request.client else ""
        proxied = any(request.headers.get(h) is not None for h in _PROXY_TRANSIT_HEADERS)
        if peer not in ("127.0.0.1", "::1", "testclient") or proxied:
            raise HTTPException(
                status_code=403,
                detail="indexing over a proxy or remote peer requires api_token",
            )
    svc = _service()
    failed: list[str] = []
    try:
        if req.sources:
            docs, chunks, skipped = svc.index_many(
                req.sources, req.corpus, req.chunker, force=req.force,
                include=req.include, failed=failed, refresh=req.refresh,
            )
        else:
            docs, chunks, skipped = svc.index(
                req.source or "", req.corpus, req.chunker, force=req.force, include=req.include,
                failed=failed, visual_key=req.visual_key, refresh=req.refresh,
            )
    except AdapterError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    except CorpusError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return IndexResponse(docs=docs, chunks=chunks, skipped=skipped, failed=failed)


def _hit_out(r) -> SearchHit:
    return SearchHit(
        similarity_pct=r.similarity_pct,
        chunk=r.chunk,
        context_before=r.context_before,
        context_after=r.context_after,
        source_id=r.source_id,
        corpus=r.corpus,
        metadata=r.metadata,
        chunk_id=r.chunk_id,
        matched_by=r.matched_by,
        doc_timestamp=r.doc_timestamp,
        line_start=r.line_start,
        line_end=r.line_end,
        anchor=r.anchor,
        relevance_pct=r.relevance_pct,
        relevance_label=r.relevance_label,
        explain=r.explain or {},
        source_label=r.source_label,
    )


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    started = _time.monotonic()

    def took() -> int:
        return round((_time.monotonic() - started) * 1000)

    svc = _service()
    if req.mode not in ("hybrid", "vector", "bm25"):
        raise HTTPException(status_code=400, detail=f"Unknown search mode: {req.mode}")
    common = {
        "mode": req.mode,
        "rerank": req.rerank,
        "rerank_model": req.rerank_model,
        "filters": req.filters or None,
        "explain": req.explain,
    }
    if req.rerank_pool is not None:
        common["rerank_pool"] = req.rerank_pool
    try:
        if req.budget:
            # Breadth mode: full head + one-line stub tail. Expand a stub via
            # GET /api/chunk/{corpus}/{chunk_id}.
            if hasattr(svc, "search_budgeted_with_diagnostics"):
                full, stubs, warnings = svc.search_budgeted_with_diagnostics(
                    req.query,
                    req.corpus,
                    corpus_names=req.corpora,
                    full_k=req.full_k,
                    max_total=req.max_total,
                    token_ceiling=req.token_ceiling,
                    **common,
                )
            else:
                # Compatibility for in-process service adapters that implement
                # the pre-diagnostics interface. The real service always takes
                # the branch above.
                full, stubs = svc.search_budgeted(
                    req.query,
                    req.corpus,
                    full_k=req.full_k,
                    max_total=req.max_total,
                    token_ceiling=req.token_ceiling,
                    **common,
                )
                warnings = []
            return SearchResponse(
                took_ms=took(),
                hits=[_hit_out(r) for r in full],
                stubs=[
                    SearchStub(
                        chunk_id=s.chunk_id,
                        corpus=s.corpus,
                        source_id=s.source_id,
                        doc_timestamp=s.doc_timestamp,
                        snippet=s.snippet,
                        similarity_pct=s.similarity_pct,
                        relevance_pct=s.relevance_pct,
                        relevance_label=s.relevance_label,
                        matched_by=list(s.matched_by),
                        scores=s.scores,
                    )
                    for s in stubs
                ],
                calibration=Calibration(**svc.calibration(req.corpus)),
                warnings=[
                    SearchWarningOut(corpus=w.corpus, code=w.code, message=w.message)
                    for w in warnings
                ],
            )
        outcome = svc.search_with_diagnostics(
            req.query,
            req.corpus,
            req.top_k,
            corpus_names=req.corpora,
            **common,
        )
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    except RerankerError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return SearchResponse(
        took_ms=took(),
        hits=[_hit_out(r) for r in outcome.results],
        calibration=Calibration(**svc.calibration(req.corpus)),
        warnings=[
            SearchWarningOut(corpus=w.corpus, code=w.code, message=w.message)
            for w in outcome.warnings
        ],
        timings_ms=getattr(outcome, "timings_ms", {}) or {},
    )


@router.post("/timeline", response_model=list[TimelineGroup])
def timeline(req: TimelineRequest) -> list[TimelineGroup]:
    """'What happened?' mode: contiguous chronological slices grouped by
    source file, transcript slices parsed into (speaker, time, text) events."""
    svc = _service()
    if req.mode not in ("hybrid", "vector", "bm25"):
        raise HTTPException(status_code=400, detail=f"Unknown search mode: {req.mode}")
    try:
        groups = svc.timeline(
            req.query,
            req.corpus,
            top_k=req.top_k,
            max_groups=req.max_groups,
            padding=req.padding,
            mode=req.mode,
            filters=req.filters or None,
        )
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    return [TimelineGroup(**g) for g in groups]


@router.post("/incident")
def incident(req: IncidentRequest) -> dict | None:
    """Structured incident reconstruction with primary and related evidence."""
    if req.mode not in ("hybrid", "vector", "bm25"):
        raise HTTPException(status_code=400, detail=f"Unknown search mode: {req.mode}")
    try:
        return _service().incident(
            req.query,
            req.corpus,
            mode=req.mode,
            filters=req.filters or None,
        )
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


@router.post("/browse")
def browse(req: BrowseRequest) -> list[dict]:
    """Location-first reading by channel, date/range, or source path."""
    try:
        return _service().browse(
            req.corpus,
            channel=req.channel,
            date=req.date,
            source_path=req.source_path,
            since=req.since,
            until=req.until,
            tail=req.tail,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


@router.get("/explorer/{corpus}")
def explore_corpus(
    corpus: str,
    path: list[str] = Query(default=[]),
    q: str = Query(default="", max_length=200),
    sort: str = Query(default="name"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict:
    """List logical folders and source documents without touching chunks."""
    try:
        return _service().explore(
            corpus,
            path=path,
            query=q,
            sort=sort,
            offset=offset,
            limit=limit,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


@router.get("/explorer/{corpus}/source")
def explorer_source(
    corpus: str,
    source_id: str = Query(..., min_length=1, max_length=4096),
    max_chars: int = Query(default=100_000, ge=1_000, le=200_000),
) -> dict:
    """Read one explorer document and include its logical catalog home."""
    try:
        source = _service().explorer_source(
            corpus, source_id, max_chars=max_chars
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    if source is None:
        raise HTTPException(status_code=404, detail="source not found")
    return source


@router.get("/oauth/status")
def oauth_status() -> dict:
    """State for the inventory's OAuth panel. Token VALUES never leave
    the store — clients, counts, issuer only."""
    from ..config import get_settings
    s = get_settings()
    issuer = getattr(s, "oauth_issuer_url", None)
    enabled = bool(getattr(s, "oauth_enabled", False) and issuer)
    if not enabled:
        return {"enabled": False}
    from ...mcp.server import _shared_provider
    prov = _shared_provider()
    return {
        "enabled": True,
        "issuer": issuer,
        "scopes": list(prov.valid_scopes),
        "clients": [
            {
                "client_id": c.client_id,
                "name": getattr(c, "client_name", None) or c.client_id,
                "redirect_uris": [str(u) for u in (c.redirect_uris or [])],
            }
            for c in prov._clients.values()
        ],
        "tokens": prov.store.counts(),
    }


@router.post("/oauth/revoke_client")
def oauth_revoke_client(req: dict) -> dict:
    """Inventory revoke button: kill every token a client holds."""
    client_id = (req or {}).get("client_id") or ""
    if not client_id:
        raise HTTPException(status_code=400, detail="client_id required")
    from ...mcp.server import _shared_provider
    return {"revoked": _shared_provider().store.revoke_client(client_id)}


@router.get("/related/{corpus}/{chunk_id}")
def related(corpus: str, chunk_id: str, top_k: int = Query(default=8, ge=1, le=100)) -> dict:
    """Nearest neighbours of an existing chunk (query-by-example)."""
    svc = _service()
    try:
        results = svc.related(chunk_id, corpus, top_k=top_k)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    return {"hits": [_hit_out(r).model_dump() for r in results]}


@router.post("/compare")
def compare(req: CompareRequest) -> dict:
    """Temporal diff: {query, corpus, a_after?, a_before?, b_after?,
    b_before?, top_k?, mode?}. Same window grammar as after:/before: filters."""
    if req.mode not in ("hybrid", "vector", "bm25"):
        raise HTTPException(status_code=400, detail=f"Unknown search mode: {req.mode}")
    try:
        out = _service().compare(
            req.query, req.corpus,
            a_after=req.a_after, a_before=req.a_before,
            b_after=req.b_after, b_before=req.b_before,
            top_k=req.top_k, mode=req.mode,
        )
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="Invalid comparison parameters.")
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    for side in ("a", "b"):
        out[side]["results"] = [
            _hit_out(r).model_dump() for r in out[side]["results"]
        ]
    return out


@router.get("/health/detail")
def instance_health() -> dict:
    """One snapshot of the whole instance, cheap enough to poll.

    Deliberately NOT an extension of /api/health. That one is the public,
    unauthenticated liveness probe and is exempt from api_token by design; this
    reports corpus names, on-disk paths and process memory, so it belongs on
    the authenticated router.

    Deliberately NOT built on corpus_stats: that walks every payload in a
    corpus, which is fine for one corpus on demand and hopeless for a page you
    want to glance at. Everything here is a count the registry already holds, a
    file size, a /proc read, or one trivial query we time ourselves.

    Host-agnostic on purpose. This is an OSS project that happens to run on a
    box with systemd and cgroups; it reports on ITS OWN process and its own
    data, and says nothing about units, disks or hosts it cannot portably know.
    """
    import os
    import sqlite3
    import time
    import urllib.error
    import urllib.request
    from pathlib import Path

    settings = get_settings()
    svc = _service()
    checks: list[dict] = []

    def check(name: str, ok: bool | None, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # ---- corpora -------------------------------------------------------
    corpora = []
    models: set[str] = set()
    chunks = 0
    for c in getattr(svc, "corpus_summaries", svc.list_corpora)():
        row = {"name": c.name, "documents": getattr(c, "doc_count", None),
               "chunks": getattr(c, "chunk_count", None),
               "embed_model": getattr(c, "embed_model", None),
               "embed_backend": getattr(c, "embed_backend", None),
               "dim": getattr(c, "dim", None)}
        corpora.append(row)
        chunks += row["chunks"] or 0
        if row["embed_model"]:
            models.add(str(row["embed_model"]))
    # Mixed embedding models across corpora is the fault that silently degrades
    # hybrid search for weeks and reads as "search got worse".
    check("embedding model", len(models) <= 1,
          next(iter(models)) if len(models) == 1
          else (f"{len(models)} different models: {', '.join(sorted(models))}"
                if models else "no corpora indexed"))
    check("corpora", bool(corpora), f"{len(corpora)} corpora, {chunks:,} chunks")

    # ---- embedding cache ----------------------------------------------
    cache: dict[str, Any] = {"path": None, "bytes": None, "rows": None, "coverage_pct": None}
    # `home` is vecgrep's data root; the cache lives beside the vector store.
    home = getattr(settings, "home", None)
    cache_path = Path(home) / "embed_cache.db" if home else None
    if cache_path and cache_path.is_file():
        cache["path"] = str(cache_path)
        cache["bytes"] = cache_path.stat().st_size
        try:
            con = sqlite3.connect(f"file:{cache_path}?mode=ro", uri=True, timeout=2)
            cache["rows"] = con.execute("SELECT count(*) FROM embed_cache").fetchone()[0]
            con.close()
        except sqlite3.Error as exc:
            check("embed cache", False, str(exc)[:80])
        if cache["rows"] is not None and chunks:
            coverage_pct = round(100 * cache["rows"] / chunks, 1)
            cache["coverage_pct"] = coverage_pct
            # Re-embedding is the expensive half of a rebuild; a cache that has
            # fallen behind the index is the warning you want before, not after.
            check("embed cache", coverage_pct >= 80,
                  f"{cache['rows']:,} embeddings, {coverage_pct}% of chunks")
    else:
        check("embed cache", None, "no cache file")

    # ---- vector store ---------------------------------------------------
    url = getattr(settings, "qdrant_url", "") or ""
    if url:
        started = time.monotonic()
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/healthz", timeout=3):
                check("vector store", True,
                      f"reachable in {round((time.monotonic() - started) * 1000)} ms")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            check("vector store", False, str(exc)[:80])

    # ---- this process ---------------------------------------------------
    process: dict = {}
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        fields = Path("/proc/self/statm").read_text().split()
        process["rss_bytes"] = int(fields[1]) * page
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    process["peak_rss_bytes"] = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass

    # ---- one real query, timed -----------------------------------------
    latency_ms = None
    if corpora:
        started = time.monotonic()
        try:
            svc.search("health check", corpus_name=corpora[0]["name"], top_k=1)
            latency_ms = round((time.monotonic() - started) * 1000)
            # A cold first query loads the model; this is a warm-path signal.
            check("search", True, f"answered in {latency_ms} ms")
        except Exception as exc:                       # noqa: BLE001
            check("search", False, str(exc)[:80])

    failing = [c["name"] for c in checks if c["ok"] is False]
    return {
        "ok": not failing,
        "failing": failing,
        "checks": checks,
        "corpora": corpora,
        "chunks": chunks,
        "cache": cache,
        "process": process,
        "search_ms": latency_ms,
    }


@router.get("/stats/{corpus}")
def corpus_stats(corpus: str) -> dict:
    """Corpus health snapshot (counts, date coverage, gaps, source sizes)."""
    try:
        return _service().corpus_stats(corpus)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


@router.get("/summarize/{corpus}")
def summarize_corpus(corpus: str, after: str = "", before: str = "",
                     sample: int = Query(default=40, ge=0, le=500)) -> dict:
    """Rollup: speakers, span, top sources, sampled chunks (explicit flag)."""
    try:
        return _service().summarize_corpus(
            corpus, after=after or None, before=before or None, sample=sample)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})


@router.get("/chunk/{corpus}/{chunk_id}", response_model=ChunkWindow)
def get_chunk(corpus: str, chunk_id: str, window: str = str(_DEFAULT_CHUNK_WINDOW)) -> ChunkWindow:
    """Fetch an expanded context window around a chunk.

    `window` is char count per side, or "full" for the whole source. Capped
    at `_MAX_CHUNK_WINDOW` per side to bound response size.
    """
    if window == "full":
        win = -1
    else:
        try:
            win = int(window)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="window must be an int or 'full'")
        if win < 0:
            raise HTTPException(status_code=400, detail="window must be >= 0")
        win = min(win, _MAX_CHUNK_WINDOW)
    svc = _service()
    try:
        data = svc.get_chunk_window(corpus, chunk_id, win)
    except CorpusError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except _SEARCH_UNAVAILABLE_ERRORS as exc:
        raise HTTPException(status_code=503, detail={"error": "search_unavailable", "reason": str(exc)})
    if data is None:
        raise HTTPException(status_code=404, detail=f"chunk {chunk_id} not found in {corpus}")
    return ChunkWindow(**data)
