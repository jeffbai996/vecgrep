"""High-level service: index and search.

Sits between the API/CLI and the store/embed/adapter layers. Owns the
corpus lifecycle so callers don't have to coordinate four subsystems.
"""
from __future__ import annotations

import contextlib
import contextvars
import fnmatch
import hashlib
import json
import logging
import math
import os
import re
import stat
import threading
import time
import uuid
import weakref
from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait as _wait_futures
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, get_args

from qdrant_client.http import models as qm

from .aliases import aliases_path, expand_query, load_alias_map_cached
from .assembly import (
    DEFAULT_FULL_K,
    DEFAULT_MAX_TOTAL,
    DEFAULT_STUB_TOKEN_CEILING,
    ResultStub,
    TextScoreCache,
    dedup_near_duplicates,
    mmr_select,
    split_full_and_stubs,
)
from .config import Settings, get_settings
from .embed import EmbedBackend, EmbedBackendError, get_embed_backend
from .embed.cache import CachedBackend, EmbedCache
from .explorer import ExplorerCatalog, build_catalog, list_catalog
from .explorer_store import CatalogGeneration, ExplorerStore
from .ingestion.adapters import (
    AdapterError,
    Document,
    detect_adapter,
)
from .ingestion.chunkers import (
    Chunk,
    Chunker,
    CodeSymbolChunker,
    FixedTokenChunker,
    MarkdownSectionChunker,
    SentenceWindowChunker,
    TurnWindowChunker,
)
from .ingestion import contextualize
from .ingestion.enrich import chunk_enrichment
from .ingestion.redact import redact_document
from .mutation import CorpusLocks
from .mutation_journal import MutationJournal
from .source_labels import apply_labels, load_source_labels_cached, source_labels_path
from .lexical import (
    build_morph_variants,
    exact_literal_match_boost,
    extract_quoted_phrases,
    extract_structured_codes,
    has_quoted_phrase,
    has_structured_code,
    lexical_coverage,
    merge_morph_hits,
    min_should_match,
    proximity_boost,
)
from .store import (
    EPHEMERAL_NAME,
    BM25SqliteStore,
    BM25Store,
    Corpus,
    CorpusError,
    CorpusRegistry,
    QdrantStore,
    StoredHit,
)
from .store.bm25_store import (
    BM25_LONG_QUERY_COVERAGE,
    coverage_config,
    query_tokens,
    tokenize,
)
from .store.qdrant_store import SearchBackendError
from .symbol_query import (
    definition_boost,
    extract_query_symbols,
    pin_definitions,
    symbol_query,
)
from .timeline import (
    _EVENT_HEADER,
    ANCHOR_TOP_K,
    MAX_GROUPS,
    SLICE_PADDING,
    build_timeline,
    parse_events,
)
from .privacy import is_retired, is_withheld, opt_in_withheld, private_audience
from .write.temp import expires_at_of, is_expired


def _env_int(name: str, default: int | None) -> int | None:
    """An integer knob from the environment, or `default` when unset or junk.

    Unset and unparseable are treated the same on purpose: a typo in a unit
    file should fall back to the shipped default rather than crash the search
    server at import time."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


_DEFAULT_SLOW_SEARCH_MS = 2000.0
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def _env_flag(name: str) -> bool:
    """Return True when an environment variable is set to a truthy toggle."""
    raw = os.environ.get(name)
    return raw is not None and raw.strip().lower() in _TRUTHY_ENV_VALUES


def _env_float(name: str, default: float) -> float:
    """A non-negative finite float knob from the environment, or `default`."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value < 0:
        return default
    return value


def _cross_corpus_search_logger(
    *, elapsed_ms: float, has_failures: bool
) -> Callable[..., None]:
    """Log routine fast cross-corpus searches at DEBUG; promote slow, failed, or opted-in searches to INFO."""
    if (
        has_failures
        or _env_flag("VECGREP_SEARCH_TIMING_LOG")
        or elapsed_ms >= _env_float("VECGREP_SLOW_SEARCH_MS", _DEFAULT_SLOW_SEARCH_MS)
    ):
        return logger.info
    return logger.debug



logger = logging.getLogger(__name__)


CHUNKERS: dict[str, type[Chunker]] = {
    "sentence_window": SentenceWindowChunker,
    "fixed_token": FixedTokenChunker,
    "markdown_section": MarkdownSectionChunker,
    "code_symbol": CodeSymbolChunker,
    # Groups whole chat messages instead of cutting every N sentences:
    # a sentence window starts mid-answer and usually carries no speaker
    # line, so "who said what" is lost from the chunk that states it.
    "turn_window": TurnWindowChunker,
}

SearchMode = Literal["hybrid", "vector", "bm25"]
DEFAULT_MODE: SearchMode = "hybrid"
# Single source of truth for mode validation. An unrecognized mode used to
# fall through every `if mode in (...)` branch in _search_one_locked and land
# in the RRF block with two empty retriever dicts, returning [] — which a
# caller cannot distinguish from "no results exist" and will report as a
# confident absence. Unknown modes raise instead.
SEARCH_MODES: frozenset[str] = frozenset(get_args(SearchMode))


def _validate_search_mode(mode: str) -> None:
    """Raise on an unrecognized search mode rather than returning []."""
    if mode not in SEARCH_MODES:
        known = ", ".join(sorted(SEARCH_MODES))
        raise CorpusError(f"Unknown search mode: {mode!r} (known modes: {known})")


@dataclass(frozen=True)
class SearchWarning:
    corpus: str
    code: str
    message: str


def _vector_failure_reason(exc: BaseException) -> str:
    """Return a sanitized failure category for hybrid vector fallback warnings."""
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__.lower()
        if isinstance(cur, TimeoutError) or "timeout" in name:
            return "timeout"
        if isinstance(cur, ConnectionError) or "connect" in name:
            return "unreachable"
        cur = cur.__cause__ or cur.__context__
    if isinstance(exc, EmbedBackendError):
        return "embed_unavailable"
    if isinstance(exc, SearchBackendError):
        return "storage_unavailable"
    return "backend_error"


@dataclass
class SearchOutcome:
    results: list[SearchResult]
    warnings: list[SearchWarning]
    # Milliseconds per stage; see _StageTimer for what each key means.
    timings_ms: dict[str, float] = field(default_factory=dict)
    # Safe caller-facing diagnostics (audience-filtered at the MCP boundary).
    diagnostics: dict[str, Any] = field(default_factory=dict)


_TaskResult = TypeVar("_TaskResult")


class _StageTimer:
    """Per-search stage clock, shared by the corpus tasks of one fan-out.

    The parallel stages sum work across corpora and can exceed wall time.
    Their *_max fields track the longest individual operation (a corpus can
    make several BM25 calls). prefetch times the caller fetching distinct
    embeddings while workers may also wait for them in embed. It overlaps
    retrieve. retrieve, rerank and total are wall-clock.
    """

    _PARALLEL = ("corpus_queue", "admit", "embed", "vector", "bm25_queue", "bm25")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seconds: dict[str, float] = {}
        self.warnings: list[SearchWarning] = []
        self.user_filters: list[str] | None = None
        self.effective_filters: list[str] | None = None
        self.raw_query: str | None = None
        # Merged (multi-corpus) searches decide cross-channel abstention for
        # the whole scope: corpora that would abstain alone are recorded here
        # and their weak candidates kept only if another corpus answered.
        self.defer_abstention = False
        self.abstained: set[str] = set()
        self.allow_retired = False
        self.retired_sources: set[tuple[str, str]] = set()
        self.expired_sources: set[tuple[str, str]] = set()
        self.vector_raw_hits = 0
        self.vector_kept_hits = 0
        self.vector_failed_corpora: set[str] = set()
        # Optional per-search precomputed query/filter state reused across
        # every corpus in a fan-out to avoid repeating identical work N times.
        self.is_priv: bool | None = None
        self.filters_validated = False
        self.filter_now: float | None = None
        self.compiled_filter: Any = None
        self.base_qdrant_filter: Any = None
        self.base_has_unpushed: bool | None = None
        self.q_toks: list[str] | None = None
        self.unique_q: list[str] | None = None
        self.q_set: set[str] | None = None
        self.structured_codes: tuple[str, ...] | None = None
        self.quoted_phrases: tuple[str, ...] | None = None
        self.symbols: Any = None
        self.literal_query: bool | None = None
        # Multi-corpus hybrid searches collect raw per-candidate fusion inputs
        # here so search_with_diagnostics can re-fuse across corpora on one
        # global rank and calibrated semantic confidence scale.
        self.collect_fusion_meta = False
        self.fusion_meta: dict[tuple[str, str], dict[str, Any]] = {}

    def record_fusion_meta(
        self, corpus_name: str, entries: dict[str, dict[str, Any]]
    ) -> None:
        if not entries:
            return
        with self._lock:
            for cid, info in entries.items():
                self.fusion_meta[(corpus_name, cid)] = info

    def record_retired(self, corpus_name: str, source_id: str) -> None:
        with self._lock:
            self.retired_sources.add((corpus_name, source_id))

    def record_expired(self, corpus_name: str, source_id: str) -> None:
        with self._lock:
            self.expired_sources.add((corpus_name, source_id))

    @property
    def vector_failed(self) -> bool:
        return bool(self.vector_failed_corpora)

    @vector_failed.setter
    def vector_failed(self, value: bool) -> None:
        if value:
            self.vector_failed_corpora.add("<unknown>")
        else:
            self.vector_failed_corpora.clear()

    def record_vector(
        self, *, raw: int, kept: int, failed: bool, corpus_name: str | None = None
    ) -> None:
        with self._lock:
            self.vector_raw_hits += raw
            self.vector_kept_hits += kept
            if failed:
                self.vector_failed_corpora.add(corpus_name or "<unknown>")

    def mark_abstained(self, corpus_name: str) -> None:
        with self._lock:
            self.abstained.add(corpus_name)

    def add(self, stage: str, seconds: float) -> None:
        with self._lock:
            self._seconds[stage] = self._seconds.get(stage, 0.0) + seconds
            if stage in self._PARALLEL:
                peak = stage + "_max"
                self._seconds[peak] = max(self._seconds.get(peak, 0.0), seconds)

    def submit(
        self, pool: ThreadPoolExecutor, stage: str, fn: Callable[..., _TaskResult],
        *args: Any, **kwargs: Any,
    ) -> Future[_TaskResult]:
        """Time the wait for a pool thread separately from corpus admission and I/O."""
        submitted = time.monotonic()

        def run() -> _TaskResult:
            self.add(stage, time.monotonic() - submitted)
            return fn(*args, **kwargs)

        return pool.submit(contextvars.copy_context().run, run)

    @contextlib.contextmanager
    def measure(self, stage: str):
        started = time.monotonic()
        try:
            yield
        finally:
            self.add(stage, time.monotonic() - started)

    def as_ms(self, *, total_s: float, corpora: int) -> dict[str, float]:
        with self._lock:
            out = {k: round(v * 1000, 1) for k, v in self._seconds.items()}
        for stage in self._PARALLEL:
            out.setdefault(stage, 0.0)
            out.setdefault(stage + "_max", 0.0)
        out.setdefault("retrieve", 0.0)
        out["total"] = round(total_s * 1000, 1)
        out["corpora"] = corpora
        return out


class _SearchRuntime:
    """Process-shared resources for one immutable settings generation.

    REST and MCP each keep their own ``VecgrepService`` instance, but they use
    the same Settings object. Sharing the inner executor through that identity
    keeps simultaneous requests from multiplying into one thread pool per
    request (and per transport). Query vectors are singleflighted only while
    work is in progress; completed queries are left to the persistent embed
    cache, so raw query text never becomes process-global retained state.
    """

    def __init__(self, workers: int) -> None:
        self.workers = max(1, workers)
        self.executor = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="vecgrep-corpus",
        )
        # Dedicated bounded leaf executor for overlapping BM25 reads with
        # embed+vector calls and fanning out contextualized _rerank_texts
        # fetches. Leaf tasks never submit back into `executor` or
        # `io_executor`, so waiting from a corpus worker cannot deadlock.
        self.io_executor = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="vecgrep-io",
        )
        self._embedding_lock = threading.Lock()
        self._embedding_futures: dict[
            tuple[str, int, bytes], Future[list[float]]
        ] = {}

    def query_vector(
        self,
        service: VecgrepService,
        corpus: Corpus,
        query: str,
    ) -> list[float]:
        # A digest is sufficient to coordinate identical in-flight work and
        # avoids retaining private query text in a long-lived runtime object.
        key = (
            service._cache_key_for(corpus),
            corpus.dim,
            hashlib.sha256(query.encode("utf-8")).digest(),
        )
        with self._embedding_lock:
            future = self._embedding_futures.get(key)
            owns_work = future is None
            if future is None:
                future = Future()
                self._embedding_futures[key] = future

        if owns_work:
            try:
                vector = service._embed_query_with_failover(corpus, query)
            except BaseException as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                # Resolve before removal so every waiter already holding this
                # Future observes the same failure. A later request may retry.
                future.set_exception(exc)
            else:
                future.set_result(vector)
            finally:
                with self._embedding_lock:
                    if self._embedding_futures.get(key) is future:
                        self._embedding_futures.pop(key, None)
        return future.result()

    def shutdown(self) -> None:
        # Settings cannot become unreachable while submitted bound methods are
        # still running, so pending work is allowed to finish without blocking
        # the config-reload or garbage-collection thread.
        self.executor.shutdown(wait=False, cancel_futures=False)
        self.io_executor.shutdown(wait=False, cancel_futures=False)


_SEARCH_RUNTIMES_LOCK = threading.Lock()
_SEARCH_RUNTIMES: dict[int, _SearchRuntime] = {}
_SEARCH_RUNTIME_FINALIZERS: dict[int, weakref.finalize] = {}


def _release_search_runtime(key: int, runtime: _SearchRuntime) -> None:
    with _SEARCH_RUNTIMES_LOCK:
        if _SEARCH_RUNTIMES.get(key) is not runtime:
            return
        _SEARCH_RUNTIMES.pop(key, None)
        _SEARCH_RUNTIME_FINALIZERS.pop(key, None)
    runtime.shutdown()


def _search_runtime_for(settings: Settings) -> _SearchRuntime:
    """Return the bounded runtime shared by services using ``settings``."""
    key = id(settings)
    with _SEARCH_RUNTIMES_LOCK:
        runtime = _SEARCH_RUNTIMES.get(key)
        if runtime is None:
            workers = max(
                1,
                int(getattr(settings, "search_fanout_workers", 8) or 1),
            )
            runtime = _SearchRuntime(workers)
            _SEARCH_RUNTIMES[key] = runtime
            finalizer = weakref.finalize(
                settings, _release_search_runtime, key, runtime
            )
            # ThreadPoolExecutor has its own interpreter-exit handling. Avoid
            # running a registry callback after module globals are torn down.
            finalizer.atexit = False
            _SEARCH_RUNTIME_FINALIZERS[key] = finalizer
        return runtime


class _QueryVectorMemo:
    """One query embedding per backend/model/dimension within a search.

    Cross-corpus fan-out runs one thread per corpus. Most installations pin
    several corpora to the same embedding model, so without request-local
    coordination every thread can miss the persistent cache at the same time
    and send the identical query to Ollama. A Future gives one owner the
    embedding work while peers wait for its result. `prefetch_distinct` lets
    the calling thread start the embedding immediately at t=0 while corpus
    worker threads execute BM25 concurrently instead of blocking on HTTP.
    """

    def __init__(self, service: VecgrepService, query: str) -> None:
        self._service = service
        self._query = query
        self._lock = threading.Lock()
        self._futures: dict[tuple[str, int], Future[list[float]]] = {}

    def is_ready(self, corpus: Corpus) -> bool:
        try:
            key = (self._service._cache_key_for(corpus), corpus.dim)
        except Exception:  # noqa: BLE001 -- leave error handling to _run_vector's graceful degradation
            return False
        with self._lock:
            fut = self._futures.get(key)
            return fut is not None and fut.done()

    def prefetch_distinct(self, corpora: list[Corpus]) -> None:
        seen: set[tuple[str, int]] = set()
        for corpus in corpora:
            try:
                key = (self._service._cache_key_for(corpus), corpus.dim)
                if key in seen:
                    continue
                seen.add(key)
                self.get(corpus)
            except Exception:  # noqa: BLE001 -- per-corpus errors surface through worker get()
                continue

    def get(self, corpus: Corpus) -> list[float]:
        key = (self._service._cache_key_for(corpus), corpus.dim)
        with self._lock:
            future = self._futures.get(key)
            owns_work = future is None
            if future is None:
                future = Future()
                self._futures[key] = future

        if owns_work:
            try:
                vector = self._service._embed_query_singleflight(
                    corpus, self._query
                )
            except BaseException as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                # Always resolve the Future: a waiting corpus must observe the
                # same backend failure rather than hang behind a dead owner.
                future.set_exception(exc)
            else:
                future.set_result(vector)
        return future.result()


def _bm25_store(home: Path | None, backend: str) -> BM25Store | BM25SqliteStore:
    """Construct the configured lexical store without silent downgrades."""
    backend = backend.strip().lower()
    if backend in {"", "pickle"}:
        return BM25Store(
            home,
            max_cached_corpora=_env_int("VECGREP_BM25_CACHE_CORPORA", None),
            max_cached_bytes=_env_int("VECGREP_BM25_CACHE_BYTES", None),
        )
    if backend != "sqlite":
        raise ValueError(
            f"unsupported VECGREP_BM25_BACKEND={backend!r}; use 'pickle' or 'sqlite'"
        )

    if home is not None:
        stale = []
        for path in home.glob("*.pkl"):
            database = path.with_suffix(".db")
            if (
                not database.exists()
                or database.stat().st_mtime_ns < path.stat().st_mtime_ns
            ):
                stale.append(path.stem)
        if stale:
            names = ", ".join(sorted(stale))
            raise RuntimeError(
                f"SQLite BM25 backend has unmigrated or stale pickle indexes: {names}; "
                "migrate them before switching backends"
            )
    return BM25SqliteStore(home)


# Score-aware RRF modulation floors. A non-zero floor keeps vector rank order
# monotonic and preserves rank signal on unknown/stub embedders, while the
# complementary span lets calibrated dense confidence and relative BM25 score
# separate strong matches from weak single-term or near-floor hits.
RRF_VECTOR_FLOOR = 0.30
RRF_BM25_REL_FLOOR = 0.25
# Residual BM25 weight for a non-literal query's lexical hit that the dense
# channel rated as noise; the rest scales with (dense confidence)^2.
LEXICAL_GATE_FLOOR = 0.03
# Width (calibrated-pct points) of the lexical gate's decay below the best dense hit.
LEXICAL_GATE_TAU = 5.0
# Calibrated natural-language (non-literal) hybrid fusion parameters:
# - Lower vector floor preserves separation between strong and weak semantic hits.
# - Bounded NL lexical scale keeps BM25 as a corroboration/tie-breaking signal
#   rather than overpowering large dense confidence margins.
# - Standardized logit decay (slope * (cos - center)) avoids sigmoid saturation
#   at high confidence (90-99%) masking real cosine gaps.
RRF_NL_VECTOR_FLOOR = 0.05
NL_BM25_SCALE = 0.25
LEXICAL_GATE_LOGIT_TAU = 0.18
# Extra cosine-floor margin (COSINE_FLOOR_MARGIN units) for merged-scope
# natural-language searches.
MERGED_SCOPE_FLOOR_SLACK = 0.04


def _hybrid_rrf_score(
    *,
    vec_pct: float | None,
    vec_logit: float | None,
    vec_rank: int | None,
    ref_max_logit: float,
    bm25_score: float | None,
    bm25_rank: int | None,
    ref_max_bm25: float,
    eff_cov: float,
    bm25_w: float,
    prox: float,
    lit_boost: float,
    gate_lexical: bool,
) -> float:
    """Shared hybrid RRF formula used by both single-corpus fusion and
    scope-level multi-corpus re-fusion so rankings stay corpus-partition
    consistent.

    When `gate_lexical` is True (natural-language query on a healthy calibrated
    dense channel), phrase proximity multiplies only the dense-gated lexical
    term — never the dense term — so keyword-stuffed traps cannot bypass dense
    gating via bigram proximity. Literal queries and vector-degraded fallbacks
    retain full lexical and proximity weight.
    """
    raw = 0.0
    if vec_pct is not None and vec_rank is not None:
        p_vec = vec_pct / 100.0
        v_floor = RRF_NL_VECTOR_FLOOR if gate_lexical else RRF_VECTOR_FLOOR
        vec_strength = v_floor + (1.0 - v_floor) * p_vec
        raw += vec_strength / (RRF_K + vec_rank + 1)

    if bm25_score is not None and bm25_rank is not None:
        if ref_max_bm25 > 0.0:
            bm25_rel = max(0.0, min(1.0, bm25_score / ref_max_bm25))
            bm25_quality = eff_cov * (
                RRF_BM25_REL_FLOOR + (1.0 - RRF_BM25_REL_FLOOR) * bm25_rel
            )
        else:
            bm25_quality = RRF_BM25_REL_FLOOR * eff_cov

        if gate_lexical:
            p_dense = (vec_pct / 100.0) if vec_pct is not None else 0.0
            gate = (
                LEXICAL_GATE_FLOOR
                + (1.0 - LEXICAL_GATE_FLOOR) * p_dense * p_dense
            )
            if (
                vec_logit is not None
                and LEXICAL_GATE_TAU > 0.0
                and LEXICAL_GATE_LOGIT_TAU > 0.0
            ):
                gap_z = max(0.0, ref_max_logit - vec_logit)
                gate *= math.exp(-gap_z / LEXICAL_GATE_LOGIT_TAU)
            bm25_quality *= NL_BM25_SCALE * prox * gate
        raw += (bm25_w * bm25_quality) / (RRF_K + bm25_rank + 1)

    if not gate_lexical:
        raw *= prox
    if lit_boost != 1.0:
        raw *= lit_boost
    return raw


def _refuse_cross_corpus_hybrid(
    results: list[SearchResult],
    fusion_meta: dict[tuple[str, str], dict[str, Any]],
) -> None:
    """Re-fuse multi-corpus hybrid candidates on one global rank and calibrated
    semantic confidence scale (in-place, O(N log N), zero extra I/O).

    Per-corpus RRF awards every irrelevant corpus its own vector rank #1, BM25
    rank #1, local max_bm25, and local max dense confidence (yielding zero
    lexical distance decay for traps inside irrelevant corpora). Computing
    ranks and reference maxima across the merged candidate pool removes those
    corpus-boundary artifacts while preserving per-corpus rank_weight,
    bm25_weight, recency decay, and symbol definition boosts.
    """
    meta_rows: list[tuple[int, dict[str, Any]]] = []
    for idx, r in enumerate(results):
        info = fusion_meta.get((r.corpus, r.chunk_id))
        if info is not None:
            meta_rows.append((idx, info))
    if len(meta_rows) < 2:
        return
    if len({results[idx].corpus for idx, _ in meta_rows}) < 2:
        return

    vec_rows = [
        (idx, info) for idx, info in meta_rows if info["vec_pct"] is not None
    ]
    vec_rows.sort(
        key=lambda item: (
            item[1]["vec_logit"],
            item[1]["vec_pct"],
            item[1]["vec_cos"] or 0.0,
        ),
        reverse=True,
    )
    global_vec_rank: dict[int, int] = {
        idx: rank for rank, (idx, _) in enumerate(vec_rows)
    }
    cal_logits = [
        float(info["vec_logit"]) for _, info in vec_rows if info["gate_lexical"]
    ]
    global_max_logit = (
        max(cal_logits)
        if cal_logits
        else (float(vec_rows[0][1]["vec_logit"]) if vec_rows else 0.0)
    )

    bm25_rows = [
        (idx, info) for idx, info in meta_rows if info["bm25_score"] is not None
    ]
    bm25_rows.sort(key=lambda item: item[1]["bm25_score"], reverse=True)
    global_bm25_rank: dict[int, int] = {
        idx: rank for rank, (idx, _) in enumerate(bm25_rows)
    }
    global_max_bm25 = (
        float(bm25_rows[0][1]["bm25_score"]) if bm25_rows else 0.0
    )

    for idx, info in meta_rows:
        new_rrf = _hybrid_rrf_score(
            vec_pct=info["vec_pct"],
            vec_logit=info["vec_logit"],
            vec_rank=global_vec_rank.get(idx),
            ref_max_logit=global_max_logit,
            bm25_score=info["bm25_score"],
            bm25_rank=global_bm25_rank.get(idx),
            ref_max_bm25=global_max_bm25,
            eff_cov=float(info["eff_cov"]),
            bm25_w=float(info["bm25_w"]),
            prox=float(info["prox"]),
            lit_boost=float(info["lit_boost"]),
            gate_lexical=bool(info["gate_lexical"]),
        )
        r = results[idx]
        decay = float(info["decay"])
        weight = float(info["weight"])
        def_boost = float(info["def_boost"])
        r.explain["rrf"] = float(new_rrf)
        r.score = float(new_rrf * decay * weight * def_boost)

_LITERAL_TOKEN_RE = re.compile(
    r"[\"`]|\b\w*(?:[0-9_]\w*[A-Za-z]|[A-Za-z]\w*[0-9_])\w*\b|\b[a-z]+[A-Z]\w*|\b[A-Z][a-z0-9]+[A-Z]\w*|\w[.:/]\w"
)


def _is_literal_query(raw_query: str, symbols, structured_codes) -> bool:
    """True when the query names literals (codes, identifiers, quoted
    phrases, paths) whose exact lexical match is the primary evidence."""
    if symbols or structured_codes:
        return True
    return bool(_LITERAL_TOKEN_RE.search(raw_query or ""))

# Reciprocal Rank Fusion constant. 60 is the canonical value from the
# original RRF paper; we expose it here as a single knob.
RRF_K = 60

# BM25 weight in hybrid fusion. >1 boosts literal-keyword hits over
# semantic-only matches, which matters because nomic-embed-text floors
# around 70-75% similarity for *any* English query — the vector retriever
# almost always returns a noisy top-50 even when nothing matches
# semantically. Without a BM25 boost, that noise crowds out genuine
# keyword hits in the fused ranking. 1.5 chosen empirically: enough to
# float exact-match hits to the top of short queries, not so much that
# it dominates long conceptual queries where vector should win.
# Override via env var VECGREP_BM25_WEIGHT.
BM25_WEIGHT = float(os.environ.get("VECGREP_BM25_WEIGHT", "1.5"))

# Canonical threshold separating "related" from "weak" calibrated semantic
# confidence (shared by SearchResult.relevance_label and hybrid abstention).
RELEVANCE_RELATED_PCT = 40.0

# Lexical-only confidence stays below the related/strong semantic bands.
# Within that band the rank-relative scale preserves lexical ordering, while
# raw BM25/RRF scores and corpus rank weights retain their existing meaning.
BM25_DISPLAY_FLOOR = 25.0
BM25_DISPLAY_TOP = 39.0

# How many candidates each retriever returns before fusion. Larger pool
# = better recall, marginal cost. 50 is a good default for small corpora.
CANDIDATE_POOL = 50

# Admission this slow is worth a line in the journal: the silent version
# of this wait is what made a wedged corpus invisible until a restart.
SLOW_ADMISSION_S = 1.0
# An index that holds a corpus write lock this long is logged: searches on
# that corpus wait for it.
SLOW_WRITE_HOLD_S = 1.0

# How many candidates the cross-encoder is allowed to score in one search.
#
# Reranking only ever surfaces top_k, and a candidate sitting 200th on fusion
# score is not a plausible winner -- scoring it is latency spent on an answer
# nobody receives. Scoped to one corpus the fused pool IS CANDIDATE_POOL, so
# this cap is inert; unscoped it is CANDIDATE_POOL per corpus, and a
# seven-corpus fan-out sent ~350 pairs through the model (unscoped p50 873 ->
# 2936 ms, round 4). Capping the head bounds that cost by the number of
# corpora rather than scaling with it.
#
# The tail is NOT dropped -- it is returned below the reranked head in fusion
# order. A latency cap must not shrink a result set. 0 or less disables the
# cap (score everything), which is the pre-2026-09-10 behaviour.
RERANK_POOL_MAX = int(os.environ.get("VECGREP_RERANK_POOL_MAX", CANDIDATE_POOL))


def _rerank_pool_limit(requested: int | None) -> int:
    """How many candidates one search may send to the cross-encoder.

    RERANK_POOL_MAX is the operator's ceiling. A request may ask for fewer:
    scoring time grows with every pair, so a caller that keeps one result
    under a deadline should not wait on the whole pool. A request
    never raises the ceiling. 0 means no limit.
    """
    if requested is None or requested <= 0:
        return RERANK_POOL_MAX
    if RERANK_POOL_MAX <= 0:
        return requested
    return min(requested, RERANK_POOL_MAX)

# Vector noise floor. The vector retriever returns a full top-50 even when
# nothing matches semantically -- those sub-noise hits then flood RRF. Drop any
# vector hit whose cosine sits MARGIN below the model's calibration center,
# before fusion. The margin is deliberately gentle (0.10): for bge-m3
# (center 0.55) that floors at ~0.45, which displays around 8% -- clearly junk,
# nothing a user would want -- while leaving the real signal band untouched.
# Raise VECGREP_COSINE_FLOOR_MARGIN to filter harder, set it high (>=1) to
# disable. (Conservative on purpose: a too-aggressive floor hides weak-but-real
# hits; the calibration + optional rerank already de-emphasize them.)
COSINE_FLOOR_MARGIN = float(os.environ.get("VECGREP_COSINE_FLOOR_MARGIN", "0.10"))

# Stable namespace for chunk IDs. Lets BM25 and Qdrant reference the same
# chunks deterministically — re-indexing a source with the same content
# regenerates the same IDs.
_ID_NAMESPACE = uuid.UUID("3a7d9e5f-0c1b-4a2e-9f4d-abcdef000001")
_chunk_ids = TextScoreCache[str]()

_SECONDS_PER_DAY = 86400.0
# Texts gathered across documents before one prewarm embed call: eight
# 64-text windows, enough to keep two or three overflow hosts busy at once.
_PREWARM_BATCH = 512
# Most document text one index call carries from prewarm to the locked phase.
# Files past it are read again, so a huge backfill does not sit in memory.
_LOADED_DOCS_MAX_CHARS = 32 * 1024 * 1024
_EXPLORER_CACHE_MAX_ENTRIES = 16

# Lowest multiplier recency decay may apply (1.0 disables decay's effect,
# 0.0 restores the pre-2026-08 unfloored curve). 0.5 measured best on the
# eval harness: transcript hit@3 82 -> 84, hit@5 86 -> 89, nothing lost
# elsewhere. See _recency_factor and docs/STORAGE_RETRIEVAL_2026-08.md.
DECAY_FLOOR = float(os.environ.get("VECGREP_DECAY_FLOOR", "0.5"))


def _bm25_fusion_weight(corpus: Corpus | None) -> float:
    """The corpus's pinned BM25 fusion weight, else the install default."""
    w = getattr(corpus, "bm25_weight", None) if corpus is not None else None
    return float(w) if w is not None else BM25_WEIGHT


def _recency_factor(doc_ts: float | None, half_life_days: float | None, now: float) -> float:
    """Multiplier in (0, 1] applied to a hit's fused score for recency decay.

    `0.5 ** (age_days / half_life)`: a chunk one half-life old scores as if
    half as relevant, two half-lives as a quarter, etc. Returns 1.0 (no decay)
    when the corpus has no half-life configured or the chunk has no timestamp —
    so undated content is never penalized, only de-prioritized relative to
    dated-and-fresh content. Future-dated chunks (clock skew) clamp to 1.0.
    """
    if not half_life_days or half_life_days <= 0 or doc_ts is None:
        return 1.0
    age_days = max(0.0, (now - doc_ts) / _SECONDS_PER_DAY)
    # DECAY_FLOOR caps how far age alone can push a hit down. Unfloored, a
    # 100-day-old chunk on a 45-day half-life scores at 0.21x, so an EXACT
    # match on an old fact loses to a vague match on a recent one — measured
    # 2026-08-17: a Chinese-language query whose only correct transcript was
    # 100 days old ranked #1 on vector-only and dropped out of the top 10 the
    # moment decay was applied. Recency should break ties, not veto relevance.
    return max(DECAY_FLOOR, 0.5 ** (age_days / half_life_days))


@dataclass
class SearchResult:
    score: float
    similarity_pct: float
    chunk: str
    chunk_start: int
    chunk_end: int
    context_before: str
    context_after: str
    source_id: str
    corpus: str
    metadata: dict
    # Deterministic chunk id (uuid5 of corpus|source_id|chunk_index). Used by
    # the /api/chunk endpoint to fetch expanded context on demand.
    chunk_id: str
    # Which retrievers placed this result. "vector", "bm25", or both.
    matched_by: list[str]
    # The source document's own date (epoch seconds), when ingestion could
    # extract one. Drives the stub tier's timestamp column, date filters, and
    # timeline ordering. None for undated sources.
    doc_timestamp: float | None = None
    # Precise source anchors: 1-based inclusive line range of the chunk in
    # its source document, so a caller can cite/re-open the exact region.
    # None when the source text wasn't available at conversion time.
    line_start: int | None = None
    line_end: int | None = None
    # Per-retriever score breakdown — populated when --explain is on.
    # Empty dict otherwise. Keys: vector_cosine, vector_rank, bm25_score,
    # bm25_rank, rrf, rerank_score (when reranked).
    explain: dict = field(default_factory=dict)
    # Deployment-defined origin stamp (source_labels.json glob map) — e.g.
    # which agent/host owns the channel a chat transcript came from. The
    # inline display names frozen into archived text drift; this doesn't.
    source_label: str | None = None
    # Lazily computed text features for near-duplicate detection; see
    # assembly.py. Excluded from __init__, repr and equality.
    _asm_norm: str | None = field(default=None, init=False, repr=False, compare=False)
    _asm_digest: bytes | None = field(default=None, init=False, repr=False, compare=False)
    _asm_words: list[str] | None = field(default=None, init=False, repr=False, compare=False)
    _asm_shingles: frozenset[str] | None = field(
        default=None, init=False, repr=False, compare=False)
    _asm_word_counts: dict[str, int] | None = field(
        default=None, init=False, repr=False, compare=False)
    _asm_char_counts: dict[str, int] | None = field(
        default=None, init=False, repr=False, compare=False)

    @property
    def anchor(self) -> str:
        """Compact citation: 'source_id#L<start>-L<end>' (or just #L<start>
        for one-line chunks; bare source_id when lines are unknown)."""
        if self.line_start is None:
            return self.source_id
        if self.line_end and self.line_end != self.line_start:
            return f"{self.source_id}#L{self.line_start}-L{self.line_end}"
        return f"{self.source_id}#L{self.line_start}"

    @property
    def relevance_pct(self) -> float:
        """The going-forward name for the calibrated display percent.
        `similarity_pct` remains as a compatibility alias of the same value."""
        return self.similarity_pct

    @property
    def relevance_label(self) -> str:
        """Qualitative bucket so callers don't have to interpret percentages:
        exact >= 95, strong >= 75, related >= 40, else weak.

        A hit the dense channel never corroborated is "lexical-only" instead
        of a confidence bucket. Its percentage is rank-relative within one
        corpus (see BM25_DISPLAY_FLOOR/TOP), so the top lexical hit stays below 40
        whether its absolute BM25 score is 7.5 or 0.067 — a bucket derived
        from that number reads as semantic confidence it does not have.
        """
        if "bm25" in self.matched_by and "vector" not in self.matched_by:
            return "lexical-only"
        pct = self.similarity_pct
        if pct >= 95.0:
            return "exact"
        if pct >= 75.0:
            return "strong"
        if pct >= RELEVANCE_RELATED_PCT:
            return "related"
        return "weak"


_coverage_scores = TextScoreCache[tuple[int, int, float]]()
_proximity_scores = TextScoreCache[float]()


class VecgrepService:
    def __init__(
        self,
        settings: Settings | None = None,
        ephemeral: bool = False,
        embed_cache_read_only: bool = False,
        recover_pending: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.ephemeral = ephemeral
        self.locks = CorpusLocks(
            None if ephemeral else self.settings.home / "locks"
        )
        self.registry = CorpusRegistry(
            self.settings.corpora_file,
            locks=self.locks,
            in_memory=ephemeral,
        )
        self.store = QdrantStore(
            None if ephemeral else self.settings.qdrant_path,
            url=None if ephemeral else self.settings.qdrant_url,
        )
        # SQLite keeps large lexical indexes on disk; pickle remains the
        # default for compatibility and uses the resident-byte budget.
        self.bm25 = _bm25_store(
            None if ephemeral else self.settings.home / "bm25",
            self.settings.bm25_backend,
        )
        self.explorer_store = ExplorerStore(
            None if ephemeral else self.settings.home / "explorer.db"
        )
        self.mutations = MutationJournal(
            None if ephemeral else self.settings.home / "mutations"
        )
        self._backend_cache: dict[str, EmbedBackend] = {}
        # A previous successful index can verify the last unlink in an
        # otherwise empty directory. After restart (or eviction), require a
        # surviving registered sibling instead. Never learn from an empty scan.
        self._indexed_dirs: dict[str, OrderedDict[Path, tuple[int, int]]] = {}
        self._backend_cache_lock = threading.RLock()
        self._search_runtime_instance: _SearchRuntime | None = None
        # Source-level explorer catalogs live in a compact, disposable SQLite
        # sidecar. Cache their rendered tree by corpus generation; canonical
        # search data remains Qdrant + BM25.
        self._explorer_cache: OrderedDict[
            str, tuple[CatalogGeneration, dict[bool, tuple[ExplorerCatalog, float | None]]]
        ] = OrderedDict()
        self._explorer_cache_lock = threading.Lock()
        # Embedding cache lives on disk except in ephemeral mode. Wrapping
        # is opt-in per backend in _backend_for() so tests / mocks can
        # bypass it by sticking a backend directly into _backend_cache.
        cache_db = self.settings.home / "embed_cache.db"
        self._embed_cache: EmbedCache | None = (
            None if (ephemeral or (embed_cache_read_only and not cache_db.exists()))
            else EmbedCache(
                cache_db,
                read_only=embed_cache_read_only,
                max_rows=self.settings.embed_cache_max_rows,
            )
        )
        if recover_pending:
            self.recover_pending_mutations()

    def close(self) -> None:
        """Flush and close caches, derived stores, backends, and the vector client."""
        with self._backend_cache_lock:
            backends = list(self._backend_cache.values())
            self._backend_cache.clear()
        seen_backends: set[int] = set()
        for backend in backends:
            if id(backend) in seen_backends:
                continue
            seen_backends.add(id(backend))
            closer = getattr(backend, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:  # noqa: BLE001 -- best-effort resource cleanup
                    logger.warning("embed backend close failed: %s", exc)
        if self._embed_cache is not None:
            cache = self._embed_cache
            self._embed_cache = None
            try:
                cache.close()
            except Exception as exc:  # noqa: BLE001 -- best-effort resource cleanup
                logger.warning("embed cache close failed: %s", exc)
        try:
            self.explorer_store.close()
        except Exception as exc:  # noqa: BLE001 -- best-effort resource cleanup
            logger.warning("explorer store close failed: %s", exc)
        close_bm25 = getattr(self.bm25, "close_all", None)
        if callable(close_bm25):
            try:
                close_bm25()
            except Exception as exc:  # noqa: BLE001 -- best-effort resource cleanup
                logger.warning("bm25 close_all failed: %s", exc)
        client = getattr(self.store, "client", None)
        close_client = getattr(client, "close", None)
        if callable(close_client):
            try:
                close_client()
            except Exception as exc:  # noqa: BLE001 -- best-effort resource cleanup
                logger.warning("qdrant client close failed: %s", exc)

    # ----- mutation recovery --------------------------------------------------
    def recover_pending_mutations(self) -> list[str]:
        """Repair incomplete corpus commits left by a dead writer.

        Admission is reacquired per corpus. If the journal belongs to a live
        writer this waits; once that writer commits the record disappears and
        there is nothing to recover.

        Also reconciles any corpus whose deferred corpora.json flush was
        interrupted (see CorpusRegistry.deferred_saves) and rebuilds any BM25
        sidecar left `.dirty` by a bulk index that died before its single
        deferred persist (see BM25Store.bulk): qdrant is canonical, so both
        derivatives are regenerated from it.
        """
        recovered: list[str] = []
        for corpus_name in self.mutations.pending_corpora():
            with self.locks.write(corpus_name):
                if self._recover_corpus_locked(corpus_name):
                    recovered.append(corpus_name)
        for corpus_name in self.registry.dirty_corpora():
            with self.locks.write(corpus_name):
                if (
                    not self.registry.is_dirty(corpus_name)
                    or self.registry.is_deferred(corpus_name)
                ):
                    continue    # the live writer finished while we waited
                if self._recover_corpus_locked(corpus_name) and corpus_name not in recovered:
                    recovered.append(corpus_name)
        for corpus_name in self.bm25.dirty_corpora():
            with self.locks.write(corpus_name):
                if not self.bm25.dirty_corpora().count(corpus_name):
                    continue    # the live writer finished while we waited
                if self.registry.has(corpus_name):
                    self._rebuild_bm25_from_store(self.registry.get(corpus_name))
                else:
                    self.bm25.drop(corpus_name)
                self.bm25.clear_dirty(corpus_name)
                if corpus_name not in recovered:
                    recovered.append(corpus_name)
        return recovered

    def rebuild_bm25(self, corpus_name: str) -> int:
        """Regenerate one corpus's BM25 sidecar from qdrant under the corpus
        write lock. Needed after a tokenizer change (the sidecar stores
        pre-tokenized documents) or whenever the sidecar is suspect. Returns
        the point count rebuilt."""
        with self.locks.write(corpus_name):
            self._recover_corpus_locked(corpus_name)
            corpus = self.registry.get(corpus_name)
            self._rebuild_bm25_from_store(corpus)
            return self.bm25.count(corpus_name)

    def _rebuild_bm25_from_store(self, corpus: Corpus) -> None:
        """Regenerate one corpus's BM25 sidecar from qdrant, the canonical
        payload store. Raises if the point count read back differs."""
        with self.locks.write(corpus.name):
            collection = _collection_for(corpus.name)
            expected = self.store.count(collection)

            def records():
                for point_id, payload in self.store.iter_payloads(
                    collection,
                    exclude_payload_fields={"source_text"},
                ):
                    text = payload.get("text")
                    if not isinstance(text, str):
                        raise RuntimeError(  # noqa: TRY004 -- Malformed persisted chunk data retains the RuntimeError contract.
                            f"cannot rebuild BM25 for {corpus.name}: {point_id} has no chunk text"
                        )
                    # Qdrant is the canonical source payload store. The scroll
                    # omits source_text, which would otherwise repeat the same
                    # large transcript once per chunk in both RAM and the pickle.
                    # Index what ingest indexed: a code chunk's search_text carries
                    # its qualified name, which the display text does not.
                    yield point_id, payload.get("search_text") or text, payload

            rebuilt = self.bm25.replace(corpus.name, records())
            if rebuilt != expected:
                self.bm25.drop(corpus.name)
                raise RuntimeError(
                    f"BM25 rebuild for {corpus.name} read {rebuilt} points; expected {expected}"
                )
            self._drop_explorer_catalog(corpus.name)

    def _has_pending_recovery(self, corpus_name: str) -> bool:
        return (
            self.mutations.has(corpus_name)
            or (
                self.registry.is_dirty(corpus_name)
                and not self.registry.is_deferred(corpus_name)
            )
            or (
                corpus_name in self.bm25.dirty_corpora()
                and corpus_name not in getattr(self.bm25, "_bulk", ())
            )
        )

    def _recover_if_pending(
        self, corpus_name: str, *, timeout: float | None = None
    ) -> None:
        if not self._has_pending_recovery(corpus_name):
            return
        with self.locks.write(corpus_name, timeout=timeout):
            self._recover_corpus_locked(corpus_name)

    def _sync_corpus_from_store_locked(
        self, corpus: Corpus, *, rebuild_bm25: bool = True
    ) -> None:
        corpus_name = corpus.name
        collection = _collection_for(corpus_name)
        sources: list[str] = []
        seen_sources: set[str] = set()
        source_hashes: dict[str, str] = {}
        chunk_count = 0

        def _recovery_records():
            nonlocal chunk_count
            for point_id, payload in self.store.iter_payloads(collection):
                text = payload.get("text")
                if not isinstance(text, str):
                    raise CorpusError(
                        f"cannot recover {corpus_name}: {point_id} has no chunk text"
                    )
                sid = payload.get("source_id")
                if isinstance(sid, str):
                    # Dedup the source list on its own. Gating it on the hash
                    # (as this used to) appends a source once per chunk whenever
                    # the hash can't be taken — which is now every non-carrier
                    # chunk, since only chunk 0 holds the document.
                    if sid not in seen_sources:
                        seen_sources.add(sid)
                        sources.append(sid)
                    source_text = payload.get("source_text")
                    if isinstance(source_text, str) and source_text and sid not in source_hashes:
                        source_hashes[sid] = hashlib.sha256(
                            source_text.encode("utf-8")
                        ).hexdigest()
                compact_payload = (
                    {k: v for k, v in payload.items() if k != "source_text"}
                    if "source_text" in payload
                    else dict(payload)
                )
                chunk_count += 1
                # Same document ingest indexed: search_text when the chunk has one.
                yield point_id, payload.get("search_text") or text, compact_payload

        if rebuild_bm25:
            self.bm25.replace(corpus_name, _recovery_records())
        else:
            for _ in _recovery_records():
                pass
            if (
                (chunk_count > 0 and (not self.bm25.exists(corpus_name) or self.bm25.count(corpus_name) != chunk_count))
                or (chunk_count == 0 and self.bm25.exists(corpus_name) and self.bm25.count(corpus_name) != 0)
            ):
                self._rebuild_bm25_from_store(corpus)
        # The catalog is derived. Invalidate it here and let the next Browse
        # request backfill from the freshly recovered BM25 sidecar.
        self._drop_explorer_catalog(corpus_name)
        corpus.sources = sources
        corpus.source_hashes = source_hashes
        corpus.doc_count = len(sources)
        corpus.chunk_count = chunk_count
        corpus.updated_at = time.time()
        self.registry.upsert(corpus)

    def _recover_corpus_locked(self, corpus_name: str) -> bool:
        record = self.mutations.read(corpus_name)
        collection = _collection_for(corpus_name)
        if record is None:
            if self.registry.is_deferred(corpus_name):
                return False
            dirty_meta = self.registry.read_dirty(corpus_name)
            bm25_is_dirty = (
                corpus_name in self.bm25.dirty_corpora()
                and corpus_name not in getattr(self.bm25, "_bulk", ())
            )
            if dirty_meta is None:
                if not bm25_is_dirty:
                    return False
                if self.registry.has(corpus_name):
                    self._rebuild_bm25_from_store(self.registry.get(corpus_name))
                else:
                    self.bm25.drop(corpus_name)
                self.bm25.clear_dirty(corpus_name)
                return True
            live_count = self.store.count(collection)
            if live_count == 0 and not self.registry.has(corpus_name):
                self.store.drop_collection(collection)
                self.bm25.drop(corpus_name)
                self.bm25.clear_dirty(corpus_name)
                self._drop_explorer_catalog(corpus_name)
                self.registry.clear_dirty(corpus_name)
                return True
            known_fields = {f.name for f in fields(Corpus)}
            corpus = (
                self.registry.get(corpus_name, include_sources=False)
                if self.registry.has(corpus_name)
                else Corpus(**{k: v for k, v in dirty_meta.items() if k in known_fields})
            )
            bm25_is_dirty = corpus_name in self.bm25.dirty_corpora()
            need_bm25 = (
                bm25_is_dirty
                or (live_count > 0 and (not self.bm25.exists(corpus_name) or self.bm25.count(corpus_name) != live_count))
                or (live_count == 0 and self.bm25.exists(corpus_name) and self.bm25.count(corpus_name) != 0)
            )
            self._sync_corpus_from_store_locked(corpus, rebuild_bm25=need_bm25)
            if bm25_is_dirty:
                self.bm25.clear_dirty(corpus_name)
            self.registry.clear_dirty(corpus_name)
            return True

        operation = record.get("operation")
        phase = record.get("phase")

        if operation == "promote_corpus":
            self._promote_corpus(record)
            return True

        if operation == "delete_corpus":
            self.store.drop_collection(collection)
            self.bm25.drop(corpus_name)
            self.bm25.clear_dirty(corpus_name)
            self._drop_explorer_catalog(corpus_name)
            if self.registry.has(corpus_name):
                self.registry.delete(corpus_name)
            self.registry.clear_dirty(corpus_name)
            self.mutations.finish(corpus_name)
            return True

        if operation not in {"index_source", "delete_source"}:
            raise CorpusError(
                f"unknown pending mutation {operation!r} for {corpus_name}"
            )

        before_data = record.get("corpus_before")
        target_data = record.get("corpus_target")
        source_id = str(record.get("source_id") or "")

        if operation == "index_source" and phase == "prepared":
            # Qdrant may have accepted zero, some, or all batches before the
            # writer died. Restore the exact old point set, then rebuild both
            # derivatives from that canonical state.
            metadata = before_data
            old_points = list(record.get("old_points") or [])
            if old_points and metadata:
                self.store.ensure_collection(
                    collection, int(metadata["dim"]),
                    datatype=str(metadata.get("datatype") or "float32"),
                    quantization=metadata.get("quantization"),
                )
            if record.get("restore_mode") == "delta":
                added_ids = [str(cid) for cid in (record.get("added_ids") or [])]
                if added_ids:
                    self.store.delete_points(collection, added_ids)
                if old_points:
                    self.store.upsert(
                        collection,
                        [str(r["id"]) for r in old_points],
                        [list(r["vector"]) for r in old_points],
                        [dict(r["payload"]) for r in old_points],
                    )
                for patch in record.get("payload_patches") or []:
                    patch_ids = [str(cid) for cid in (patch.get("ids") or [])]
                    if patch_ids:
                        self.store.patch_payload(
                            collection,
                            patch_ids,
                            has_doc_timestamp=bool(patch.get("has_doc_timestamp")),
                            doc_timestamp=patch.get("old_doc_timestamp"),
                            metadata=patch.get("old_metadata") or None,
                        )
            else:
                self.store.restore_source(collection, source_id, old_points)
        elif operation == "delete_source":
            # A persisted delete intent is always completed. The source file
            # is outside vecgrep's authority and may already be gone.
            self.store.delete_by_source(collection, source_id)
            metadata = target_data or before_data
        else:
            # Qdrant finished before the phase marker landed. Complete BM25 +
            # registry from Qdrant; both operations are deterministic.
            metadata = target_data or before_data

        live_count = self.store.count(collection)
        if metadata is None and live_count == 0:
            self.store.drop_collection(collection)
            self.bm25.drop(corpus_name)
            self.bm25.clear_dirty(corpus_name)
            self._drop_explorer_catalog(corpus_name)
            if self.registry.has(corpus_name):
                self.registry.delete(corpus_name)
            self.registry.clear_dirty(corpus_name)
            self.mutations.finish(corpus_name)
            return True
        if metadata is None:
            raise CorpusError(
                f"cannot recover {corpus_name}: live points have no corpus metadata"
            )

        corpus = Corpus(**metadata)
        self._sync_corpus_from_store_locked(corpus, rebuild_bm25=True)
        self.bm25.clear_dirty(corpus_name)
        self.registry.clear_dirty(corpus_name)
        self.mutations.finish(corpus_name)
        return True

    # ----- backend resolution ---------------------------------------------------
    def _backend_for(self, corpus: Corpus | None) -> EmbedBackend:
        prefer = corpus.embed_backend if corpus else None
        # Resolve to the corpus's OWN pinned model, not the global env model.
        # This is what lets one running service query corpora embedded with
        # different models — each gets its own backend, keyed by (backend,model).
        model = corpus.embed_model if corpus else None
        cache_key = f"{prefer}:{model}" if (prefer and model) else (prefer or "auto")
        with self._backend_cache_lock:
            if cache_key not in self._backend_cache:
                # Reuse an already-resolved 'auto' backend if it happens to
                # match the corpus's pinned backend AND model — avoids a
                # redundant live resolve (and lets tests inject one mock).
                auto = self._backend_cache.get("auto")
                if (
                    auto is not None
                    and auto.name == prefer
                    and (model is None or auto.model == model)
                ):
                    self._backend_cache[cache_key] = auto
                else:
                    raw = get_embed_backend(self.settings, prefer=prefer, model=model)
                    self._backend_cache[cache_key] = (
                        CachedBackend(raw, self._embed_cache)
                        if self._embed_cache
                        else raw
                    )
            backend = self._backend_cache[cache_key]
        # Dim is the only hard invariant left: a model mismatch can't happen now
        # (we resolved by the corpus's model), but a dim mismatch would mean the
        # stored vectors are incompatible — recreate is the only fix.
        if corpus and backend.dim != corpus.dim:
            raise EmbedBackendError(
                f"Corpus '{corpus.name}' has dim={corpus.dim} but backend "
                f"{backend.name}/{backend.model} produces dim={backend.dim}. "
                "Recreate the corpus."
            )
        return backend

    def _cache_key_for(self, corpus: Corpus | None) -> str:
        prefer = corpus.embed_backend if corpus else None
        model = corpus.embed_model if corpus else None
        return f"{prefer}:{model}" if (prefer and model) else (prefer or "auto")

    def _search_runtime(self) -> _SearchRuntime:
        runtime = self._search_runtime_instance
        if runtime is None:
            runtime = _search_runtime_for(self.settings)
            self._search_runtime_instance = runtime
        return runtime

    def _embed_query_singleflight(self, corpus: Corpus, query: str) -> list[float]:
        return self._search_runtime().query_vector(self, corpus, query)

    def _embed_query_with_failover(self, corpus: Corpus | None, query: str) -> list[float]:
        """Embed a query, recovering from a backend that died mid-session.

        The resolved backend is cached for the life of the service. If its
        embedder dies (the primary Ollama goes down while we're running), the
        cached object keeps raising. Catch that once, EVICT the stale cache
        entry, and re-resolve via get_embed_backend — which re-runs the
        primary→fallback probe, so a downed primary transparently fails over to
        the secondary Ollama without a service restart. One retry only (a dead
        re-resolve re-raises rather than looping)."""
        backend = self._backend_for(corpus)
        try:
            return backend.embed_one(query)
        except EmbedBackendError:
            # Drop the dead backend so _backend_for re-resolves from scratch
            # (re-probing primary→fallback). Clearing 'auto' too forces a true
            # re-resolve rather than reusing the same dead object.
            key = self._cache_key_for(corpus)
            evicted = False
            still_referenced = False
            with self._backend_cache_lock:
                # Do not evict a healthy replacement another request resolved
                # after this request captured its now-stale backend reference.
                if self._backend_cache.get(key) is backend:
                    self._backend_cache.pop(key, None)
                    evicted = True
                if self._backend_cache.get("auto") is backend:
                    self._backend_cache.pop("auto", None)
                    evicted = True
                if evicted:
                    still_referenced = any(b is backend for b in self._backend_cache.values())
            if evicted and not still_referenced:
                closer = getattr(backend, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:  # noqa: BLE001, S110 -- best-effort resource cleanup
                        pass
            backend = self._backend_for(corpus)
            return backend.embed_one(query)

    # ----- chunkers -------------------------------------------------------------
    @staticmethod
    def chunker(name: str) -> Chunker:
        if name not in CHUNKERS:
            raise CorpusError(f"Unknown chunker: {name}")
        return CHUNKERS[name]()

    # ----- indexing -------------------------------------------------------------
    def _prewarm_index_embeddings(
        self,
        source: str,
        corpus_name: str,
        chunker_name: str,
        *,
        include: str | None = None,
        refresh: bool = False,
        loaded: _LoadedDocs | None = None,
    ) -> tuple[dict[tuple[str, str], list[Chunk]], dict[tuple[str, str], list[float]]]:
        """Warm EmbedCache for dirty chunks outside the corpus write lock so slow
        network/GPU embedding never blocks concurrent search readers.

        `refresh` also warms documents whose content hash is unchanged: their
        chunk contexts may have changed, and that changes the embedded text.
        `loaded` collects the documents read here for the locked phase."""
        prewarmed_chunks: dict[tuple[str, str], list[Chunk]] = {}
        prewarmed_vectors: dict[tuple[str, str], list[float]] = {}
        if self.ephemeral or self._embed_cache is None:
            return prewarmed_chunks, prewarmed_vectors
        try:
            corpus = (
                self.registry.get(corpus_name)
                if self.registry.has(corpus_name)
                else None
            )
            if corpus is not None and corpus.chunker != chunker_name:
                return prewarmed_chunks, prewarmed_vectors
            backend = self._backend_for(corpus)
            if not isinstance(backend, CachedBackend) or getattr(backend, "bypass", False):
                return prewarmed_chunks, prewarmed_vectors
            is_dir = (
                not source.startswith(("http://", "https://"))
                and Path(source).is_dir()
            )
            adapter = None if is_dir else detect_adapter(source)()
            chunker = self.chunker(chunker_name)
            context_store = (contextualize.ContextStore.default()
                             if corpus_name in contextualize.enabled_corpora() else None)
            docs = _expand(
                source,
                adapter,
                include=include,
                exclude_dir=self.registry.sources_dir,
                collect=loaded,
            )
            recorded_hashes = corpus.source_hashes if corpus is not None else {}
            max_rows = getattr(self._embed_cache, "_max_rows", 0)
            # Texts from several documents share one embed call, so a backlog
            # of small files still reaches the backend as multi-window batches
            # that the overflow pool can spread across its hosts.
            pending: list[str] = []

            def flush() -> None:
                if pending:
                    vecs = backend.embed(pending)
                    ident = backend.identity
                    for t, v in zip(pending, vecs):
                        if v and any(v):
                            prewarmed_vectors[(ident, EmbedCache._sha(t))] = v
                    pending.clear()

            for doc in docs:
                doc_hash = hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
                if not refresh and recorded_hashes.get(doc.source_id) == doc_hash:
                    continue
                chunk_doc = getattr(chunker, "chunk_doc", None)
                chunks: list[Chunk] = (
                    cast(list[Chunk], chunk_doc(doc))
                    if callable(chunk_doc)
                    else chunker.chunk(doc.text)
                )
                if not chunks:
                    continue
                if context_store is None:
                    prewarmed_chunks[(doc.source_id, doc_hash)] = chunks
                else:
                    contextualize.apply(context_store, corpus_name, chunker_name, doc, chunks,
                                        enqueue=False)
                texts = [c.search_text or c.text for c in chunks if (c.search_text or c.text)]
                if texts and (max_rows <= 0 or len(texts) <= max_rows):
                    if max_rows > 0 and len(pending) + len(texts) > max_rows:
                        flush()
                    pending.extend(texts)
                    if len(pending) >= _PREWARM_BATCH:
                        flush()
            flush()
        except Exception:  # noqa: BLE001 -- Prewarm is best-effort; canonical errors surface inside _index_locked.
            if loaded is not None:
                loaded.clear()
            return {}, {}
        return prewarmed_chunks, prewarmed_vectors

    @contextlib.contextmanager
    def _index_admission(self, corpus_name: str, what: str) -> Iterator[None]:
        """The corpus write lock for an index call, with a log line when the
        call keeps searches waiting."""
        with self.locks.write(corpus_name):
            admitted = time.monotonic()
            try:
                yield
            finally:
                held = time.monotonic() - admitted
                if held >= SLOW_WRITE_HOLD_S:
                    logger.warning(
                        "%s held the %s write lock for %.1fs", what, corpus_name, held
                    )

    def index(
        self,
        source: str,
        corpus_name: str,
        chunker_name: str = "sentence_window",
        force: bool = False,
        include: str | None = None,
        refresh: bool = False,
        **kwargs,
    ) -> tuple[int, int, int]:
        """Serialize one corpus mutation across every process and surface.

        `refresh` reprocesses a source whose content is unchanged, as `force`
        does, but embeds only the chunks whose embedded text changed and does
        that before taking the write lock. It is what a context reindex needs:
        searches on the corpus keep answering while the model runs.
        """
        prewarmed_chunks: dict[tuple[str, str], list[Chunk]] = {}
        prewarmed_vectors: dict[tuple[str, str], list[float]] = {}
        loaded = _LoadedDocs()
        visual_key = kwargs.get("visual_key")
        allow_internal = bool(kwargs.get("_allow_internal", False))
        if corpus_name == EPHEMERAL_NAME:
            if not self.ephemeral:
                raise CorpusError("Use --ephemeral to write to the ephemeral corpus.")
        elif allow_internal:
            self.registry.validate_name(corpus_name)
        else:
            self.registry.validate_user_name(corpus_name)
        if (
            visual_key is None
            and not force
            and not kwargs.get("bypass_embed_cache")
            and kwargs.get("resume_source_counts") is None
        ):
            prewarmed_chunks, prewarmed_vectors = self._prewarm_index_embeddings(
                source,
                corpus_name,
                chunker_name,
                include=include,
                refresh=refresh,
                loaded=loaded,
            )
        with self._index_admission(corpus_name, "index"):
            self._recover_corpus_locked(corpus_name)
            visual_key = kwargs.pop("visual_key", None)
            if visual_key is not None:
                from .ingestion.visual_queue import VisualQueue
                queue = VisualQueue(self.settings.home / "visual" / "queue.db")
                if not queue.allows_delivery(source, corpus_name, visual_key):
                    raise CorpusError("Visual delivery was cancelled or its source changed")
            return self._index_locked(
                source,
                corpus_name,
                chunker_name,
                force,
                include,
                prune_directory=True,
                refresh=refresh,
                prewarmed_chunks=prewarmed_chunks,
                prewarmed_vectors=prewarmed_vectors,
                loaded=loaded,
                **kwargs,
            )

    def index_many(
        self,
        sources: list[str],
        corpus_name: str,
        chunker_name: str = "sentence_window",
        force: bool = False,
        include: str | None = None,
        failed: list[str] | None = None,
        refresh: bool = False,
    ) -> tuple[int, int, int]:
        """Index multiple local sources in one corpus under a single deferred
        corpora.json flush, avoiding O(N) full-registry rewrites during backfill.

        Everything that can be embedded ahead of the write lock is: see `index`
        for `refresh`. The lock is held across sources, and given up between
        two of them when a search is waiting for the corpus."""
        cleaned = [s for s in sources if s and s.strip()]
        if not cleaned:
            return 0, 0, 0
        prewarmed_chunks: dict[tuple[str, str], list[Chunk]] = {}
        prewarmed_vectors: dict[tuple[str, str], list[float]] = {}
        loaded = _LoadedDocs()
        if not force:
            for src in cleaned:
                pc, pv = self._prewarm_index_embeddings(
                    src,
                    corpus_name,
                    chunker_name,
                    include=include,
                    refresh=refresh,
                    loaded=loaded,
                )
                prewarmed_chunks.update(pc)
                prewarmed_vectors.update(pv)
        total_docs = 0
        total_chunks = 0
        total_skipped = 0
        remaining = list(cleaned)
        while remaining:
            with self._index_admission(corpus_name, f"index of {len(remaining)} sources"):
                self._recover_corpus_locked(corpus_name)
                with self.registry.deferred_saves(corpus_name):
                    indexed_here = 0
                    while remaining:
                        # A queued search gets the corpus between sources: the
                        # registry is saved, the lock released, and the batch
                        # takes it again for what is left.
                        if indexed_here and self.locks.readers_waiting(corpus_name):
                            break
                        indexed_here += 1
                        src = remaining.pop(0)
                        src_failed: list[str] = []
                        try:
                            docs, chunks, skipped = self._index_locked(
                                src,
                                corpus_name,
                                chunker_name,
                                force,
                                include,
                                failed=src_failed,
                                refresh=refresh,
                                prewarmed_chunks=prewarmed_chunks,
                                prewarmed_vectors=prewarmed_vectors,
                                loaded=loaded,
                            )
                        except (AdapterError, CorpusError) as exc:
                            if failed is not None:
                                failed.append(f"{src}: {exc}")
                            continue
                        total_docs += docs
                        total_chunks += chunks
                        total_skipped += skipped
                        if failed is not None and src_failed:
                            failed.extend(src_failed)
        return total_docs, total_chunks, total_skipped

    def _other_spellings(self, corpus: Corpus, path: str) -> list[str]:
        """Registered sources, other than `path` itself, naming the file at `path`.

        Adapters register a file under its resolved path at index time. A
        directory that later became a symlink (a home moved to another disk
        and linked back) leaves older entries under the pre-move spelling,
        while new index calls register the resolved one. Only same-named
        entries are resolved, so the check costs one string comparison per
        registered source plus a resolve for the few candidates.
        """
        real = str(Path(path).resolve())
        name = os.path.basename(real)
        return [
            sid for sid in corpus.sources
            if sid != real
            and "://" not in sid
            and os.path.basename(sid) == name
            and str(Path(sid).resolve()) == real
        ]

    def _retire_other_spellings(self, source: str, corpus_name: str) -> None:
        """Keep one registry entry per file after indexing a single file.

        Without this, re-indexing a file registered under an older spelling
        adds a second entry and both versions are served. The older entries go
        only once the file's resolved entry exists, so a failed or skipped
        index never leaves the file unindexed.
        """
        if source.startswith(("http://", "https://")) or not Path(source).is_file():
            return
        if not self.registry.has(corpus_name):
            return
        corpus = self.registry.get(corpus_name)
        canonical = str(Path(source).resolve())
        if canonical not in corpus.sources:
            return
        for alias in self._other_spellings(corpus, canonical):
            self.delete_source(corpus_name, alias)

    def delete_file(self, corpus_name: str, path: str) -> list[str]:
        """De-index the file at `path` under every spelling registered for it.

        delete_source removes exactly the id it is given. A confirmed delete
        or merge must remove the file's chunks whichever spelling the registry
        uses, or retracted text stays searchable after the file is gone. The
        resolved path is always included so points stored under it are cleared
        even if the registry has drifted. Returns the ids de-indexed.
        """
        with self.locks.write(corpus_name):
            if not self.registry.has(corpus_name):
                return []
            canonical = str(Path(path).resolve())
            ids = [canonical, *self._other_spellings(self.registry.get(corpus_name), canonical)]
            for source_id in ids:
                self.delete_source(corpus_name, source_id)
            return ids

    def _index_locked(
        self,
        source: str,
        corpus_name: str,
        chunker_name: str = "sentence_window",
        force: bool = False,
        include: str | None = None,
        *,
        prune_directory: bool = False,
        bypass_embed_cache: bool | None = None,
        update_bm25: bool = True,
        update_registry: bool = True,
        replace_existing: bool = True,
        resume_source_counts: dict[str, int] | None = None,
        failed: list[str] | None = None,
        refresh: bool = False,
        prewarmed_chunks: dict[tuple[str, str], list[Chunk]] | None = None,
        prewarmed_vectors: dict[tuple[str, str], list[float]] | None = None,
        loaded: _LoadedDocs | None = None,
        _allow_internal: bool = False,
    ) -> tuple[int, int, int]:
        """Index a source into a corpus. Returns (docs, chunks, skipped).

        Incremental: per-document content hashes are persisted in the corpus
        metadata. A second index() call against the same source skips
        embedding when the content hash hasn't changed. Pass force=True to
        re-embed unconditionally (e.g. after a chunker change you want to
        replay). Pass refresh=True to reprocess unchanged content while keeping
        the stored vector of every chunk whose embedded text is the same.

        `include` is an optional filename glob applied when `source` is a
        directory — e.g. `*.md` to index only markdown and skip sibling raws.

        A document the chunker raises on is skipped and logged, and appended
        to `failed` as "<source_id>: <error>" when a list is passed. A list
        rather than a fourth return value, so (docs, chunks, skipped) callers
        keep working.
        """
        if corpus_name == EPHEMERAL_NAME:
            if not self.ephemeral:
                raise CorpusError("Use --ephemeral to write to the ephemeral corpus.")
        elif _allow_internal:
            self.registry.validate_name(corpus_name)
        else:
            self.registry.validate_user_name(corpus_name)

        # Directories don't have a single adapter — they walk and dispatch
        # per-file in _expand. Only resolve an adapter for non-directory sources.
        root = None
        root_id = None
        inventory = _SourceInventory()
        known_dirs = self._indexed_dirs.setdefault(corpus_name, OrderedDict())
        if not source.startswith(("http://", "https://")):
            path = Path(source)
            try:
                info = path.stat()
                if stat.S_ISDIR(info.st_mode):
                    root = path.resolve(strict=True)
                    root_id = (info.st_dev, info.st_ino)
            except (OSError, RuntimeError, ValueError) as exc:
                # Preserve the adapter error for a missing individual source.
                # A formerly indexed directory can still be identified by its
                # registered descendants even when it cannot be resolved.
                if self.registry.has(corpus_name):
                    prefix = str(path.absolute()) + os.sep
                    count = sum(s.startswith(prefix) for s in self.registry.get(corpus_name).sources)
                    if count:
                        return _refuse_index(failed, count, "root_unavailable")
                raise AdapterError(f"Cannot access source: {source}") from exc
        adapter = None if root is not None else detect_adapter(source)()

        # Resolve corpus or create on the fly using current backend.
        is_new_corpus = False
        if self.registry.has(corpus_name):
            corpus = self.registry.get(corpus_name)
            if root is not None:
                inventory = _source_inventory(corpus, known_dirs, root)
                if inventory.reason:
                    return _refuse_index(failed, inventory.refused, inventory.reason)
            if corpus.chunker != chunker_name:
                raise CorpusError(
                    f"Corpus '{corpus_name}' uses chunker '{corpus.chunker}', "
                    f"requested '{chunker_name}'. Stay consistent or recreate the corpus."
                )
        else:
            is_new_corpus = True
            backend = self._backend_for(None)
            corpus = Corpus(
                name=corpus_name,
                embed_backend=backend.name,
                embed_model=backend.model,
                dim=backend.dim,
                chunker=chunker_name,
                created_at=time.time(),
                updated_at=time.time(),
            )
            self.store.ensure_collection(
                _collection_for(corpus_name), corpus.dim,
                datatype=corpus.datatype,
                quantization=corpus.quantization,
            )

        # Incremental updates may only advance a catalog that was complete for
        # the prior corpus generation. On an upgrade, explorer.db starts empty
        # while BM25 already has years of sources; stamping the first changed
        # document complete would hide every untouched source.
        catalog_sync_ok = (
            corpus.doc_count == 0
            and corpus.chunk_count == 0
            and not corpus.sources
        )
        if not catalog_sync_ok:
            try:
                catalog_sync_ok = (
                    self.explorer_store.generation(corpus.name)
                    == self._explorer_generation(corpus)
                )
            except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                logger.warning(
                    "explorer catalog state read failed for %s: %s",
                    corpus_name,
                    exc,
                )

        backend = self._backend_for(corpus)
        chunker = self.chunker(chunker_name)
        context_store = (contextualize.ContextStore.default()
                         if corpus_name in contextualize.enabled_corpora() else None)
        collection = _collection_for(corpus_name)

        # --force should also bust the embedding cache for these texts;
        # otherwise we just re-write identical vectors. The wrapped backend
        # has a `bypass` flag we toggle for the duration of this call.
        prev_bypass = backend.bypass if isinstance(backend, CachedBackend) else None
        use_bypass = force if bypass_embed_cache is None else bypass_embed_cache
        if use_bypass and isinstance(backend, CachedBackend):
            backend.bypass = True

        try:
            total_docs = 0
            total_chunks = 0
            skipped = 0
            try:
                docs = _expand(
                    source, adapter, include=include, exclude_dir=self.registry.sources_dir,
                    inventory=inventory if root is not None else None, failed=failed,
                    reuse=loaded,
                )
            except OSError:
                if root is None:
                    raise
                return _refuse_index(failed, inventory.refused, "incomplete_walk")
            if root is not None and (inventory.reason or _directory_id(Path(source)) != root_id):
                return _refuse_index(failed, inventory.refused, inventory.reason or "root_changed")
            # Take identities before publishing new records. A replacement
            # mount must never serve as proof of its predecessor's absence.
            parents = {_source_path(doc.source_id).parent for doc in docs
                       if os.path.isabs(doc.source_id)}
            identities = {parent: _directory_id(parent) for parent in parents}
            # A multi-source index (a directory) defers the BM25 sidecar write to
            # the end of the batch: persisting per source re-pickled the whole
            # growing index N times (O(N^2) bytes -- see BM25Store.bulk).
            _bulk = contextlib.ExitStack()
            # SQLite must commit before each source intent is retired. Its bulk
            # transaction would otherwise roll back earlier sources after their
            # Qdrant writes and journal removals have already committed.
            if update_bm25 and len(docs) > 1 and not isinstance(self.bm25, BM25SqliteStore):
                _bulk.enter_context(self.bm25.bulk(corpus_name))
            # corpora.json lands once per run, not once per source (see
            # CorpusRegistry.deferred_saves). The journal record per source is the
            # crash boundary; the registry is derived state recovery can rebuild.
            if update_registry and not self.ephemeral:
                _bulk.enter_context(self.registry.deferred_saves(corpus_name))
            with _bulk:
                explorer_pending: list[dict] = []
                corpus_source_set = set(corpus.sources)
                collection_ensured = is_new_corpus
                collection_empty_at_start = is_new_corpus and self.store.count(collection) == 0
                bm25_empty_at_start = (
                    collection_empty_at_start
                    and (not self.bm25.exists(corpus_name) or self.bm25.count(corpus_name) == 0)
                )
                seen_sources_in_run: set[str] = set()
                can_reuse_prewarm_vecs = (
                    bool(prewarmed_vectors)
                    and not use_bypass
                    and isinstance(backend, CachedBackend)
                )
                doc_hashes = [hashlib.sha256(d.text.encode("utf-8")).hexdigest() for d in docs]
                # One unfiltered iter_payloads() pass replaces M full-collection
                # source_payloads() scans on local Qdrant (O(N) vs O(M*N)).
                prefetched_payloads: dict[str, list[dict]] | None = None
                if (
                    replace_existing and not force and not collection_empty_at_start
                    and resume_source_counts is None
                    and self.settings.qdrant_url is None
                    and getattr(self.store, "_url", None) is None
                    and hasattr(self.store, "iter_payloads")
                    and hasattr(self.store, "source_payloads")
                    and hasattr(self.store, "get_records")
                ):
                    dirty_sids = {
                        d.source_id for d, h in zip(docs, doc_hashes)
                        if refresh or corpus.source_hashes.get(d.source_id) != h
                    }
                    if len(dirty_sids) >= 2:
                        prefetched_payloads = {sid: [] for sid in dirty_sids}
                        for pid, pl in self.store.iter_payloads(
                            collection, exclude_payload_fields={"source_text"}
                        ):
                            sid = pl.get("source_id")
                            if isinstance(sid, str) and sid in prefetched_payloads:
                                prefetched_payloads[sid].append({"id": pid, "payload": pl})
                bm25_is_sqlite = isinstance(self.bm25, BM25SqliteStore)
                for doc, doc_hash in zip(docs, doc_hashes):
                    if doc.metadata.get("visual_state") in {"pending", "running", "done"}:
                        from .ingestion.visual_queue import VisualQueue
                        VisualQueue.default().target(Path(doc.source_id), corpus_name, chunker_name)
                    matches_recorded_source = corpus.source_hashes.get(doc.source_id) == doc_hash
                    # Recovery still needs the chunk count below to verify that a
                    # partially restored source is complete. Ordinary unchanged
                    # sources do not need chunk construction a second time.
                    if (
                        not force
                        and not refresh
                        and resume_source_counts is None
                        and matches_recorded_source
                    ):
                        skipped += 1
                        continue
                    # doc-aware chunkers (code_symbol) see the source path for
                    # language detection; text-only chunkers keep the old contract
                    try:
                        cached_chunks = (
                            prewarmed_chunks.get((doc.source_id, doc_hash))
                            if prewarmed_chunks and context_store is None
                            else None
                        )
                        if cached_chunks is not None:
                            chunks = cached_chunks
                        else:
                            chunk_doc = getattr(chunker, "chunk_doc", None)
                            chunks = (
                                cast(list[Chunk], chunk_doc(doc))
                                if callable(chunk_doc)
                                else chunker.chunk(doc.text)
                            )
                    except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                        # One file the chunker cannot handle must not cost every
                        # file after it. Its previous chunks and recorded hash stay,
                        # so the next run tries it again.
                        reason = f"{type(exc).__name__}: {exc}"
                        logger.warning("chunking failed, source skipped: %s: %s", doc.source_id, reason)
                        if failed is not None:
                            failed.append(f"{doc.source_id}: {reason}")
                        continue
                    if not chunks:
                        continue
                    if context_store is not None:
                        # Stored contexts ride in search_text; chunks without one
                        # are queued for context_worker and indexed plain for now.
                        contextualize.apply(context_store, corpus_name, chunker_name, doc, chunks)

                    if (
                        resume_source_counts is not None
                        and matches_recorded_source
                        and resume_source_counts.get(doc.source_id) == len(chunks)
                    ):
                        # This source already has every deterministic point for the
                        # exact content recorded in the registry. Leave it alone.
                        skipped += 1
                        continue
                    # Normal re-indexing removes a prior version so a source that
                    # shrank cannot leave old tail chunks behind. A partial Qdrant
                    # recovery can skip that scan: point IDs are deterministic for the
                    # same corpus/source/chunk index, so upsert overwrites completed
                    # sources and fills only the missing points.
                    is_fresh_in_empty = (
                        collection_empty_at_start and doc.source_id not in seen_sources_in_run
                    )
                    should_replace = (
                        replace_existing
                        and not is_fresh_in_empty
                        and not (resume_source_counts is not None and matches_recorded_source)
                    )

                    newline_offsets = _newline_offsets(doc.text) if len(chunks) > 1 else None
                    header_spans = _speaker_header_spans(doc.text)
                    ids = [_chunk_id(corpus_name, doc.source_id, c.index) for c in chunks]
                    payloads = [
                        {
                            "corpus": corpus_name,
                            "source_id": doc.source_id,
                            # The full document rides on chunk 0 only — "the carrier".
                            # Duplicating it onto every chunk cost ~8.3 GB across a
                            # 186k-point install and grows as S^2/chunk_size in
                            # document size. Whole-document readers fetch the carrier
                            # in O(1) via _source_text_for; per-chunk context comes
                            # from the precomputed fields below.
                            **({"source_text": doc.text} if c.index == 0 else {}),
                            **_chunk_context_fields(
                                doc.text, c.start, c.end, newline_offsets=newline_offsets
                            ),
                            "chunk_index": c.index,
                            "chunk_start": c.start,
                            "chunk_end": c.end,
                            "text": c.text,
                            # What was embedded and BM25-indexed when it differs from text;
                            # BM25 rebuilds read it back so names stay searchable.
                            **({"search_text": c.search_text} if c.search_text else {}),
                            # Doc metadata + per-chunk enrichment (speakers, bot flag,
                            # content shapes) — powers speaker:/bot:/has: filters.
                            "metadata": {
                                **doc.metadata,
                                **chunk_enrichment(
                                    c.text,
                                    fallback_speaker=_active_speaker_at(
                                        header_spans, c.start
                                    ),
                                ),
                                **(getattr(c, "meta", None) or {}),
                            },
                            # Document's own date (epoch seconds) when discoverable.
                            # Powers optional recency decay at search time. None is fine.
                            "doc_timestamp": doc.timestamp,
                        }
                        for c in chunks
                    ]

                    old_count = 0
                    old_payload_by_id: dict[str, dict] = {}
                    vectors: list[list[float]] = [[] for _ in chunks]
                    dirty_embed_indices: list[int] = []
                    dirty_embed_set: set[int] = set()
                    incremental_update = False
                    qdrant_indices: list[int] = []
                    stale_ids: list[str] = []
                    journal_old_points: list[dict] = []
                    journal_restore_mode: str | None = None
                    journal_added_ids: list[str] = []
                    payload_patches: list[dict[str, Any]] = []

                    # On non-forced updates, diff lightweight payloads (no vectors, no
                    # carrier source_text) and retrieve/journal only the points we will
                    # actually overwrite or delete. Pulling every 1024-d vector of a
                    # 400-3,800 chunk transcript stalled the corpus write lock for seconds.
                    use_delta_probe = (
                        should_replace
                        and not force
                        and hasattr(self.store, "source_payloads")
                        and hasattr(self.store, "get_records")
                    )
                    if use_delta_probe:
                        prefetched = (
                            prefetched_payloads.pop(doc.source_id, None)
                            if prefetched_payloads is not None
                            else None
                        )
                        old_metas = (
                            prefetched
                            if prefetched is not None
                            else self.store.source_payloads(
                                collection, doc.source_id, exclude_fields=("source_text",)
                            )
                        )
                        old_count = len(old_metas)
                        old_payload_by_id = {
                            str(r["id"]): (r.get("payload") or {}) for r in old_metas
                        }
                        if old_payload_by_id:
                            for idx, c in enumerate(chunks):
                                old_pl = old_payload_by_id.get(ids[idx])
                                if old_pl is not None:
                                    embed_text = c.search_text or c.text
                                    old_embed_text = old_pl.get("search_text") or old_pl.get("text", "")
                                    if old_embed_text == embed_text and old_pl.get("text") == c.text:
                                        continue
                                dirty_embed_indices.append(idx)
                            reused_chunks = len(chunks) - len(dirty_embed_indices)
                            dirty_embed_set = set(dirty_embed_indices)
                            incremental_update = reused_chunks > 0
                            if incremental_update:
                                new_id_set = set(ids)
                                stale_ids = [oid for oid in old_payload_by_id if oid not in new_id_set]
                                can_patch = hasattr(self.store, "patch_payload")
                                patch_groups: dict[tuple[Any, ...], dict[str, Any]] = {}
                                for i in range(len(chunks)):
                                    cid = ids[i]
                                    old_pl = old_payload_by_id.get(cid)
                                    if (
                                        i == 0
                                        or "source_text" in payloads[i]
                                        or i in dirty_embed_set
                                        or old_pl is None
                                    ):
                                        qdrant_indices.append(i)
                                        continue
                                    patch_info = (
                                        _compute_metadata_patch(old_pl, payloads[i])
                                        if can_patch
                                        else None
                                    )
                                    if patch_info is None:
                                        if not _chunk_payload_unchanged(old_pl, payloads[i]):
                                            qdrant_indices.append(i)
                                        continue
                                    ts_changed, old_ts, new_ts, old_md, new_md = patch_info
                                    if not ts_changed and not new_md:
                                        continue
                                    gkey = (
                                        ts_changed,
                                        (type(old_ts).__name__, old_ts) if ts_changed else None,
                                        (type(new_ts).__name__, new_ts) if ts_changed else None,
                                        tuple((k, type(v).__name__, v) for k, v in sorted(old_md.items())),
                                        tuple((k, type(v).__name__, v) for k, v in sorted(new_md.items())),
                                    )
                                    group = patch_groups.get(gkey)
                                    if group is None:
                                        group = {
                                            "ids": [],
                                            "has_doc_timestamp": ts_changed,
                                            "old_doc_timestamp": old_ts,
                                            "new_doc_timestamp": new_ts,
                                            "old_metadata": old_md,
                                            "new_metadata": new_md,
                                        }
                                        patch_groups[gkey] = group
                                    group["ids"].append(cid)
                                payload_patches = list(patch_groups.values())
                                upsert_ids = [ids[i] for i in qdrant_indices]
                                mutated_old_ids = list(dict.fromkeys([
                                    *stale_ids,
                                    *(cid for cid in upsert_ids if cid in old_payload_by_id),
                                ]))
                                delta_records = (
                                    self.store.get_records(collection, mutated_old_ids)
                                    if mutated_old_ids
                                    else []
                                )
                                delta_by_id = {str(r["id"]): r for r in delta_records}
                                journal_added_ids = [
                                    cid for cid in dict.fromkeys(upsert_ids)
                                    if cid not in delta_by_id
                                ]
                                for i in qdrant_indices:
                                    if i not in dirty_embed_set:
                                        old_rec = delta_by_id.get(ids[i])
                                        old_vec = old_rec.get("vector") if old_rec is not None else None
                                        if isinstance(old_vec, list) and len(old_vec) == corpus.dim:
                                            vectors[i] = old_vec
                                        else:
                                            dirty_embed_indices.append(i)
                                            dirty_embed_set.add(i)
                                if dirty_embed_indices:
                                    dirty_embed_indices.sort()
                                journal_old_points = delta_records
                                journal_restore_mode = "delta"
                            else:
                                old_records = self.store.source_records(collection, doc.source_id)
                                old_count = len(old_records)
                                journal_old_points = old_records
                                dirty_embed_indices = list(range(len(chunks)))
                                dirty_embed_set = set(dirty_embed_indices)
                        else:
                            dirty_embed_indices = list(range(len(chunks)))
                            dirty_embed_set = set(dirty_embed_indices)
                    else:
                        old_records = (
                            self.store.source_records(collection, doc.source_id)
                            if should_replace
                            else []
                        )
                        old_count = len(old_records)
                        journal_old_points = old_records
                        old_by_id = (
                            {str(r["id"]): r for r in old_records}
                            if old_records and not force
                            else {}
                        )
                        old_payload_by_id = {
                            cid: (r.get("payload") or {}) for cid, r in old_by_id.items()
                        }
                        for idx, c in enumerate(chunks):
                            cid = ids[idx]
                            old_rec = old_by_id.get(cid)
                            if old_rec is not None:
                                old_pl = old_rec.get("payload") or {}
                                old_vec = old_rec.get("vector")
                                embed_text = c.search_text or c.text
                                old_embed_text = old_pl.get("search_text") or old_pl.get("text", "")
                                if (
                                    old_embed_text == embed_text
                                    and old_pl.get("text") == c.text
                                    and isinstance(old_vec, list)
                                    and len(old_vec) == corpus.dim
                                ):
                                    vectors[idx] = old_vec
                                    continue
                            dirty_embed_indices.append(idx)
                        reused_chunks = len(chunks) - len(dirty_embed_indices)
                        dirty_embed_set = set(dirty_embed_indices)
                        incremental_update = bool(old_by_id and reused_chunks > 0)
                        new_id_set = set(ids)
                        stale_ids = [oid for oid in old_by_id if oid not in new_id_set]
                        if incremental_update:
                            qdrant_indices = [
                                i
                                for i in range(len(chunks))
                                if i == 0
                                or "source_text" in payloads[i]
                                or i in dirty_embed_set
                                or not _chunk_payload_unchanged(
                                    old_payload_by_id.get(ids[i]),
                                    payloads[i],
                                )
                            ]

                    if dirty_embed_indices:
                        need_embed_indices: list[int] = []
                        if can_reuse_prewarm_vecs and prewarmed_vectors is not None:
                            ident = backend.identity
                            for i in dirty_embed_indices:
                                t = chunks[i].search_text or chunks[i].text
                                pv = prewarmed_vectors.get((ident, EmbedCache._sha(t)))
                                if pv is not None and len(pv) == corpus.dim:
                                    vectors[i] = pv
                                else:
                                    need_embed_indices.append(i)
                        else:
                            need_embed_indices = dirty_embed_indices
                        if need_embed_indices:
                            dirty_texts = [
                                chunks[i].search_text or chunks[i].text
                                for i in need_embed_indices
                            ]
                            embedded = backend.embed(dirty_texts)
                            for i, vec in zip(need_embed_indices, embedded):
                                vectors[i] = vec

                    journaled = update_bm25 and update_registry
                    if journaled:
                        before_journal = (
                            _journal_corpus(corpus)
                            if (total_docs > 0 or self.registry.has(corpus_name))
                            else None
                        )
                        target_journal = _journal_corpus(corpus)
                        if target_journal is not None and doc.source_id not in corpus_source_set:
                            target_journal["doc_count"] = len(corpus.sources) + 1
                        journal_entry: dict[str, Any] = {
                            "version": 1,
                            "corpus": corpus_name,
                            "operation": "index_source",
                            "phase": "prepared",
                            "source_id": doc.source_id,
                            "corpus_before": before_journal,
                            "corpus_target": target_journal,
                            "old_points": journal_old_points,
                        }
                        if journal_restore_mode == "delta":
                            journal_entry["restore_mode"] = "delta"
                            journal_entry["added_ids"] = journal_added_ids
                            if payload_patches:
                                journal_entry["payload_patches"] = [
                                    {
                                        "ids": p["ids"],
                                        "has_doc_timestamp": p["has_doc_timestamp"],
                                        "old_doc_timestamp": p["old_doc_timestamp"],
                                        "old_metadata": p["old_metadata"],
                                    }
                                    for p in payload_patches
                                ]
                        self.mutations.write(journal_entry)

                    if not collection_ensured:
                        self.store.ensure_collection(
                            collection, corpus.dim,
                            datatype=corpus.datatype,
                            quantization=corpus.quantization,
                        )
                        collection_ensured = True
                    if incremental_update:
                        if stale_ids:
                            self.store.delete_points(collection, stale_ids)
                        if qdrant_indices:
                            self.store.upsert(
                                collection,
                                [ids[i] for i in qdrant_indices],
                                [vectors[i] for i in qdrant_indices],
                                [payloads[i] for i in qdrant_indices],
                            )
                        for patch in payload_patches:
                            self.store.patch_payload(
                                collection,
                                patch["ids"],
                                has_doc_timestamp=patch["has_doc_timestamp"],
                                doc_timestamp=patch["new_doc_timestamp"],
                                metadata=patch["new_metadata"] or None,
                            )
                    else:
                        if (
                            old_count
                            and replace_existing
                            and not (resume_source_counts is not None and matches_recorded_source)
                        ):
                            self.store.delete_by_source(collection, doc.source_id)
                        self.store.upsert(collection, ids, vectors, payloads)

                    if journaled:
                        self.mutations.advance_phase(corpus_name, "qdrant_done")
                    if update_bm25:
                        bm25_payloads = [
                            {k: v for k, v in p.items() if k != "source_text"}
                            if "source_text" in p
                            else p
                            for p in payloads
                        ]
                        if incremental_update:
                            if stale_ids:
                                self.bm25.delete_ids(corpus_name, stale_ids)
                            bm25_patched_ids: set[str] = set()
                            if payload_patches and hasattr(self.bm25, "patch_payload"):
                                for patch in payload_patches:
                                    self.bm25.patch_payload(
                                        corpus_name,
                                        patch["ids"],
                                        has_doc_timestamp=patch["has_doc_timestamp"],
                                        doc_timestamp=patch["new_doc_timestamp"],
                                        metadata=patch["new_metadata"] or None,
                                    )
                                    bm25_patched_ids.update(patch["ids"])
                            bm25_indices = [
                                i
                                for i in range(len(chunks))
                                if ids[i] not in bm25_patched_ids
                                and (
                                    i in dirty_embed_set
                                    or not _chunk_payload_unchanged(
                                        old_payload_by_id.get(ids[i]),
                                        bm25_payloads[i],
                                    )
                                )
                            ]
                            if bm25_indices:
                                self.bm25.upsert(
                                    corpus_name,
                                    [ids[i] for i in bm25_indices],
                                    [
                                        chunks[i].search_text or chunks[i].text
                                        for i in bm25_indices
                                    ],
                                    [bm25_payloads[i] for i in bm25_indices],
                                )
                        else:
                            need_del = not (bm25_empty_at_start and doc.source_id not in seen_sources_in_run)
                            bm25_tx = (
                                self.bm25.bulk(corpus_name, checkpoint=False)
                                if bm25_is_sqlite and need_del
                                else contextlib.nullcontext()
                            )
                            with bm25_tx:
                                if need_del:
                                    self.bm25.delete_by_source(corpus_name, doc.source_id)
                                self.bm25.upsert(
                                    corpus_name,
                                    ids,
                                    [c.search_text or c.text for c in chunks],
                                    bm25_payloads,
                                )
                        # Browse metadata lands once per pass (see the flush after
                        # the loop): a commit per source rewrote the catalog for
                        # every document of every incremental pass.
                        explorer_pending.append({
                            "source_id": doc.source_id,
                            "metadata": payloads[0].get("metadata") or {},
                            "doc_timestamp": doc.timestamp,
                            "chunk_count": len(chunks),
                        })
                        if journaled:
                            self.mutations.advance_phase(corpus_name, "bm25_done")

                    seen_sources_in_run.add(doc.source_id)
                    total_docs += 1
                    total_chunks += len(chunks)
                    if doc.source_id not in corpus_source_set:
                        corpus_source_set.add(doc.source_id)
                        corpus.sources.append(doc.source_id)
                    corpus.source_hashes[doc.source_id] = doc_hash

                    if update_registry:
                        corpus.doc_count = len(corpus.sources)
                        if replace_existing and not (
                            resume_source_counts is not None and matches_recorded_source
                        ):
                            corpus.chunk_count = max(
                                0, corpus.chunk_count - old_count + len(chunks)
                            )
                        else:
                            corpus.chunk_count = self.store.count(collection)
                        corpus.updated_at = time.time()
                        if self.ephemeral:
                            self.registry._corpora[corpus.name] = corpus
                        else:
                            self.registry.upsert(corpus)
                        if journaled:
                            self.mutations.finish(corpus_name)

                if update_registry and total_docs > 0:
                    exact_count = self.store.count(collection)
                    if corpus.chunk_count != exact_count:
                        corpus.chunk_count = exact_count
                        corpus.updated_at = time.time()
                        if self.ephemeral:
                            self.registry._corpora[corpus.name] = corpus
                        else:
                            self.registry.upsert(corpus)

            # During recovery, do not persist an intermediate point count as the
            # corpus's expected total. If interrupted, diagnose() must retain count
            # drift instead of accepting a partial collection as healthy.
            if update_bm25 and explorer_pending:
                # Browse metadata is disposable. Never fail canonical indexing
                # because its derived cache needs a rebuild; a stale generation
                # marker is caught at read time and the catalog rebuilt from BM25.
                try:
                    self.explorer_store.upsert_many(corpus_name, explorer_pending)
                    # Stamp the generation only when the catalog was complete going
                    # in; a partial legacy catalog stays unstamped so the explorer
                    # rebuilds it from BM25 instead of trusting a short list.
                    if update_registry and catalog_sync_ok:
                        self.explorer_store.set_generation(
                            corpus.name, self._explorer_generation(corpus)
                        )
                except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                    catalog_sync_ok = False
                    logger.warning(
                        "explorer catalog update failed for %s: %s", corpus_name, exc,
                    )
            if not update_registry:
                if prev_bypass is not None and isinstance(backend, CachedBackend):
                    backend.bypass = prev_bypass
                return total_docs, total_chunks, skipped

            # Normal mutations commit the registry per source so every journal
            # record has a complete recovery boundary. Maintenance callers may
            # deliberately defer registry publication until a whole repair ends.
            if update_registry and total_docs == 0 and self.registry.has(corpus_name):
                corpus = self.registry.get(corpus_name)

            if root is not None and prune_directory and inventory.missing:
                # Indexing may take minutes. Do not use a stale observation
                # or grow the deletion set to include newly missing sources.
                check = _source_inventory(self.registry.get(corpus_name), known_dirs, root)
                if (check.reason or _directory_id(Path(source)) != root_id
                        or check.missing != inventory.missing
                        or check.parents != inventory.parents):
                    _refuse_index(failed, check.refused, check.reason or "inventory_changed")
                else:
                    for done, sid in enumerate(inventory.missing):
                        if not inventory.still_absent(sid):
                            _refuse_index(failed, inventory.refused - done, "inventory_changed")
                            break
                        self.delete_source(corpus_name, sid)
            elif root is None and (total_docs or skipped):
                self._retire_other_spellings(source, corpus_name)

            if total_docs or skipped:
                for parent, identity in identities.items():
                    if identity is not None:
                        if root is not None:
                            known_dirs[parent] = identity
                        else:
                            known_dirs.setdefault(parent, identity)
                        if len(known_dirs) > 4096:
                            known_dirs.popitem(last=False)

            # Restore the bypass flag for subsequent calls (other corpora etc.)
            if prev_bypass is not None and isinstance(backend, CachedBackend):
                backend.bypass = prev_bypass

            return total_docs, total_chunks, skipped
        finally:
            if prev_bypass is not None and isinstance(backend, CachedBackend):
                backend.bypass = prev_bypass

    # ----- search ---------------------------------------------------------------
    def _searchable_corpora(self) -> list[Corpus]:
        """Corpora an unscoped search fans out over.

        Skips hidden corpora (settings.cross_corpus_exclude) and real corpora
        kept out of the default fan-out (settings.unscoped_exclude), both as
        fnmatch patterns. Never applied to an explicitly named corpus -- see
        search().
        """
        return [
            c
            for c in self.registry.list(include_sources=False)
            if self.in_default_search(c.name)
        ]

    def in_default_search(self, name: str) -> bool:
        """Does a search that names no corpus cover this one?"""
        if self.is_hidden_corpus(name):
            return False
        unscoped = list(getattr(self.settings, "unscoped_exclude", None) or [])
        return not any(fnmatch.fnmatch(name, pat) for pat in unscoped)

    def is_hidden_corpus(self, name: str) -> bool:
        """Is this corpus a build artifact rather than one someone curates?

        Reads settings.cross_corpus_exclude -- the same patterns that keep an
        eval-* copy out of an unscoped fan-out. Deliberately one setting, so a
        corpus cannot end up hidden from search but still offered in a picker.

        Callers that present a LIST use this; list_corpora() itself stays
        unfiltered, because backup and the eval harness read it and a backup
        that silently skips corpora is a much worse bug than an untidy list.
        """
        patterns = list(getattr(self.settings, "cross_corpus_exclude", None) or [])
        return any(fnmatch.fnmatch(name, pat) for pat in patterns)

    def search_with_diagnostics(
        self,
        query: str,
        corpus_name: str | None = None,
        top_k: int | None = None,
        mode: SearchMode = DEFAULT_MODE,
        rerank: bool = False,
        rerank_model: str | None = None,
        filters: list[str] | None = None,
        explain: bool = False,
        include_superseded: bool = False,
        expand_aliases: bool = True,
        corpus_names: list[str] | None = None,
        rerank_pool: int | None = None,
    ) -> SearchOutcome:
        started = time.monotonic()
        _validate_search_mode(mode)
        top_k = self.settings.default_top_k if top_k is None else top_k
        if top_k <= 0:
            return SearchOutcome([], [])
        raw_query = query
        if expand_aliases:
            # Entity alias expansion (user-supplied map, outside the repo;
            # empty/missing map = exact no-op). A query naming one surface
            # form of an entity also matches evidence written under its
            # other forms.
            alias_map = load_alias_map_cached(aliases_path())
            if alias_map:
                query, _matched = expand_query(query, alias_map)
        if corpus_name is not None and corpus_names is not None:
            raise CorpusError("corpus and corpora are mutually exclusive")
        plural_scope = corpus_names is not None
        if corpus_names is not None:
            if not corpus_names:
                raise CorpusError("corpora cannot be empty")
            names = list(dict.fromkeys(corpus_names))
            timeout = self._search_admission_timeout()
            for name in names:
                if not self.registry.has(name) and self._has_pending_recovery(name):
                    self._recover_if_pending(name, timeout=timeout)
            # Resolve every requested name before beginning any search. This
            # avoids a typo returning a misleading partial result.
            corpora = [self.registry.get(name, include_sources=False) for name in names]
        elif corpus_name:
            if not self.registry.has(corpus_name) and self._has_pending_recovery(corpus_name):
                self._recover_if_pending(
                    corpus_name, timeout=self._search_admission_timeout()
                )
            # An explicitly named corpus is always searched, exclusions or not
            # -- otherwise the eval harness could not query its own build.
            corpora = [self.registry.get(corpus_name, include_sources=False)]
        else:
            corpora = self._searchable_corpora()
        if not corpora:
            if corpus_name is None:
                elapsed_ms = (time.monotonic() - started) * 1000.0
                _cross_corpus_search_logger(
                    elapsed_ms=elapsed_ms, has_failures=False
                )(
                    "cross-corpus search requested=[] successful=[] failed=[] "
                    "result_counts={} elapsed_ms=%d",
                    round(elapsed_ms),
                )
            return SearchOutcome([], [])

        # Pull a wider pool than top_k whenever post-retrieval steps can shrink
        # the set — filtering, reranking, OR dedup — so we don't return fewer
        # than top_k results just because the top hits got filtered/collapsed.
        # Budgeted searches ask for top_k > CANDIDATE_POOL; widen so the pool
        # itself never silently clips the requested breadth.
        per_corpus_k = max(CANDIDATE_POOL, top_k)

        is_priv = private_audience()
        user_filters = list(filters or [])
        has_explicit_status = any(
            f.removeprefix("-").startswith("meta.status=") for f in user_filters
        )
        explicit_retired = any(
            f.strip().lower() == "meta.status=retired" for f in user_filters
        )
        allow_retired = is_priv and explicit_retired
        effective_filters = list(user_filters)
        if not include_superseded and not has_explicit_status:
            effective_filters.append("meta.status=active")

        timer = _StageTimer()
        timer.user_filters = user_filters
        timer.effective_filters = effective_filters
        timer.raw_query = raw_query
        timer.allow_retired = allow_retired
        if user_filters and _has_invalid_filter(user_filters):
            return SearchOutcome(
                [],
                [],
                timings_ms=timer.as_ms(
                    total_s=time.monotonic() - started, corpora=0
                ),
            )
        if len(corpora) > 1 and user_filters:
            corpora = _filter_corpora_by_name(corpora, user_filters)
            if not corpora:
                return SearchOutcome(
                    [],
                    [],
                    timings_ms=timer.as_ms(
                        total_s=time.monotonic() - started, corpora=0
                    ),
                )
        timer.defer_abstention = len(corpora) > 1 and mode == "hybrid"
        timer.collect_fusion_meta = len(corpora) > 1 and mode == "hybrid"

        has_source_filter = any(
            f.removeprefix("-").startswith(("source:", "source_path:"))
            for f in (user_filters or ())
        )
        filter_now = time.time()
        timer.is_priv = is_priv
        timer.filters_validated = True
        timer.filter_now = filter_now
        timer.compiled_filter = _compile_payload_filter(
            effective_filters, default_active=True, now=filter_now
        )
        if not has_source_filter and mode != "bm25":
            timer.base_qdrant_filter, timer.base_has_unpushed = _build_qdrant_filter(
                effective_filters, allowed_sources=None, now=filter_now
            )
        if len(corpora) > 1:
            q_toks = query_tokens(query)
            unique_q = list(dict.fromkeys(q_toks))
            structured_codes = extract_structured_codes(raw_query)
            quoted_phrases = extract_quoted_phrases(raw_query)
            symbols = extract_query_symbols(raw_query)
            timer.q_toks = q_toks
            timer.unique_q = unique_q
            timer.q_set = set(unique_q)
            timer.structured_codes = structured_codes
            timer.quoted_phrases = quoted_phrases
            timer.symbols = symbols
            timer.literal_query = _is_literal_query(raw_query, symbols, structured_codes)

        results: list[SearchResult] = []
        warnings: list[SearchWarning] = []
        successful: list[str] = []
        failures: list[tuple[Corpus, Exception]] = []
        query_vectors = (
            _QueryVectorMemo(self, query)
            if len(corpora) > 1 and mode in ("hybrid", "vector")
            else None
        )
        workers = min(
            len(corpora), max(1, int(getattr(self.settings, "search_fanout_workers", 8) or 1))
        )
        retrieve_started = time.monotonic()
        if workers > 1 and len(corpora) > 1:
            # Serial fan-out made unscoped latency the SUM of per-corpus cost.
            # Each _search_one is an independent read (its own qdrant query and
            # BM25 lookup), so they overlap cleanly. The executor is shared by
            # every request using this settings generation: concurrent bots
            # queue behind one bound instead of creating N request-local pools.
            # Results are still consumed in corpus order, not completion order,
            # so ranking and warnings remain deterministic.
            pool = self._search_runtime().executor
            pending = [
                (c, timer.submit(
                    pool, "corpus_queue",
                    self._search_one, c, query, per_corpus_k, mode,
                    explain=explain,
                    query_vectors=query_vectors,
                    timer=timer,
                ))
                for c in corpora
            ]
            # Kick off distinct query embeddings immediately on the calling
            # thread so corpus workers can run BM25 concurrently instead of
            # parking behind HTTP /api/embed.
            if query_vectors is not None and not has_source_filter:
                with timer.measure("prefetch"):
                    query_vectors.prefetch_distinct(corpora)
            # Consume in request/registry order, not completion order, so
            # both results and warnings remain deterministic.
            for c, future in pending:
                try:
                    results.extend(future.result())
                    successful.append(c.name)
                except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                    failures.append((c, exc))
        else:
            for c in corpora:
                try:
                    results.extend(self._search_one(
                        c, query, per_corpus_k, mode, explain=explain,
                        query_vectors=query_vectors, timer=timer,
                    ))
                    successful.append(c.name)
                except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                    failures.append((c, exc))

        timer.add("retrieve", time.monotonic() - retrieve_started)

        partial_allowed = corpus_name is None
        if failures and (not partial_allowed or not successful):
            if corpus_name is None or plural_scope:
                logger.info(
                    "cross-corpus search requested=%s successful=%s failed=%s "
                    "result_counts=%s elapsed_ms=%d",
                    [c.name for c in corpora],
                    successful,
                    [c.name for c, _ in failures],
                    {name: 0 for name in successful},
                    round((time.monotonic() - started) * 1000),
                )
            raise failures[0][1]
        warnings = [
            SearchWarning(
                corpus=c.name,
                code="search_failed",
                message=f"{type(exc).__name__}: corpus search failed",
            )
            for c, exc in failures
        ]

        warnings.extend(timer.warnings)

        # Default to active-only retrieval (write-tool status schema): a
        # superseded version never surfaces as current truth. Caller opts out
        # with include_superseded=True (audit trail) or by passing its own
        # meta.status= filter explicitly. Legacy chunks (no status) stay visible
        # via default_active back-compat in _passes_filters.
        if effective_filters:
            results = [
                r
                for r in results
                if _passes_filters(r, effective_filters, default_active=True)
            ]
        # A temp doc (write/temp.py) leaves search the moment its own expiry
        # passes, whether or not the sweep has deleted it yet. Opt-in-only and
        # retired docs follow the same audience boundary across all readers.
        filtered_results: list[SearchResult] = []
        for r in results:
            meta = r.metadata or {}
            if is_expired(meta):
                timer.record_expired(r.corpus, r.source_id or r.chunk_id)
                continue
            if opt_in_withheld(meta):
                continue
            if is_retired(meta) and not allow_retired:
                timer.record_retired(r.corpus, r.source_id or r.chunk_id)
                continue
            filtered_results.append(r)
        results = filtered_results

        if timer.abstained and not any(
            r.corpus not in timer.abstained for r in results
        ):
            # Every corpus that produced candidates abstained on its own:
            # the scope as a whole has no credible evidence.
            results = []

        if timer.collect_fusion_meta and results:
            _refuse_cross_corpus_hybrid(results, timer.fusion_meta)

        # Collapse near-duplicate chunks from the same source before selecting,
        # so adjacent sentence-windows and repeated messages (bot alert spam,
        # quoted replies) don't each eat a top_k slot.
        results = dedup_near_duplicates(results)
        # An identifier-shaped query ("Importer.run") asks for a definition:
        # keep the pre-selection pool so the definition is pinned first even
        # when reranking or diversity selection would have left it out.
        symbol = symbol_query(raw_query)
        definition_pool = list(results) if symbol else []

        # A cold cross-encoder takes minutes to load and would hold a sync
        # threadpool slot for all of it (see rerank.RERANK_WAIT_S). Falling
        # through to the plain path costs accuracy on one search; blocking
        # costs the server.
        reranked = False
        ready = False
        if rerank:
            # Right after a restart this waits up to RERANK_WAIT_S for the
            # model; timed apart so `total` still adds up from its stages.
            with timer.measure("rerank_wait"):
                ready = self._rerank_ready(rerank_model)
        if ready:
            try:
                with timer.measure("rerank"):
                    results = self._apply_rerank(
                        raw_query, results, top_k, rerank_model, explain=explain,
                        pool=rerank_pool)
                reranked = True
            except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                # Readiness only proves the model LOADED. predict() can still
                # blow up later — a wedged GPU is the live example: the host's
                # card started reporting a garbage VRAM figure and every
                # rerank raised `CUDA error: unknown error`, which 500'd the
                # whole search for every client (2026-08-20).
                # Reranking is an enhancement over a result set we already
                # have; losing it must degrade the answer, never fail it.
                logger.warning(
                    "rerank failed (%s: %s) — returning fusion order",
                    type(exc).__name__, exc)
        if not reranked:
            # Diversity-aware top_k: MMR keeps relevance dominant but skips
            # near-clones of already-selected results, so the returned set is
            # distinct evidence, not five slices of one exchange. On corpora
            # with no near-dups this degrades to plain score order.
            # When len(results) <= top_k, mmr_select returns every element (with
            # clone backfill), and the sort below determines the exact order
            # uniquely whenever all scores are distinct.
            if len(results) > top_k or len({r.score for r in results}) < len(results):
                results = mmr_select(results, top_k)
            results.sort(key=lambda r: r.score, reverse=True)
        results = pin_definitions(results, definition_pool, symbol, top_k)
        if corpus_name is None or plural_scope:
            counts = {name: 0 for name in successful}
            for result in results:
                if result.corpus in counts:
                    counts[result.corpus] += 1
            # Report elapsed time and the slowest individual operations. The
            # sums in the response can exceed wall time when reads overlap.
            elapsed = time.monotonic() - started
            elapsed_ms = elapsed * 1000.0
            stages = timer.as_ms(total_s=elapsed, corpora=len(corpora))
            _cross_corpus_search_logger(
                elapsed_ms=elapsed_ms, has_failures=bool(failures)
            )(
                "cross-corpus search requested=%s successful=%s failed=%s "
                "result_counts=%s elapsed_ms=%d retrieve_ms=%.1f rerank_wait_ms=%.1f rerank_ms=%.1f "
                "corpus_queue_max_ms=%.1f admit_max_ms=%.1f prefetch_ms=%.1f embed_max_ms=%.1f "
                "vector_max_ms=%.1f bm25_queue_max_ms=%.1f bm25_max_ms=%.1f",
                [c.name for c in corpora],
                successful,
                [c.name for c, _ in failures],
                counts,
                round(elapsed_ms),
                stages["retrieve"], stages.get("rerank_wait", 0.0), stages.get("rerank", 0.0),
                stages["corpus_queue_max"], stages["admit_max"],
                stages.get("prefetch", 0.0), stages["embed_max"],
                stages["vector_max"], stages["bm25_queue_max"], stages["bm25_max"],
            )
        # Origin stamp (deployment-supplied glob map, outside the repo;
        # missing map = exact no-op). Applied here so every assembly built on
        # this — search, budget, timeline, incident — inherits the stamp.
        apply_labels(results, load_source_labels_cached(source_labels_path()))
        vector_status = (
            "skipped" if mode == "bm25"
            else ("unavailable" if timer.vector_failed else "ok")
        )
        diagnostics: dict[str, Any] = {"vector_status": vector_status}
        if is_priv:
            diagnostics["retired_excluded"] = len(timer.retired_sources)
            diagnostics["expired_excluded"] = len(timer.expired_sources)
            if (
                mode in ("hybrid", "vector")
                and not timer.vector_failed
                and timer.vector_raw_hits > 0
                and timer.vector_kept_hits == 0
            ):
                diagnostics["vector_below_floor_only"] = True
        return SearchOutcome(
            results,
            warnings,
            timings_ms=timer.as_ms(
                total_s=time.monotonic() - started, corpora=len(corpora)
            ),
            diagnostics=diagnostics,
        )

    def search(
        self,
        query: str,
        corpus_name: str | None = None,
        top_k: int | None = None,
        mode: SearchMode = DEFAULT_MODE,
        rerank: bool = False,
        rerank_model: str | None = None,
        filters: list[str] | None = None,
        explain: bool = False,
        include_superseded: bool = False,
        expand_aliases: bool = True,
        corpus_names: list[str] | None = None,
        rerank_pool: int | None = None,
    ) -> list[SearchResult]:
        """Backward-compatible search result list without diagnostics."""
        return self.search_with_diagnostics(
            query,
            corpus_name,
            top_k,
            mode=mode,
            rerank=rerank,
            rerank_model=rerank_model,
            filters=filters,
            explain=explain,
            include_superseded=include_superseded,
            expand_aliases=expand_aliases,
            corpus_names=corpus_names,
            rerank_pool=rerank_pool,
        ).results

    def search_budgeted(
        self,
        query: str,
        corpus_name: str | None = None,
        full_k: int = DEFAULT_FULL_K,
        max_total: int = DEFAULT_MAX_TOTAL,
        token_ceiling: int = DEFAULT_STUB_TOKEN_CEILING,
        **kwargs,
    ) -> tuple[list[SearchResult], list[ResultStub]]:
        """Breadth search: (full head, stub tail).

        Runs a normal search() with top_k=max_total (dedup + MMR apply, so
        the widened budget is spent on distinct evidence), then splits: the
        top full_k results keep context windows, the rest degrade to
        one-line stubs until `token_ceiling` estimated tokens. Stubs carry
        chunk_id — expand any of them via get_chunk_window / /api/chunk /
        MCP get_chunk. Extra kwargs pass through to search() (mode, rerank,
        filters, ...).
        """
        results = self.search(query, corpus_name, top_k=max_total, **kwargs)
        return split_full_and_stubs(
            results, full_k=full_k, max_total=max_total, token_ceiling=token_ceiling
        )

    def search_budgeted_outcome(
        self,
        query: str,
        corpus_name: str | None = None,
        full_k: int = DEFAULT_FULL_K,
        max_total: int = DEFAULT_MAX_TOTAL,
        token_ceiling: int = DEFAULT_STUB_TOKEN_CEILING,
        **kwargs,
    ) -> tuple[list[SearchResult], list[ResultStub], SearchOutcome]:
        outcome = self.search_with_diagnostics(
            query, corpus_name, top_k=max_total, **kwargs
        )
        full, stubs = split_full_and_stubs(
            outcome.results,
            full_k=full_k,
            max_total=max_total,
            token_ceiling=token_ceiling,
        )
        return full, stubs, outcome

    def search_budgeted_with_diagnostics(
        self,
        query: str,
        corpus_name: str | None = None,
        full_k: int = DEFAULT_FULL_K,
        max_total: int = DEFAULT_MAX_TOTAL,
        token_ceiling: int = DEFAULT_STUB_TOKEN_CEILING,
        **kwargs,
    ) -> tuple[list[SearchResult], list[ResultStub], list[SearchWarning]]:
        full, stubs, outcome = self.search_budgeted_outcome(
            query,
            corpus_name,
            full_k=full_k,
            max_total=max_total,
            token_ceiling=token_ceiling,
            **kwargs,
        )
        return full, stubs, outcome.warnings

    def timeline(
        self,
        query: str,
        corpus_name: str | None = None,
        top_k: int = ANCHOR_TOP_K,
        max_groups: int = MAX_GROUPS,
        padding: int = SLICE_PADDING,
        **kwargs,
    ) -> list[dict]:
        """'What happened?' mode: contiguous chronological slices, not chunks.

        Runs a normal search (dedup/MMR/filters all apply) to find anchor
        chunks, keeps the best `max_groups` source files, cuts ONE contiguous
        slice per file spanning its anchors (+`padding` chars each side), and
        parses transcript slices into (speaker, time, text) events — in
        document order, which for transcripts IS chronological order. Groups
        come back oldest → newest. Non-transcript sources return the raw
        slice with no events. Extra kwargs pass to search() (mode, filters…).
        """
        anchors = self.search(query, corpus_name, top_k=top_k, **kwargs)
        return build_timeline(
            anchors,
            self._payload_for_result,
            max_groups=max_groups,
            padding=padding,
            source_text_for=self._source_text_for,
        )

    def incident(
        self,
        query: str,
        corpus_name: str | None = None,
        **kwargs,
    ) -> dict | None:
        """One structured answer for "what happened?" — pure assembly over
        the existing primitives (search anchors → timeline groups), no new
        retrieval.

        Returns None when nothing matches; otherwise:
          title             — the caller's question, verbatim (no invention)
          confidence        — best anchor's relevance label
          sources           — every file contributing evidence
          participants      — distinct speakers across all events
          time_range        — {"start","end"}: "<YYYY-MM-DD> <HH:MM>" bounds
          primary_source    — the file holding the strongest evidence
          primary_timeline  — that file's chronological events
          related           — the other timeline groups, kept separate so
                              context never blends into the primary narrative
        """
        anchors = self.search(query, corpus_name, top_k=ANCHOR_TOP_K, **kwargs)
        if not anchors:
            return None
        groups = build_timeline(
            anchors,
            lambda r: self._payload_for_result(r),
            source_text_for=self._source_text_for,
        )
        if not groups:
            return None

        def _anchor_strength(a: SearchResult) -> float:
            explain = a.explain or {}
            if "rerank_ranked" in explain:
                return float(explain["rerank_ranked"])
            if "rerank_score" in explain:
                return float(explain["rerank_score"])
            return float(a.score)

        primary_sid = max(anchors, key=_anchor_strength).source_id
        primary = next(
            (g for g in groups if g["source_id"] == primary_sid), groups[0]
        )
        related = [g for g in groups if g is not primary]

        def _day(g: dict) -> str:
            if not g["doc_timestamp"]:
                return ""
            return datetime.fromtimestamp(
                g["doc_timestamp"], tz=timezone.utc
            ).strftime("%Y-%m-%d")

        dated_stamps = [
            f"{_day(g)} {e['time'].zfill(5)}"
            for g in groups
            if _day(g)
            for e in g["events"]
        ]
        stamps = dated_stamps or [
            e["time"].zfill(5)
            for g in groups
            for e in g["events"]
        ]
        participants = sorted(
            {e["speaker"] for g in groups for e in g["events"]}
        )
        return {
            "title": query,
            "confidence": anchors[0].relevance_label,
            "sources": [g["source_id"] for g in groups],
            "participants": participants,
            "time_range": {
                "start": min(stamps) if stamps else "",
                "end": max(stamps) if stamps else "",
            },
            "primary_source": primary["source_id"],
            "primary_timeline": primary["events"],
            "primary_slice": primary.get("slice_text", ""),
            "related": related,
        }

    def browse(
        self,
        corpus_name: str,
        channel: str | None = None,
        date: str | None = None,
        source_path: str | None = None,
        since: str | None = None,
        until: str | None = None,
        tail: int | None = None,
        include_retired: bool = False,
    ) -> list[dict]:
        """Location-first reading: no query, no ranking — the full event
        sequence of the sources matching channel / date / path glob.

        Search answers "where did we say X?"; browse answers "show me
        channel Y on day Z". At least one selector is required — refusing a
        bare corpus dump keeps a fat corpus from flooding the caller.
        Groups come back oldest → newest, events chronological (document
        order). Non-transcript sources return raw text, no events.
        """
        if not (channel or date or source_path or since or until):
            raise ValueError(
                "browse needs at least one selector: channel, date, "
                "since/until, or source_path"
            )
        day_start = _parse_filter_time(date) if date else None
        if date and day_start is None:
            raise ValueError(f"unparseable date: {date!r} (want YYYY-MM-DD)")
        since_ts = _parse_filter_time(since) if since else None
        if since and since_ts is None:
            raise ValueError(f"unparseable since: {since!r} (want YYYY-MM-DD)")
        until_ts = _parse_filter_time(until) if until else None
        if until and until_ts is None:
            raise ValueError(f"unparseable until: {until!r} (want YYYY-MM-DD)")

        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            matched_records: list[dict] = []
            for rec in self._explorer_records_for(corpus.name):
                source_id = str(rec.get("source_id") or "")
                meta = rec.get("metadata") or {}
                if is_withheld(meta, include_retired=include_retired) or is_expired(meta):
                    continue
                if channel is not None:
                    have = str(meta.get("channel", "")).strip().strip("\"'")
                    if have != channel:
                        continue
                ts = rec.get("doc_timestamp")
                if day_start is not None and (ts is None or not (
                    day_start <= float(ts) < day_start + _SECONDS_IN_DAY
                )):
                    continue
                if source_path is not None and not fnmatch.fnmatch(
                    source_id, source_path
                ):
                    continue
                # since/until: inclusive day range (until covers its whole day).
                if since_ts is not None and (ts is None or float(ts) < since_ts):
                    continue
                if until_ts is not None and (
                    ts is None or float(ts) >= until_ts + _SECONDS_IN_DAY
                ):
                    continue
                matched_records.append(rec)

            matched_records.sort(
                key=lambda r: (
                    r.get("doc_timestamp") is None,
                    float(r["doc_timestamp"])
                    if r.get("doc_timestamp") is not None
                    else 0.0,
                )
            )

            # tail=N: keep only the NEWEST N events across the matched sources —
            # "the last N messages", not the last N days. Walk newest-first,
            # trimming the oldest events of the boundary group; groups that fall
            # entirely outside the window are dropped without fetching or parsing
            # their carrier documents. A non-transcript source (no parsed events)
            # counts as one slot.
            if tail is not None and int(tail) > 0:
                remaining = int(tail)
                kept: list[dict] = []
                for rec in reversed(matched_records):
                    source_id = str(rec.get("source_id") or "")
                    ts = rec.get("doc_timestamp")
                    source_text = self._source_text_for(corpus.name, source_id)
                    events = parse_events(source_text)
                    evs = [
                        {"speaker": e.speaker, "time": e.time, "text": e.text}
                        for e in events
                    ]
                    if evs:
                        if len(evs) > remaining:
                            evs = evs[-remaining:]
                        remaining -= len(evs)
                    else:
                        remaining -= 1
                    kept.append(
                        {
                            "corpus": corpus.name,
                            "source_id": source_id,
                            "doc_timestamp": float(ts) if ts is not None else None,
                            "events": evs,
                            "slice_text": "" if evs else source_text,
                        }
                    )
                    if remaining <= 0:
                        break
                kept.reverse()
                return kept

            groups: list[dict] = []
            for rec in matched_records:
                source_id = str(rec.get("source_id") or "")
                ts = rec.get("doc_timestamp")
                source_text = self._source_text_for(corpus.name, source_id)
                events = parse_events(source_text)
                groups.append(
                    {
                        "corpus": corpus.name,
                        "source_id": source_id,
                        "doc_timestamp": float(ts) if ts is not None else None,
                        "events": [
                            {"speaker": e.speaker, "time": e.time, "text": e.text}
                            for e in events
                        ],
                        "slice_text": "" if events else source_text,
                    }
                )
            return groups

    def get_source(
        self, corpus_name: str, source_id: str, *, include_retired: bool = False,
    ) -> dict | None:
        """Whole source document by source_id: raw text + parsed events (for
        transcripts) + timestamp/metadata. The by-source complement of
        get_chunk_window — a stub or corpus listing hands you the source_id;
        this hands back the file. None when the source isn't indexed or is
        withheld from the caller's audience."""
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            first = self.bm25.first_chunk_for_source(corpus.name, source_id)
            if first is None:
                return None
            first_cid, payload = first
            # A recovery-built BM25 sidecar intentionally omits the duplicated
            # full source document. Qdrant is the canonical payload store, so use
            # it when available and retain BM25 only as the offline fallback.
            qdrant_payload = self.store.get_by_id(
                _collection_for(corpus.name), first_cid
            )
            if qdrant_payload is not None:
                payload = qdrant_payload
            meta = payload.get("metadata", {}) or {}
            if is_withheld(meta, include_retired=include_retired) or is_expired(meta):
                return None
            # Whole document, not the hit's chunk — resolved from the carrier.
            source_text = self._source_text_for(corpus.name, source_id)
            ts = payload.get("doc_timestamp")
            events = parse_events(source_text)
            return {
                "corpus": corpus.name,
                "source_id": source_id,
                "doc_timestamp": float(ts) if ts is not None else None,
                "metadata": meta,
                "text": source_text,
                "events": [
                    {"speaker": e.speaker, "time": e.time, "text": e.text}
                    for e in events
                ],
            }

    def _explorer_records_for(self, corpus_name: str) -> list[dict]:
        corpus = self.registry.get(corpus_name, include_sources=False)
        generation = self._explorer_generation(corpus)
        try:
            catalog_is_current = (
                self.explorer_store.generation(corpus.name) == generation
            )
            records = (
                self.explorer_store.records(corpus.name)
                if catalog_is_current
                else None
            )
        except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
            logger.warning(
                "explorer catalog read failed for %s: %s", corpus.name, exc
            )
            records = None
        if records is None:
            # One-time path for existing installations (and self-healing after
            # catalog loss): collapse the canonical chunk sidecar, then persist
            # the compact source rows so future process starts stay cheap.
            records = []
            for source_id, payload, chunk_count in self.bm25.iter_sources(corpus.name):
                records.append(
                    {
                        "source_id": source_id,
                        "metadata": payload.get("metadata") or {},
                        "doc_timestamp": payload.get("doc_timestamp"),
                        "chunk_count": chunk_count,
                    }
                )
            try:
                self.explorer_store.replace(corpus.name, records, generation)
            except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                logger.warning(
                    "explorer catalog backfill persist failed for %s: %s",
                    corpus.name,
                    exc,
                )
        return records

    def _discovery_records(self, corpus_name: str) -> list[dict]:
        return [record for record in self._explorer_records_for(corpus_name)
                if not is_withheld(record.get("metadata"))
                and not is_expired(record.get("metadata"))]

    def _explorer_catalog_for(self, corpus_name: str) -> ExplorerCatalog:
        corpus = self.registry.get(corpus_name, include_sources=False)
        generation = self._explorer_generation(corpus)
        is_priv = private_audience()
        now = time.time()
        with self._explorer_cache_lock:
            cached = self._explorer_cache.get(corpus.name)
            if cached is not None and cached[0] == generation:
                by_audience = cached[1]
                entry = by_audience.get(is_priv)
                if entry is not None:
                    catalog, earliest_expiry = entry
                    if earliest_expiry is None or now < earliest_expiry:
                        self._explorer_cache.move_to_end(corpus.name)
                        return catalog

        records = self._discovery_records(corpus.name)
        catalog = build_catalog(records)
        earliest_expiry: float | None = None
        for rec_entry in catalog.entries:
            exp = expires_at_of(rec_entry.metadata)
            if exp is not None:
                exp_ts = exp.timestamp()
                if exp_ts > now and (earliest_expiry is None or exp_ts < earliest_expiry):
                    earliest_expiry = exp_ts
        with self._explorer_cache_lock:
            cached = self._explorer_cache.get(corpus.name)
            if cached is not None and cached[0] == generation:
                by_audience = dict(cached[1])
            else:
                by_audience = {}
            by_audience[is_priv] = (catalog, earliest_expiry)
            self._explorer_cache[corpus.name] = (generation, by_audience)
            self._explorer_cache.move_to_end(corpus.name)
            if len(self._explorer_cache) > _EXPLORER_CACHE_MAX_ENTRIES:
                self._explorer_cache.popitem(last=False)
        return catalog

    @staticmethod
    def _explorer_generation(corpus: Corpus) -> CatalogGeneration:
        return corpus.updated_at, corpus.doc_count, corpus.chunk_count

    def _drop_explorer_catalog(self, corpus_name: str) -> None:
        with self._explorer_cache_lock:
            self._explorer_cache.pop(corpus_name, None)
        try:
            self.explorer_store.drop(corpus_name)
        except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
            logger.warning(
                "explorer catalog drop failed for %s: %s", corpus_name, exc
            )

    def explore(
        self,
        corpus_name: str,
        *,
        path: list[str] | None = None,
        query: str = "",
        sort: str = "name",
        offset: int = 0,
        limit: int = 50,
    ) -> dict:
        """Paginated source-level navigation for one corpus."""
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            return list_catalog(
                self._explorer_catalog_for(corpus_name),
                corpus=corpus_name,
                path=path,
                query=query,
                sort=sort,
                offset=offset,
                limit=limit,
            )

    def explorer_source(
        self,
        corpus_name: str,
        source_id: str,
        *,
        max_chars: int = 100_000,
    ) -> dict | None:
        """Resolve a source's explorer home and return a bounded text preview."""
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            catalog = self._explorer_catalog_for(corpus_name)
            entry = catalog.find(source_id)
            if entry is None:
                return None
            source = self.get_source(corpus_name, source_id)
            if source is None:
                return None
            text = str(source.get("text") or "")
            return {
                **entry.summary(),
                "corpus": corpus_name,
                "metadata": source.get("metadata") or {},
                "text": text[:max_chars],
                "source_length": len(text),
                "truncated": len(text) > max_chars,
            }

    # ----- v1.2 tools: related / compare / stats / summarize ----------------

    def related(
        self, chunk_id: str, corpus_name: str, top_k: int = 8
    ) -> list[SearchResult]:
        """Nearest neighbours of an EXISTING chunk by its stored vector —
        query-by-example without re-embedding anything. Excludes the seed
        chunk and collapses near-duplicate slices of the same exchange with
        the same dedup the normal search path uses."""
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            collection = _collection_for(corpus.name)
            seed_payload = self.store.get_by_id(collection, chunk_id)
            if seed_payload is not None and (
                is_withheld(seed_payload.get("metadata"))
                or is_expired(seed_payload.get("metadata"))
            ):
                raise CorpusError(
                    f"chunk '{chunk_id}' not found in corpus '{corpus_name}'"
                )
            vector = self.store.get_vector(collection, chunk_id)
            if vector is None:
                raise CorpusError(
                    f"chunk '{chunk_id}' not found in corpus '{corpus_name}'"
                )
            query_filter, _ = _build_qdrant_filter(["meta.status=active"])
            hits = self.store.search(collection, vector, top_k * 3 + 1, query_filter=query_filter)
            results: list[SearchResult] = []
            for h in hits:
                r = _hit_to_result(h, ["vector"], model=corpus.embed_model)
                if (r.chunk_id == chunk_id or is_expired(r.metadata)
                        or is_withheld(r.metadata)):
                    continue
                results.append(r)
            return dedup_near_duplicates(results)[:top_k]

    def compare(
        self,
        query: str,
        corpus_name: str,
        a_after: str | None = None,
        a_before: str | None = None,
        b_after: str | None = None,
        b_before: str | None = None,
        top_k: int = 8,
        mode: SearchMode = "hybrid",
    ) -> dict:
        """Temporal diff: the same query run in two time windows, side by
        side, plus the source-level delta. Answers "how did we talk about X
        then vs now" — the institutional-memory question a flat search can't.
        Window values accept everything after:/before: accept (ISO or
        relative like '30d'). The delta is source-set based; the caller (an
        LLM, usually) narrates the content change from the two result sets."""

        def _side(after: str | None, before: str | None) -> dict:
            filters = []
            if after:
                filters.append(f"after:{after}")
            if before:
                filters.append(f"before:{before}")
            res = self.search(
                query, corpus_name, top_k=top_k, mode=mode, filters=filters
            )
            return {
                "results": res,
                "sources": sorted({r.source_id for r in res}),
            }

        a = _side(a_after, a_before)
        b = _side(b_after, b_before)
        a_set, b_set = set(a["sources"]), set(b["sources"])
        return {
            "windows": {
                "a": {"after": a_after, "before": a_before},
                "b": {"after": b_after, "before": b_before},
            },
            "a": a,
            "b": b,
            "only_in_a": sorted(a_set - b_set),
            "only_in_b": sorted(b_set - a_set),
            "in_both": sorted(a_set & b_set),
        }

    def corpus_stats(self, corpus_name: str) -> dict:
        """Ops-facing health snapshot: counts, date coverage, gaps (days with
        zero chunks inside the covered span — a broken archiver shows up as a
        growing gap), and per-source chunk sizes."""
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            records = self._discovery_records(corpus.name)
            by_source: dict[str, int] = {}
            total_chunks = 0
            ts: list[float] = []
            for rec in records:
                sid = str(rec.get("source_id") or "")
                cnt = int(rec.get("chunk_count") or 0)
                by_source[sid] = by_source.get(sid, 0) + cnt
                total_chunks += cnt
                if rec.get("doc_timestamp"):
                    ts.append(float(rec["doc_timestamp"]))
            span: dict = {"first": None, "last": None}
            gap_days = 0
            dated_days: set[int] = set()
            if ts:
                first, last = min(ts), max(ts)
                span = {
                    "first": datetime.fromtimestamp(first, tz=timezone.utc)
                    .strftime("%Y-%m-%d"),
                    "last": datetime.fromtimestamp(last, tz=timezone.utc)
                    .strftime("%Y-%m-%d"),
                }
                dated_days = {int(t // 86400) for t in ts}
                total_days = int(last // 86400) - int(first // 86400) + 1
                gap_days = total_days - len(dated_days)
            top_sources = dict(
                sorted(by_source.items(), key=lambda kv: -kv[1])[:25]
            )
            return {
                "corpus": corpus.name,
                "chunks": total_chunks,
                "docs": len(by_source),
                "date_span": span,
                "days_covered": len(dated_days),
                "gap_days": gap_days,
                "sources": top_sources,
                # No silent caps: say when the source table was cut.
                "sources_truncated": len(by_source) > len(top_sources),
            }

    def summarize_corpus(
        self,
        corpus_name: str,
        after: str | None = None,
        before: str | None = None,
        sample: int = 40,
    ) -> dict:
        """Boot-context rollup of a corpus (optionally windowed): speaker
        tally (from chunk enrichment), date span, top sources, and an evenly
        spaced deterministic sample of chunks for an LLM to theme. Sampling
        is explicit in the output — never a silent truncation."""
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            after_cut = _parse_filter_time(after) if after else None
            before_cut = _parse_filter_time(before) if before else None
            invalid_window = bool(
                (after and after_cut is None) or (before and before_cut is None)
            )
            has_window = after_cut is not None or before_cut is not None
            speakers: dict[str, int] = {}
            by_source: dict[str, int] = {}
            first_ts: float | None = None
            last_ts: float | None = None
            compact_samples: list[tuple[str, int, str]] = []
            if not invalid_window:
                for p in self.bm25.iter_payloads(corpus.name):
                    if is_withheld(p.get("metadata")) or is_expired(p.get("metadata")):
                        continue
                    doc_ts = p.get("doc_timestamp")
                    if has_window:
                        if doc_ts is None:
                            continue
                        t_val = float(doc_ts)
                        if after_cut is not None and t_val < after_cut:
                            continue
                        if before_cut is not None and t_val >= before_cut:
                            continue
                    md = p.get("metadata", {}) or {}
                    for sp in md.get("speakers") or []:
                        speakers[str(sp)] = speakers.get(str(sp), 0) + 1
                    sid = p.get("source_id", "") or ""
                    by_source[sid] = by_source.get(sid, 0) + 1
                    if doc_ts:
                        t = float(doc_ts)
                        first_ts = t if first_ts is None or t < first_ts else first_ts
                        last_ts = t if last_ts is None or t > last_ts else last_ts
                    compact_samples.append(
                        (
                            sid,
                            int(p.get("chunk_index", 0)),
                            (p.get("text", "") or "")[:240],
                        )
                    )
            span: dict = {"first": None, "last": None}
            if first_ts is not None and last_ts is not None:
                span = {
                    "first": datetime.fromtimestamp(first_ts, tz=timezone.utc)
                    .strftime("%Y-%m-%d"),
                    "last": datetime.fromtimestamp(last_ts, tz=timezone.utc)
                    .strftime("%Y-%m-%d"),
                }
            n = len(compact_samples)
            take = min(max(0, sample), n)
            step = max(1, n // take) if take else 1
            sampled_rows = compact_samples[::step][:take]
            sample_chunks = [
                {
                    "chunk_id": _chunk_id(corpus.name, sid, cidx),
                    "source_id": sid,
                    "text": txt,
                }
                for sid, cidx, txt in sampled_rows
            ]
            return {
                "corpus": corpus.name,
                "chunks": n,
                "date_span": span,
                "top_speakers": sorted(speakers.items(), key=lambda kv: -kv[1])[:15],
                "top_sources": sorted(by_source.items(), key=lambda kv: -kv[1])[:15],
                "sampled": take < n,
                "sample_chunks": sample_chunks,
            }

    def _source_text_for(self, corpus_name: str, source_id: str) -> str:
        """Full document text for one source, from its carrier point.

        O(1): the carrier is chunk_index 0 and _chunk_id is a pure function
        of (corpus, source_id, index), so this is a direct retrieve. A
        filtered lookup would be a full scan — the collections carry no
        payload indexes.

        Falls back to scanning the source's points when the carrier is
        missing, which also covers stores written before v1.1 (where every
        chunk carried the text) and sources whose chunk 0 was pruned.
        """
        collection = _collection_for(corpus_name)
        carrier_id = _chunk_id(corpus_name, source_id, 0)
        payload = self.store.get_by_id(collection, carrier_id)
        if payload is None:
            payload = self.bm25.get_by_id(corpus_name, carrier_id)
        text = (payload or {}).get("source_text", "") or ""
        if text:
            return text
        for record in self.store.source_records(collection, source_id):
            text = (record.get("payload") or {}).get("source_text", "") or ""
            if text:
                return text
        return ""

    def _source_texts_for(
        self, corpus_name: str, source_ids: list[str]
    ) -> dict[str, str]:
        """_source_text_for over many sources in one round trip."""
        if not source_ids:
            return {}
        collection = _collection_for(corpus_name)
        wanted = list(dict.fromkeys(source_ids))
        by_carrier = {_chunk_id(corpus_name, s, 0): s for s in wanted}
        found = self.store.get_many_by_id(collection, list(by_carrier))
        out: dict[str, str] = {}
        for pid, payload in found.items():
            text = (payload or {}).get("source_text", "") or ""
            if text:
                out[by_carrier[pid]] = text
        for sid in wanted:
            if sid not in out:
                out[sid] = self._source_text_for(corpus_name, sid)
        return out

    def _payload_for_result(self, r: SearchResult) -> dict | None:
        """Stored payload for a result's chunk. Carries the precomputed
        context fields; source_text only when the chunk is its carrier."""
        corpus = self.registry.get(r.corpus, include_sources=False)
        payload = self.store.get_by_id(_collection_for(corpus.name), r.chunk_id)
        if payload is None:
            payload = self.bm25.get_by_id(corpus.name, r.chunk_id)
        return payload

    def _copy_points(self, src: str, dst: str, expect: int) -> None:
        """Bulk-copy every point from one collection to another.

        `wait=False` on the upserts: waiting for each 256-point batch to be
        flushed measured ~1,900 points/min on a 123k-point corpus, which is
        90 minutes of downtime for a copy qdrant can do in a fraction of that.
        Correctness does not depend on per-batch acknowledgement — it depends
        on the count check below, which the caller then re-verifies before
        anything is dropped.
        """
        from qdrant_client.http import models as qm

        offset: object = None
        batch_idx = 0
        while True:
            points, offset = self.store.client.scroll(
                collection_name=src,
                with_payload=True,
                with_vectors=True,
                limit=512,
                offset=offset,
            )
            if points:
                batch_idx += 1
                self.store.client.upsert(
                    collection_name=dst,
                    points=[
                        qm.PointStruct(id=p.id, vector=cast(Any, p.vector), payload=p.payload or {})
                        for p in points
                    ],
                    wait=(batch_idx % 8 == 0 or offset is None),
                )
            if offset is None:
                break

        # Unacknowledged writes are still in flight; settle before counting.
        deadline = time.time() + 900
        while time.time() < deadline:
            if self.store.client.count(dst, exact=True).count >= expect:
                return
            time.sleep(2)
        raise CorpusError(
            f"copy {src!r} -> {dst!r} settled at "
            f"{self.store.client.count(dst, exact=True).count} of {expect} points"
        )

    def migrate_datatype(self, name: str, datatype: str) -> Corpus:
        """Rebuild a corpus's qdrant collection with a different on-disk vector
        datatype, in place, WITHOUT re-embedding anything.

        Qdrant pins the vector datatype at collection creation, so changing it
        means a new collection. The vectors themselves are already correct --
        float16 is a storage width, not a different embedding -- so this
        scrolls the existing points across rather than re-running the embedder.

        Two passes, because qdrant cannot rename: live -> temp, then back into
        a freshly-created live at the new datatype. The original is only
        dropped after the temp copy is verified point-for-point, so an
        interrupted run loses nothing.

        BM25 is untouched: it holds no vectors.

        Takes the corpus WRITE lock for the whole run. A scroll+copy is not
        atomic, so a concurrent indexer makes the copy come up short and the
        migration abort — which is exactly what happened on the first live
        attempt (2026-08-18): `vecgrep-indexer-chats` runs `vecgrep watch` as
        its own daemon, independent of vecgrep-serve, and added 19 points
        mid-copy. Stopping the server is not enough; the lock is what actually
        excludes the writer.
        """
        if datatype not in ("float32", "float16"):
            raise ValueError(f"unsupported vector datatype {datatype!r}")
        corpus = self.registry.get(name)
        if corpus.datatype == datatype:
            return corpus
        with self.locks.write(name):
            return self._migrate_datatype_locked(name, datatype, corpus)

    def _migrate_datatype_locked(self, name: str, datatype: str, corpus) -> Corpus:
        live = _collection_for(name)
        temp = _collection_for(f"{name}__dt")
        src_n = self.store.client.count(live, exact=True).count

        # A leftover temp from an interrupted run must not be appended to.
        self.store.drop_collection(temp)
        self.store.ensure_collection(temp, corpus.dim, datatype=datatype)
        self._copy_points(live, temp, src_n)

        # Verify BEFORE dropping the original: it is the only copy.
        dst_n = self.store.client.count(temp, exact=True).count
        if dst_n != src_n:
            self.store.drop_collection(temp)
            raise CorpusError(
                f"datatype migration for {name!r} copied {dst_n} of {src_n} "
                f"points; original left untouched"
            )

        self.store.drop_collection(live)
        self.store.ensure_collection(
            live,
            corpus.dim,
            datatype=datatype,
            quantization=corpus.quantization,
        )
        self._copy_points(temp, live, src_n)
        final_n = self.store.client.count(live, exact=True).count
        if final_n != src_n:
            raise CorpusError(
                f"datatype migration for {name!r} left {final_n} of {src_n} "
                f"points on the live collection; temp {temp!r} still holds a "
                f"full copy"
            )
        self.store.drop_collection(temp)

        corpus.datatype = datatype
        self.registry.upsert(corpus)
        return corpus

    def set_quantization(self, name: str, quantization: str | None) -> Corpus:
        """Enable, change, or clear Qdrant vector quantization on a corpus in
        place and persist the choice on the corpus record so future rebuilds
        and datatype migrations preserve it."""
        if quantization not in (None, "int8", "binary"):
            raise ValueError(f"unsupported quantization {quantization!r}")
        with self.locks.write(name):
            corpus = self.registry.get(name)
            collection = _collection_for(name)
            if self.store._has_collection(collection):
                self.store.set_quantization(collection, quantization)
            corpus.quantization = quantization
            self.registry.upsert(corpus)
            return corpus

    def _rerank_ready(self, model_name: str | None) -> bool:
        """Is the cross-encoder loaded (or loadable within the wait budget)?

        Kicks off the background warm on the way past, so the first search
        after a cold start pays nothing and the second one usually reranks."""
        from .rerank import DEFAULT_RERANKER, wait_ready

        name = model_name or DEFAULT_RERANKER
        try:
            ready = wait_ready(name)
        except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work. never let warming break a search
            logger.warning("reranker readiness check failed: %s", exc)
            return False
        if not ready:
            logger.info(
                "reranker %s not ready — returning fusion order for this search",
                name,
            )
        return ready

    def _rerank_texts(self, candidates: list[SearchResult]) -> dict[str, str]:
        """Context + chunk for candidates in contextualized corpora, keyed by chunk id.

        One payload fetch per corpus, projected to search_text: a carrier chunk
        also holds its whole document (source_text), which the reranker does not
        need. Anything missing (no context yet, a fetch failure) is simply
        absent, and the caller falls back to the bare chunk.
        """
        enabled = contextualize.enabled_corpora()
        if not enabled:
            return {}
        by_corpus: dict[str, list[str]] = {}
        seen_by_corpus: dict[str, set[str]] = {}
        for c in candidates:
            if c.chunk_id and c.corpus in enabled:
                seen = seen_by_corpus.get(c.corpus)
                if seen is None:
                    seen = set()
                    seen_by_corpus[c.corpus] = seen
                    by_corpus[c.corpus] = []
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    by_corpus[c.corpus].append(c.chunk_id)
        if not by_corpus:
            return {}
        items = list(by_corpus.items())
        runtime = self._search_runtime() if len(items) > 1 else None
        if runtime is not None and runtime.workers > 1:
            pool = runtime.io_executor
            pending = [
                pool.submit(
                    self.store.get_many_by_id,
                    _collection_for(corpus_name),
                    ids,
                    fields=("search_text",),
                )
                for corpus_name, ids in items[1:]
            ]
            try:
                first_batch = self.store.get_many_by_id(
                    _collection_for(items[0][0]), items[0][1], fields=("search_text",)
                )
                batches = [first_batch, *(fut.result() for fut in pending)]
            except BaseException:
                for fut in pending:
                    fut.cancel()
                _wait_futures(pending)
                raise
        else:
            batches = [
                self.store.get_many_by_id(
                    _collection_for(corpus_name), ids, fields=("search_text",)
                )
                for corpus_name, ids in items
            ]
        return {
            point_id: payload["search_text"]
            for payloads in batches
            for point_id, payload in payloads.items()
            if payload.get("search_text")
        }

    def _apply_rerank(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
        model_name: str | None,
        explain: bool = False,
        pool: int | None = None,
    ) -> list[SearchResult]:
        from .rerank import DEFAULT_RERANKER
        from .rerank import rerank as _rerank

        if not candidates:
            return []
        # Cap the cross-encoder's workload at the most plausible candidates.
        # The pool arrives in fan-out order (corpus by corpus), NOT in global
        # fusion order, so ranking by similarity_pct here is what makes "top
        # N" mean anything -- slicing the arrival order would just hand the
        # model the first corpora searched. similarity_pct is still the fused
        # score at this point; _apply_rerank overwrites it below, which is
        # precisely why the tail has to be split off BEFORE that happens.
        tail: list[SearchResult] = []
        limit = _rerank_pool_limit(pool)
        if 0 < limit < len(candidates):
            ordered = sorted(
                candidates,
                key=lambda r: (r.score, r.similarity_pct),
                reverse=True,
            )
            candidates, tail = ordered[:limit], ordered[limit:]
        # rerank() takes (text, payload-ish) pairs. We pass each candidate's
        # text + a dict that lets us reconstruct the SearchResult. In a
        # contextualized corpus that text is the stored search_text (an
        # LLM-written line situating the chunk, then the chunk): a fragment like
        # "yeah restart it" only scores well once the model can see what "it"
        # is. On the gold set (2026-12-02) this lifted chats+cli MRR from .570
        # to .647 over scoring the bare chunk.
        texts = self._rerank_texts(candidates)
        pairs = [(texts.get(c.chunk_id) or c.chunk, c) for c in candidates]
        scored = _rerank(query, pairs, model_name or DEFAULT_RERANKER)
        out: list[SearchResult] = []
        for score, r in scored:
            # The cross-encoder score IS the canonical relevance signal when
            # reranking is on: it's the single number that best approximates
            # P(relevant), computed identically for every hit regardless of
            # which retriever found it. So the displayed pct comes from it via
            # one calibrated sigmoid (_rerank_to_pct), replacing the per-hit
            # cosine/BM25 mix. The earlier "everything lands at 50%" problem is
            # solved by the steep, properly-centered calibration (center 0.57,
            # slope 35) instead of the naive score*100. Raw rerank score is
            # kept in explain for inspection; sort order is the rerank order.
            r.score = float(score)
            r.similarity_pct = _rerank_to_pct(float(score))
            r.explain = {**(r.explain or {}), "rerank_score": float(score)}
            if "rerank" not in r.matched_by:
                r.matched_by = [*r.matched_by, "rerank"]
            out.append(r)
        # `scored` is sorted by reranker score desc, and we appended in that
        # order -- so `out` already reflects the reranked ordering. MMR selects
        # top_k from it using the rerank score as relevance, skipping
        # near-clones; re-sorting `selected` by `key` afterward ensures the
        # displayed order stays monotonic in relevance even when MMR's
        # diversity penalty picked a lower-relevance candidate ahead of a
        # higher-relevance one. Do NOT re-sort by similarity_pct here.
        key = lambda r: r.explain.get("rerank_score", 0.0)
        if getattr(self.settings, "rerank_prior", False):
            self._apply_rerank_prior(out)
            out.sort(key=lambda r: r.explain["rerank_ranked"], reverse=True)
            key = lambda r: r.explain["rerank_ranked"]
        selected = mmr_select(out, top_k, key=key)
        selected.sort(key=key, reverse=True)
        if tail and len(selected) < top_k:
            # Backfill from the unscored tail, in fusion order. These carry no
            # rerank_score and are NOT marked as reranked: the model never saw
            # them, so claiming it did would misreport why they are here (and
            # would let an unscored hit's calibrated-looking pct be compared
            # against a real one). They sit strictly below the reranked head.
            selected = selected + tail[:top_k - len(selected)]
        return selected

    def _apply_rerank_prior(self, results: list[SearchResult]) -> None:
        """Weight each reranker score by its corpus's rank weight.

        Weight only, not recency decay. Measured 2026-10-10: applying the
        45-day chats decay after the reranker halved every transcript older
        than a couple of months and took chats hit@3 from 31/44 to 0/44.
        Decay keeps doing its job before the reranker, choosing the pool.

        The weight goes on the raw cross-encoder score, not similarity_pct:
        the calibrated percent is steep around its centre, so a 1.25 weight
        on it would decide almost nothing. similarity_pct is left as the
        reranker's own value.
        """
        corpora: dict[str, Corpus | None] = {}
        for r in results:
            if r.corpus not in corpora:
                try:
                    corpora[r.corpus] = self.registry.get(r.corpus, include_sources=False)
                except Exception:  # noqa: BLE001 -- an unknown corpus gets no prior
                    corpora[r.corpus] = None
            corpus = corpora[r.corpus]
            prior = (getattr(corpus, "rank_weight", 1.0) or 1.0) if corpus else 1.0
            r.explain["rerank_prior"] = prior
            r.explain["rerank_ranked"] = r.explain.get("rerank_score", 0.0) * prior
            r.score = float(r.explain["rerank_ranked"])

    def _search_admission_timeout(self) -> float | None:
        """Seconds one corpus gets to admit a search; None waits."""
        timeout = getattr(self.settings, "search_lock_timeout_s", 10.0)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            return 10.0
        return timeout if timeout > 0 else None

    def _search_one(
        self,
        corpus: Corpus,
        query: str,
        top_k: int,
        mode: SearchMode,
        explain: bool = False,
        query_vectors: _QueryVectorMemo | None = None,
        timer: _StageTimer | None = None,
        user_filters: list[str] | None = None,
        effective_filters: list[str] | None = None,
    ) -> list[SearchResult]:
        # LockTimeout leaves this corpus in search()'s failures list, which an
        # unscoped search reports as a warning beside the corpora that did
        # answer. The alternative is the whole call hanging on one busy corpus.
        # Acquire the shared read lock BEFORE checking for pending mutations:
        # if a live writer holds the write lock, the read lock queues until the
        # writer finishes (at which point the journal marker is already gone).
        # Only if a journal marker still exists inside the read lock (meaning
        # a prior writer crashed without a live lock holder) do we drop out to
        # recover under the write lock.
        timeout = self._search_admission_timeout()
        if user_filters is None and timer is not None:
            user_filters = timer.user_filters
        if effective_filters is None and timer is not None:
            effective_filters = timer.effective_filters
        needs_sources = any(
            f.removeprefix("-").startswith(("source:", "source_path:"))
            for f in (user_filters or [])
        )
        queued = time.monotonic()
        needs_recovery = False
        with self.locks.read(corpus.name, timeout=timeout):
            if self._has_pending_recovery(corpus.name):
                needs_recovery = True
            else:
                waited = time.monotonic() - queued
                if timer is not None:
                    timer.add("admit", waited)
                if waited >= SLOW_ADMISSION_S:
                    logger.warning(
                        "corpus %s took %.1fs to admit a search", corpus.name, waited
                    )
                corpus = self.registry.get(corpus.name, include_sources=needs_sources)
                return self._search_one_locked(
                    corpus,
                    query,
                    top_k,
                    mode,
                    explain,
                    query_vectors,
                    timer,
                    user_filters=user_filters,
                    effective_filters=effective_filters,
                )

        if needs_recovery:
            self._recover_if_pending(corpus.name)
        with self.locks.read(corpus.name, timeout=timeout):
            waited = time.monotonic() - queued
            if timer is not None:
                # Time spent queued behind an indexer's write lock: the gap
                # between `retrieve` and the stage sums when a corpus is busy.
                timer.add("admit", waited)
            if waited >= SLOW_ADMISSION_S:
                logger.warning(
                    "corpus %s took %.1fs to admit a search", corpus.name, waited
                )
            # A migration/delete may have completed while query assembly was
            # selecting corpora. Re-resolve metadata inside admission.
            corpus = self.registry.get(corpus.name, include_sources=needs_sources)
            return self._search_one_locked(
                corpus,
                query,
                top_k,
                mode,
                explain,
                query_vectors,
                timer,
                user_filters=user_filters,
                effective_filters=effective_filters,
            )

    def _search_one_locked(
        self,
        corpus: Corpus,
        query: str,
        top_k: int,
        mode: SearchMode,
        explain: bool = False,
        query_vectors: _QueryVectorMemo | None = None,
        timer: _StageTimer | None = None,
        user_filters: list[str] | None = None,
        effective_filters: list[str] | None = None,
    ) -> list[SearchResult]:
        collection = _collection_for(corpus.name)
        timer = timer or _StageTimer()
        if top_k <= 0:
            return []
        fetch_k = max(CANDIDATE_POOL, top_k)

        bm25_known_empty = False
        if mode in ("hybrid", "bm25") and isinstance(self.bm25, BM25SqliteStore):
            with timer.measure("bm25"):
                expected = corpus.chunk_count or self.store.count(collection)
                if not expected:
                    consistent = True
                    bm25_known_empty = True
                else:
                    consistent = (
                        self.bm25.exists(corpus.name)
                        and self.bm25.count(corpus.name) == expected
                    )
                    if not consistent and corpus.chunk_count:
                        # Fast path used cached registry chunk_count; verify against
                        # Qdrant (canonical) before rejecting search so stale
                        # count_drift does not mask a consistent SQLite sidecar.
                        live = self.store.count(collection)
                        if live > 0:
                            consistent = (
                                self.bm25.exists(corpus.name)
                                and self.bm25.count(corpus.name) == live
                            )
            if not consistent:
                raise CorpusError(
                    f"BM25 SQLite index missing or inconsistent for {corpus.name}; "
                    f"run vecgrep bm25 rebuild {corpus.name} before searching"
                )

        allowed_sources: set[str] | None = None
        qdrant_filter = None
        has_unpushed = False
        if user_filters:
            if not timer.filters_validated and _has_invalid_filter(user_filters):
                return []
            if not _corpus_matches_filters(corpus.name, user_filters):
                return []
            allowed_sources = _filter_corpus_sources(corpus, user_filters)
            if allowed_sources is not None and not allowed_sources:
                return []
        filter_now = timer.filter_now if timer.filter_now is not None else time.time()
        if mode == "bm25":
            pass
        elif allowed_sources is None and timer.base_has_unpushed is not None:
            qdrant_filter = timer.base_qdrant_filter
            has_unpushed = timer.base_has_unpushed
        else:
            qdrant_filter, has_unpushed = _build_qdrant_filter(
                effective_filters or [], allowed_sources=allowed_sources, now=filter_now
            )

        qdrant_fetch_k = (
            max(fetch_k * 8, 400) if has_unpushed else fetch_k
        )
        bm25_supports_payload_filter = isinstance(self.bm25, (BM25SqliteStore, BM25Store))
        bm25_fetch_k = (
            fetch_k
            if bm25_supports_payload_filter
            else (
                max(fetch_k * 8, 400)
                if user_filters and _has_non_source_filters(user_filters)
                else fetch_k
            )
        )

        is_priv = timer.is_priv if timer.is_priv is not None else private_audience()
        allow_retired = bool(timer.allow_retired) and is_priv
        can_skip_payload_filter = is_priv and (
            allow_retired or "meta.status=active" in (effective_filters or ())
        )
        compiled_filter = (
            timer.compiled_filter
            if timer.compiled_filter is not None
            else _compile_payload_filter(
                effective_filters or [], default_active=True, now=filter_now
            )
        )

        def _payload_visible(payload: dict, fallback_id: str = "") -> bool:
            meta = payload.get("metadata") or {}
            if is_expired(meta):
                timer.record_expired(corpus.name, str(payload.get("source_id") or fallback_id))
                return False
            if opt_in_withheld(meta):
                return False
            if is_retired(meta) and not allow_retired:
                timer.record_retired(corpus.name, str(payload.get("source_id") or fallback_id))
                return False
            return True

        def eligible_payload(payload: dict) -> bool:
            if not _payload_visible(payload):
                return False
            return compiled_filter(payload)

        raw_query = getattr(timer, "raw_query", None) or query
        if timer.q_toks is not None and timer.unique_q is not None and timer.q_set is not None:
            q_toks = timer.q_toks
            unique_q = timer.unique_q
            q_set = timer.q_set
            structured_codes = timer.structured_codes or ()
            quoted_phrases = timer.quoted_phrases or ()
            symbols = timer.symbols
            literal_query = bool(timer.literal_query)
        else:
            q_toks = query_tokens(query)
            unique_q = list(dict.fromkeys(q_toks))
            q_set = set(unique_q)
            structured_codes = extract_structured_codes(raw_query)
            quoted_phrases = extract_quoted_phrases(raw_query)
            symbols = extract_query_symbols(raw_query)
            literal_query = _is_literal_query(raw_query, symbols, structured_codes)
        # Merged natural-language searches judge dense noise at scope level
        # (see _StageTimer.defer_abstention): a hard per-corpus cosine cliff
        # would hide a near-floor semantic match in one corpus while keyword
        # look-alikes in others still surface lexically. Admit a narrow band
        # below the floor; they compete on calibrated confidence, and the
        # scope-level abstention still drops everything when all are weak.
        floor_slack = (
            MERGED_SCOPE_FLOOR_SLACK
            if mode == "hybrid" and timer.defer_abstention and not literal_query
            else 0.0
        )
        # Only lexical features depend solely on the ordered query tokens,
        # literal codes and chunk text. Never reuse eligibility or final ranks.
        query_digest = hashlib.sha256(
            json.dumps((q_toks, structured_codes)).encode()
        ).digest()
        query_hasher = hashlib.sha256(query_digest)
        word_sources: dict[str, tuple[str, bytes]] = {}
        chunk_words: dict[str, list[str]] = {}
        coverage_local: dict[str, tuple[int, int, float]] = {}
        prox_local: dict[str, float] = {}

        def _word_source(cid: str, payload: dict) -> tuple[str, bytes]:
            source = word_sources.get(cid)
            if source is None:
                text = _lexical_text(payload)
                h = query_hasher.copy()
                h.update(text.encode("utf-8", "surrogatepass"))
                source = word_sources[cid] = (text, h.digest())
            return source

        def _chunk_words(cid: str, payload: dict) -> list[str]:
            words = chunk_words.get(cid)
            if words is None:
                text, _ = _word_source(cid, payload)
                words = tokenize(text)
                chunk_words[cid] = words
            return words

        def _coverage_for(cid: str, payload: dict) -> tuple[int, int, float]:
            score = coverage_local.get(cid)
            if score is not None:
                return score
            _, key = _word_source(cid, payload)
            score = _coverage_scores.get(key)
            if score is None:
                score = lexical_coverage(
                    unique_q, _chunk_words(cid, payload), allow_morph=True
                )
                _coverage_scores.put(key, score)
            coverage_local[cid] = score
            return score

        def _prox_for(cid: str, payload: dict) -> float:
            if not structured_codes and len(q_toks) < 2:
                return 1.0
            local_boost = prox_local.get(cid)
            if local_boost is not None:
                return local_boost
            existing = word_sources.get(cid)
            if existing is None:
                word_text, key = _word_source(cid, payload)
                text = word_text
            else:
                word_text, key = existing
                text = _lexical_text(payload)
                # A vector hit may supply different raw text for the same ID.
                # Preserve BM25's token source even when coverage was a cache hit.
                if text != word_text:
                    key += hashlib.sha256(
                        text.encode("utf-8", "surrogatepass")
                    ).digest()
            cached = _proximity_scores.get(key)
            if cached is not None:
                prox_local[cid] = cached
                return cached
            raw_text = text.lower()
            if not raw_text:
                prox_local[cid] = 1.0
                return 1.0
            if not structured_codes:
                hits = 0
                for qt in unique_q:
                    if qt in raw_text:
                        hits += 1
                        if hits >= 2:
                            break
                if hits < 2:
                    _proximity_scores.put(key, 1.0)
                    prox_local[cid] = 1.0
                    return 1.0
            boost = proximity_boost(
                structured_codes, q_toks, q_set, _chunk_words(cid, payload), raw_text
            )
            _proximity_scores.put(key, boost)
            prox_local[cid] = boost
            return boost

        def _lit_boost_for(payload: dict) -> float:
            if not structured_codes and not quoted_phrases:
                return 1.0
            raw_text = _lexical_text(payload).lower()
            return exact_literal_match_boost(structured_codes, quoted_phrases, raw_text)

        def _filter_bm25_hits(
            hits_local: list[tuple[str, float, dict]],
        ) -> list[tuple[str, float, dict]]:
            # Always enforce audience/expiry/retirement before scoring so a
            # backend that skips payload_filter cannot leak bm25_max from a
            # withheld document.
            out_hits: list[tuple[str, float, dict]] = []
            check_filters = bool(effective_filters and not bm25_supports_payload_filter)
            for cid, score, payload in hits_local:
                if not _payload_visible(payload, cid):
                    continue
                if check_filters and not (
                    (
                        not user_filters
                        and "status" not in (payload.get("metadata") or {})
                    )
                    or compiled_filter(payload)
                ):
                    continue
                out_hits.append((cid, score, payload))
            return out_hits

        supports_raw_bm25 = isinstance(self.bm25, (BM25Store, BM25SqliteStore))

        def _run_bm25_query(
            q_str: str, k_limit: int, *, apply_coverage: bool = True
        ) -> list[tuple[str, float, dict]]:
            if isinstance(self.bm25, BM25SqliteStore):
                kw_sql: dict[str, Any] = {
                    "top_k": k_limit,
                    "source_ids": allowed_sources,
                    "payload_filter": eligible_payload,
                    "filter_clauses": effective_filters,
                    "default_active": True,
                    "now": filter_now,
                    "filter_is_standard_eligible": can_skip_payload_filter,
                }
                if not apply_coverage:
                    kw_sql["apply_coverage"] = False
                return self.bm25.search(corpus.name, q_str, **kw_sql)
            kw: dict[str, Any] = {"top_k": k_limit, "payload_filter": eligible_payload}
            if allowed_sources is not None:
                kw["source_ids"] = allowed_sources
            if not apply_coverage and supports_raw_bm25:
                kw["apply_coverage"] = False
            return self.bm25.search(corpus.name, q_str, **kw)

        def _run_bm25() -> list[tuple[str, float, dict]]:
            with timer.measure("bm25"):
                hits_local = _run_bm25_query(query, bm25_fetch_k)
            hits_local = _filter_bm25_hits(hits_local)

            # Lightweight morphological candidate rescue when exact tokens do not
            # yield any full-coverage hit. Uses the store's public coverage_config()
            # and leaves exact-match, filter, and coverage-disabled modes untouched.
            cov_mode, cov_exp, cov_disabled = coverage_config()
            if unique_q and not cov_disabled and cov_mode == "penalty":
                has_full_exact = any(
                    _coverage_for(cid, payload)[0] == len(unique_q)
                    for cid, _score, payload in hits_local[:12]
                )
                if not has_full_exact:
                    variant_tokens = build_morph_variants(unique_q)
                    morph_hits: list[tuple[str, float, dict]] = []
                    if variant_tokens and supports_raw_bm25:
                        with timer.measure("bm25"):
                            morph_hits = _run_bm25_query(
                                " ".join(variant_tokens),
                                min(fetch_k, 30),
                                apply_coverage=False,
                            )
                        morph_hits = _filter_bm25_hits(morph_hits)
                    if morph_hits or hits_local:
                        hits_local = merge_morph_hits(
                            hits_local,
                            morph_hits,
                            unique_q,
                            _chunk_words,
                            penalty_exp=cov_exp,
                            coverage_fn=_coverage_for,
                        )
            return hits_local[:fetch_k]

        vector_failed = False

        def _run_vector() -> list[StoredHit]:
            nonlocal vector_failed
            try:
                # Use the failover-aware embed so a backend that died mid-session
                # (primary Ollama down) re-resolves to the fallback instead of
                # raising forever on a stale cached backend.
                with timer.measure("embed"):
                    qv = (
                        query_vectors.get(corpus)
                        if query_vectors is not None
                        else self._embed_query_singleflight(corpus, query)
                    )
                with timer.measure("vector"):
                    if qdrant_filter is not None:
                        hits_local = self.store.search(
                            collection,
                            qv,
                            top_k=qdrant_fetch_k,
                            query_filter=qdrant_filter,
                        )
                    else:
                        hits_local = self.store.search(
                            collection, qv, top_k=qdrant_fetch_k
                        )
                raw_count = len(hits_local)
                # Drop sub-noise vector hits before they reach fusion (see
                # COSINE_FLOOR_MARGIN). Gentle by default; keeps the real signal band.
                floor = _cosine_floor(corpus.embed_model, floor_slack)
                if floor > 0.0:
                    hits_local = [h for h in hits_local if h.score >= floor]
                after_floor = len(hits_local)
                visible_vec: list[StoredHit] = []
                for h in hits_local:
                    meta = h.metadata or {}
                    if is_expired(meta):
                        sid = str(getattr(h, "source_id", "") or _hit_payload(h).get("source_id") or "")
                        timer.record_expired(corpus.name, sid)
                        continue
                    if opt_in_withheld(meta):
                        continue
                    if is_retired(meta) and not allow_retired:
                        sid = str(getattr(h, "source_id", "") or _hit_payload(h).get("source_id") or "")
                        timer.record_retired(corpus.name, sid)
                        continue
                    visible_vec.append(h)
                hits_local = visible_vec
                if effective_filters:
                    hits_local = [
                        h
                        for h in hits_local
                        if (
                            not user_filters
                            and "status" not in (h.metadata or {})
                        )
                        or compiled_filter(_hit_payload(h))
                    ]
                timer.record_vector(
                    raw=raw_count, kept=after_floor, failed=False, corpus_name=corpus.name
                )
                return hits_local[:fetch_k]
            except (EmbedBackendError, SearchBackendError, TimeoutError, ConnectionError) as exc:
                if mode != "hybrid":
                    raise
                vector_failed = True
                reason = _vector_failure_reason(exc)
                logger.warning(
                    "vector search degraded to bm25 for corpus=%s (%s)",
                    corpus.name,
                    reason,
                )
                timer.record_vector(raw=0, kept=0, failed=True, corpus_name=corpus.name)
                with timer._lock:
                    timer.warnings.append(SearchWarning(
                        corpus=corpus.name, code="vector_unavailable",
                        message=f"Vector search is unavailable ({reason}); results use keyword search only.",
                    ))
                return []

        vector_hits: list[StoredHit] = []
        bm25_hits: list[tuple[str, float, dict]] = []

        if mode == "hybrid":
            if bm25_known_empty or (supports_raw_bm25 and not q_toks):
                vector_hits = _run_vector()
            elif query_vectors is None and self._search_runtime().workers > 1:
                bm25_fut = timer.submit(
                    self._search_runtime().io_executor, "bm25_queue", _run_bm25
                )
                try:
                    vector_hits = _run_vector()
                    bm25_hits = bm25_fut.result()
                except BaseException:
                    bm25_fut.cancel()
                    _wait_futures((bm25_fut,))
                    raise
            elif query_vectors is not None and not query_vectors.is_ready(corpus):
                # Embedding is still in flight on the calling thread (`prefetch_distinct`);
                # run BM25 immediately instead of parking this worker behind HTTP.
                bm25_hits = _run_bm25()
                vector_hits = _run_vector()
            else:
                vector_hits = _run_vector()
                bm25_hits = _run_bm25()
        elif mode == "vector":
            vector_hits = _run_vector()
        elif mode == "bm25":
            if not bm25_known_empty:
                bm25_hits = _run_bm25()

        half_life = corpus.decay_half_life_days
        weight = getattr(corpus, "rank_weight", 1.0) or 1.0
        now = time.time()

        if mode == "vector":
            scored_vec: list[tuple[float, int, StoredHit]] = []
            for rank, h in enumerate(vector_hits):
                pl = _hit_payload(h)
                decay = _recency_factor(pl.get("doc_timestamp"), half_life, now)
                weighted = float(h.score) * decay * weight * definition_boost(symbols, pl)
                scored_vec.append((weighted, rank, h))
            scored_vec.sort(key=lambda item: item[0], reverse=True)
            out: list[SearchResult] = []
            for weighted, rank, h in scored_vec[:top_k]:
                r = _hit_to_result(h, ["vector"], model=corpus.embed_model)
                # Always include raw vector_cosine + rank so the UI can
                # re-derive display % under user-tuned calibration without
                # re-querying. Cheap, never sensitive.
                r.explain = {"vector_cosine": float(h.score), "vector_rank": rank + 1}
                r.score = weighted
                out.append(r)
            return out

        if mode == "bm25":
            out = []
            max_score = max((s for _, s, _ in bm25_hits), default=0.0)
            scored_bm25: list[tuple[float, float, int, str, float, dict]] = []
            for rank, (cid, score, payload) in enumerate(bm25_hits):
                decay = _recency_factor(payload.get("doc_timestamp"), half_life, now)
                dboost = definition_boost(symbols, payload)
                prox = _prox_for(cid, payload)
                lit_boost = _lit_boost_for(payload)
                weighted = float(score) * decay * weight * dboost * prox * lit_boost
                scored_bm25.append((weighted, dboost, rank, cid, score, payload))
            scored_bm25.sort(key=lambda item: (item[0], item[1]), reverse=True)
            selected = scored_bm25[:top_k]
            missing = [
                cid for _, _, _, cid, _, payload in selected
                if "context_before" not in payload
            ]
            hydrated = self.store.get_many_by_id(collection, missing) if missing else {}
            for weighted, _dboost, rank, cid, score, payload in selected:
                if "context_before" not in payload:
                    payload = hydrated.get(cid) or payload
                r = _bm25_to_result(corpus.name, cid, score, payload, ["bm25"], max_score=max_score)
                r.score = weighted
                r.explain = {
                    "bm25_score": float(score),
                    "bm25_rank": rank + 1,
                    "bm25_max": float(max_score),
                }
                out.append(r)
            return out

        # mode == "hybrid": Score-aware Reciprocal Rank Fusion.
        # Modulates vector RRF by calibrated cosine strength and BM25 RRF by
        # lexical coverage & relative BM25 strength so weak single-term lexical
        # hits do not override high-confidence semantic matches, while exact
        # multi-term hits retain full lexical weight.
        rrf: dict[str, float] = {}
        sources: dict[str, list[str]] = {}
        payloads_by_id: dict[str, dict] = {}
        vector_score_by_id: dict[str, float] = {}
        vector_rank_by_id: dict[str, int] = {}
        bm25_score_by_id: dict[str, float] = {}
        bm25_rank_by_id: dict[str, int] = {}

        cal_center, cal_slope = _calibration_for(corpus.embed_model)
        max_vec_pct = 0.0
        max_vec_logit = -60.0
        vec_pct_by_id: dict[str, float] = {}
        vec_logit_by_id: dict[str, float] = {}
        vec_cids: list[str] = []
        for rank, hit in enumerate(vector_hits):
            cid = _id_for(hit)
            if not cid:
                continue
            vec_cids.append(cid)
            cos_clamped = max(-1.0, min(1.0, float(hit.score)))
            vec_logit = cal_slope * (cos_clamped - cal_center)
            vec_pct = _cosine_to_pct(hit.score, center=cal_center, slope=cal_slope)
            if vec_pct > max_vec_pct:
                max_vec_pct = vec_pct
            if vec_logit > max_vec_logit:
                max_vec_logit = vec_logit
            vec_pct_by_id[cid] = vec_pct
            vec_logit_by_id[cid] = vec_logit
            sources.setdefault(cid, []).append("vector")
            payloads_by_id[cid] = _hit_payload(hit)
            vector_score_by_id[cid] = hit.score
            vector_rank_by_id[cid] = rank + 1

        bm25_w = _bm25_fusion_weight(corpus)
        # Dense-gated lexical evidence: for natural-language (non-literal)
        # queries with a healthy, calibrated dense channel, a BM25 hit counts
        # in proportion to how semantically plausible the dense channel finds
        # the same chunk. Keyword-stuffed chunks the embedder rates as noise
        # can no longer outvote a confident semantic match (within a corpus
        # or across corpora). Literal queries (codes, identifiers, quoted
        # phrases) keep full lexical weight.
        gate_lexical = (
            not vector_failed
            and (
                corpus.embed_backend != "stub"
                or _is_calibrated_model(corpus.embed_model)
            )
            and _cosine_floor(corpus.embed_model) > 0.0
            and not literal_query
        )
        # A lexical hit the (healthy) dense channel did not return above its
        # noise floor must match a minimum share of a long query's terms, or
        # carry one of its literal codes; otherwise it is incidental overlap.
        # With the dense channel down, BM25 is the only evidence: keep it all.
        required_terms = 0 if vector_failed else min_should_match(len(unique_q), unique_q)
        has_lexical_evidence = False
        has_joint_evidence = False
        bm25_eff_cov_by_id: dict[str, float] = {}
        kept_bm25_rank = 0
        for cid, score, payload in bm25_hits:
            n_exact, n_morph, eff_cov = _coverage_for(cid, payload)
            has_code = _has_query_code(structured_codes, payload)
            has_quoted = bool(quoted_phrases) and has_quoted_phrase(
                quoted_phrases,
                _lexical_text(payload).lower(),
            )
            has_exact_lit = has_code or has_quoted
            meets_minimum = n_exact + n_morph >= required_terms
            if (
                not meets_minimum
                and cid not in vector_score_by_id
                and not has_exact_lit
            ):
                continue
            if eff_cov >= BM25_LONG_QUERY_COVERAGE or has_exact_lit:
                has_lexical_evidence = True
            if meets_minimum and vec_pct_by_id.get(cid, 0.0) >= RELEVANCE_RELATED_PCT:
                has_joint_evidence = True
            kept_bm25_rank += 1
            sources.setdefault(cid, []).append("bm25")
            existing_pl = payloads_by_id.get(cid)
            if existing_pl is None:
                payloads_by_id[cid] = payload
            elif payload.get("search_text") and not existing_pl.get("search_text"):
                existing_pl["search_text"] = payload["search_text"]
            bm25_score_by_id[cid] = score
            bm25_rank_by_id[cid] = kept_bm25_rank
            bm25_eff_cov_by_id[cid] = eff_cov

        if not vector_failed and (not has_joint_evidence or not has_lexical_evidence):
            for cid in vec_cids:
                if cid in bm25_score_by_id:
                    continue
                if vec_pct_by_id.get(cid, 0.0) < RELEVANCE_RELATED_PCT:
                    continue
                pl = payloads_by_id[cid]
                n_exact, n_morph, eff_cov = _coverage_for(cid, pl)
                has_code = _has_query_code(structured_codes, pl)
                has_quoted = bool(quoted_phrases) and has_quoted_phrase(
                    quoted_phrases,
                    _lexical_text(pl).lower(),
                )
                has_exact_lit = has_code or has_quoted
                if eff_cov >= BM25_LONG_QUERY_COVERAGE or has_exact_lit:
                    has_lexical_evidence = True
                if n_exact + n_morph >= required_terms:
                    has_joint_evidence = True
                if has_joint_evidence and has_lexical_evidence:
                    break

        max_bm25 = max(bm25_score_by_id.values(), default=0.0)

        # For long prose, a below-center cosine can reflect a single incidental
        # word. Accept that borderline band only when the SAME related chunk
        # meets the lexical minimum. Strong lexical or semantic matches can
        # still stand alone, including paraphrases with no words in common.
        needs_support = gate_lexical and required_terms > 0 and not has_joint_evidence
        dense_threshold = 50.0 if needs_support else RELEVANCE_RELATED_PCT
        if (
            not vector_failed
            and _cosine_floor(corpus.embed_model) > 0.0
            and max_vec_pct < dense_threshold
            and not has_lexical_evidence
            and not (
                symbols
                and any(
                    definition_boost(symbols, pl) > 1.0
                    for pl in payloads_by_id.values()
                )
            )
        ):
            if not timer.defer_abstention:
                return []
            timer.mark_abstained(corpus.name)

        # Recency decay: multiply each candidate's RRF score by its decay
        # factor BEFORE truncating to top_k, so a fresh chunk just outside the
        # window can be rescued above a stale one and lexical closeness can't
        # float stale content to the top. No-op when the corpus has no
        # half-life or the chunk has no timestamp (factor 1.0).
        # Cross-corpus rank weight rides the same multiplier: neutral (1.0)
        # within a single corpus, decisive when corpora compete in a merged
        # search (curated shelves above the transcript firehose).
        decay_by_id: dict[str, float] = {}
        decayed: dict[str, float] = {}
        prox_by_id: dict[str, float] = {}
        lit_boost_by_id: dict[str, float] = {}
        def_boost_by_id: dict[str, float] = {}
        # Fold phrase proximity and exact literal boosts into pre-decay
        # `rrf[cid]` before applying recency decay so
        # `score == explain["rrf"] * explain["decay"]` holds.
        # A definition of the queried symbol outranks lines that only mention it.
        for cid, pl in payloads_by_id.items():
            # Under dense-gated NL fusion, proximity only scales the gated BM25
            # term, so skip tokenizing vector-only chunks.
            prox = (
                _prox_for(cid, pl)
                if (not gate_lexical or cid in bm25_score_by_id)
                else 1.0
            )
            lit_boost = _lit_boost_for(pl)
            vr_one = vector_rank_by_id.get(cid)
            br_one = bm25_rank_by_id.get(cid)
            pre_decay = _hybrid_rrf_score(
                vec_pct=vec_pct_by_id.get(cid),
                vec_logit=vec_logit_by_id.get(cid),
                vec_rank=(vr_one - 1) if vr_one is not None else None,
                ref_max_logit=max_vec_logit,
                bm25_score=bm25_score_by_id.get(cid),
                bm25_rank=(br_one - 1) if br_one is not None else None,
                ref_max_bm25=max_bm25,
                eff_cov=bm25_eff_cov_by_id.get(cid, 0.0),
                bm25_w=bm25_w,
                prox=prox,
                lit_boost=lit_boost,
                gate_lexical=gate_lexical,
            )
            rrf[cid] = pre_decay
            prox_by_id[cid] = prox
            lit_boost_by_id[cid] = lit_boost
            ts = pl.get("doc_timestamp")
            factor = _recency_factor(ts, half_life, now)
            decay_by_id[cid] = factor
            dboost = definition_boost(symbols, pl)
            def_boost_by_id[cid] = dboost
            decayed[cid] = pre_decay * factor * weight * dboost

        fused = sorted(decayed.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        if timer.collect_fusion_meta and fused and not vector_failed:
            timer.record_fusion_meta(
                corpus.name,
                {
                    cid: {
                        "vec_pct": vec_pct_by_id.get(cid),
                        "vec_logit": vec_logit_by_id.get(cid),
                        "vec_cos": vector_score_by_id.get(cid),
                        "bm25_score": bm25_score_by_id.get(cid),
                        "eff_cov": bm25_eff_cov_by_id.get(cid, 0.0),
                        "bm25_w": bm25_w,
                        "prox": prox_by_id[cid],
                        "lit_boost": lit_boost_by_id[cid],
                        "gate_lexical": gate_lexical,
                        "decay": decay_by_id[cid],
                        "weight": weight,
                        "def_boost": def_boost_by_id[cid],
                    }
                    for cid, _ in fused
                },
            )
        missing = [
            cid for cid, _ in fused
            if "context_before" not in payloads_by_id[cid]
        ]
        hydrated = self.store.get_many_by_id(collection, missing) if missing else {}
        # For BM25-only display: rescale per-query so the top BM25 hit reads
        # at BM25_DISPLAY_TOP (below 40%) and weaker BM25 hits taper toward
        # BM25_DISPLAY_FLOOR. The raw fused RRF score is unchanged for ranking.

        out = []
        for cid, fused_score in fused:
            payload = payloads_by_id[cid]
            # A recovery-built BM25 sidecar omits the derived context fields;
            # Qdrant is canonical, so refetch when they are absent.
            if "context_before" not in payload:
                payload = hydrated.get(cid) or payload
            matched_by = sources.get(cid, [])
            # similarity_pct: pick the most informative signal for display.
            # When vector saw it, the calibrated cosine pct (after sigmoid)
            # already reflects semantic relevance, and it is ABSOLUTE — so it
            # is the number we show, even when BM25 also fired. When only BM25
            # saw it, fall back to rank-relative scaling so a strong keyword
            # hit doesn't read as "1.6% noise" (the raw RRF score for a
            # BM25-only hit).
            #
            # This used to be max(cos_pct, bm_pct) on the theory that
            # cross-modal confirmation should boost confidence. It does the
            # opposite: bm_pct is normalized against the best BM25 score in
            # THIS corpus for THIS query, so the top lexical hit always reads
            # ~BM25_DISPLAY_TOP regardless of absolute score, and max() let
            # that overwrite a weak semantic verdict. Measured 2026-09-09: one
            # chunk displayed 90.0 "strong" in hybrid and 25.8 "weak" in
            # vector mode — same chunk, same query. matched_by already tells a
            # caller both retrievers fired; it does not need to be smuggled
            # into the percentage.
            cos_pct = vec_pct_by_id.get(cid)
            bm_pct = None
            if max_bm25 > 0 and cid in bm25_score_by_id:
                ratio = bm25_score_by_id[cid] / max_bm25
                bm_pct = BM25_DISPLAY_FLOOR + (BM25_DISPLAY_TOP - BM25_DISPLAY_FLOOR) * ratio
            if cos_pct is not None:
                pct = cos_pct
            elif bm_pct is not None:
                pct = bm_pct
            else:
                # Should not happen — fused candidate must come from at
                # least one retriever. Defensive fallback at the floor.
                pct = BM25_DISPLAY_FLOOR
            r = _payload_to_result(
                payload,
                fused_score,
                pct,
                matched_by,
                chunk_id=cid if cid in vector_score_by_id else None,
            )
            # Always emit raw scores so the UI can re-derive display % under
            # user-tuned calibration. `rrf` is the pre-decay fusion score;
            # `decay` is the recency multiplier (1.0 when off); the result's
            # `score` is rrf * decay, i.e. the value that actually ranked it.
            r.explain = {"rrf": float(rrf[cid]), "decay": float(decay_by_id[cid])}
            if cid in vector_score_by_id:
                r.explain["vector_cosine"] = float(vector_score_by_id[cid])
                r.explain["vector_rank"] = vector_rank_by_id[cid]
            if cid in bm25_score_by_id:
                r.explain["bm25_score"] = float(bm25_score_by_id[cid])
                r.explain["bm25_rank"] = bm25_rank_by_id[cid]
                r.explain["bm25_max"] = float(max_bm25)
            out.append(r)
        # Final display sort happens in search() — _search_one returns RRF
        # order so the outer caller can fuse multi-corpus results sensibly.
        return out

    # ----- embed cache housekeeping ------------------------------------------------
    def cache_keep_set(self) -> dict[str, set[str]]:
        """{embed identity: shas of every text a REGISTERED corpus embedded}.

        Derived from qdrant, not from the cache, so it is exactly the set a
        re-index of any live corpus would ask the cache for. Identity is the
        backend's `name:model`, which is what CachedBackend keys rows under.
        Ingest embeds a chunk's search_text when it has one, so that is the
        text hashed here; hashing `text` let a sweep delete every code-chunk
        vector."""
        keep: dict[str, set[str]] = {}
        for c in self.registry.list():
            ident = f"{c.embed_backend}:{c.embed_model}"
            shas = keep.setdefault(ident, set())
            for _pid, payload in self.store.iter_payloads(
                _collection_for(c.name), include_payload_fields={"text", "search_text"}
            ):
                text = payload.get("search_text") or payload.get("text")
                if text:
                    shas.add(EmbedCache._sha(text))
        return keep


    def flush_embed_cache(self) -> None:
        """Land buffered LRU stamps. Called on server shutdown.

        Cache hits defer their last_used write (see cache._TOUCH_FLUSH_SECONDS);
        without this, every restart would discard up to one interval of reads
        and leave the whole cache looking equally cold to eviction.
        """
        if self._embed_cache is None:
            return
        try:
            self._embed_cache.flush_touches()
        except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work. bookkeeping only -- never block shutdown
            logger.warning("embed cache flush on shutdown failed: %s", exc)

    def cache_sweep(
        self,
        *,
        dry_run: bool = False,
        identities: list[str] | None = None,
        max_delete_fraction: float | None = None,
    ) -> dict:
        """Delete cached vectors no registered corpus references.

        The cache exists to make a re-index cheap; rows for chunks that no
        longer exist in any corpus (deleted sources, retired corpora, a
        chunker change) buy nothing and were making it effectively
        append-only. Returns {kept: {identity: n}, deleted: {identity: n},
        dry_run: bool}."""
        if self._embed_cache is None:
            return {"kept": {}, "deleted": {}, "dry_run": dry_run}
        keep = self.cache_keep_set()
        deleted = self._embed_cache.sweep(
            keep,
            identities=identities,
            dry_run=dry_run,
            max_delete_fraction=max_delete_fraction,
        )
        return {
            "kept": {k: len(v) for k, v in keep.items()},
            "deleted": deleted,
            "dry_run": dry_run,
        }

    # ----- corpus management ----------------------------------------------------
    def delete_corpus(self, name: str) -> None:
        with self.locks.write(name):
            self._cancel_visual_target(None, name)
            self._recover_corpus_locked(name)
            corpus = self.registry.get(name)
            self.mutations.write({
                "version": 1,
                "corpus": name,
                "operation": "delete_corpus",
                "phase": "prepared",
                "corpus_before": _journal_corpus(corpus),
            })
            self.store.drop_collection(_collection_for(corpus.name))
            record = self.mutations.read(name) or {}
            record["phase"] = "qdrant_done"
            self.mutations.write(record)
            self.bm25.drop(corpus.name)
            self._drop_explorer_catalog(corpus.name)
            record["phase"] = "bm25_done"
            self.mutations.write(record)
            self.registry.delete(name)
            record["phase"] = "registry_done"
            self.mutations.write(record)
            self.mutations.finish(name)

    def set_decay(self, name: str, half_life_days: float | None) -> Corpus:
        """Set (or clear, with None) a corpus's recency-decay half-life in days.

        No re-index needed — decay is applied at search time from the
        per-chunk doc_timestamp already in each payload.
        """
        if half_life_days is not None and (
            isinstance(half_life_days, bool) or not math.isfinite(half_life_days)
        ):
            raise ValueError("half-life must be a finite positive number (or omit to disable decay)")
        with self.locks.write(name):
            self._recover_corpus_locked(name)
            corpus = self.registry.get(name)
            if half_life_days is not None and half_life_days <= 0:
                raise CorpusError("half-life must be positive (or omit to disable decay)")
            corpus.decay_half_life_days = half_life_days
            self.registry.upsert(corpus)
            return corpus

    def set_bm25_weight(self, name: str, weight: float | None) -> Corpus:
        """Pin (or with None, unpin) a corpus's BM25 fusion weight."""
        if weight is not None and (
            isinstance(weight, bool) or not math.isfinite(weight)
        ):
            raise ValueError("bm25 weight must be a finite non-negative number (or omit to use the default)")
        with self.locks.write(name):
            self._recover_corpus_locked(name)
            corpus = self.registry.get(name)
            if weight is not None and weight < 0:
                raise CorpusError("bm25 weight must be >= 0 (or omit to use the default)")
            corpus.bm25_weight = None if weight is None else float(weight)
            self.registry.upsert(corpus)
            return corpus

    def set_rank_weight(self, name: str, weight: float | None) -> Corpus:
        """Set (or reset, with None) a corpus's cross-corpus rank weight."""
        if weight is not None and (
            isinstance(weight, bool) or not math.isfinite(weight)
        ):
            raise ValueError("rank weight must be a finite positive number (or omit to reset to 1.0)")
        with self.locks.write(name):
            self._recover_corpus_locked(name)
            corpus = self.registry.get(name)
            if weight is not None and weight <= 0:
                raise CorpusError("rank weight must be positive (or omit to reset to 1.0)")
            corpus.rank_weight = 1.0 if weight is None else weight
            self.registry.upsert(corpus)
            return corpus

    def set_corpus_context(
        self,
        name: str,
        description: str = "",
        use_for: list[str] | None = None,
        avoid_for: list[str] | None = None,
    ) -> Corpus:
        """Replace operator-authored routing metadata without re-indexing."""
        description = description.strip()
        use_for = [hint.strip() for hint in (use_for or [])]
        avoid_for = [hint.strip() for hint in (avoid_for or [])]
        if len(description) > 500:
            raise CorpusError("description must be at most 500 characters")
        for label, hints in (("use_for", use_for), ("avoid_for", avoid_for)):
            if len(hints) > 8:
                raise CorpusError(f"{label} accepts at most 8 hints")
            if any(not hint for hint in hints):
                raise CorpusError(f"{label} hints cannot be empty")
            if any(len(hint) > 240 for hint in hints):
                raise CorpusError(f"each {label} hint must be at most 240 characters")
        with self.locks.write(name):
            self._recover_corpus_locked(name)
            corpus = self.registry.get(name)
            corpus.description = description
            corpus.use_for = use_for
            corpus.avoid_for = avoid_for
            self.registry.upsert(corpus)
            return corpus

    def get_chunk_window(
        self,
        corpus_name: str,
        chunk_id: str,
        window: int,
        *,
        include_retired: bool = False,
    ) -> dict | None:
        """Return an expanded context window around a chunk.

        `window` is the number of chars on each side. Pass -1 for the full
        source. Returns None if the chunk can't be found in either store or is
        withheld from the caller's audience.
        """
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            payload = self.store.get_by_id(_collection_for(corpus.name), chunk_id)
            if payload is None:
                # Vector store missed — try BM25 in case this chunk only lives
                # there (shouldn't happen under normal indexing, but be safe).
                payload = self.bm25.get_by_id(corpus.name, chunk_id)
            if payload is None:
                return None
            if is_withheld(payload.get("metadata"), include_retired=include_retired) or is_expired(payload.get("metadata")):
                return None
            chunk_start = int(payload.get("chunk_start", 0))
            chunk_end = int(payload.get("chunk_end", 0))
            # An expanded window is explicitly asking to see past the chunk, so
            # resolve the whole document from the carrier rather than clamping to
            # the CONTEXT_CHARS stored alongside this chunk.
            source_text = payload.get("source_text", "") or ""
            if not source_text:
                source_text = self._source_text_for(
                    corpus.name, payload.get("source_id", "") or ""
                )
            if window < 0:
                before_start = 0
                after_end = len(source_text)
            else:
                before_start = max(0, chunk_start - window)
                after_end = min(len(source_text), chunk_end + window)
            return {
                "corpus": corpus.name,
                "chunk_id": chunk_id,
                "source_id": payload.get("source_id", ""),
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "before": source_text[before_start:chunk_start],
                "chunk": payload.get("text", "") or source_text[chunk_start:chunk_end],
                "after": source_text[chunk_end:after_end],
                "source_length": len(source_text),
                "window": window,
            }

    def _cancel_visual_target(self, source: str | None, corpus: str) -> None:
        queue_path = self.settings.home / "visual" / "queue.db"
        if queue_path.exists():
            from .ingestion.visual_queue import VisualQueue
            VisualQueue(queue_path).cancel_target(source, corpus)

    def delete_source(self, corpus_name: str, source_id: str) -> None:
        with self.locks.write(corpus_name):
            self._cancel_visual_target(source_id, corpus_name)
            self._recover_corpus_locked(corpus_name)
            corpus = self.registry.get(corpus_name)
            collection = _collection_for(corpus.name)
            target = replace(
                corpus,
                sources=[s for s in corpus.sources if s != source_id],
                source_hashes={
                    k: v
                    for k, v in corpus.source_hashes.items()
                    if k != source_id
                },
            )
            self.mutations.write({
                "version": 1,
                "corpus": corpus_name,
                "operation": "delete_source",
                "phase": "prepared",
                "source_id": source_id,
                "corpus_before": _journal_corpus(corpus),
                "corpus_target": _journal_corpus(target),
            })
            self.store.delete_by_source(collection, source_id)
            self.mutations.advance_phase(corpus_name, "qdrant_done")
            self.bm25.delete_by_source(corpus.name, source_id)
            catalog_sync_ok = (
                self.explorer_store.generation(corpus.name)
                == self._explorer_generation(corpus)
            )
            try:
                self.explorer_store.delete_source(corpus.name, source_id)
            except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                catalog_sync_ok = False
                logger.warning(
                    "explorer catalog delete failed for %s: %s",
                    corpus_name,
                    exc,
                )
            with self._explorer_cache_lock:
                self._explorer_cache.pop(corpus.name, None)
            self.mutations.advance_phase(corpus_name, "bm25_done")
            target.doc_count = len(target.sources)
            target.chunk_count = self.store.count(collection)
            target.updated_at = time.time()
            if self.ephemeral:
                self.registry._corpora[target.name] = target
            else:
                self.registry.upsert(target)
            if catalog_sync_ok:
                try:
                    self.explorer_store.set_generation(
                        target.name, self._explorer_generation(target)
                    )
                except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
                    logger.warning(
                        "explorer catalog commit failed for %s: %s",
                        corpus_name,
                        exc,
                    )
            self.mutations.advance_phase(corpus_name, "registry_done")
            self.mutations.finish(corpus_name)

    def discovery_corpus(self, name: str) -> Corpus:
        with self.locks.read(name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(name)
            entries = self._explorer_catalog_for(name).entries
            visible = {entry.source_id for entry in entries}
            corpus.sources = [sid for sid in corpus.sources if sid in visible]
            corpus.source_hashes = {sid: h for sid, h in corpus.source_hashes.items()
                                    if sid in visible}
            if not private_audience():
                corpus.doc_count = len(entries)
                corpus.chunk_count = sum(entry.chunk_count for entry in entries)
            return corpus

    def list_corpora(self) -> list[Corpus]:
        return [self.discovery_corpus(c.name) for c in self.registry.list(include_sources=False)]

    def corpus_summaries(self) -> list[Corpus]:
        return self.registry.list(include_sources=False)

    def _record_recovery_progress(
        self,
        corpus: Corpus,
        *,
        source_done: int,
        sources_total: int,
        chunks_done: int,
        active: bool,
    ) -> None:
        """Atomically publish coarse recovery progress for an off-box monitor."""
        path = self.settings.home / "recovery-progress.json"
        payload = {
            "corpus": corpus.name,
            "source_done": source_done,
            "sources_total": sources_total,
            "chunks_done": chunks_done,
            "last_progress_at": time.time(),
            "active": active,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary, path)

    def diagnose(self, *, corpora: set[str] | None = None) -> list[dict]:
        """Reconcile the registry against the vector store — the check that
        catches a corpus a Qdrant flap wiped, a count that drifted, or an
        orphan collection with no registry entry. One dict per issue found:

          {corpus, kind, detail, fixable}

        kind is one of:
          - "missing_collection": registry has the corpus but Qdrant has no
            points (0 or a 404'd collection). The classic post-flap data loss.
            Fixable iff every recorded source still exists on disk.
          - "count_drift": registry chunk_count != live Qdrant point count.
            Always fixable (recount, or re-index if sources exist).
          - "orphan_collection": a vecgrep__* collection with points but no
            registry entry — searchable via Qdrant but invisible to the app.
          - "orphaned_source": a verified missing file, eligible for purge
            from both backends. Carries an extra "source_id" key.
          - "source_loss_guard": uncertain inventory or excessive loss. No
            automatic repairs until verified. Reports counts without paths.
          - "source_path_aliases": multiple registered IDs resolve to the same
            existing file. Carries "groups" and "extra_sources". Requires manual
            canonical-coverage verification before deleting legacy IDs.
          - "embed_model_split": corpora on the same backend disagree about
            which embedding model to use. Not corruption — everything still
            answers — which is exactly why it hides. Ollama treats each model
            name as a separate model and only keeps OLLAMA_MAX_LOADED_MODELS
            resident, so any search crossing the split evicts and reloads.
            Measured on a live install 2026-08-18: 900 loads in 6 hours and
            embeds at 13-28s against a 0.13s warm baseline, presenting as
            "retrieval feels slow" for who knows how long. NOT auto-fixable:
            repointing a corpus is only safe when the two models emit the same
            vectors, which is a human call.

        Read-only. `reconcile()` acts on what this reports."""
        issues: list[dict] = []
        selected = set(corpora or ())
        all_corpora = self.registry.list(include_sources=False)
        registered_names = [
            c.name
            for c in all_corpora
            if not selected or c.name in selected
        ]

        # Majority is taken over EVERY corpus, not just the selected ones, so
        # `--corpora x` still compares x against the install rather than
        # against itself.
        by_backend: dict[str, list] = {}
        for c in all_corpora:
            by_backend.setdefault(c.embed_backend, []).append(c)
        majority: dict[str, str] = {}
        for backend, group in by_backend.items():
            models = [c.embed_model for c in group]
            if len(set(models)) > 1:
                majority[backend] = max(set(models), key=models.count)

        seen_registered: set[str] = set()
        for name in registered_names:
            with self.locks.read(name):
                if not self.registry.has(name):
                    continue
                c = self.registry.get(name)
                seen_registered.add(name)
                inventory = _source_inventory(c, self._indexed_dirs.get(name, {}))
                if inventory.reason:
                    issues.append({
                        "corpus": name,
                        "kind": "source_loss_guard",
                        "detail": f"refused={inventory.refused} reason={inventory.reason}",
                        "refused": inventory.refused,
                        "fixable": False,
                    })
                want = majority.get(c.embed_backend)
                if want is not None and c.embed_model != want:
                    issues.append({
                        "corpus": name,
                        "kind": "embed_model_split",
                        "detail": f"embed_model {c.embed_model!r} differs from the "
                                  f"{c.embed_backend!r} majority {want!r}; every "
                                  f"search crossing the two reloads the model",
                        "fixable": False,
                    })
                live = self.store.count(_collection_for(name))
                if live == 0 and c.chunk_count > 0:
                    srcs = list(c.sources or [])
                    have = len(srcs) - inventory.refused
                    issues.append({
                        "corpus": name,
                        "kind": "missing_collection",
                        "detail": f"registry has {c.chunk_count} chunks, vector store has 0"
                                  + (f"; {have}/{len(srcs)} sources available" if srcs else "; no source paths recorded"),
                        "fixable": bool(srcs) and have == len(srcs) and not inventory.reason,
                    })
                elif live != c.chunk_count:
                    issues.append({
                        "corpus": name,
                        "kind": "count_drift",
                        "detail": f"registry {c.chunk_count} vs vector store {live}",
                        "fixable": not inventory.reason,
                    })
                if not inventory.reason:
                    for src_id in inventory.missing:
                        issues.append({
                            "corpus": name,
                            "kind": "orphaned_source",
                            "source_id": src_id,
                            "detail": f"source no longer exists: {src_id}",
                            "fixable": True,
                        })

                groups = _source_path_aliases(
                    list(set(c.sources or []) | set(c.source_hashes or {}))
                )
                if groups:
                    extra = sum(len(group["source_ids"]) - 1 for group in groups)
                    issues.append({
                        "corpus": name,
                        "kind": "source_path_aliases",
                        "detail": f"{len(groups)} file(s) registered under multiple "
                                  f"path spellings ({extra} extra source IDs)",
                        "fixable": False,
                        "extra_sources": extra,
                        "groups": groups,
                    })

                if c.chunk_count > 0:
                    if not self.bm25.exists(name):
                        issues.append({
                            "corpus": name,
                            "kind": "missing_bm25",
                            "detail": f"registry has {c.chunk_count} chunks but the BM25 index is absent",
                            "fixable": live > 0 and not inventory.reason,
                        })
                    elif live > 0:
                        bm25_count = self.bm25.count(name)
                        if bm25_count != live:
                            issues.append({
                                "corpus": name,
                                "kind": "bm25_count_drift",
                                "detail": f"vector store {live} vs BM25 {bm25_count}",
                                "fixable": not inventory.reason,
                            })

        # Orphan collections: in Qdrant under our prefix, absent from registry.
        for coll in self.store.list_collections():
            cname = _corpus_from_collection(coll)
            if (
                cname
                and (not selected or cname in selected)
                and cname not in seen_registered
            ):
                with self.locks.read(cname):
                    if self.registry.has(cname):
                        continue
                    live = self.store.count(coll)
                    if live > 0:
                        issues.append({
                            "corpus": cname,
                            "kind": "orphan_collection",
                            "detail": f"{live} points in vector store, no registry entry",
                            "fixable": False,  # needs the source to rebuild the registry row
                        })
        return issues

    def reconcile(
        self,
        *,
        reindex: bool = False,
        corpora: set[str] | None = None,
    ) -> list[dict]:
        """Repair what diagnose() finds. Returns the actions taken (one dict per
        issue: {corpus, kind, action}).

        - count_drift → recount chunk_count from Qdrant (cheap, always safe).
        - missing_collection → only re-index from recorded sources when
          `reindex=True` AND every source still exists (embeds — not free).
        Otherwise reported as "needs_reindex" so a human decides.
        - orphan_collection → left alone (rebuilding the registry row needs the
          original source; reported for a human to `vecgrep index` it back)."""
        def rebuild_qdrant_only(corpus: Corpus) -> None:
            collection = _collection_for(corpus.name)
            resume_source_counts = self.store.source_counts(collection)
            sources = list(corpus.sources or [])
            completed = 0
            finished = False
            self._record_recovery_progress(
                corpus,
                source_done=0,
                sources_total=len(sources),
                chunks_done=self.store.count(collection),
                active=True,
            )
            try:
                for source_done, src in enumerate(sources, start=1):
                    self.index(
                        src,
                        corpus.name,
                        chunker_name=corpus.chunker,
                        force=True,
                        bypass_embed_cache=False,
                        update_bm25=False,
                        update_registry=False,
                        resume_source_counts=resume_source_counts,
                    )
                    completed = source_done
                    # Every source is a durable resume point. Avoid thousands of
                    # point-count calls during a normal run while still updating a
                    # monitor much more often than its ten-minute stale threshold.
                    if source_done % 16 == 0 or source_done == len(sources):
                        self._record_recovery_progress(
                            corpus,
                            source_done=source_done,
                            sources_total=len(sources),
                            chunks_done=self.store.count(collection),
                            active=True,
                        )
                # Publish health against the current sources only. Another
                # writer may have changed this corpus between recovered files.
                with self.locks.write(corpus.name):
                    current = self.registry.get(corpus.name)
                    check = _source_inventory(current, self._indexed_dirs.get(corpus.name, {}))
                    if current.sources != sources or check.reason or check.missing:
                        raise CorpusError("Sources changed during reindex. Verify the corpus before retrying.")
                    live_source_counts = self.store.source_counts(collection)
                    canonical_by_src: dict[str, str] = {}
                    srcs_by_canonical: dict[str, list[str]] = {}
                    for src in sources:
                        if src.startswith(("http://", "https://")) or "#" in src:
                            canonical = src
                        else:
                            try:
                                canonical = str(Path(src).resolve())
                            except (OSError, RuntimeError, ValueError):
                                canonical = src
                        canonical_by_src[src] = canonical
                        srcs_by_canonical.setdefault(canonical, []).append(src)
                    new_sources: list[str] = []
                    new_hashes: dict[str, str] = {}
                    seen_sources: set[str] = set()
                    for src in sources:
                        canonical = canonical_by_src[src]
                        should_remap = (
                            canonical != src
                            and len(srcs_by_canonical.get(canonical, ())) == 1
                            and canonical in live_source_counts
                        )
                        if should_remap:
                            if src in live_source_counts:
                                self.store.delete_by_source(collection, src)
                            effective_src = canonical
                        else:
                            effective_src = src
                        if effective_src not in seen_sources:
                            seen_sources.add(effective_src)
                            new_sources.append(effective_src)
                        if src in current.source_hashes and effective_src not in new_hashes:
                            new_hashes[effective_src] = current.source_hashes[src]
                    current.sources = new_sources
                    current.source_hashes = new_hashes
                    # Commit registry health only after every source has completed.
                    current.chunk_count = self.store.count(_collection_for(current.name))
                    current.doc_count = len(current.sources)
                    current.updated_at = time.time()
                    self.registry.upsert(current)
                    self._record_recovery_progress(
                        current,
                        source_done=len(sources),
                        sources_total=len(sources),
                        chunks_done=current.chunk_count,
                        active=False,
                    )
                    finished = True
            finally:
                if not finished:
                    try:
                        chunks_done = self.store.count(collection)
                    except Exception:  # noqa: BLE001 -- Best-effort progress clear on abort.
                        chunks_done = 0
                    try:
                        self._record_recovery_progress(
                            corpus,
                            source_done=completed,
                            sources_total=len(sources),
                            chunks_done=chunks_done,
                            active=False,
                        )
                    except Exception:  # noqa: BLE001 -- Never mask the original failure.
                        logger.warning(
                            "failed to clear recovery progress for %s", corpus.name
                        )

        actions: list[dict] = []

        def refuse(name: str, count: int) -> None:
            actions.append({"corpus": name, "kind": "source_loss_guard",
                            "action": "purge_refused", "refused": count})

        grouped: dict[str, list[dict]] = {}
        for issue in self.diagnose(corpora=corpora):
            grouped.setdefault(issue["corpus"], []).append(issue)
        for name, issues in grouped.items():
            blocked = next((i for i in issues if i["kind"] == "source_loss_guard"), None)
            if blocked:
                refuse(name, blocked["refused"])
                continue
            # Diagnosis is a snapshot, never authorization. Recheck the whole
            # raw corpus under admission before recounting, rebuilding BM25,
            # reindexing or purging. Nested index/delete calls are reentrant.
            rebuild = None
            with self.locks.write(name):
                self._recover_corpus_locked(name)
                if not self.registry.has(name):
                    if any(i["kind"] == "orphan_collection" for i in issues):
                        actions.append({"corpus": name, "kind": "orphan_collection",
                                        "action": "needs_manual_index"})
                    continue
                inventory = _source_inventory(self.registry.get(name), self._indexed_dirs.get(name, {}))
                if inventory.reason:
                    refuse(name, inventory.refused)
                    continue
                for issue in issues:
                    kind = issue["kind"]
                    if kind == "count_drift":
                        c = self.registry.get(name)
                        live = self.store.count(_collection_for(name))
                        if live == c.chunk_count:
                            continue
                        sources = list(c.sources or [])
                        all_sources_exist = bool(sources) and not inventory.missing
                        if reindex and live < c.chunk_count and all_sources_exist:
                            rebuild = c
                            action = "reindexed"
                        else:
                            c.chunk_count = live
                            c.updated_at = time.time()
                            self.registry.upsert(c)
                            action = "recounted"
                        actions.append({"corpus": name, "kind": kind, "action": action})
                    elif kind == "missing_collection":
                        c = self.registry.get(name)
                        live = self.store.count(_collection_for(name))
                        if live > 0 or c.chunk_count == 0:
                            continue
                        fixable = bool(c.sources) and not inventory.missing
                        if reindex and fixable:
                            rebuild = c
                            actions.append({"corpus": name, "kind": kind, "action": "reindexed"})
                        else:
                            actions.append({"corpus": name, "kind": kind, "action": "needs_reindex"})
                    elif kind in {"missing_bm25", "bm25_count_drift"}:
                        if rebuild is not None:
                            continue  # Recheck against the completed vector index below.
                        c = self.registry.get(name)
                        live = self.store.count(_collection_for(name))
                        if not live and not c.chunk_count:
                            # Removing the final source obsoletes this issue.
                            continue
                        if live > 0 and self.bm25.exists(name) and self.bm25.count(name) == live:
                            # An earlier repair or concurrent writer already restored consistency.
                            continue
                        if live > 0:
                            self.rebuild_bm25(name)
                            actions.append({"corpus": name, "kind": kind, "action": "rebuilt_bm25"})
                        else:
                            actions.append({"corpus": name, "kind": kind, "action": "needs_reindex"})
                    elif kind == "orphaned_source":
                        sid = issue["source_id"]
                        if sid not in inventory.missing:
                            # Restored on disk or already removed by another writer.
                            continue
                        if not inventory.still_absent(sid):
                            refuse(name, len(inventory.missing))
                            break
                        self.delete_source(name, sid)
                        del inventory.missing[sid]
                        actions.append({
                            "corpus": name,
                            "kind": kind,
                            "source_id": issue["source_id"],
                            "action": "purged",
                        })
                    elif kind == "source_path_aliases":
                        actions.append({
                            "corpus": name, "kind": kind,
                            "action": "needs_source_deduplication",
                        })
                    elif kind == "orphan_collection":
                        if not self.registry.has(name):
                            actions.append({"corpus": name, "kind": kind, "action": "needs_manual_index"})
                    else:
                        actions.append({"corpus": name, "kind": kind, "action": "needs_manual_index"})
            if rebuild is not None:
                rebuild_qdrant_only(rebuild)
                with self.locks.write(name):
                    current = self.registry.get(name)
                    check = _source_inventory(current, self._indexed_dirs.get(name, {}))
                    if check.reason or check.missing:
                        refuse(name, check.refused)
                    else:
                        live = self.store.count(_collection_for(name))
                        bm25_missing = live > 0 and not self.bm25.exists(name)
                        if bm25_missing or self.bm25.count(name) != live:
                            self.rebuild_bm25(name)
                            actions.append({
                                "corpus": name,
                                "kind": "missing_bm25" if bm25_missing else "bm25_count_drift",
                                "action": "rebuilt_bm25",
                            })
        return actions

    def calibration(self, corpus_name: str | None) -> dict:
        """The display calibration the UI must mirror to reproduce a search's
        similarity_pct for THIS corpus's embed model.

        The web UI re-derives the displayed % client-side (so a tuning slider
        updates without a round-trip). It used to seed those sliders from a
        HARDCODED calibration (nomic's 0.66/12) regardless of the corpus's actual
        model, so on a bge-m3 corpus (the default) the panel's % drifted from the
        server's until the user matched the sliders by hand. Emitting the real
        per-model calibration here lets the client seed the panel correctly for
        whatever model the corpus is pinned to.
        """
        model = None
        if corpus_name:
            try:
                try:
                    model = self.registry.get(corpus_name, include_sources=False).embed_model
                except TypeError:
                    model = self.registry.get(corpus_name).embed_model
            except CorpusError:
                model = None
        center, slope = _calibration_for(model)
        return {
            "cosine_center": center,
            "cosine_slope": slope,
            "bm25_top": BM25_DISPLAY_TOP,
            "bm25_floor": BM25_DISPLAY_FLOOR,
        }

    def filterable_fields(self, corpus_name: str, max_values: int = 12) -> dict:
        """Describe what `filters` a caller can pass for this corpus.

        The `filters` param is otherwise a black box. This scans the corpus's
        stored payloads and reports the concrete filter expressions available:
        the always-present `source:` and `corpus:` filters, plus every
        `meta.<key>` discovered in chunk metadata with up to `max_values`
        observed sample values each. Lets a caller pre-filter by
        actor/channel/date before semantic ranking instead of guessing keys.
        """
        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)  # raises CorpusError if absent
            meta_values: dict[str, set] = {}
            has_timestamp = False
            for rec in self._discovery_records(corpus.name):
                if rec.get("doc_timestamp") is not None:
                    has_timestamp = True
                meta = rec.get("metadata") or {}
                for k, v in meta.items():
                    if isinstance(v, (str, int, float, bool)):
                        meta_values.setdefault(k, set())
                        if len(meta_values[k]) < max_values:
                            meta_values[k].add(v)
        out: dict = {
            "corpus": corpus.name,
            "filters": {
                "source": {"form": "source:GLOB", "description": "fnmatch on source_id"},
                "source_path": {
                    "form": "source_path:GLOB",
                    "description": "alias of source: (fnmatch on source_id)",
                },
                "corpus": {"form": "corpus:NAME", "description": "exact corpus match"},
                "channel": {
                    "form": "channel:NAME",
                    "description": "metadata channel match (quote-tolerant)",
                },
                "meta": {
                    "form": "meta.KEY=VALUE",
                    "keys": {
                        k: sorted(str(x) for x in vals) for k, vals in sorted(meta_values.items())
                    },
                },
                "speaker": {
                    "form": "speaker:NAME (alias author:NAME)",
                    "description": "chunk contains a transcript line by NAME "
                                   "(case-insensitive, ' [bot]' suffix optional; "
                                   "chunk-level, not per-line attribution)",
                },
                "bot": {
                    "form": "bot:true|false",
                    "description": "chunk does/doesn't contain a bot speaker "
                                   "(archiver '[bot]' marker)",
                },
                "has": {
                    "form": "has:code|table|link",
                    "description": "chunk contains a fenced code block / "
                                   "markdown table / URL",
                },
                "negation": {
                    "form": "-<any filter>",
                    "description": "leading '-' inverts: -corpus:scratch, "
                                   "-channel:cl-6, -speaker:NAME …",
                },
            },
            "has_doc_timestamp": has_timestamp,
        }
        if has_timestamp:
            # Time filters only make sense on corpora whose chunks carry dates.
            out["filters"]["date"] = {
                "form": "date:YYYY-MM-DD | date:today | date:yesterday",
                "description": "doc_timestamp inside that UTC day (hard constraint)",
            }
            out["filters"]["after"] = {
                "form": "after:ISO | after:7d|24h|30m|2w",
                "description": "doc_timestamp >= ISO date/datetime, or a "
                               "relative window back from now",
            }
            out["filters"]["before"] = {
                "form": "before:ISO | before:today|7d…",
                "description": "doc_timestamp < ISO date/datetime or relative",
            }
        return out

    # ----- migration ------------------------------------------------------------
    def migrate_corpus(
        self,
        name: str,
        to_backend: str,
        to_model: str | None = None,
    ) -> Corpus:
        """Re-embed every chunk in `name` with a new backend / model.

        Strategy: re-index every original source under a temp corpus using
        the requested backend, then atomically swap names. If everything
        fails the original corpus is untouched (we created the temp first
        and never modified the original until success).

        Sources that no longer exist (deleted files, dead URLs) are skipped
        with a warning rather than failing the whole migration.
        """
        with self.locks.write(name), self._backend_cache_lock:
            self._recover_corpus_locked(name)
            return self._migrate_corpus_locked(name, to_backend, to_model)

    def _migrate_corpus_locked(self, name: str, to_backend: str, to_model: str | None) -> Corpus:
        old = self.registry.get(name)
        if old.embed_backend == to_backend and (to_model is None or old.embed_model == to_model):
            raise CorpusError(
                f"Corpus '{name}' already uses {to_backend}"
                + (f"/{to_model}" if to_model else "")
                + " — nothing to migrate."
            )

        # Override the embed_model setting just long enough to resolve the
        # new backend; we don't replace self.settings, so other corpora are
        # untouched.
        prev_embed_model = self.settings.embed_model
        prev_openai_model = self.settings.openai_embed_model
        if to_model:
            if to_backend == "openai":
                self.settings.openai_embed_model = to_model
            else:
                self.settings.embed_model = to_model
        try:
            new_backend = get_embed_backend(self.settings, prefer=to_backend)
        finally:
            self.settings.embed_model = prev_embed_model
            self.settings.openai_embed_model = prev_openai_model

        if to_model and new_backend.model != to_model:
            raise EmbedBackendError(
                f"Requested model '{to_model}' did not resolve to the expected "
                f"backend model (got '{new_backend.model}'). Check env vars."
            )

        wrapped_new = (
            CachedBackend(new_backend, self._embed_cache) if self._embed_cache else new_backend
        )

        # Reserve a temp slot in the same backend cache so index() finds the
        # new backend when called against the temp corpus.
        temp_name = f"__migrate__{name}__"
        if self.registry.has(temp_name):
            self.delete_corpus(temp_name)
        temp_collection = _collection_for(temp_name)
        self.store.ensure_collection(
            temp_collection,
            wrapped_new.dim,
            datatype=old.datatype,
            quantization=old.quantization,
        )
        # Stash the new backend under both 'auto' (for corpus creation) and
        # under the new backend's name (for subsequent _backend_for calls).
        prev_cache = dict(self._backend_cache)
        self._backend_cache["auto"] = wrapped_new
        self._backend_cache[wrapped_new.name] = wrapped_new

        skipped: list[str] = []
        try:
            for src in old.sources:
                try:
                    self.index(src, temp_name, chunker_name=old.chunker, _allow_internal=True)
                except (AdapterError, EmbedBackendError) as e:
                    skipped.append(f"{src}: {e}")
        finally:
            # Restore prior backend cache so subsequent operations against
            # other corpora behave normally.
            self._backend_cache = prev_cache

        if not self.registry.has(temp_name):
            self.store.drop_collection(temp_collection)
            raise CorpusError(
                f"Migration produced an empty corpus — every source failed. "
                f"Original '{name}' left untouched. Errors: {skipped}"
            )

        new_corpus = self.registry.get(temp_name)
        new_corpus.name = name
        new_corpus.created_at = old.created_at
        new_corpus.decay_half_life_days = old.decay_half_life_days
        new_corpus.rank_weight = old.rank_weight
        new_corpus.bm25_weight = old.bm25_weight
        new_corpus.datatype = old.datatype
        new_corpus.quantization = old.quantization
        new_corpus.description = old.description
        new_corpus.use_for = list(old.use_for)
        new_corpus.avoid_for = list(old.avoid_for)

        # Persist the completed replacement before touching the old collection.
        # Recovery resumes promotion from this immutable staging collection.
        record = {
            "version": 1, "corpus": name, "operation": "promote_corpus",
            "phase": "prepared", "temp_name": temp_name,
            "corpus_target": _journal_corpus(new_corpus),
            "expected_count": self.store.count(_collection_for(temp_name)),
        }
        self.mutations.write(record)
        return self._promote_corpus(record)

    def _promote_corpus(self, record: dict) -> Corpus:
        from qdrant_client.http import models as qm
        name, temp_name = record["corpus"], record["temp_name"]
        target = Corpus(**record["corpus_target"])
        source, dest = _collection_for(temp_name), _collection_for(name)
        expected = record["expected_count"]
        if self.store.count(source) != expected:
            raise CorpusError("Staged migration is incomplete; promotion has not proceeded.")
        self.store.drop_collection(dest)
        if self.registry.has(name):
            self.registry.delete(name)
        self.store.ensure_collection(
            dest,
            target.dim,
            datatype=target.datatype,
            quantization=target.quantization,
        )
        offset = None
        batch_idx = 0
        while True:
            points, offset = self.store.client.scroll(
                collection_name=source, with_payload=True, with_vectors=True,
                limit=512, offset=offset,
            )
            if points:
                batch_idx += 1
                self.store.client.upsert(
                    collection_name=dest,
                    points=[
                        qm.PointStruct(
                            id=point.id,
                            vector=cast(Any, point.vector),
                            payload={**(point.payload or {}), "corpus": name},
                        )
                        for point in points
                    ],
                    wait=(batch_idx % 8 == 0 or offset is None),
                )
            if offset is None:
                break
        if self.store.count(dest) != expected:
            for _ in range(10):
                if self.store.count(dest) == expected:
                    break
                time.sleep(0.05)
        if self.store.count(dest) != expected:
            raise CorpusError("Migration copy is incomplete; staged content retained for recovery.")
        self._sync_corpus_from_store_locked(target, rebuild_bm25=True)
        # Once the intent is retired the complete final copy is authoritative.
        # A cleanup interruption may leave staging, never an unrecoverable live corpus.
        self.mutations.finish(name)
        self.store.drop_collection(source)
        self.bm25.drop(temp_name)
        self._drop_explorer_catalog(temp_name)
        if self.registry.has(temp_name):
            self.registry.delete(temp_name)
        return target

    # ----- export / import ------------------------------------------------------
    def export_corpus(self, name: str, dest: Path) -> Path:
        """Write a portable .tar.gz containing this corpus' state.

        Bundle layout:
            corpus.json            metadata (name, embed model, dim, source list, hashes)
            qdrant/                collection storage (dir tree)
            bm25.pkl               inverted index pickle (if present)
        """
        import json
        import tarfile
        import tempfile

        corpus = self.registry.get(name)
        if self.settings.qdrant_url and not self.ephemeral:
            raise CorpusError(
                "export_corpus is not supported in Qdrant server mode"
            )
        # Force an explicit close on the qdrant client so the storage dir is
        # in a consistent state before we tar it. Re-create on next use.
        self.store.client.close()

        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            (staging / "corpus.json").write_text(
                json.dumps(_corpus_to_dict(corpus), indent=2, sort_keys=True)
            )

            # Qdrant embedded mode stores everything in one folder; per-collection
            # data lives under that folder. Easiest portable export: ship the
            # whole Qdrant dir but only collections matching this corpus.
            collection = _collection_for(name)
            src_qdrant = self.settings.qdrant_path / "collection" / collection
            if src_qdrant.is_dir():
                _copytree(src_qdrant, staging / "qdrant" / "collection" / collection)
            meta_root = self.settings.qdrant_path / "meta.json"
            if meta_root.is_file():
                (staging / "qdrant" / "meta.json").parent.mkdir(parents=True, exist_ok=True)
                (staging / "qdrant" / "meta.json").write_bytes(meta_root.read_bytes())

            bm25_src = self.settings.home / "bm25" / f"{name}.pkl"
            if bm25_src.is_file():
                (staging / "bm25.pkl").write_bytes(bm25_src.read_bytes())

            dest = dest.expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(dest, "w:gz") as tar:
                for child in staging.iterdir():
                    tar.add(child, arcname=child.name)

        # Re-open the store so subsequent calls work.
        self.store = QdrantStore(
            None if self.ephemeral else self.settings.qdrant_path,
            url=None if self.ephemeral else self.settings.qdrant_url,
        )
        return dest

    def import_corpus(self, archive: Path, rename: str | None = None) -> Corpus:
        """Restore a corpus from a tarball produced by export_corpus()."""
        import json
        import tarfile
        import tempfile

        archive = archive.expanduser().resolve()
        if not archive.is_file():
            raise CorpusError(f"Archive not found: {archive}")

        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            with tarfile.open(archive, "r:gz") as tar:
                # SECURITY: 'data' blocks traversal, absolute paths, special
                # files, and links that resolve outside the staging directory.
                tar.extractall(staging, filter="data")

            meta_path = staging / "corpus.json"
            if not meta_path.is_file():
                raise CorpusError(f"Archive missing corpus.json: {archive}")
            meta = json.loads(meta_path.read_text())
            archive_name = meta.get("name") if isinstance(meta, dict) else None
            self.registry.validate_user_name(archive_name)
            if not isinstance(archive_name, str):
                raise CorpusError("Archive missing a valid corpus name")

            target_name = archive_name if rename is None else rename
            # Names become filesystem components below. Validate both archive
            # metadata and an explicit rename before closing or writing storage.
            self.registry.validate_user_name(target_name)
            if not isinstance(target_name, str):
                raise CorpusError("Target corpus name must be a string")

            if self.registry.has(target_name):
                raise CorpusError(
                    f"Corpus '{target_name}' already exists. "
                    "Pass --rename to import under a different name."
                )

            # Construct Corpus before closing storage so malformed metadata fails
            # cleanly without leaving partially restored files on disk.
            meta["name"] = target_name
            meta["updated_at"] = time.time()
            corpus = Corpus(**meta)

            # Close current store so we can write into its dir.
            self.store.client.close()

            # Restore qdrant collection. If we're renaming, stage the archived
            # collection under a unique non-user-valid name so we can
            # stream-rekey point IDs and payload["corpus"] cleanly without
            # scrolling while mutating or colliding with concurrent imports.
            src_qdrant = staging / "qdrant" / "collection"
            old_collection = _collection_for(archive_name)
            new_collection = _collection_for(target_name)
            needs_rekey = target_name != archive_name
            rekey_collection = f"__import_tmp__{uuid.uuid4().hex}"
            copied_collection = False
            if src_qdrant.is_dir():
                src_collection_dir = src_qdrant / old_collection
                if src_collection_dir.is_dir():
                    dest_collection_dir = (
                        self.settings.qdrant_path / "collection"
                        / (rekey_collection if needs_rekey else new_collection)
                    )
                    if dest_collection_dir.exists():
                        raise CorpusError(
                            f"Collection directory already exists: {dest_collection_dir.name}"
                        )
                    dest_collection_dir.parent.mkdir(parents=True, exist_ok=True)
                    _copytree(src_collection_dir, dest_collection_dir)
                    copied_collection = True

            # Register the restored collection in Qdrant's meta.json. Embedded
            # QdrantLocal builds get_collections() PURELY from meta.json at open
            # time — so copying the collection DIRECTORY isn't enough; without its
            # meta.json entry the collection is invisible and every search against
            # the restored corpus returns nothing (silent data-loss on round-trip).
            # The export ships the source meta.json, so we read
            # the old collection's config out of it, re-key it to the (possibly
            # renamed) target, and merge it into the live meta.json.
            src_meta = staging / "qdrant" / "meta.json"
            dst_meta = self.settings.qdrant_path / "meta.json"
            if src_meta.is_file():
                src_collections = json.loads(src_meta.read_text()).get("collections", {})
                entry = src_collections.get(old_collection)
                if entry is not None:
                    if dst_meta.is_file():
                        dst = json.loads(dst_meta.read_text())
                    else:
                        dst = {"collections": {}, "aliases": {}}
                    target_meta_key = (
                        rekey_collection if (needs_rekey and copied_collection) else new_collection
                    )
                    dst.setdefault("collections", {})[target_meta_key] = entry
                    dst_meta.parent.mkdir(parents=True, exist_ok=True)
                    dst_meta.write_text(json.dumps(dst))

            # SECURITY: do NOT import the tarball's bm25.pkl — loading an
            # attacker-supplied pickle is arbitrary code execution. The BM25
            # index is rebuilt from the imported documents on the next index
            # (bm25_store load is a no-op when the .pkl is absent), so skipping
            # the untrusted pickle is safe and closes the RCE vector.

        # Re-open store so the new collection is visible.
        self.store = QdrantStore(
            None if self.ephemeral else self.settings.qdrant_path,
            url=None if self.ephemeral else self.settings.qdrant_url,
        )

        if needs_rekey and copied_collection and self.store._has_collection(rekey_collection):
            expected = self.store.count(rekey_collection)
            self.store.drop_collection(new_collection)
            self.store.ensure_collection(
                new_collection,
                corpus.dim,
                datatype=corpus.datatype,
                quantization=corpus.quantization,
            )
            offset = None
            batch_idx = 0
            while True:
                points, offset = self.store.client.scroll(
                    collection_name=rekey_collection,
                    with_payload=True,
                    with_vectors=True,
                    limit=512,
                    offset=offset,
                )
                if points:
                    batch_idx += 1
                    rekeyed_points = []
                    for point in points:
                        pl = dict(point.payload or {})
                        pl["corpus"] = target_name
                        sid = pl.get("source_id")
                        cidx = pl.get("chunk_index")
                        if (
                            isinstance(sid, str)
                            and isinstance(cidx, int)
                            and not isinstance(cidx, bool)
                        ):
                            point_id: Any = _chunk_id(target_name, sid, cidx)
                        else:
                            point_id = point.id
                        rekeyed_points.append(
                            qm.PointStruct(
                                id=point_id,
                                vector=cast(Any, point.vector),
                                payload=pl,
                            )
                        )
                    self.store.client.upsert(
                        collection_name=new_collection,
                        points=rekeyed_points,
                        wait=(batch_idx % 8 == 0 or offset is None),
                    )
                if offset is None:
                    break
            if self.store.count(new_collection) != expected:
                self.store.drop_collection(new_collection)
                raise CorpusError(
                    f"Imported rename copy incomplete for '{target_name}'; staged collection retained."
                )
            self.store.drop_collection(rekey_collection)

        # Register only after any rekey copy count verification has succeeded.
        self.registry.upsert(corpus)

        # Rebuild the BM25 index from the restored points. We deliberately did NOT
        # import the tarball's bm25.pkl (loading an attacker-supplied pickle is
        # RCE), and the "rebuilt on next index" the old comment promised never
        # happens on a plain round-trip — so without this, a restored corpus has
        # NO keyword index, hybrid/bm25 search returns nothing, and a vector-only
        # hit below the model's cosine floor is silently dropped (the round-trip
        # data-loss bug). Scroll the collection's payloads and
        # re-upsert them into BM25 under the target name — text + payload only, no
        # pickle, no re-embedding.
        try:
            self._rebuild_bm25_from_store(corpus)
        except Exception:  # noqa: BLE001, S110 -- Provider failures are propagated or reported here without stranding concurrent corpus work.
            # BM25 rebuild is best-effort — a restored corpus still works on the
            # vector half; the next index of any doc rebuilds BM25 anyway.
            pass

        return corpus


# ----- helpers ------------------------------------------------------------------
_COLLECTION_PREFIX = "vecgrep__"


def _collection_for(corpus_name: str) -> str:
    return f"{_COLLECTION_PREFIX}{corpus_name}"


def _journal_corpus(corpus: Corpus | None) -> dict | None:
    """The corpus as the crash journal should remember it: metadata only.

    Recovery rebuilds `sources` and `source_hashes` from the live Qdrant
    payloads and never reads them from the record, yet the record used to
    carry both. On a 5,791-source corpus that made every journal write a
    4.4 MB fsync'd file, rewritten four times per indexed source: 76% of all
    bytes an index run put on disk, ~6 GB for one reindex of a large repo corpus
    (2026-09-13). Keep the fields so old readers still see a full Corpus,
    just empty.
    """
    if corpus is None:
        return None
    data: dict = {}
    for f in fields(Corpus):
        if f.name == "sources":
            data["sources"] = []
        elif f.name == "source_hashes":
            data["source_hashes"] = {}
        else:
            val = getattr(corpus, f.name)
            data[f.name] = list(val) if isinstance(val, list) else val
    return data


def _corpus_from_collection(collection: str) -> str | None:
    """Inverse of _collection_for. None for a collection we don't own."""
    if collection.startswith(_COLLECTION_PREFIX):
        return collection[len(_COLLECTION_PREFIX):]
    return None


def _source_path_aliases(sources: list[str]) -> list[dict]:
    """Group existing file IDs by resolved path, without comparing content.

    Distinct hard-link names remain distinct identities because adapters keep
    those names after resolving symlinks. Missing files are diagnosed separately.
    """
    by_path: dict[str, list[str]] = {}
    for source in sorted(set(sources)):
        if source.startswith(("http://", "https://")) or "#" in source:
            continue
        try:
            path = Path(source).resolve(strict=True)
            if not path.is_file():
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        by_path.setdefault(str(path), []).append(source)
    return [
        {
            "canonical_source_id": canonical,
            "source_ids": aliases,
            "canonical_registered": canonical in aliases,
        }
        for canonical, aliases in sorted(by_path.items())
        if len(aliases) > 1
    ]


def _source_path(source_id: str) -> Path:
    # Export adapters append a conversation fragment to the JSON filename.
    # A literal '#' in an ordinary file or directory name is not a fragment.
    match = re.search(r"\.json#", source_id, re.IGNORECASE)
    return Path(source_id[:match.end() - 1] if match else source_id)


def _directory_id(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
        if stat.S_ISDIR(info.st_mode):
            return info.st_dev, info.st_ino
    except (OSError, ValueError):
        pass
    return None


def _mass_loss(missing: int, total: int) -> bool:
    return missing > 50 and 20 * missing > total


@dataclass
class _SourceInventory:
    missing: dict[str, Path] = field(default_factory=dict)
    present: set[Path] = field(default_factory=set)
    parents: dict[Path, tuple[Path, tuple[int, int]]] = field(default_factory=dict)
    uncertain: int = 0
    reason: str = ""

    @property
    def refused(self) -> int:
        return len(self.missing) + self.uncertain

    def still_absent(self, sid: str) -> bool:
        path = self.missing[sid]
        try:
            path.stat()
        except FileNotFoundError:
            parent, identity = self.parents[path.parent]
            anchor = parent / path.relative_to(parent).parts[0]
            if _directory_id(parent) != identity:
                return False
            try:
                anchor.lstat()
            except FileNotFoundError:
                return True
            except OSError:
                pass
            return False
        except (OSError, ValueError):
            pass
        return False


def _source_inventory(
    corpus: Corpus, known_dirs: dict[Path, tuple[int, int]], root: Path | None = None,
) -> _SourceInventory:
    """Plan once from the full private registry, before changing either index.

    A failed stat is not evidence of deletion. Even ENOENT needs a readable,
    independently verified parent and a complete listing without the leaf.
    Check both the entire scope and individual directories so a large healthy
    tree cannot hide the disappearance of a smaller mount.
    """
    result = _SourceInventory()
    registered = set(corpus.sources)
    if (len(registered) != len(corpus.sources) or corpus.doc_count > len(registered)
            or not registered.issuperset(corpus.source_hashes)):
        result.reason = "incomplete_registry"
    totals: Counter[Path] = Counter()
    absent: dict[Path, list[str]] = {}
    live: set[Path] = set()
    for sid in corpus.sources:
        path = _source_path(sid)
        if sid.startswith(("http://", "https://")):
            continue
        if not path.is_absolute():
            result.uncertain += 1
            result.reason = "incomplete_registry"
            continue
        if root is not None and not path.is_relative_to(root):
            continue
        totals[path.parent] += 1
        try:
            if stat.S_ISREG(path.stat().st_mode):
                live.add(path.parent)
                if root is not None:
                    result.present.add(path)
                continue
        except FileNotFoundError:
            result.missing[sid] = path
            absent.setdefault(path.parent, []).append(path.name)
            continue
        except (OSError, ValueError):
            pass
        result.uncertain += 1
        result.reason = "stat_failed"

    if (_mass_loss(len(result.missing), sum(totals.values()))
            or any(_mass_loss(len(names), totals[parent]) for parent, names in absent.items())):
        result.reason = "mass_loss"
    if result.reason:
        return result
    for parent, names in absent.items():
        try:
            # A removed subtree can be verified at a surviving ancestor,
            # but never climb out of the explicitly supplied index root.
            original = parent
            while root is not None and parent != root:
                try:
                    parent.lstat()
                    break
                except FileNotFoundError:
                    names = [parent.name]
                    parent = parent.parent
            identity = _directory_id(parent)
            expected = known_dirs.get(parent.resolve(strict=True))
            if identity is None or (identity != expected and (expected is not None or parent not in live)):
                result.reason = "unverified_directory"
                break
            entries = {entry.name for entry in parent.iterdir()}
            if _directory_id(parent) != identity or not entries.isdisjoint(names):
                result.reason = "inventory_changed"
                break
            result.parents[original] = (parent, identity)
        except (OSError, RuntimeError, ValueError):
            result.reason = "directory_unavailable"
            break
    return result


def _refuse_index(failed: list[str] | None, count: int, reason: str) -> tuple[int, int, int]:
    message = f"source_loss_guard: refused={count} reason={reason}"
    logger.warning("%s", message)
    if failed is not None:
        failed.append(message)
    return 0, 0, 0


def _source_exists(source_id: str) -> bool:
    """A recorded source is on disk (so a wiped corpus can be rebuilt from it).
    URLs are treated as present — we can't cheaply verify them, and re-indexing
    a URL just re-fetches it."""
    if source_id.startswith(("http://", "https://")):
        return True
    try:
        return stat.S_ISREG(_source_path(source_id).stat().st_mode)
    except (OSError, ValueError):
        return False


def _chunk_id(corpus_name: str, source_id: str, chunk_index: int) -> str:
    # Vector fusion and result construction derive the same UUID independently.
    # Memoize only that pure mapping, never source paths or document state.
    name = f"{corpus_name}|{source_id}|{chunk_index}"
    key = hashlib.sha256(name.encode("utf-8")).digest()
    cid = _chunk_ids.get(key)
    if cid is None:
        cid = str(uuid.uuid5(_ID_NAMESPACE, name))
        _chunk_ids.put(key, cid)
    return cid


def _id_for(hit: StoredHit) -> str:
    # StoredHit doesn't carry the Qdrant point id, but we can regenerate it
    # from payload — same inputs to uuid5 produce the same id.
    return _chunk_id(hit.corpus, hit.source_id, hit.chunk_index)


def _hit_payload(hit: StoredHit) -> dict:
    return {
        "corpus": hit.corpus,
        "source_id": hit.source_id,
        "source_text": hit.source_text,
        "source_length": hit.source_length,
        "chunk_index": hit.chunk_index,
        "chunk_start": hit.chunk_start,
        "chunk_end": hit.chunk_end,
        "text": hit.chunk_text,
        "context_before": hit.context_before,
        "context_after": hit.context_after,
        "line_start": hit.line_start,
        "line_end": hit.line_end,
        "metadata": hit.metadata,
        "doc_timestamp": hit.doc_timestamp,
    }


def _corpus_to_dict(c: Corpus) -> dict:
    return asdict(c)


def _copytree(src: Path, dst: Path) -> None:
    import shutil

    shutil.copytree(src, dst, dirs_exist_ok=False)


# Relative time sugar: after:7d, before:24h, after:2w, date:today/yesterday.
# Resolved against an injectable `now` so tests stay deterministic.
_RELATIVE_TIME_RE = re.compile(r"^(\d+)([mhdw])$")
_RELATIVE_UNIT_S = {"m": 60.0, "h": 3600.0, "d": 86400.0, "w": 7 * 86400.0}


def _parse_filter_time(value: str, now: float | None = None) -> float | None:
    """ISO date/datetime OR a relative form → epoch seconds. None = unparseable.

    Relative forms: `<N>[m|h|d|w]` (that long ago, from `now`), `today` (start
    of the current UTC day), `yesterday` (start of the previous UTC day). ISO
    input behaves exactly as before (UTC when naive)."""
    value = value.strip()
    low = value.lower()
    if low in ("today", "yesterday"):
        ref = time.time() if now is None else now
        day_start = (
            datetime.fromtimestamp(ref, tz=timezone.utc)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
        )
        return day_start if low == "today" else day_start - _SECONDS_IN_DAY
    rel = _RELATIVE_TIME_RE.match(low)
    if rel:
        ref = time.time() if now is None else now
        return ref - int(rel.group(1)) * _RELATIVE_UNIT_S[rel.group(2)]
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


_SECONDS_IN_DAY = 86400.0


# Sentinel: a RECOGNIZED filter form whose value is unparseable (typo'd date).
# Fails closed in EITHER polarity — `-after:notadate` must not invert into
# match-everything.
_INVALID = object()


def _filter_matches(
    result: SearchResult, f: str, now: float | None = None
):
    """One filter's verdict for one result. Returns True/False (matched / not),
    None (unknown form — ignored for back-compat), or _INVALID (recognized
    form, unparseable value — the caller fails closed)."""
    if f.startswith(("source:", "source_path:")):
        pat = f.split(":", 1)[1]
        return fnmatch.fnmatch(result.source_id, pat)
    if f.startswith("corpus:"):
        return result.corpus == f[len("corpus:"):]
    if f.startswith("date:"):
        day_start = _parse_filter_time(f[len("date:"):], now=now)
        if day_start is None:
            return _INVALID
        ts = result.doc_timestamp
        return ts is not None and day_start <= ts < day_start + _SECONDS_IN_DAY
    if f.startswith("after:"):
        cut = _parse_filter_time(f[len("after:"):], now=now)
        if cut is None:
            return _INVALID
        ts = result.doc_timestamp
        return ts is not None and ts >= cut
    if f.startswith("before:"):
        cut = _parse_filter_time(f[len("before:"):], now=now)
        if cut is None:
            return _INVALID
        ts = result.doc_timestamp
        return ts is not None and ts < cut
    if f.startswith("channel:"):
        want = f[len("channel:"):].strip()
        have = str(result.metadata.get("channel", "")).strip().strip("\"'")
        return have == want
    if f.startswith(("speaker:", "author:")):
        # Chunk-level membership: a chunk containing ANY line by NAME passes.
        # Case-insensitive; the archiver's " [bot]" suffix is stripped on both
        # sides so `speaker:analysis_bot` matches "analysis_bot [bot]".
        # Chunks without enrichment (pre-reindex) fail closed — hard filter.
        want = f.split(":", 1)[1].strip().lower().removesuffix(" [bot]").strip()
        if not want:
            return _INVALID
        speakers = result.metadata.get("speakers")
        if not isinstance(speakers, list):
            return False
        return any(
            str(s).strip().lower().removesuffix(" [bot]").strip() == want
            for s in speakers
        )
    if f.startswith("bot:"):
        val = f[len("bot:"):].strip().lower()
        if val not in ("true", "false", "1", "0", "yes", "no"):
            return _INVALID
        want_bot = val in ("true", "1", "yes")
        return bool(result.metadata.get("has_bot_speaker")) is want_bot
    if f.startswith("has:"):
        shape = f[len("has:"):].strip().lower()
        if shape not in ("code", "table", "link"):
            return _INVALID
        return bool(result.metadata.get(f"has_{shape}"))
    if f.startswith("meta."):
        key_value = f[len("meta."):]
        if "=" not in key_value:
            return None
        key, value = key_value.split("=", 1)
        return str(result.metadata.get(key, "")) == value
    return None


def _passes_filters(
    result: SearchResult, filters: list[str], default_active: bool = False,
    now: float | None = None,
) -> bool:
    """Apply --filter expressions. Supported forms:

        source:GLOB       — fnmatch against result.source_id
        source_path:GLOB  — alias of source: (the assistant-facing name)
        corpus:NAME       — exact corpus name match
        meta.KEY=VALUE    — exact metadata field match (string compare)
        date:YYYY-MM-DD   — doc_timestamp inside that UTC day
        after:<t>         — doc_timestamp >= <t>
        before:<t>        — doc_timestamp <  <t>
        channel:NAME      — metadata 'channel' match (quote-tolerant, since
                            archiver frontmatter is `channel: "name"`)

    Time values <t> accept ISO dates/datetimes AND relative forms: `7d`,
    `24h`, `30m`, `2w`, `today`, `yesterday` (resolved against `now`, which
    is injectable for tests and defaults to the wall clock).

    NEGATION: a leading `-` on any recognized filter inverts it —
    `-corpus:scratch` excludes the scratch corpus, `-channel:cl-6` excludes a
    channel, `-source:GLOB` excludes matching sources.

    All filters AND together. Unknown filter forms are silently ignored
    (back-compat), but recognized forms with unparseable values are HARD
    fail-closed in either polarity: a typo'd date is visible as zero results
    instead of silently leaking out-of-window evidence back in. A chunk with
    no doc_timestamp fails every positive time filter.

    default_active: back-compat for the write-tool status schema. When True, a
    `meta.status=active` filter also passes a chunk that has NO status field at
    all (legacy chunks indexed before the schema existed) — so the default
    "show only active" retrieval doesn't make every pre-schema chunk vanish.
    Only relaxes the status=active case; every other filter stays strict.
    """
    for f in filters:
        if default_active and f == "meta.status=active":
            # Legacy chunk (no status key) counts as active; an explicit
            # non-active status still fails.
            if str(result.metadata.get("status", "active")) != "active":
                return False
            continue
        if ":" not in f and "=" not in f:
            continue
        negated = f.startswith("-")
        form = f[1:] if negated else f
        verdict = _filter_matches(result, form, now=now)
        if verdict is None:
            continue  # unknown form — ignored (back-compat)
        if verdict is _INVALID:
            return False  # typo'd value: zero results, either polarity
        if negated:
            verdict = not verdict
        if not verdict:
            return False
    return True


_IGNORED_WALK_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "target",
    "dist",
    "build",
})


class _LoadedDocs:
    """Documents prewarm read, handed once to the locked phase of the same call.

    Reading, parsing and redacting every file a second time was nearly all the
    cost of re-indexing an unchanged directory. An entry is handed over only
    while the file's stat is what it was before prewarm read it, so an edit
    made while the call waited for the write lock is still picked up.
    """

    def __init__(self) -> None:
        self._entries: dict[str, tuple[tuple[int, ...], list[Document]]] = {}
        self._chars = 0

    @staticmethod
    def version(source: str) -> tuple[int, ...] | None:
        try:
            st = os.stat(source)
        except OSError:
            return None
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def clear(self) -> None:
        self._entries.clear()
        self._chars = 0

    def take(self, source: str, version: tuple[int, ...] | None) -> list[Document] | None:
        entry = self._entries.pop(source, None)
        if entry is None:
            return None
        self._chars -= sum(len(d.text) for d in entry[1])
        return entry[1] if entry[0] == version else None

    def put(self, source: str, version: tuple[int, ...] | None, docs: list[Document]) -> None:
        # Visual enrichment comes from a queue, not from the file's own bytes.
        if version is None or any("visual_state" in d.metadata for d in docs):
            return
        chars = sum(len(d.text) for d in docs)
        if self._chars + chars <= _LOADED_DOCS_MAX_CHARS:
            self._entries[source] = version, docs
            self._chars += chars


def _expand(
    source: str,
    adapter,
    include: str | None = None,
    *,
    exclude_dir: Path | None = None,
    inventory: _SourceInventory | None = None,
    failed: list[str] | None = None,
    collect: _LoadedDocs | None = None,
    reuse: _LoadedDocs | None = None,
) -> list[Document]:
    """Adapters yield one or more docs. For directories, walk and re-detect.

    A directory path: walk recursively, dispatch each file through detect_adapter
    so a single index call can mix file types. `include` is an optional glob
    (fnmatch against the filename) to restrict which files are indexed — e.g.
    `*.md` to index only markdown and skip sibling `.jsonl` raws. None = all.
    `collect` keeps local files' redacted documents for a later call to `reuse`.
    """
    p = Path(source) if not source.startswith(("http://", "https://")) else None
    if p and (inventory is not None or p.is_dir()):
        docs: list[Document] = []
        candidates: list[Path] = []
        excluded = None
        walk_root = p.resolve()
        if exclude_dir is not None:
            exclude_dir = exclude_dir.resolve()
            if exclude_dir.is_relative_to(walk_root):
                excluded = p / exclude_dir.relative_to(walk_root)

        def incomplete(error: OSError) -> None:
            if inventory is None:
                return
            if not error.filename or Path(error.filename) == p or inventory.missing:
                inventory.reason = "incomplete_walk"
            # A truncated walk of a registered subtree also leaves paths in
            # inventory.present. An unrelated inaccessible subtree is skipped.

        def unreadable(path: Path) -> None:
            if inventory is not None and inventory.missing:
                inventory.reason = "incomplete_walk"
            elif failed is not None:
                failed.append(f"Could not read {path.name}")

        walked = False
        for root, dirs, files in os.walk(p, onerror=incomplete):
            walked = True
            root_path = Path(root)
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_WALK_DIRS and root_path / d != excluded)
            if inventory is not None:
                current = walk_root / root_path.relative_to(p)
                for name in files:
                    inventory.present.discard(current / name)
            for fname in sorted(files):
                if include and not fnmatch.fnmatch(fname, include):
                    continue
                sub = root_path / fname
                try:
                    if stat.S_ISREG(sub.stat().st_mode):
                        candidates.append(sub)
                except FileNotFoundError:
                    if not sub.is_symlink():
                        unreadable(sub)
                except OSError:
                    unreadable(sub)
        if inventory is not None:
            # A truncated walk may end without invoking onerror. Registered
            # files in intentionally unvisited subtrees are checked by stat.
            if not walked or any(
                path.is_relative_to(walk_root)
                and not _IGNORED_WALK_DIRS.intersection(path.relative_to(walk_root).parts[:-1])
                and not any(d.is_symlink() for d in path.parents if d.is_relative_to(walk_root))
                and not (excluded is not None and exclude_dir is not None and path.is_relative_to(exclude_dir))
                for path in inventory.present
            ):
                inventory.reason = "incomplete_walk"
        for sub in sorted(candidates):
            path_str = str(sub)
            version = (
                _LoadedDocs.version(path_str)
                if collect is not None or reuse is not None
                else None
            )
            if reuse is not None:
                known = reuse.take(path_str, version)
                if known is not None:
                    docs.extend(known)
                    continue
            try:
                sub_adapter_cls = detect_adapter(path_str)
            except AdapterError:
                # Unsupported file types are normal in mixed directories.
                continue
            except Exception:  # noqa: BLE001 -- Adapter detection must not authorize pruning.
                unreadable(sub)
                continue
            try:
                raw_docs = list(sub_adapter_cls().load(path_str))
            except Exception:  # noqa: BLE001 -- A failed load cannot authorize pruning.
                unreadable(sub)
                continue
            # Redact outside the adapter catch so a redaction error aborts
            # ingestion instead of silently dropping the file.
            redacted = [redact_document(doc) for doc in raw_docs]
            docs.extend(redacted)
            if collect is not None:
                collect.put(path_str, version, redacted)
        return docs
    if p is None:
        collect = reuse = None
    version = (
        _LoadedDocs.version(source)
        if collect is not None or reuse is not None
        else None
    )
    if reuse is not None:
        known = reuse.take(source, version)
        if known is not None:
            return list(known)
    redacted = [redact_document(doc) for doc in adapter.load(source)]
    if collect is not None:
        collect.put(source, version, redacted)
    return redacted


# Cosine-to-percentage calibration.
#
# The naive `(cos + 1) / 2 * 100` mapping is misleading for dense embedding
# models: with `nomic-embed-text` the empirical noise floor sits at cos~0.50
# (which reads as 75% under the naive map) and meaningful matches start at
# cos~0.65. Under the naive map the whole user-relevant range (50% → 95%
# usefulness) is squashed into the top ~20 display points and ~75% of the
# scale is wasted on noise that the user would never inspect.
#
# We map cos → pct via a sigmoid centered on the empirical
# inflection point so display percentages spread where they matter:
#
#   cos 0.40 → ~3%    (well below noise — irrelevant)
#   cos 0.55 → ~17%   (noise floor for unrelated queries)
#   cos 0.66 → 50%    (inflection)
#   cos 0.75 → ~75%   (clearly relevant)
#   cos 0.85 → ~91%   (strong match)
#   cos 0.92 → ~97%   (near-duplicate)
#
# Calibration is per-embedding-model because each model's cosine distribution
# differs: where its noise floor sits and where genuine matches start. A center
# tuned for one model reads pessimistically (or optimistically) on another.
#
# nomic-embed-text: noise floor ~0.50, strong matches ~0.65+. (center 0.66)
# bge-m3:           cosines run LOWER — noise floor ~0.52, strong matches ~0.60-0.66.
#                   Empirically: gibberish tops ~0.53; real hits 0.60-0.66. So
#                   center 0.55, slope 25 maps 0.50→~22%, 0.55→50%, 0.62→~85%,
#                   0.66→~94% — spreading display % across bge-m3's actual range
#                   instead of squashing everything below 50% (the old 0.66
#                   center sat ABOVE almost every bge-m3 cosine).
# Fallback (unknown model): the nomic-ish defaults.
CALIBRATION_CENTER = 0.66
CALIBRATION_SLOPE = 12.0

_MODEL_CALIBRATION: dict[str, tuple[float, float]] = {
    "nomic-embed-text": (0.66, 12.0),
    "bge-m3": (0.55, 25.0),
    "mxbai-embed-large": (0.55, 25.0),  # same family/range as bge-m3
}


def _calibration_base_name(model: str) -> str:
    """The calibration key for an embed model ref, tag stripped.

    Ollama model refs carry a `:tag` suffix that selects runtime options, not
    a different model — `bge-m3:batch4k` embeds identically to `bge-m3`. The
    calibration table is keyed by model, so the tag must not participate in
    the lookup.
    """
    return model.split(":", 1)[0]


def _is_calibrated_model(model: str | None) -> bool:
    """Whether `model` has an empirically calibrated cosine distribution.

    Uncalibrated or synthetic test embedders (e.g. `stub-1`) do not emit
    calibrated semantic probabilities, so dense-only suppression of BM25
    evidence must not trust their raw cosines over exact lexical matches.
    """
    if not model:
        return False
    return model in _MODEL_CALIBRATION or _calibration_base_name(model) in _MODEL_CALIBRATION


def _calibration_for(model: str | None) -> tuple[float, float]:
    """(center, slope) for an embed model, falling back to module defaults.

    Exact ref first (so a tagged ref can be pinned deliberately), then the
    tag-stripped base name. An unmatched tag silently fell back to the
    nomic-ish defaults, whose 0.66 center sits ABOVE almost every bge-m3
    cosine — that pushed `_cosine_floor` to 0.56 and discarded nearly the
    whole dense channel before fusion. Measured 2026-09-09 on a two-corpus
    install: a plain-prose query returned 0 vector hits under the fallback.
    """
    if model:
        if model in _MODEL_CALIBRATION:
            return _MODEL_CALIBRATION[model]
        base = _calibration_base_name(model)
        if base in _MODEL_CALIBRATION:
            return _MODEL_CALIBRATION[base]
    return CALIBRATION_CENTER, CALIBRATION_SLOPE


def _cosine_floor(model: str | None, slack: float = 0.0) -> float:
    """The minimum cosine a vector hit must clear to enter fusion.

    `slack` widens the margin (same standardized units) for callers that
    make the noise decision later with more context (merged-scope search).

    Applies COSINE_FLOOR_MARGIN in calibration-standardized units
    (scaled by CALIBRATION_SLOPE / slope) so models with narrower cosine
    distributions like bge-m3 enforce the same calibrated noise threshold
    (~23%) as the default nomic-embed-text calibration. Margin >= 1 disables.
    """
    if COSINE_FLOOR_MARGIN >= 1.0:
        return 0.0
    center, slope = _calibration_for(model)
    scale = (CALIBRATION_SLOPE / slope) if slope > 0 else 1.0
    return max(0.0, center - (COSINE_FLOOR_MARGIN + slack) * scale)


def _cosine_to_pct(
    score: float,
    center: float | None = None,
    slope: float | None = None,
    model: str | None = None,
) -> float:
    """Sigmoid-calibrated cosine → display percentage.

    `model` selects the per-model calibration (center/slope). Explicit `center`
    /`slope` args override it (used by the web-UI tuning page). With neither,
    falls back to the module defaults.
    """
    if center is None or slope is None:
        mc, ms = _calibration_for(model)
        c = mc if center is None else center
        s = ms if slope is None else slope
    else:
        c = center
        s = slope
    cos = max(-1.0, min(1.0, score))
    x = s * (cos - c)
    # Guard against overflow for extreme x.
    if x > 60:
        return 100.0
    if x < -60:
        return 0.0
    return 100.0 / (1.0 + math.exp(-x))


# Cross-encoder-reranker → percentage calibration.
#
# When reranking is on, the cross-encoder's sigmoid-squashed score (0..1) is the
# single best proxy for P(relevant) — it's roughly query-independent, unlike raw
# cosine (whose absolute value drifts per query) or RRF (contaminated by which
# retrievers fired). So the displayed pct comes straight from it via one sigmoid,
# the SAME formula for every hit regardless of which retriever surfaced it.
#
# Empirically (bge-reranker-base on this corpus): the noise floor sits ~0.50-0.53,
# genuine-but-weak hits ~0.57, strong hits 0.66-0.75. Center 0.57, slope 18 maps:
#   0.51 → ~25%   (noise)
#   0.57 → 50%    (uncertain boundary)
#   0.66 → ~84%   (strong)
#   0.75 → ~96%   (very strong)
# Slope 18 (was 35): the steeper sigmoid saturated everything strong into a
# 99.x cluster, so 99.6-vs-99.2 carried no information. The flatter curve
# keeps the anchors (noise low, boundary 50%) while spreading the strong
# range across ~84-96 — differences are visible again. Ranking is unaffected
# (monotonic remap; order comes from the rerank score itself).
RERANK_CALIBRATION_CENTER = 0.57
RERANK_CALIBRATION_SLOPE = 18.0


def _rerank_to_pct(prob: float) -> float:
    """Sigmoid-calibrated cross-encoder score (0..1) → display percentage."""
    x = RERANK_CALIBRATION_SLOPE * (prob - RERANK_CALIBRATION_CENTER)
    if x > 60:
        return 100.0
    if x < -60:
        return 0.0
    return 100.0 / (1.0 + math.exp(-x))


# Near-duplicate collapse + MMR selection live in assembly.py (Phase 1 of the
# memory-v1 release). `_dedup_overlapping` remains as the historical name:
# same span-overlap semantics as v0.7.0, now also collapsing same-source text
# clones at distant spans (repeated messages / bot alert spam).
_dedup_overlapping = dedup_near_duplicates


def _hit_to_result(h: StoredHit, matched_by: list[str], model: str | None = None) -> SearchResult:
    return _payload_to_result(
        _hit_payload(h), h.score, _cosine_to_pct(h.score, model=model), matched_by
    )


def _lexical_text(payload: dict) -> str:
    return payload.get("search_text") or payload.get("text") or ""


def _has_query_code(codes: tuple[str, ...], payload: dict) -> bool:
    """Whether the chunk text contains one of the query's literal structured codes."""
    if not codes:
        return False
    text = _lexical_text(payload).lower()
    return has_structured_code(codes, text)


def _bm25_to_result(
    corpus_name: str,
    cid: str,
    score: float,
    payload: dict,
    matched_by: list[str],
    max_score: float | None = None,
) -> SearchResult:
    """BM25 hit → SearchResult with rank-relative display percentage.

    If `max_score` is provided (caller has the full BM25 candidate set),
    pct = floor + (top - floor) * (score / max_score). Otherwise falls back
    to a soft cap at score=20 — only meaningful for a single hit in
    isolation, but at least bounded.
    """
    if max_score and max_score > 0:
        ratio = max(0.0, min(1.0, score / max_score))
        pct = BM25_DISPLAY_FLOOR + (BM25_DISPLAY_TOP - BM25_DISPLAY_FLOOR) * ratio
    else:
        pct = min(BM25_DISPLAY_TOP, score / 20 * BM25_DISPLAY_TOP)
    return _payload_to_result(payload, score, pct, matched_by)


# How much text on each side of a chunk is stored with the chunk itself.
# Sized to what the search path renders per hit; anything wider resolves
# against the carrier point instead (see VecgrepService._source_text_for).
CONTEXT_CHARS = 400


def _newline_offsets(text: str) -> list[int]:
    """Sorted character offsets of every '\\n' in text."""
    offsets: list[int] = []
    pos = text.find("\n")
    while pos != -1:
        offsets.append(pos)
        pos = text.find("\n", pos + 1)
    return offsets


def _speaker_header_spans(text: str) -> list[tuple[int, str]]:
    """Sorted (char_offset, speaker_name) for every transcript turn header in text."""
    if "**" not in text:
        return []
    spans: list[tuple[int, str]] = []
    for m in _EVENT_HEADER.finditer(text):
        speaker = m.group("speaker").strip()
        if speaker:
            spans.append((m.start(), speaker))
    return spans


def _active_speaker_at(headers: list[tuple[int, str]], offset: int) -> str | None:
    """Most recent speaker header at or before `offset`."""
    if not headers:
        return None
    idx = bisect_right(headers, (offset, "\uffff")) - 1
    return headers[idx][1] if idx >= 0 else None


_CHUNK_CONTENT_KEYS = (
    "text",
    "search_text",
    "chunk_index",
    "chunk_start",
    "chunk_end",
    "context_before",
    "context_after",
    "line_start",
    "line_end",
)
_PATCH_META_KEY_RE = re.compile(r"^[A-Za-z0-9_]+$")
_PATCH_UNSAFE_META_KEYS = frozenset({"status", "expires_at"})


def _is_patchable_scalar(val: Any) -> bool:
    if val is None or isinstance(val, str):
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    return isinstance(val, float) and math.isfinite(val)


def _compute_metadata_patch(
    old_pl: dict | None, new_pl: dict
) -> tuple[bool, Any, Any, dict[str, Any], dict[str, Any]] | None:
    """Return an in-place (doc_timestamp, metadata) patch when chunk content is identical.

    Returns None when content changed or the metadata diff requires a full upsert
    (added/removed keys, non-scalar values, or status/expires_at keys that update
    derived BM25 index flags).
    """
    if not isinstance(old_pl, dict) or "source_text" in new_pl:
        return None
    for key in _CHUNK_CONTENT_KEYS:
        if old_pl.get(key) != new_pl.get(key):
            return None
    old_ts = old_pl.get("doc_timestamp")
    new_ts = new_pl.get("doc_timestamp")
    ts_changed = old_ts != new_ts
    if ts_changed and not (_is_patchable_scalar(old_ts) and _is_patchable_scalar(new_ts)):
        return None
    old_meta = old_pl.get("metadata")
    new_meta = new_pl.get("metadata")
    if old_meta == new_meta:
        return (ts_changed, old_ts, new_ts, {}, {})
    if not isinstance(old_meta, dict) or not isinstance(new_meta, dict):
        return None
    if set(old_meta) != set(new_meta):
        return None
    old_diff: dict[str, Any] = {}
    new_diff: dict[str, Any] = {}
    for key, new_val in new_meta.items():
        old_val = old_meta[key]
        if old_val == new_val and type(old_val) is type(new_val):
            continue
        if (
            not isinstance(key, str)
            or key in _PATCH_UNSAFE_META_KEYS
            or not _PATCH_META_KEY_RE.fullmatch(key)
            or not _is_patchable_scalar(old_val)
            or not _is_patchable_scalar(new_val)
        ):
            return None
        old_diff[key] = old_val
        new_diff[key] = new_val
    return (ts_changed, old_ts, new_ts, old_diff, new_diff)


def _chunk_payload_unchanged(old_pl: dict | None, new_pl: dict) -> bool:
    """True when an existing chunk payload needs no rewrite on incremental update."""
    if not isinstance(old_pl, dict):
        return False
    for key in (
        "text",
        "search_text",
        "chunk_index",
        "chunk_start",
        "chunk_end",
        "context_before",
        "context_after",
        "line_start",
        "line_end",
        "metadata",
        "doc_timestamp",
    ):
        if old_pl.get(key) != new_pl.get(key):
            return False
    return not ("source_text" in new_pl and old_pl.get("source_text") != new_pl.get("source_text"))


def _has_invalid_filter(filters: list[str], now: float | None = None) -> bool:
    """True when any recognized filter expression has an unparseable value."""
    dummy = SearchResult(
        score=0.0,
        similarity_pct=0.0,
        chunk="",
        chunk_start=0,
        chunk_end=0,
        context_before="",
        context_after="",
        source_id="",
        corpus="",
        metadata={},
        chunk_id="",
        matched_by=[],
    )
    for f in filters:
        if ":" not in f and "=" not in f:
            continue
        form = f.removeprefix("-")
        if _filter_matches(dummy, form, now=now) is _INVALID:
            return True
    return False


def _corpus_matches_filters(corpus_name: str, filters: list[str]) -> bool:
    for f in filters:
        negated = f.startswith("-")
        form = f[1:] if negated else f
        if form.startswith("corpus:"):
            want = form[len("corpus:"):]
            matched = corpus_name == want
            if negated:
                matched = not matched
            if not matched:
                return False
    return True


def _filter_corpora_by_name(corpora: list[Corpus], filters: list[str]) -> list[Corpus]:
    return [c for c in corpora if _corpus_matches_filters(c.name, filters)]


def _filter_corpus_sources(corpus: Corpus, filters: list[str]) -> set[str] | None:
    """Resolve source:/source_path: glob filters against corpus.sources.
    Returns None when no source filter is present or corpus.sources is empty."""
    if not corpus.sources:
        return None
    source_clauses: list[tuple[bool, str]] = []
    for f in filters:
        negated = f.startswith("-")
        form = f[1:] if negated else f
        if form.startswith(("source:", "source_path:")):
            source_clauses.append((negated, form.split(":", 1)[1]))
    if not source_clauses:
        return None
    allowed = set(corpus.sources)
    for negated, pat in source_clauses:
        if negated:
            allowed = {s for s in allowed if not fnmatch.fnmatch(s, pat)}
        else:
            allowed = {s for s in allowed if fnmatch.fnmatch(s, pat)}
    return allowed


def _has_non_source_filters(filters: list[str]) -> bool:
    for f in filters:
        form = f.removeprefix("-")
        if form.startswith(("source:", "source_path:", "corpus:")):
            continue
        if ":" in form or "=" in form:
            return True
    return False


def _build_qdrant_filter(
    filters: list[str],
    *,
    allowed_sources: set[str] | None = None,
    now: float | None = None,
) -> tuple[qm.Filter | None, bool]:
    """Translate user filter clauses into a Qdrant Filter plus a flag indicating
    whether any clause still requires post-retrieval Python evaluation."""
    must: list = []
    must_not: list = []
    has_unpushed = False

    if allowed_sources is not None:
        must.append(
            qm.FieldCondition(
                key="source_id",
                match=qm.MatchAny(any=sorted(allowed_sources)),
            )
        )

    for f in filters:
        if ":" not in f and "=" not in f:
            continue
        negated = f.startswith("-")
        form = f[1:] if negated else f
        target = must_not if negated else must

        if form.startswith(("source:", "source_path:", "corpus:")):
            continue
        if form.startswith("date:"):
            day_start = _parse_filter_time(form[len("date:"):], now=now)
            if day_start is not None:
                target.append(
                    qm.FieldCondition(
                        key="doc_timestamp",
                        range=qm.Range(
                            gte=day_start, lt=day_start + _SECONDS_IN_DAY
                        ),
                    )
                )
        elif form.startswith("after:"):
            cut = _parse_filter_time(form[len("after:"):], now=now)
            if cut is not None:
                target.append(
                    qm.FieldCondition(
                        key="doc_timestamp",
                        range=qm.Range(gte=cut),
                    )
                )
        elif form.startswith("before:"):
            cut = _parse_filter_time(form[len("before:"):], now=now)
            if cut is not None:
                target.append(
                    qm.FieldCondition(
                        key="doc_timestamp",
                        range=qm.Range(lt=cut),
                    )
                )
        elif form.startswith("channel:"):
            want = form[len("channel:"):].strip()
            target.append(
                qm.FieldCondition(
                    key="metadata.channel",
                    match=qm.MatchAny(
                        any=sorted({want, f'"{want}"', f"'{want}'"})
                    ),
                )
            )
        elif form.startswith("bot:"):
            val = form[len("bot:"):].strip().lower()
            if val in ("true", "false", "1", "0", "yes", "no"):
                want_bot = val in ("true", "1", "yes")
                effective_bot = (not want_bot) if negated else want_bot
                if effective_bot:
                    must.append(
                        qm.FieldCondition(
                            key="metadata.has_bot_speaker",
                            match=qm.MatchValue(value=True),
                        )
                    )
                else:
                    must_not.append(
                        qm.FieldCondition(
                            key="metadata.has_bot_speaker",
                            match=qm.MatchValue(value=True),
                        )
                    )
        elif form == "meta.status=active" and not negated:
            must_not.append(
                qm.FieldCondition(
                    key="metadata.status",
                    match=qm.MatchExcept(**{"except": ["active"]}),
                )
            )
        elif form.startswith("meta.") and "=" in form[len("meta."):]:
            key, value = form[len("meta."):].split("=", 1)
            if key:
                field_key = f"metadata.{key}"
                if value == "":
                    cond = qm.Filter(
                        should=[
                            qm.FieldCondition(
                                key=field_key, match=qm.MatchValue(value="")
                            ),
                            qm.IsEmptyCondition(
                                is_empty=qm.PayloadField(key=field_key)
                            ),
                        ]
                    )
                else:
                    candidates: list = [
                        qm.FieldCondition(
                            key=field_key, match=qm.MatchValue(value=value)
                        )
                    ]
                    if value in ("True", "False"):
                        candidates.append(
                            qm.FieldCondition(
                                key=field_key,
                                match=qm.MatchValue(value=(value == "True")),
                            )
                        )
                    elif value.lstrip("-").isdigit():
                        with contextlib.suppress(ValueError):
                            candidates.append(
                                qm.FieldCondition(
                                    key=field_key,
                                    match=qm.MatchValue(value=int(value)),
                                )
                            )
                    cond = (
                        candidates[0]
                        if len(candidates) == 1
                        else qm.Filter(should=candidates)
                    )
                target.append(cond)
            else:
                has_unpushed = True
        elif form.startswith("has:"):
            shape = form[len("has:"):].strip().lower()
            if shape in ("code", "table", "link"):
                target.append(
                    qm.FieldCondition(
                        key=f"metadata.has_{shape}",
                        match=qm.MatchValue(value=True),
                    )
                )
        else:
            # speaker:/author:/meta.KEY=VALUE or unknown filter: evaluate in Python
            has_unpushed = True

    if not must and not must_not:
        return None, has_unpushed
    return qm.Filter(must=must or None, must_not=must_not or None), has_unpushed


def _line_anchors(
    text: str,
    start: int,
    end: int,
    newline_offsets: list[int] | None = None,
) -> tuple[int | None, int | None]:
    """1-based inclusive line span of text[start:end].

    chunk_end is exclusive, so the end line is counted at the last char
    INSIDE the span (end-1) — otherwise a chunk ending exactly at a newline
    would claim the following line too.
    """
    if not text or end <= start:
        return None, None
    last_char = max(start, end - 1)
    if newline_offsets is not None:
        return (
            bisect_left(newline_offsets, start) + 1,
            bisect_left(newline_offsets, last_char) + 1,
        )
    return (
        text.count("\n", 0, start) + 1,
        text.count("\n", 0, last_char) + 1,
    )


def _chunk_context_fields(
    source_text: str,
    start: int,
    end: int,
    newline_offsets: list[int] | None = None,
) -> dict:
    """Per-chunk payload fields derived from the full document at write time.

    Storing these (~800 bytes) beats storing the whole document on every
    chunk (~97 KB on the chats corpus) and keeps the search path free of
    per-hit store lookups.
    """
    line_start, line_end = _line_anchors(
        source_text, start, end, newline_offsets=newline_offsets
    )
    return {
        "source_length": len(source_text),
        "context_before": source_text[max(0, start - CONTEXT_CHARS):start],
        "context_after": source_text[end:end + CONTEXT_CHARS],
        "line_start": line_start,
        "line_end": line_end,
    }


def _compile_payload_filter(
    filters: list[str],
    *,
    default_active: bool = False,
    now: float | None = None,
):
    """Precompile filter clauses once into a fast predicate over raw payload dicts.

    Exact semantics of `_passes_filters(_payload_to_filter_stub(payload), filters,
    default_active=default_active, now=now)` without per-row stub allocation or
    repeated date parsing.
    """
    if not filters:
        return lambda _payload: True

    checks: list[tuple[str, bool, Any]] = []
    for f in filters:
        if default_active and f == "meta.status=active":
            checks.append(("default_active", False, None))
            continue
        if ":" not in f and "=" not in f:
            continue
        negated = f.startswith("-")
        form = f[1:] if negated else f
        if form.startswith(("source:", "source_path:")):
            checks.append(("source", negated, form.split(":", 1)[1]))
        elif form.startswith("corpus:"):
            checks.append(("corpus", negated, form[len("corpus:"):]))
        elif form.startswith("date:"):
            day_start = _parse_filter_time(form[len("date:"):], now=now)
            if day_start is None:
                return lambda _payload: False
            checks.append(("date", negated, (day_start, day_start + _SECONDS_IN_DAY)))
        elif form.startswith("after:"):
            cut = _parse_filter_time(form[len("after:"):], now=now)
            if cut is None:
                return lambda _payload: False
            checks.append(("after", negated, cut))
        elif form.startswith("before:"):
            cut = _parse_filter_time(form[len("before:"):], now=now)
            if cut is None:
                return lambda _payload: False
            checks.append(("before", negated, cut))
        elif form.startswith("channel:"):
            checks.append(("channel", negated, form[len("channel:"):].strip()))
        elif form.startswith(("speaker:", "author:")):
            want = form.split(":", 1)[1].strip().lower().removesuffix(" [bot]").strip()
            if not want:
                return lambda _payload: False
            checks.append(("speaker", negated, want))
        elif form.startswith("bot:"):
            val = form[len("bot:"):].strip().lower()
            if val not in ("true", "false", "1", "0", "yes", "no"):
                return lambda _payload: False
            checks.append(("bot", negated, val in ("true", "1", "yes")))
        elif form.startswith("has:"):
            shape = form[len("has:"):].strip().lower()
            if shape not in ("code", "table", "link"):
                return lambda _payload: False
            checks.append(("has", negated, f"has_{shape}"))
        elif form.startswith("meta."):
            kv = form[len("meta."):]
            if "=" not in kv:
                continue
            key, value = kv.split("=", 1)
            checks.append(("meta", negated, (key, value)))

    if not checks:
        return lambda _payload: True

    def _pred(payload: dict) -> bool:
        meta = payload.get("metadata") or {}
        ts_parsed = False
        ts: float | None = None
        for kind, negated, arg in checks:
            if kind == "default_active":
                if "status" in meta and str(meta["status"]) != "active":
                    return False
                continue
            if kind == "meta":
                key, value = arg
                verdict = str(meta.get(key, "")) == value
            elif kind == "date":
                if not ts_parsed:
                    raw_ts = payload.get("doc_timestamp")
                    ts = float(raw_ts) if raw_ts is not None else None
                    ts_parsed = True
                lo, hi = arg
                verdict = ts is not None and lo <= ts < hi
            elif kind == "after":
                if not ts_parsed:
                    raw_ts = payload.get("doc_timestamp")
                    ts = float(raw_ts) if raw_ts is not None else None
                    ts_parsed = True
                verdict = ts is not None and ts >= arg
            elif kind == "before":
                if not ts_parsed:
                    raw_ts = payload.get("doc_timestamp")
                    ts = float(raw_ts) if raw_ts is not None else None
                    ts_parsed = True
                verdict = ts is not None and ts < arg
            elif kind == "source":
                verdict = fnmatch.fnmatch(payload.get("source_id", "") or "", arg)
            elif kind == "corpus":
                verdict = (payload.get("corpus", "") or "") == arg
            elif kind == "channel":
                verdict = str(meta.get("channel", "")).strip().strip("\"'") == arg
            elif kind == "speaker":
                speakers = meta.get("speakers")
                verdict = isinstance(speakers, list) and any(
                    str(s).strip().lower().removesuffix(" [bot]").strip() == arg
                    for s in speakers
                )
            elif kind == "bot":
                verdict = bool(meta.get("has_bot_speaker")) is arg
            elif kind == "has":
                verdict = bool(meta.get(arg))
            else:
                continue
            if negated:
                verdict = not verdict
            if not verdict:
                return False
        return True

    return _pred


def _payload_to_filter_stub(payload: dict) -> SearchResult:
    """Minimal SearchResult carrying only the fields `_passes_filters` reads.

    Avoids computing `uuid.uuid5` (`_chunk_id`), context slices, and line
    anchors on every candidate visited during Stage-2 BM25 or post-retrieval
    filtering.
    """
    doc_ts = payload.get("doc_timestamp")
    return SearchResult(
        score=0.0,
        similarity_pct=0.0,
        chunk="",
        chunk_start=0,
        chunk_end=0,
        context_before="",
        context_after="",
        source_id=payload.get("source_id", "") or "",
        corpus=payload.get("corpus", "") or "",
        metadata=payload.get("metadata", {}) or {},
        chunk_id="",
        matched_by=[],
        doc_timestamp=float(doc_ts) if doc_ts is not None else None,
    )


def _hit_to_filter_stub(h: StoredHit) -> SearchResult:
    """Minimal SearchResult for vector post-filtering without `calibrated_pct` or `uuid5`."""
    doc_ts = h.doc_timestamp
    return SearchResult(
        score=0.0,
        similarity_pct=0.0,
        chunk="",
        chunk_start=0,
        chunk_end=0,
        context_before="",
        context_after="",
        source_id=h.source_id,
        corpus=h.corpus,
        metadata=h.metadata or {},
        chunk_id="",
        matched_by=[],
        doc_timestamp=float(doc_ts) if doc_ts is not None else None,
    )


def _payload_to_result(
    payload: dict,
    score: float,
    pct: float,
    matched_by: list[str],
    chunk_id: str | None = None,
) -> SearchResult:
    chunk_start = int(payload.get("chunk_start", 0))
    chunk_end = int(payload.get("chunk_end", 0))
    corpus_name = payload.get("corpus", "") or ""
    source_id = payload.get("source_id", "") or ""
    chunk_index = int(payload.get("chunk_index", 0))
    cid = (
        chunk_id
        if chunk_id is not None and corpus_name and source_id
        else (_chunk_id(corpus_name, source_id, chunk_index) if corpus_name and source_id else "")
    )
    doc_ts = payload.get("doc_timestamp")
    # Context and line anchors are precomputed at write time (see
    # _chunk_context_fields) so the hot search path never needs the full
    # document. Points written before v1.1 still carry source_text on every
    # chunk; derive from it so a pre-migration store keeps rendering.
    before = payload.get("context_before")
    after = payload.get("context_after")
    line_start = payload.get("line_start")
    line_end = payload.get("line_end")
    if before is None or after is None or line_start is None:
        legacy = payload.get("source_text", "") or ""
        if before is None:
            before = legacy[max(0, chunk_start - CONTEXT_CHARS):chunk_start]
        if after is None:
            after = legacy[chunk_end:chunk_end + CONTEXT_CHARS]
        if line_start is None and legacy:
            line_start, line_end = _line_anchors(legacy, chunk_start, chunk_end)
    before = before or ""
    after = after or ""
    return SearchResult(
        score=score,
        similarity_pct=pct,
        chunk=payload.get("text", ""),
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        context_before=before,
        context_after=after,
        source_id=source_id,
        corpus=corpus_name,
        metadata=payload.get("metadata", {}) or {},
        chunk_id=cid,
        matched_by=matched_by,
        doc_timestamp=float(doc_ts) if doc_ts is not None else None,
        line_start=line_start,
        line_end=line_end,
    )
