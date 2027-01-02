"""Standalone search types, runtime singleflight/memo, RRF fusion, and calibration helpers."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args

from .assembly import TextScoreCache, dedup_near_duplicates
from .config import Settings
from .embed import EmbedBackendError
from .ingestion.chunkers import (
    Chunker,
    CodeSymbolChunker,
    FixedTokenChunker,
    MarkdownSectionChunker,
    SentenceWindowChunker,
    TurnWindowChunker,
)
from .lexical import has_structured_code
from .store import (
    BM25SqliteStore,
    BM25Store,
    Corpus,
    CorpusError,
    StoredHit,
)
from .store.qdrant_store import SearchBackendError

if TYPE_CHECKING:
    from collections import OrderedDict

    from .embed import EmbedBackend
    from .embed.cache import EmbedCache
    from .explorer import ExplorerCatalog
    from .explorer_store import CatalogGeneration, ExplorerStore
    from .mutation import CorpusLocks
    from .mutation_journal import MutationJournal
    from .store import CorpusRegistry, QdrantStore

    class _ServiceMixinHost:
        """Static attribute contract shared by VecgrepService mixins."""

        settings: Settings
        ephemeral: bool
        locks: CorpusLocks
        registry: CorpusRegistry
        store: QdrantStore
        bm25: BM25Store | BM25SqliteStore
        explorer_store: ExplorerStore
        mutations: MutationJournal
        _backend_cache: dict[str, EmbedBackend]
        _indexed_dirs: dict[str, OrderedDict[Path, tuple[int, int]]]
        _backend_cache_lock: threading.RLock
        _search_runtime_instance: _SearchRuntime | None
        _explorer_cache: OrderedDict[
            str, tuple[CatalogGeneration, dict[bool, tuple[ExplorerCatalog, float | None]]]
        ]
        _explorer_cache_lock: threading.Lock
        _embed_cache: EmbedCache | None

        def __getattr__(self, name: str) -> Any: ...
else:
    _ServiceMixinHost = object


def _service_override(name: str, default: Any) -> Any:
    """Resolve a module attribute through ``vecgrep.backend.service`` when loaded.

    Keeps tests and the eval harness able to monkeypatch constants or helper
    functions directly on ``vecgrep.backend.service`` after modular extraction.
    """
    mod = sys.modules.get("vecgrep.backend.service")
    return getattr(mod, name, default) if mod is not None else default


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
        or elapsed_ms >= _env_float(
            "VECGREP_SLOW_SEARCH_MS",
            _service_override("_DEFAULT_SLOW_SEARCH_MS", _DEFAULT_SLOW_SEARCH_MS),
        )
    ):
        return _service_override("logger", logger).info
    return _service_override("logger", logger).debug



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
    search_modes = _service_override("SEARCH_MODES", SEARCH_MODES)
    if mode not in search_modes:
        known = ", ".join(sorted(search_modes))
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
        clock = _service_override("time", time)
        submitted = clock.monotonic()

        def run() -> _TaskResult:
            self.add(stage, _service_override("time", time).monotonic() - submitted)
            return fn(*args, **kwargs)

        return pool.submit(contextvars.copy_context().run, run)

    @contextlib.contextmanager
    def measure(self, stage: str):
        started = _service_override("time", time).monotonic()
        try:
            yield
        finally:
            self.add(stage, _service_override("time", time).monotonic() - started)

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
        service: _ServiceMixinHost,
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

    def __init__(self, service: _ServiceMixinHost, query: str) -> None:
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
    rrf_k = _service_override("RRF_K", RRF_K)
    rrf_nl_vec_floor = _service_override("RRF_NL_VECTOR_FLOOR", RRF_NL_VECTOR_FLOOR)
    rrf_vec_floor = _service_override("RRF_VECTOR_FLOOR", RRF_VECTOR_FLOOR)
    rrf_bm25_rel_floor = _service_override("RRF_BM25_REL_FLOOR", RRF_BM25_REL_FLOOR)
    raw = 0.0
    if vec_pct is not None and vec_rank is not None:
        p_vec = vec_pct / 100.0
        v_floor = rrf_nl_vec_floor if gate_lexical else rrf_vec_floor
        vec_strength = v_floor + (1.0 - v_floor) * p_vec
        raw += vec_strength / (rrf_k + vec_rank + 1)

    if bm25_score is not None and bm25_rank is not None:
        if ref_max_bm25 > 0.0:
            bm25_rel = max(0.0, min(1.0, bm25_score / ref_max_bm25))
            bm25_quality = eff_cov * (
                rrf_bm25_rel_floor + (1.0 - rrf_bm25_rel_floor) * bm25_rel
            )
        else:
            bm25_quality = rrf_bm25_rel_floor * eff_cov

        if gate_lexical:
            lex_gate_floor = _service_override("LEXICAL_GATE_FLOOR", LEXICAL_GATE_FLOOR)
            lex_gate_tau = _service_override("LEXICAL_GATE_TAU", LEXICAL_GATE_TAU)
            lex_gate_logit_tau = _service_override("LEXICAL_GATE_LOGIT_TAU", LEXICAL_GATE_LOGIT_TAU)
            nl_bm25_scale = _service_override("NL_BM25_SCALE", NL_BM25_SCALE)
            p_dense = (vec_pct / 100.0) if vec_pct is not None else 0.0
            gate = (
                lex_gate_floor
                + (1.0 - lex_gate_floor) * p_dense * p_dense
            )
            if (
                vec_logit is not None
                and lex_gate_tau > 0.0
                and lex_gate_logit_tau > 0.0
            ):
                gap_z = max(0.0, ref_max_logit - vec_logit)
                gate *= math.exp(-gap_z / lex_gate_logit_tau)
            bm25_quality *= nl_bm25_scale * prox * gate
        raw += (bm25_w * bm25_quality) / (rrf_k + bm25_rank + 1)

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
        new_rrf = _service_override("_hybrid_rrf_score", _hybrid_rrf_score)(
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
    pool_max = _service_override("RERANK_POOL_MAX", RERANK_POOL_MAX)
    if requested is None or requested <= 0:
        return pool_max
    if pool_max <= 0:
        return requested
    return min(requested, pool_max)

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
    return float(w) if w is not None else _service_override("BM25_WEIGHT", BM25_WEIGHT)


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
    return max(_service_override("DECAY_FLOOR", DECAY_FLOOR), 0.5 ** (age_days / half_life_days))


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
    _asm_char_counts: dict[str, int] | None = field(
        default=None, init=False, repr=False, compare=False)
    # In-memory contextualized search_text carried from BM25/hydrated payloads so
    # _rerank_texts can skip redundant Qdrant lookups. Excluded from public APIs.
    _search_text: str | None = field(default=None, init=False, repr=False, compare=False)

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
        if pct >= _service_override("RELEVANCE_RELATED_PCT", RELEVANCE_RELATED_PCT):
            return "related"
        return "weak"


_coverage_scores = TextScoreCache[tuple[int, int, float]]()
_proximity_scores = TextScoreCache[float]()


_COLLECTION_PREFIX = "vecgrep__"


def _collection_for(corpus_name: str) -> str:
    prefix = _service_override("_COLLECTION_PREFIX", _COLLECTION_PREFIX)
    return f"{prefix}{corpus_name}"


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
    prefix = _service_override("_COLLECTION_PREFIX", _COLLECTION_PREFIX)
    if collection.startswith(prefix):
        return collection[len(prefix):]
    return None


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
    return _service_override("_chunk_id", _chunk_id)(hit.corpus, hit.source_id, hit.chunk_index)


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
    table = _service_override("_MODEL_CALIBRATION", _MODEL_CALIBRATION)
    return model in table or _calibration_base_name(model) in table


def _calibration_for(model: str | None) -> tuple[float, float]:
    """(center, slope) for an embed model, falling back to module defaults.

    Exact ref first (so a tagged ref can be pinned deliberately), then the
    tag-stripped base name. An unmatched tag silently fell back to the
    nomic-ish defaults, whose 0.66 center sits ABOVE almost every bge-m3
    cosine — that pushed `_cosine_floor` to 0.56 and discarded nearly the
    whole dense channel before fusion. Measured 2026-09-09 on a two-corpus
    install: a plain-prose query returned 0 vector hits under the fallback.
    """
    table = _service_override("_MODEL_CALIBRATION", _MODEL_CALIBRATION)
    if model:
        if model in table:
            return table[model]
        base = _calibration_base_name(model)
        if base in table:
            return table[base]
    return (
        _service_override("CALIBRATION_CENTER", CALIBRATION_CENTER),
        _service_override("CALIBRATION_SLOPE", CALIBRATION_SLOPE),
    )


def _cosine_floor(model: str | None, slack: float = 0.0) -> float:
    """The minimum cosine a vector hit must clear to enter fusion.

    `slack` widens the margin (same standardized units) for callers that
    make the noise decision later with more context (merged-scope search).

    Applies COSINE_FLOOR_MARGIN in calibration-standardized units
    (scaled by CALIBRATION_SLOPE / slope) so models with narrower cosine
    distributions like bge-m3 enforce the same calibrated noise threshold
    (~23%) as the default nomic-embed-text calibration. Margin >= 1 disables.
    """
    margin = _service_override("COSINE_FLOOR_MARGIN", COSINE_FLOOR_MARGIN)
    if margin >= 1.0:
        return 0.0
    center, slope = _service_override("_calibration_for", _calibration_for)(model)
    cal_slope = _service_override("CALIBRATION_SLOPE", CALIBRATION_SLOPE)
    scale = (cal_slope / slope) if slope > 0 else 1.0
    return max(0.0, center - (margin + slack) * scale)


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
        mc, ms = _service_override("_calibration_for", _calibration_for)(model)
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
    slope = _service_override("RERANK_CALIBRATION_SLOPE", RERANK_CALIBRATION_SLOPE)
    center = _service_override("RERANK_CALIBRATION_CENTER", RERANK_CALIBRATION_CENTER)
    x = slope * (prob - center)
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


def _lexical_text(payload: dict) -> str:
    return payload.get("search_text") or payload.get("text") or ""


def _has_query_code(codes: tuple[str, ...], payload: dict) -> bool:
    """Whether the chunk text contains one of the query's literal structured codes."""
    if not codes:
        return False
    text = _lexical_text(payload).lower()
    return has_structured_code(codes, text)
