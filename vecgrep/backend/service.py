"""High-level service: index and search.

Sits between the API/CLI and the store/embed/adapter layers. Owns the
corpus lifecycle so callers don't have to coordinate four subsystems.
"""
from __future__ import annotations

import logging
import threading
import time as time  # noqa: PLC0414
from collections import OrderedDict
from pathlib import Path

from .config import Settings, get_settings
from .doc_loading import _CHUNK_CONTENT_KEYS as _CHUNK_CONTENT_KEYS  # noqa: PLC0414
from .doc_loading import _IGNORED_WALK_DIRS as _IGNORED_WALK_DIRS  # noqa: PLC0414
from .doc_loading import _PATCH_META_KEY_RE as _PATCH_META_KEY_RE  # noqa: PLC0414
from .doc_loading import _PATCH_UNSAFE_META_KEYS as _PATCH_UNSAFE_META_KEYS  # noqa: PLC0414
from .doc_loading import _active_speaker_at as _active_speaker_at  # noqa: PLC0414
from .doc_loading import _chunk_payload_unchanged as _chunk_payload_unchanged  # noqa: PLC0414
from .doc_loading import _compute_metadata_patch as _compute_metadata_patch  # noqa: PLC0414
from .doc_loading import _expand as _expand  # noqa: PLC0414
from .doc_loading import _is_patchable_scalar as _is_patchable_scalar  # noqa: PLC0414
from .doc_loading import _LoadedDocs as _LoadedDocs  # noqa: PLC0414
from .doc_loading import _newline_offsets as _newline_offsets  # noqa: PLC0414
from .doc_loading import _speaker_header_spans as _speaker_header_spans  # noqa: PLC0414
from .embed import EmbedBackend, EmbedBackendError, get_embed_backend
from .embed.cache import CachedBackend, EmbedCache
from .explorer import ExplorerCatalog
from .explorer_store import CatalogGeneration, ExplorerStore
from .ingestion.redact import redact_document as redact_document  # noqa: PLC0414
from .mutation import CorpusLocks
from .mutation_journal import MutationJournal
from .privacy import is_retired as is_retired  # noqa: PLC0414
from .privacy import is_withheld as is_withheld  # noqa: PLC0414
from .privacy import opt_in_withheld as opt_in_withheld  # noqa: PLC0414
from .privacy import private_audience as private_audience  # noqa: PLC0414
from .query_filters import _INVALID as _INVALID  # noqa: PLC0414
from .query_filters import _RELATIVE_TIME_RE as _RELATIVE_TIME_RE  # noqa: PLC0414
from .query_filters import _RELATIVE_UNIT_S as _RELATIVE_UNIT_S  # noqa: PLC0414
from .query_filters import _SECONDS_IN_DAY as _SECONDS_IN_DAY  # noqa: PLC0414
from .query_filters import CONTEXT_CHARS as CONTEXT_CHARS  # noqa: PLC0414
from .query_filters import _bm25_to_result as _bm25_to_result  # noqa: PLC0414
from .query_filters import _build_qdrant_filter as _build_qdrant_filter  # noqa: PLC0414
from .query_filters import _chunk_context_fields as _chunk_context_fields  # noqa: PLC0414
from .query_filters import _compile_payload_filter as _compile_payload_filter  # noqa: PLC0414
from .query_filters import _corpus_matches_filters as _corpus_matches_filters  # noqa: PLC0414
from .query_filters import _directory_id as _directory_id  # noqa: PLC0414
from .query_filters import _filter_corpora_by_name as _filter_corpora_by_name  # noqa: PLC0414
from .query_filters import _filter_corpus_sources as _filter_corpus_sources  # noqa: PLC0414
from .query_filters import _filter_matches as _filter_matches  # noqa: PLC0414
from .query_filters import _has_invalid_filter as _has_invalid_filter  # noqa: PLC0414
from .query_filters import _has_non_source_filters as _has_non_source_filters  # noqa: PLC0414
from .query_filters import _hit_to_result as _hit_to_result  # noqa: PLC0414
from .query_filters import _line_anchors as _line_anchors  # noqa: PLC0414
from .query_filters import _mass_loss as _mass_loss  # noqa: PLC0414
from .query_filters import _parse_filter_time as _parse_filter_time  # noqa: PLC0414
from .query_filters import _passes_filters as _passes_filters  # noqa: PLC0414
from .query_filters import _payload_to_filter_stub as _payload_to_filter_stub  # noqa: PLC0414
from .query_filters import _payload_to_result as _payload_to_result  # noqa: PLC0414
from .query_filters import _refuse_index as _refuse_index  # noqa: PLC0414
from .query_filters import _source_exists as _source_exists  # noqa: PLC0414
from .query_filters import _source_inventory as _source_inventory  # noqa: PLC0414
from .query_filters import _source_path as _source_path  # noqa: PLC0414
from .query_filters import _source_path_aliases as _source_path_aliases  # noqa: PLC0414
from .query_filters import _SourceInventory as _SourceInventory  # noqa: PLC0414
from .search_types import _COLLECTION_PREFIX as _COLLECTION_PREFIX  # noqa: PLC0414
from .search_types import _DEFAULT_SLOW_SEARCH_MS as _DEFAULT_SLOW_SEARCH_MS  # noqa: PLC0414
from .search_types import _EXPLORER_CACHE_MAX_ENTRIES as _EXPLORER_CACHE_MAX_ENTRIES  # noqa: PLC0414
from .search_types import _ID_NAMESPACE as _ID_NAMESPACE  # noqa: PLC0414
from .search_types import _LITERAL_TOKEN_RE as _LITERAL_TOKEN_RE  # noqa: PLC0414
from .search_types import _LOADED_DOCS_MAX_CHARS as _LOADED_DOCS_MAX_CHARS  # noqa: PLC0414
from .search_types import _MODEL_CALIBRATION as _MODEL_CALIBRATION  # noqa: PLC0414
from .search_types import _PREWARM_BATCH as _PREWARM_BATCH  # noqa: PLC0414
from .search_types import _SEARCH_RUNTIME_FINALIZERS as _SEARCH_RUNTIME_FINALIZERS  # noqa: PLC0414
from .search_types import _SEARCH_RUNTIMES as _SEARCH_RUNTIMES  # noqa: PLC0414
from .search_types import _SEARCH_RUNTIMES_LOCK as _SEARCH_RUNTIMES_LOCK  # noqa: PLC0414
from .search_types import _SECONDS_PER_DAY as _SECONDS_PER_DAY  # noqa: PLC0414
from .search_types import _TRUTHY_ENV_VALUES as _TRUTHY_ENV_VALUES  # noqa: PLC0414
from .search_types import BM25_DISPLAY_FLOOR as BM25_DISPLAY_FLOOR  # noqa: PLC0414
from .search_types import BM25_DISPLAY_TOP as BM25_DISPLAY_TOP  # noqa: PLC0414
from .search_types import BM25_WEIGHT as BM25_WEIGHT  # noqa: PLC0414
from .search_types import CALIBRATION_CENTER as CALIBRATION_CENTER  # noqa: PLC0414
from .search_types import CALIBRATION_SLOPE as CALIBRATION_SLOPE  # noqa: PLC0414
from .search_types import CANDIDATE_POOL as CANDIDATE_POOL  # noqa: PLC0414
from .search_types import CHUNKERS as CHUNKERS  # noqa: PLC0414
from .search_types import COSINE_FLOOR_MARGIN as COSINE_FLOOR_MARGIN  # noqa: PLC0414
from .search_types import DECAY_FLOOR as DECAY_FLOOR  # noqa: PLC0414
from .search_types import DEFAULT_MODE as DEFAULT_MODE  # noqa: PLC0414
from .search_types import LEXICAL_GATE_FLOOR as LEXICAL_GATE_FLOOR  # noqa: PLC0414
from .search_types import LEXICAL_GATE_LOGIT_TAU as LEXICAL_GATE_LOGIT_TAU  # noqa: PLC0414
from .search_types import LEXICAL_GATE_TAU as LEXICAL_GATE_TAU  # noqa: PLC0414
from .search_types import MERGED_SCOPE_FLOOR_SLACK as MERGED_SCOPE_FLOOR_SLACK  # noqa: PLC0414
from .search_types import NL_BM25_SCALE as NL_BM25_SCALE  # noqa: PLC0414
from .search_types import RELEVANCE_RELATED_PCT as RELEVANCE_RELATED_PCT  # noqa: PLC0414
from .search_types import RERANK_CALIBRATION_CENTER as RERANK_CALIBRATION_CENTER  # noqa: PLC0414
from .search_types import RERANK_CALIBRATION_SLOPE as RERANK_CALIBRATION_SLOPE  # noqa: PLC0414
from .search_types import RERANK_POOL_MAX as RERANK_POOL_MAX  # noqa: PLC0414
from .search_types import RRF_BM25_REL_FLOOR as RRF_BM25_REL_FLOOR  # noqa: PLC0414
from .search_types import RRF_K as RRF_K  # noqa: PLC0414
from .search_types import RRF_NL_VECTOR_FLOOR as RRF_NL_VECTOR_FLOOR  # noqa: PLC0414
from .search_types import RRF_VECTOR_FLOOR as RRF_VECTOR_FLOOR  # noqa: PLC0414
from .search_types import SEARCH_MODES as SEARCH_MODES  # noqa: PLC0414
from .search_types import SLOW_ADMISSION_S as SLOW_ADMISSION_S  # noqa: PLC0414
from .search_types import SLOW_WRITE_HOLD_S as SLOW_WRITE_HOLD_S  # noqa: PLC0414
from .search_types import SearchMode as SearchMode  # noqa: PLC0414
from .search_types import SearchOutcome as SearchOutcome  # noqa: PLC0414
from .search_types import SearchResult as SearchResult  # noqa: PLC0414
from .search_types import SearchWarning as SearchWarning  # noqa: PLC0414
from .search_types import _bm25_fusion_weight as _bm25_fusion_weight  # noqa: PLC0414
from .search_types import _bm25_store as _bm25_store  # noqa: PLC0414
from .search_types import _calibration_base_name as _calibration_base_name  # noqa: PLC0414
from .search_types import _calibration_for as _calibration_for  # noqa: PLC0414
from .search_types import _chunk_id as _chunk_id  # noqa: PLC0414
from .search_types import _chunk_ids as _chunk_ids  # noqa: PLC0414
from .search_types import _collection_for as _collection_for  # noqa: PLC0414
from .search_types import _copytree as _copytree  # noqa: PLC0414
from .search_types import _corpus_from_collection as _corpus_from_collection  # noqa: PLC0414
from .search_types import _corpus_to_dict as _corpus_to_dict  # noqa: PLC0414
from .search_types import _cosine_floor as _cosine_floor  # noqa: PLC0414
from .search_types import _cosine_to_pct as _cosine_to_pct  # noqa: PLC0414
from .search_types import _coverage_scores as _coverage_scores  # noqa: PLC0414
from .search_types import _cross_corpus_search_logger as _cross_corpus_search_logger  # noqa: PLC0414
from .search_types import _dedup_overlapping as _dedup_overlapping  # noqa: PLC0414
from .search_types import _env_flag as _env_flag  # noqa: PLC0414
from .search_types import _env_float as _env_float  # noqa: PLC0414
from .search_types import _env_int as _env_int  # noqa: PLC0414
from .search_types import _has_query_code as _has_query_code  # noqa: PLC0414
from .search_types import _hit_payload as _hit_payload  # noqa: PLC0414
from .search_types import _hybrid_rrf_score as _hybrid_rrf_score  # noqa: PLC0414
from .search_types import _id_for as _id_for  # noqa: PLC0414
from .search_types import _is_calibrated_model as _is_calibrated_model  # noqa: PLC0414
from .search_types import _is_literal_query as _is_literal_query  # noqa: PLC0414
from .search_types import _journal_corpus as _journal_corpus  # noqa: PLC0414
from .search_types import _lexical_text as _lexical_text  # noqa: PLC0414
from .search_types import _proximity_scores as _proximity_scores  # noqa: PLC0414
from .search_types import _QueryVectorMemo as _QueryVectorMemo  # noqa: PLC0414
from .search_types import _recency_factor as _recency_factor  # noqa: PLC0414
from .search_types import _refuse_cross_corpus_hybrid as _refuse_cross_corpus_hybrid  # noqa: PLC0414
from .search_types import _release_search_runtime as _release_search_runtime  # noqa: PLC0414
from .search_types import _rerank_pool_limit as _rerank_pool_limit  # noqa: PLC0414
from .search_types import _rerank_to_pct as _rerank_to_pct  # noqa: PLC0414
from .search_types import _search_runtime_for as _search_runtime_for  # noqa: PLC0414
from .search_types import _SearchRuntime as _SearchRuntime  # noqa: PLC0414
from .search_types import _StageTimer as _StageTimer  # noqa: PLC0414
from .search_types import _TaskResult as _TaskResult  # noqa: PLC0414
from .search_types import _validate_search_mode as _validate_search_mode  # noqa: PLC0414
from .search_types import _vector_failure_reason as _vector_failure_reason  # noqa: PLC0414
from .service_indexing import _IndexingMixin
from .service_maintenance import _MaintenanceMixin
from .service_read import _ReadExploreMixin
from .service_search import _SearchMixin
from .store import (
    Corpus,
    CorpusRegistry,
    QdrantStore,
)
from .store import CorpusError as CorpusError  # noqa: PLC0414
from .write.temp import expires_at_of as expires_at_of  # noqa: PLC0414
from .write.temp import is_expired as is_expired  # noqa: PLC0414

logger = logging.getLogger(__name__)


class VecgrepService(
    _IndexingMixin,
    _SearchMixin,
    _ReadExploreMixin,
    _MaintenanceMixin,
):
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
