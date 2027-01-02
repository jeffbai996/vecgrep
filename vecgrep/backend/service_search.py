"""Search orchestration, cross-corpus fan-out, hybrid RRF fusion, and reranking mixin."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import time
from concurrent.futures import wait as _wait_futures
from typing import Any

from .aliases import aliases_path, expand_query, load_alias_map_cached
from .assembly import (
    DEFAULT_FULL_K,
    DEFAULT_MAX_TOTAL,
    DEFAULT_STUB_TOKEN_CEILING,
    ResultStub,
    dedup_near_duplicates,
    mmr_select,
    split_full_and_stubs,
)
from .embed import EmbedBackendError
from .ingestion import contextualize
from .lexical import (
    build_morph_variants,
    exact_literal_match_boost,
    extract_quoted_phrases,
    extract_structured_codes,
    has_quoted_phrase,
    lexical_coverage,
    merge_morph_hits,
    min_should_match,
    proximity_boost,
)
from .privacy import is_retired, opt_in_withheld, private_audience
from .query_filters import (
    _bm25_to_result,
    _build_qdrant_filter,
    _compile_payload_filter,
    _corpus_matches_filters,
    _filter_corpora_by_name,
    _filter_corpus_sources,
    _has_invalid_filter,
    _has_non_source_filters,
    _hit_to_result,
    _passes_filters,
    _payload_to_result,
)
from .search_types import (
    BM25_DISPLAY_FLOOR,
    BM25_DISPLAY_TOP,
    CANDIDATE_POOL,
    DEFAULT_MODE,
    MERGED_SCOPE_FLOOR_SLACK,
    RELEVANCE_RELATED_PCT,
    SLOW_ADMISSION_S,
    SearchMode,
    SearchOutcome,
    SearchResult,
    SearchWarning,
    _bm25_fusion_weight,
    _calibration_for,
    _collection_for,
    _cosine_floor,
    _cosine_to_pct,
    _coverage_scores,
    _cross_corpus_search_logger,
    _has_query_code,
    _hit_payload,
    _hybrid_rrf_score,
    _id_for,
    _is_calibrated_model,
    _is_literal_query,
    _lexical_text,
    _proximity_scores,
    _QueryVectorMemo,
    _recency_factor,
    _refuse_cross_corpus_hybrid,
    _rerank_pool_limit,
    _rerank_to_pct,
    _service_override,
    _ServiceMixinHost,
    _StageTimer,
    _validate_search_mode,
    _vector_failure_reason,
)
from .source_labels import apply_labels, load_source_labels_cached, source_labels_path
from .store import BM25SqliteStore, BM25Store, Corpus, CorpusError, StoredHit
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
from .write.temp import is_expired

logger = logging.getLogger(__name__)


class _SearchMixin(_ServiceMixinHost):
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
        started = _service_override("time", time).monotonic()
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
                elapsed_ms = (_service_override("time", time).monotonic() - started) * 1000.0
                _service_override("_cross_corpus_search_logger", _cross_corpus_search_logger)(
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
        per_corpus_k = max(_service_override("CANDIDATE_POOL", CANDIDATE_POOL), top_k)

        is_priv = _service_override("private_audience", private_audience)()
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

        stage_timer_cls: type[_StageTimer] = _service_override("_StageTimer", _StageTimer)
        timer = stage_timer_cls()
        timer.user_filters = user_filters
        timer.effective_filters = effective_filters
        timer.raw_query = raw_query
        timer.allow_retired = allow_retired
        if user_filters and _has_invalid_filter(user_filters):
            return SearchOutcome(
                [],
                [],
                timings_ms=timer.as_ms(
                    total_s=_service_override("time", time).monotonic() - started, corpora=0
                ),
            )
        if len(corpora) > 1 and user_filters:
            corpora = _filter_corpora_by_name(corpora, user_filters)
            if not corpora:
                return SearchOutcome(
                    [],
                    [],
                    timings_ms=timer.as_ms(
                        total_s=_service_override("time", time).monotonic() - started, corpora=0
                    ),
                )
        timer.defer_abstention = len(corpora) > 1 and mode == "hybrid"
        timer.collect_fusion_meta = len(corpora) > 1 and mode == "hybrid"

        has_source_filter = any(
            f.removeprefix("-").startswith(("source:", "source_path:"))
            for f in (user_filters or ())
        )
        filter_now = _service_override("time", time).time()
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
        retrieve_started = _service_override("time", time).monotonic()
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

        timer.add("retrieve", _service_override("time", time).monotonic() - retrieve_started)

        partial_allowed = corpus_name is None
        if failures and (not partial_allowed or not successful):
            if corpus_name is None or plural_scope:
                _service_override("logger", logger).info(
                    "cross-corpus search requested=%s successful=%s failed=%s "
                    "result_counts=%s elapsed_ms=%d",
                    [c.name for c in corpora],
                    successful,
                    [c.name for c, _ in failures],
                    {name: 0 for name in successful},
                    round((_service_override("time", time).monotonic() - started) * 1000),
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
            expired_fn = _service_override("is_expired", is_expired)
            opt_in_fn = _service_override("opt_in_withheld", opt_in_withheld)
            retired_fn = _service_override("is_retired", is_retired)
            if expired_fn(meta):
                timer.record_expired(r.corpus, r.source_id or r.chunk_id)
                continue
            if opt_in_fn(meta):
                continue
            if retired_fn(meta) and not allow_retired:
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
            _service_override("_refuse_cross_corpus_hybrid", _refuse_cross_corpus_hybrid)(results, timer.fusion_meta)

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
                _service_override("logger", logger).warning(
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
            elapsed = _service_override("time", time).monotonic() - started
            elapsed_ms = elapsed * 1000.0
            stages = timer.as_ms(total_s=elapsed, corpora=len(corpora))
            _service_override("_cross_corpus_search_logger", _cross_corpus_search_logger)(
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
                total_s=_service_override("time", time).monotonic() - started, corpora=len(corpora)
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


    def _rerank_ready(self, model_name: str | None) -> bool:
        """Is the cross-encoder loaded (or loadable within the wait budget)?

        Kicks off the background warm on the way past, so the first search
        after a cold start pays nothing and the second one usually reranks."""
        from .rerank import DEFAULT_RERANKER, wait_ready

        name = model_name or DEFAULT_RERANKER
        try:
            ready = wait_ready(name)
        except Exception as exc:  # noqa: BLE001 -- Provider failures are propagated or reported here without stranding concurrent corpus work. never let warming break a search
            _service_override("logger", logger).warning("reranker readiness check failed: %s", exc)
            return False
        if not ready:
            _service_override("logger", logger).info(
                "reranker %s not ready — returning fusion order for this search",
                name,
            )
        return ready

    def _rerank_texts(self, candidates: list[SearchResult]) -> dict[str, str]:
        """Context + chunk for candidates in contextualized corpora, keyed by chunk id.

        Reuses search_text already loaded on BM25/hydrated candidates and only
        fetches missing candidate IDs from Qdrant (projected to search_text so a
        carrier chunk's source_text is never transferred). Anything missing is
        absent and the caller falls back to the bare chunk.
        """
        enabled = contextualize.enabled_corpora()
        if not enabled:
            return {}
        texts: dict[str, str] = {}
        by_corpus: dict[str, list[str]] = {}
        seen_by_corpus: dict[str, set[str]] = {}
        for c in candidates:
            if not c.chunk_id or c.corpus not in enabled:
                continue
            cached_text = getattr(c, "_search_text", None)
            if isinstance(cached_text, str) and cached_text:
                texts[c.chunk_id] = cached_text
                continue
            if c.chunk_id in texts:
                continue
            seen = seen_by_corpus.get(c.corpus)
            if seen is None:
                seen = set()
                seen_by_corpus[c.corpus] = seen
                by_corpus[c.corpus] = []
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                by_corpus[c.corpus].append(c.chunk_id)
        if not by_corpus:
            return texts
        # Drop any id whose search_text was supplied by a later duplicate candidate.
        items = [
            (corpus_name, missing_ids)
            for corpus_name, ids in by_corpus.items()
            if (missing_ids := [cid for cid in ids if cid not in texts])
        ]
        if not items:
            return texts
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
        for payloads in batches:
            for point_id, payload in payloads.items():
                if payload.get("search_text"):
                    texts[point_id] = payload["search_text"]
        return texts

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
        limit = _service_override("_rerank_pool_limit", _rerank_pool_limit)(pool)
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
            r.similarity_pct = _service_override("_rerank_to_pct", _rerank_to_pct)(float(score))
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
        queued = _service_override("time", time).monotonic()

        def _finish_locked() -> list[SearchResult]:
            waited = _service_override("time", time).monotonic() - queued
            if timer is not None:
                # Time spent queued behind an indexer's write lock: the gap
                # between `retrieve` and the stage sums when a corpus is busy.
                timer.add("admit", waited)
            if waited >= _service_override("SLOW_ADMISSION_S", SLOW_ADMISSION_S):
                _service_override("logger", logger).warning(
                    "corpus %s took %.1fs to admit a search", corpus.name, waited
                )
            # A migration/delete may have completed while query assembly was
            # selecting corpora. Re-resolve metadata inside admission.
            resolved = self.registry.get(corpus.name, include_sources=needs_sources)
            return self._search_one_locked(
                resolved,
                query,
                top_k,
                mode,
                explain,
                query_vectors,
                timer,
                user_filters=user_filters,
                effective_filters=effective_filters,
            )

        with self.locks.read(corpus.name, timeout=timeout):
            if not self._has_pending_recovery(corpus.name):
                return _finish_locked()

        self._recover_if_pending(corpus.name)
        with self.locks.read(corpus.name, timeout=timeout):
            return _finish_locked()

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
        stage_timer_cls: type[_StageTimer] = _service_override("_StageTimer", _StageTimer)
        timer = timer or stage_timer_cls()
        if top_k <= 0:
            return []
        fetch_k = max(_service_override("CANDIDATE_POOL", CANDIDATE_POOL), top_k)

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
        filter_now = timer.filter_now if timer.filter_now is not None else _service_override("time", time).time()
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

        is_priv = (
            timer.is_priv
            if timer.is_priv is not None
            else _service_override("private_audience", private_audience)()
        )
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

        expired_fn = _service_override("is_expired", is_expired)
        opt_in_fn = _service_override("opt_in_withheld", opt_in_withheld)
        retired_fn = _service_override("is_retired", is_retired)

        def _payload_visible(payload: dict, fallback_id: str = "") -> bool:
            meta = payload.get("metadata") or {}
            if expired_fn(meta):
                timer.record_expired(corpus.name, str(payload.get("source_id") or fallback_id))
                return False
            if opt_in_fn(meta):
                return False
            if retired_fn(meta) and not allow_retired:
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
            _service_override("MERGED_SCOPE_FLOOR_SLACK", MERGED_SCOPE_FLOOR_SLACK)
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
                floor = _service_override("_cosine_floor", _cosine_floor)(corpus.embed_model, floor_slack)
                if floor > 0.0:
                    hits_local = [h for h in hits_local if h.score >= floor]
                after_floor = len(hits_local)
                visible_vec: list[StoredHit] = []
                for h in hits_local:
                    meta = h.metadata or {}
                    if expired_fn(meta):
                        sid = str(getattr(h, "source_id", "") or _hit_payload(h).get("source_id") or "")
                        timer.record_expired(corpus.name, sid)
                        continue
                    if opt_in_fn(meta):
                        continue
                    if retired_fn(meta) and not allow_retired:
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
                _service_override("logger", logger).warning(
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
            elif self._search_runtime().workers > 1:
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
                # Single-worker mode while embedding is in flight on the calling
                # thread (`prefetch_distinct`): run BM25 before waiting on HTTP.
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
        now = _service_override("time", time).time()

        if mode == "vector":
            scored_vec: list[tuple[float, int, StoredHit]] = []
            for rank, h in enumerate(vector_hits):
                pl = _hit_payload(h)
                decay = _service_override("_recency_factor", _recency_factor)(pl.get("doc_timestamp"), half_life, now)
                weighted = float(h.score) * decay * weight * definition_boost(symbols, pl)
                scored_vec.append((weighted, rank, h))
            scored_vec.sort(key=lambda item: item[0], reverse=True)
            out: list[SearchResult] = []
            hit_to_result_fn = _service_override("_hit_to_result", _hit_to_result)
            for weighted, rank, h in scored_vec[:top_k]:
                r = hit_to_result_fn(h, ["vector"], model=corpus.embed_model)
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
                decay = _service_override("_recency_factor", _recency_factor)(payload.get("doc_timestamp"), half_life, now)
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
            bm25_to_result_fn = _service_override("_bm25_to_result", _bm25_to_result)
            for weighted, _dboost, rank, cid, score, payload in selected:
                if "context_before" not in payload:
                    payload = hydrated.get(cid) or payload
                r = bm25_to_result_fn(corpus.name, cid, score, payload, ["bm25"], max_score=max_score)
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

        cal_center, cal_slope = _service_override("_calibration_for", _calibration_for)(corpus.embed_model)
        cosine_to_pct_fn = _service_override("_cosine_to_pct", _cosine_to_pct)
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
            vec_pct = cosine_to_pct_fn(hit.score, center=cal_center, slope=cal_slope)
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

        bm25_w = _service_override("_bm25_fusion_weight", _bm25_fusion_weight)(corpus)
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
                or _service_override("_is_calibrated_model", _is_calibrated_model)(corpus.embed_model)
            )
            and _service_override("_cosine_floor", _cosine_floor)(corpus.embed_model) > 0.0
            and not literal_query
        )
        # A lexical hit the (healthy) dense channel did not return above its
        # noise floor must match a minimum share of a long query's terms, or
        # carry one of its literal codes; otherwise it is incidental overlap.
        # With the dense channel down, BM25 is the only evidence: keep it all.
        required_terms = 0 if vector_failed else min_should_match(len(unique_q), unique_q)
        relevance_related_pct = _service_override("RELEVANCE_RELATED_PCT", RELEVANCE_RELATED_PCT)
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
            if meets_minimum and vec_pct_by_id.get(cid, 0.0) >= relevance_related_pct:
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
                if vec_pct_by_id.get(cid, 0.0) < relevance_related_pct:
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
        dense_threshold = 50.0 if needs_support else relevance_related_pct
        if (
            not vector_failed
            and _service_override("_cosine_floor", _cosine_floor)(corpus.embed_model) > 0.0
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
        hybrid_rrf_fn = _service_override("_hybrid_rrf_score", _hybrid_rrf_score)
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
            pre_decay = hybrid_rrf_fn(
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
            factor = _service_override("_recency_factor", _recency_factor)(ts, half_life, now)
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

        bm25_floor = _service_override("BM25_DISPLAY_FLOOR", BM25_DISPLAY_FLOOR)
        bm25_top = _service_override("BM25_DISPLAY_TOP", BM25_DISPLAY_TOP)
        payload_to_result_fn = _service_override("_payload_to_result", _payload_to_result)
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
                bm_pct = bm25_floor + (bm25_top - bm25_floor) * ratio
            if cos_pct is not None:
                pct = cos_pct
            elif bm_pct is not None:
                pct = bm_pct
            else:
                # Should not happen — fused candidate must come from at
                # least one retriever. Defensive fallback at the floor.
                pct = bm25_floor
            r = payload_to_result_fn(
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
