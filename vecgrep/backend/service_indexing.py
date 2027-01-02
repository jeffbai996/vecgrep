"""Document indexing, prewarming, and incremental upsert mixin for VecgrepService."""
from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import stat
import time
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from .doc_loading import (
    _active_speaker_at,
    _chunk_payload_unchanged,
    _compute_metadata_patch,
    _expand,
    _LoadedDocs,
    _newline_offsets,
    _speaker_header_spans,
)
from .embed.cache import CachedBackend, EmbedCache
from .ingestion import contextualize
from .ingestion.adapters import AdapterError, detect_adapter
from .ingestion.chunkers import Chunk, Chunker
from .ingestion.enrich import chunk_enrichment
from .query_filters import (
    _chunk_context_fields,
    _directory_id,
    _refuse_index,
    _source_inventory,
    _source_path,
    _SourceInventory,
)
from .search_types import (
    _PREWARM_BATCH,
    CHUNKERS,
    SLOW_WRITE_HOLD_S,
    _chunk_id,
    _collection_for,
    _journal_corpus,
    _service_override,
    _ServiceMixinHost,
)
from .store import EPHEMERAL_NAME, BM25SqliteStore, Corpus, CorpusError

logger = logging.getLogger(__name__)


class _IndexingMixin(_ServiceMixinHost):
    # ----- chunkers -------------------------------------------------------------
    @staticmethod
    def chunker(name: str) -> Chunker:
        chunkers = _service_override("CHUNKERS", CHUNKERS)
        if name not in chunkers:
            raise CorpusError(f"Unknown chunker: {name}")
        return chunkers[name]()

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
                    if len(pending) >= _service_override("_PREWARM_BATCH", _PREWARM_BATCH):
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
            clock = _service_override("time", time)
            admitted = clock.monotonic()
            try:
                yield
            finally:
                held = _service_override("time", time).monotonic() - admitted
                if held >= _service_override("SLOW_WRITE_HOLD_S", SLOW_WRITE_HOLD_S):
                    _service_override("logger", logger).warning(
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
                created_at=_service_override("time", time).time(),
                updated_at=_service_override("time", time).time(),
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
                _service_override("logger", logger).warning(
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
                        _service_override("logger", logger).warning(
                            "chunking failed, source skipped: %s: %s", doc.source_id, reason
                        )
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
                    chunk_id_fn = _service_override("_chunk_id", _chunk_id)
                    ids = [chunk_id_fn(corpus_name, doc.source_id, c.index) for c in chunks]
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
                        corpus.updated_at = _service_override("time", time).time()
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
                        corpus.updated_at = _service_override("time", time).time()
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
                    _service_override("logger", logger).warning(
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
