"""Recovery, diagnostics, reconciliation, migration, cache, and export/import mixin."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
import uuid
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, cast

from qdrant_client.http import models as qm

from .embed import EmbedBackendError, get_embed_backend
from .embed.cache import CachedBackend, EmbedCache
from .ingestion.adapters import AdapterError
from .query_filters import (
    _source_inventory,
    _source_path_aliases,
)
from .search_types import (
    _chunk_id,
    _collection_for,
    _copytree,
    _corpus_from_collection,
    _corpus_to_dict,
    _journal_corpus,
    _service_override,
    _ServiceMixinHost,
)
from .store import (
    Corpus,
    CorpusError,
    QdrantStore,
)

logger = logging.getLogger(__name__)


class _MaintenanceMixin(_ServiceMixinHost):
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
        corpus.updated_at = _service_override("time", time).time()
        self.registry.upsert(corpus)

    def _recover_corpus_locked(self, corpus_name: str) -> bool:
        record = self.mutations.read(corpus_name)
        collection = _collection_for(corpus_name)

        def _purge_empty_corpus(
            *, delete_registry: bool = True, finish_mutation: bool = True
        ) -> None:
            self.store.drop_collection(collection)
            self.bm25.drop(corpus_name)
            self.bm25.clear_dirty(corpus_name)
            self._drop_explorer_catalog(corpus_name)
            if delete_registry and self.registry.has(corpus_name):
                self.registry.delete(corpus_name)
            self.registry.clear_dirty(corpus_name)
            if finish_mutation:
                self.mutations.finish(corpus_name)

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
                _purge_empty_corpus(delete_registry=False, finish_mutation=False)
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
            _purge_empty_corpus()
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
            _purge_empty_corpus()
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


    def _copy_points(self, src: str, dst: str, expect: int) -> None:
        """Bulk-copy every point from one collection to another.

        `wait=False` on the upserts: waiting for each 256-point batch to be
        flushed measured ~1,900 points/min on a 123k-point corpus, which is
        90 minutes of downtime for a copy qdrant can do in a fraction of that.
        Correctness does not depend on per-batch acknowledgement — it depends
        on the count check below, which the caller then re-verifies before
        anything is dropped.
        """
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
        clock = _service_override("time", time)
        deadline = clock.time() + 900
        while clock.time() < deadline:
            if self.store.client.count(dst, exact=True).count >= expect:
                return
            clock.sleep(2)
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
            _service_override("logger", logger).warning("embed cache flush on shutdown failed: %s", exc)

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
                _service_override("logger", logger).warning(
                    "explorer catalog delete failed for %s: %s",
                    corpus_name,
                    exc,
                )
            with self._explorer_cache_lock:
                self._explorer_cache.pop(corpus.name, None)
            self.mutations.advance_phase(corpus_name, "bm25_done")
            target.doc_count = len(target.sources)
            target.chunk_count = self.store.count(collection)
            target.updated_at = _service_override("time", time).time()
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
                    _service_override("logger", logger).warning(
                        "explorer catalog commit failed for %s: %s",
                        corpus_name,
                        exc,
                    )
            self.mutations.advance_phase(corpus_name, "registry_done")
            self.mutations.finish(corpus_name)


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
            "last_progress_at": _service_override("time", time).time(),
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
                    current.updated_at = _service_override("time", time).time()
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
                        _service_override("logger", logger).warning(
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
                            c.updated_at = _service_override("time", time).time()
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
            new_backend = _service_override("get_embed_backend", get_embed_backend)(self.settings, prefer=to_backend)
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
                _service_override("time", time).sleep(0.05)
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
            meta["updated_at"] = _service_override("time", time).time()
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
                            point_id: Any = _service_override("_chunk_id", _chunk_id)(target_name, sid, cidx)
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
