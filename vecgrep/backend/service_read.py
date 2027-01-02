"""Read, browse, timeline, explorer, stats, and discovery mixin for VecgrepService."""
from __future__ import annotations

import fnmatch
import logging
import time
from datetime import datetime, timezone

from .assembly import dedup_near_duplicates
from .explorer import ExplorerCatalog, build_catalog, list_catalog
from .explorer_store import CatalogGeneration
from .privacy import is_withheld, private_audience
from .query_filters import (
    _SECONDS_IN_DAY,
    _build_qdrant_filter,
    _hit_to_result,
    _parse_filter_time,
)
from .search_types import (
    _EXPLORER_CACHE_MAX_ENTRIES,
    BM25_DISPLAY_FLOOR,
    BM25_DISPLAY_TOP,
    SearchMode,
    SearchResult,
    _calibration_for,
    _chunk_id,
    _collection_for,
    _service_override,
    _ServiceMixinHost,
)
from .store import Corpus, CorpusError
from .timeline import (
    ANCHOR_TOP_K,
    MAX_GROUPS,
    SLICE_PADDING,
    build_timeline,
    parse_events,
)
from .write.temp import expires_at_of, is_expired

logger = logging.getLogger(__name__)


class _ReadExploreMixin(_ServiceMixinHost):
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
        parse_time = _service_override("_parse_filter_time", _parse_filter_time)
        day_start = parse_time(date) if date else None
        if date and day_start is None:
            raise ValueError(f"unparseable date: {date!r} (want YYYY-MM-DD)")
        since_ts = parse_time(since) if since else None
        if since and since_ts is None:
            raise ValueError(f"unparseable since: {since!r} (want YYYY-MM-DD)")
        until_ts = parse_time(until) if until else None
        if until and until_ts is None:
            raise ValueError(f"unparseable until: {until!r} (want YYYY-MM-DD)")

        with self.locks.read(corpus_name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(corpus_name, include_sources=False)
            withheld_fn = _service_override("is_withheld", is_withheld)
            expired_fn = _service_override("is_expired", is_expired)
            matched_records: list[dict] = []
            for rec in self._explorer_records_for(corpus.name):
                source_id = str(rec.get("source_id") or "")
                meta = rec.get("metadata") or {}
                if withheld_fn(meta, include_retired=include_retired) or expired_fn(meta):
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
            if (
                _service_override("is_withheld", is_withheld)(meta, include_retired=include_retired)
                or _service_override("is_expired", is_expired)(meta)
            ):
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
            _service_override("logger", logger).warning(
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
                _service_override("logger", logger).warning(
                    "explorer catalog backfill persist failed for %s: %s",
                    corpus.name,
                    exc,
                )
        return records

    def _discovery_records(self, corpus_name: str) -> list[dict]:
        withheld_fn = _service_override("is_withheld", is_withheld)
        expired_fn = _service_override("is_expired", is_expired)
        return [
            record
            for record in self._explorer_records_for(corpus_name)
            if not withheld_fn(record.get("metadata"))
            and not expired_fn(record.get("metadata"))
        ]

    def _explorer_catalog_for(self, corpus_name: str) -> ExplorerCatalog:
        corpus = self.registry.get(corpus_name, include_sources=False)
        generation = self._explorer_generation(corpus)
        is_priv = _service_override("private_audience", private_audience)()
        now = _service_override("time", time).time()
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
        expires_at_fn = _service_override("expires_at_of", expires_at_of)
        for rec_entry in catalog.entries:
            exp = expires_at_fn(rec_entry.metadata)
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
            if len(self._explorer_cache) > _service_override("_EXPLORER_CACHE_MAX_ENTRIES", _EXPLORER_CACHE_MAX_ENTRIES):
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
            _service_override("logger", logger).warning(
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
            withheld_fn = _service_override("is_withheld", is_withheld)
            expired_fn = _service_override("is_expired", is_expired)
            hit_to_result_fn = _service_override("_hit_to_result", _hit_to_result)
            seed_payload = self.store.get_by_id(collection, chunk_id)
            if seed_payload is not None and (
                withheld_fn(seed_payload.get("metadata"))
                or expired_fn(seed_payload.get("metadata"))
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
                r = hit_to_result_fn(h, ["vector"], model=corpus.embed_model)
                if (
                    r.chunk_id == chunk_id
                    or expired_fn(r.metadata)
                    or withheld_fn(r.metadata)
                ):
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
            parse_time = _service_override("_parse_filter_time", _parse_filter_time)
            after_cut = parse_time(after) if after else None
            before_cut = parse_time(before) if before else None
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
                withheld_fn = _service_override("is_withheld", is_withheld)
                expired_fn = _service_override("is_expired", is_expired)
                for p in self.bm25.iter_payloads(corpus.name):
                    if withheld_fn(p.get("metadata")) or expired_fn(p.get("metadata")):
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
                    "chunk_id": _service_override("_chunk_id", _chunk_id)(corpus.name, sid, cidx),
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
        carrier_id = _service_override("_chunk_id", _chunk_id)(corpus_name, source_id, 0)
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

    def _payload_for_result(self, r: SearchResult) -> dict | None:
        """Stored payload for a result's chunk. Carries the precomputed
        context fields; source_text only when the chunk is its carrier."""
        corpus = self.registry.get(r.corpus, include_sources=False)
        payload = self.store.get_by_id(_collection_for(corpus.name), r.chunk_id)
        if payload is None:
            payload = self.bm25.get_by_id(corpus.name, r.chunk_id)
        return payload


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
            if (
                _service_override("is_withheld", is_withheld)(
                    payload.get("metadata"), include_retired=include_retired
                )
                or _service_override("is_expired", is_expired)(payload.get("metadata"))
            ):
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


    def discovery_corpus(self, name: str, *, include_sources: bool = True) -> Corpus:
        with self.locks.read(name, timeout=self._search_admission_timeout()):
            corpus = self.registry.get(name, include_sources=include_sources)
            is_priv = _service_override("private_audience", private_audience)()
            if include_sources or not is_priv:
                entries = self._explorer_catalog_for(name).entries
                if include_sources:
                    visible = {entry.source_id for entry in entries}
                    corpus.sources = [sid for sid in corpus.sources if sid in visible]
                    corpus.source_hashes = {sid: h for sid, h in corpus.source_hashes.items()
                                            if sid in visible}
                if not is_priv:
                    corpus.doc_count = len(entries)
                    corpus.chunk_count = sum(entry.chunk_count for entry in entries)
            return corpus

    def list_corpora(self, *, include_sources: bool = True) -> list[Corpus]:
        return [
            self.discovery_corpus(c.name, include_sources=include_sources)
            for c in self.registry.list(include_sources=False)
        ]

    def corpus_summaries(self) -> list[Corpus]:
        return self.registry.list(include_sources=False)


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
        center, slope = _service_override("_calibration_for", _calibration_for)(model)
        return {
            "cosine_center": center,
            "cosine_slope": slope,
            "bm25_top": _service_override("BM25_DISPLAY_TOP", BM25_DISPLAY_TOP),
            "bm25_floor": _service_override("BM25_DISPLAY_FLOOR", BM25_DISPLAY_FLOOR),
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
