"""Named corpus registry.

A corpus is a logical grouping of documents stored in a single Qdrant
collection. Metadata pins the embedding backend + dimension so we
refuse to mix models within one corpus.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

from ..mutation import CorpusLocks

EPHEMERAL_NAME = "__ephemeral__"
# Internal corpus names that bypass the user-facing name rule (they're never
# user-supplied — created transiently by migrate).
_INTERNAL_PREFIX = "__migrate__"
_VALID_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_\-]{0,63}$")


class CorpusError(RuntimeError):
    pass


@dataclass
class Corpus:
    name: str
    embed_backend: str  # "ollama" | "openai"
    embed_model: str
    dim: int
    chunker: str = "sentence_window"
    doc_count: int = 0
    chunk_count: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    sources: list[str] = field(default_factory=list)
    # Maps source_id -> content sha256. Used to skip re-embedding sources
    # whose contents haven't changed since the last index. Empty for old
    # corpora — they fall back to "always re-embed" until the next index.
    source_hashes: dict[str, str] = field(default_factory=dict)
    # Recency-decay half-life in days. When set, a hit's fused score is
    # multiplied by 0.5 ** (age_days / half_life), so a chunk one half-life
    # old ranks as if half as relevant. None = no decay (default; preserves
    # prior behavior). Tune per corpus: fast for chat/journal, slow for
    # reference, off for static seed material.
    decay_half_life_days: float | None = None
    # Cross-corpus rank weight. Multiplies a hit's fused score (and biases
    # final display order) when a search spans corpora, so a small curated
    # reference corpus can outrank a high-volume transcript corpus at
    # comparable relevance. 1.0 = neutral (default, no change).
    rank_weight: float = 1.0
    # Per-corpus BM25 fusion weight. None = the install-wide default
    # (VECGREP_BM25_WEIGHT). Short semantic notes want less lexical pull than a
    # transcript corpus full of names, dates and exact phrases; the 2026-08
    # eval measured the two optima a factor of three apart.
    bm25_weight: float | None = None
    # On-disk vector storage type: "float32" (default) or "float16". Halves
    # the dominant term of a large collection's footprint at no measured recall
    # cost (docs/STORAGE_RETRIEVAL_2026-08, 60 chats gold cases: identical
    # hit@1/3/10, qdrant -35%, vector p50 312ms -> 100ms). It is pinned when a
    # qdrant collection is CREATED and cannot be changed in place, so it lives
    # here rather than in a setting: every path that can (re)create a
    # collection -- index, create, rename-migrate, crash recovery, backup
    # restore -- has to read it back, or the collection silently reverts to
    # float32 and the corpus quietly gets slower and bigger again.
    datatype: str = "float32"
    # Optional Qdrant vector quantization ("int8" | "binary" | None). Like
    # datatype, this is persisted on the corpus record so collection rebuilds,
    # datatype migrations, crash recovery, and backup restores preserve it.
    quantization: str | None = None
    # Operator-authored routing context for agents choosing the smallest
    # relevant search scope. These fields are metadata only: changing them
    # never requires a corpus rebuild.
    description: str = ""
    use_for: list[str] = field(default_factory=list)
    avoid_for: list[str] = field(default_factory=list)


def _copy_corpus(c: Corpus, *, include_sources: bool = True) -> Corpus:
    """Explicitly copy a Corpus dataclass, avoiding deepcopy overhead."""
    return Corpus(
        name=c.name,
        embed_backend=c.embed_backend,
        embed_model=c.embed_model,
        dim=c.dim,
        chunker=c.chunker,
        doc_count=c.doc_count,
        chunk_count=c.chunk_count,
        created_at=c.created_at,
        updated_at=c.updated_at,
        sources=list(c.sources) if include_sources else [],
        source_hashes=dict(c.source_hashes) if include_sources else {},
        decay_half_life_days=c.decay_half_life_days,
        rank_weight=c.rank_weight,
        bm25_weight=c.bm25_weight,
        datatype=c.datatype,
        quantization=c.quantization,
        description=c.description,
        use_for=list(c.use_for),
        avoid_for=list(c.avoid_for),
    )


_CORPUS_FIELDS = {f.name for f in fields(Corpus)}
_SOURCE_FIELDS = {"sources", "source_hashes"}
_METADATA_FIELDS = tuple(f.name for f in fields(Corpus) if f.name not in _SOURCE_FIELDS)
_SOURCE_REF = "source_ref"
_SOURCE_VERSION = re.compile(r"[0-9a-f]{32}")


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, data: dict) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        _sync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)


class CorpusRegistry:
    def __init__(self, path: Path, locks: CorpusLocks | None = None,
                 *, in_memory: bool = False) -> None:
        self.path = path
        self.in_memory = in_memory
        self.locks = locks or CorpusLocks(path.parent / "locks")
        self.sources_dir = path.parent / "corpora_sources"
        self.dirty_dir = path.parent / "corpora_dirty"
        self._deferred: dict[str, Corpus | None] = {}
        self._dirty_marked: set[str] = set()
        self._pending_save: dict[str, Corpus | None] = {}
        self._corpora: dict[str, Corpus] = {}
        self._legacy_inline: set[str] = set()
        self._source_refs: dict[str, str] = {}
        self._source_cache: dict[str, tuple[list[str], dict[str, str]]] = {}
        self._cache_lock = threading.RLock()
        self._loaded_stat: tuple[int, int, int] | None = None
        self._loaded = False
        if not in_memory:
            with self.locks.registry_read():
                self._refresh_locked()

    def _file_stat(self) -> tuple[int, int, int] | None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None
        return st.st_mtime_ns, st.st_size, st.st_ino

    def _load(self, stat: tuple[int, int, int] | None) -> None:
        corpora, refs, legacy = {}, {}, set()
        if stat is not None:
            try:
                data = json.loads(self.path.read_text())
            except json.JSONDecodeError as exc:
                # An empty fallback could erase every corpus on the next upsert.
                raise CorpusError(
                    f"corpus registry at {self.path} is unreadable ({exc}); "
                    "refusing to load an empty registry over it"
                ) from exc
            for name, payload in data.items():
                corpus = Corpus(**{k: v for k, v in payload.items() if k in _CORPUS_FIELDS})
                corpora[name] = corpus
                if _SOURCE_REF in payload:
                    ref = payload[_SOURCE_REF]
                    if not isinstance(ref, str) or not _SOURCE_VERSION.fullmatch(ref):
                        raise CorpusError(f"invalid source reference for corpus {name!r}")
                    refs[name] = ref
                elif _SOURCE_FIELDS.intersection(payload):
                    legacy.add(name)
        self._corpora = corpora
        self._legacy_inline = legacy
        self._source_refs = refs
        self._retain_referenced_sources()
        self._loaded_stat = stat
        self._loaded = True

    def _refresh_locked(self) -> None:
        stat = self._file_stat()
        if not self._loaded or stat != self._loaded_stat:
            self._load(stat)

    def _retain_referenced_sources(self) -> None:
        self._source_cache = {
            ref: self._source_cache[ref]
            for ref in self._source_refs.values() if ref in self._source_cache
        }

    def _sources_for(self, name: str) -> tuple[list[str], dict[str, str]]:
        ref = self._source_refs.get(name)
        if ref is None:
            corpus = self._corpora[name]
            return corpus.sources, corpus.source_hashes
        if ref not in self._source_cache:
            path = self.sources_dir / f"{ref}.json"
            try:
                data = json.loads(path.read_text())
                sources, hashes = data["sources"], data["source_hashes"]
                if not isinstance(sources, list) or not isinstance(hashes, dict):
                    raise TypeError("invalid source fields")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise CorpusError(f"source data for corpus {name!r} is unreadable ({exc})") from exc
            self._source_cache[ref] = sources, hashes
        return self._source_cache[ref]

    @contextlib.contextmanager
    def _read_state(
        self, *, include_sources: bool = False, name: str | None = None
    ) -> Iterator[None]:
        with self._cache_lock:
            refs: Iterable[str] = self._source_refs.values()
            if name is not None:
                ref = self._source_refs.get(name)
                refs = (ref,) if ref is not None else ()
            if self.in_memory or (
                self._loaded and self._file_stat() == self._loaded_stat
                and (not include_sources or all(ref in self._source_cache for ref in refs))
            ):
                yield
                return
        # A cold sidecar read holds the registry generation in place so a
        # concurrent writer cannot retire the referenced file mid-read.
        with self.locks.registry_read(), self._cache_lock:
            self._refresh_locked()
            yield

    def _save(self) -> None:
        """Publish changed sidecars before atomically committing their references."""
        corpora = self._corpora.copy()
        refs = self._source_refs.copy()
        updates = {name: corpora[name] for name in self._legacy_inline} | self._pending_save
        sidecars = {}
        for name, corpus in updates.items():
            if corpus is None:
                corpora.pop(name, None)
                refs.pop(name, None)
                continue

            corpora[name] = _copy_corpus(corpus, include_sources=False)
            source_data = corpus.sources, corpus.source_hashes
            if not any(source_data):
                refs.pop(name, None)
            elif name not in refs or self._sources_for(name) != source_data:
                ref = uuid.uuid4().hex
                refs[name] = ref
                sidecars[ref] = list(corpus.sources), dict(corpus.source_hashes)

        if (self._loaded_stat is not None and not self._legacy_inline
                and refs == self._source_refs and corpora == self._corpora):
            return

        payload = {}
        for name, corpus in corpora.items():
            metadata = {key: getattr(corpus, key) for key in _METADATA_FIELDS}
            if name in refs:
                metadata[_SOURCE_REF] = refs[name]
            payload[name] = metadata
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if sidecars and not self.sources_dir.is_dir():
                self.sources_dir.mkdir(mode=0o700)
                _sync_directory(self.path.parent)
            for ref, (sources, hashes) in sidecars.items():
                _atomic_write_json(
                    self.sources_dir / f"{ref}.json", {"sources": sources, "source_hashes": hashes}
                )
            _atomic_write_json(self.path, payload)
        except BaseException:
            # If the commit did not become visible, its staged sidecars can
            # be removed. After a replace followed by an fsync error, keep
            # both generations for recovery and refresh from disk on retry.
            if self._file_stat() == self._loaded_stat:
                self._remove_sidecars(sidecars)
            raise

        retired = set(self._source_refs.values()) - set(refs.values())
        self._corpora = corpora
        self._legacy_inline.clear()
        self._source_refs = refs
        self._source_cache.update(sidecars)
        self._retain_referenced_sources()
        self._loaded_stat = self._file_stat()
        self._remove_sidecars(retired)

    def _remove_sidecars(self, refs: Iterable[str]) -> None:
        for ref in refs:
            with contextlib.suppress(OSError):
                (self.sources_dir / f"{ref}.json").unlink(missing_ok=True)

    def _apply(self, changes: dict[str, Corpus | None]) -> None:
        self._pending_save = changes
        try:
            self._save()
        finally:
            self._pending_save = {}

    @staticmethod
    def validate_user_name(name: object) -> None:
        """Validate names accepted from CLI, HTTP, or imported metadata."""
        if not isinstance(name, str) or not _VALID_NAME.fullmatch(name):
            raise CorpusError(
                f"Invalid corpus name '{name}'. Use letters, digits, underscore, hyphen "
                "(1-64 chars, must start with a letter or digit)."
            )

    @staticmethod
    def validate_name(name: str) -> None:
        if name == EPHEMERAL_NAME or name.startswith(_INTERNAL_PREFIX):
            return
        CorpusRegistry.validate_user_name(name)

    def _copy_entry(self, name: str, *, include_sources: bool) -> Corpus:
        pending = self._deferred.get(name)
        if pending is not None:
            return _copy_corpus(pending, include_sources=include_sources)
        if name not in self._corpora:
            raise CorpusError(f"No such corpus: {name}")
        corpus = _copy_corpus(self._corpora[name], include_sources=False)
        if include_sources:
            sources, hashes = self._sources_for(name)
            corpus.sources = list(sources)
            corpus.source_hashes = dict(hashes)
        return corpus

    def list(self, *, include_sources: bool = True) -> list[Corpus]:
        with self._read_state(include_sources=include_sources):
            names = self._corpora.keys() | {
                name for name, corpus in self._deferred.items() if corpus is not None
            }
            return sorted(
                (self._copy_entry(name, include_sources=include_sources) for name in names),
                key=lambda c: c.name,
            )

    def get(self, name: str, *, include_sources: bool = True) -> Corpus:
        with self._read_state(include_sources=include_sources, name=name):
            return self._copy_entry(name, include_sources=include_sources)

    def has(self, name: str) -> bool:
        with self._read_state():
            return self._deferred.get(name) is not None or name in self._corpora

    @staticmethod
    def _safe_dirty_name(name: str) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)

    def _dirty_path(self, name: str) -> Path:
        return self.dirty_dir / f"{self._safe_dirty_name(name)}.dirty"

    def _mark_dirty(self, c: Corpus) -> None:
        if self.in_memory:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.dirty_dir.is_dir():
            self.dirty_dir.mkdir(mode=0o700, exist_ok=True)
            _sync_directory(self.path.parent)
        metadata = {key: getattr(c, key) for key in _METADATA_FIELDS}
        _atomic_write_json(self._dirty_path(c.name), metadata)

    def is_deferred(self, name: str) -> bool:
        with self._cache_lock:
            return name in self._deferred

    def is_dirty(self, name: str) -> bool:
        if self.in_memory:
            return False
        return self._dirty_path(name).exists()

    def read_dirty(self, name: str) -> dict | None:
        if self.in_memory:
            return None
        path = self._dirty_path(name)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CorpusError(
                f"dirty registry marker at {path} is unreadable ({exc})"
            ) from exc
        if not isinstance(data, dict) or data.get("name") != name:
            raise CorpusError(f"dirty registry marker at {path} is malformed")
        return data

    def dirty_corpora(self) -> list[str]:
        if self.in_memory or not self.dirty_dir.is_dir():
            return []
        out: list[str] = []
        for path in sorted(self.dirty_dir.glob("*.dirty")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except (OSError, json.JSONDecodeError) as exc:
                raise CorpusError(
                    f"dirty registry marker at {path} is unreadable ({exc})"
                ) from exc
            corpus_name = data.get("name") if isinstance(data, dict) else None
            if not isinstance(corpus_name, str) or not corpus_name:
                raise CorpusError(f"dirty registry marker at {path} is malformed")
            out.append(corpus_name)
        return out

    def clear_dirty(self, name: str) -> None:
        if self.in_memory:
            return
        path = self._dirty_path(name)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        if self.dirty_dir.is_dir():
            _sync_directory(self.dirty_dir)

    def _clear_all_dirty(self) -> None:
        if self.in_memory or not self.dirty_dir.is_dir():
            return
        removed = False
        for path in self.dirty_dir.glob("*.dirty"):
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
                removed = True
        if removed:
            _sync_directory(self.dirty_dir)

    @contextlib.contextmanager
    def deferred_saves(self, name: str) -> Iterator[None]:
        """Persist this corpus's pending upserts once at the end of an index run.

        The caller holds the corpus write lock. Other corpora keep saving
        immediately. Partial progress is saved even on an exceptional exit, and
        a metadata-only crash marker stays on disk until corpora.json commits so
        a hard kill mid-run is recovered from Qdrant on next access or startup.
        """
        with self._cache_lock:
            defer_here = not self.in_memory and name not in self._deferred
            if defer_here:
                self._deferred[name] = None
        if not defer_here:
            yield
            return
        try:
            yield
        finally:
            with self._cache_lock:
                pending = self._deferred.pop(name, None)
                was_marked = name in self._dirty_marked
                self._dirty_marked.discard(name)
            if pending is not None:
                self.upsert(pending)
            if was_marked:
                self.clear_dirty(name)

    def upsert(self, c: Corpus) -> None:
        self.validate_name(c.name)
        deferred_copy: Corpus | None = None
        with self._cache_lock:
            if self.in_memory:
                self._corpora[c.name] = _copy_corpus(c)
                return
            if c.name in self._deferred:
                deferred_copy = _copy_corpus(c)
                if c.name in self._dirty_marked:
                    self._deferred[c.name] = deferred_copy
                    return
        if deferred_copy is not None:
            # Persist the crash marker before advertising the deferred update so
            # the caller never retires a per-source mutation journal without a
            # durable recovery trail on disk.
            self._mark_dirty(deferred_copy)
            with self._cache_lock:
                if c.name in self._deferred:
                    self._deferred[c.name] = deferred_copy
                    self._dirty_marked.add(c.name)
                    return
        with self.locks.registry_write(), self._cache_lock:
            self._refresh_locked()
            self._apply({c.name: c})

    def delete(self, name: str) -> None:
        if self.in_memory:
            with self._cache_lock:
                if name not in self._corpora:
                    raise CorpusError(f"No such corpus: {name}")
                del self._corpora[name]
            return
        with self.locks.registry_write(), self._cache_lock:
            self._refresh_locked()
            if name not in self._corpora:
                raise CorpusError(f"No such corpus: {name}")
            self._apply({name: None})
        self.clear_dirty(name)

    def restore_inline(self, data: dict) -> None:
        """Restore a self-contained backup, replacing the active registry."""
        with self.locks.registry_write(), self._cache_lock:
            self._refresh_locked()
            changes: dict[str, Corpus | None] = dict.fromkeys(self._corpora)
            for name, payload in data.items():
                changes[name] = Corpus(**{k: v for k, v in payload.items() if k in _CORPUS_FIELDS})
            self._apply(changes)
        self._clear_all_dirty()

    _write = _save
    save = upsert
