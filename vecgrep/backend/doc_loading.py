"""Document expansion, prewarm document reuse, speaker spans, and incremental metadata patches."""
from __future__ import annotations

import fnmatch
import math
import os
import re
import stat
from bisect import bisect_right
from pathlib import Path
from typing import Any

from .ingestion.adapters import AdapterError, Document, detect_adapter
from .ingestion.redact import redact_document
from .query_filters import _SourceInventory
from .search_types import _LOADED_DOCS_MAX_CHARS, _service_override
from .timeline import _EVENT_HEADER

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
        if self._chars + chars <= _service_override("_LOADED_DOCS_MAX_CHARS", _LOADED_DOCS_MAX_CHARS):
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
        ignored_walk_dirs = _service_override("_IGNORED_WALK_DIRS", _IGNORED_WALK_DIRS)
        for root, dirs, files in os.walk(p, onerror=incomplete):
            walked = True
            root_path = Path(root)
            dirs[:] = sorted(d for d in dirs if d not in ignored_walk_dirs and root_path / d != excluded)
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
                and not ignored_walk_dirs.intersection(path.relative_to(walk_root).parts[:-1])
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
            redact_fn = _service_override("redact_document", redact_document)
            redacted = [redact_fn(doc) for doc in raw_docs]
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
    redact_fn = _service_override("redact_document", redact_document)
    redacted = [redact_fn(doc) for doc in adapter.load(source)]
    if collect is not None:
        collect.put(source, version, redacted)
    return redacted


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
    unsafe_meta_keys = _service_override(
        "_PATCH_UNSAFE_META_KEYS", _PATCH_UNSAFE_META_KEYS
    )
    old_diff: dict[str, Any] = {}
    new_diff: dict[str, Any] = {}
    for key, new_val in new_meta.items():
        old_val = old_meta[key]
        if old_val == new_val and type(old_val) is type(new_val):
            continue
        if (
            not isinstance(key, str)
            or key in unsafe_meta_keys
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
