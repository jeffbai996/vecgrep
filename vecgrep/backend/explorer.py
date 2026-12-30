"""Document-level catalog for the web corpus explorer.

Qdrant and BM25 index chunks.  Navigation should not: this module collapses
their payloads to one entry per source and gives each source one predictable
home based on metadata already written by ingestion.
"""
from __future__ import annotations

import math
import os
import posixpath
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

_MONTHS = (
    "",
    "01 January",
    "02 February",
    "03 March",
    "04 April",
    "05 May",
    "06 June",
    "07 July",
    "08 August",
    "09 September",
    "10 October",
    "11 November",
    "12 December",
)

_KIND_PLURALS = {
    "analysis": "Analyses",
    "correction": "Corrections",
    "decision": "Decisions",
    "fact": "Facts",
    "insight": "Insights",
    "journal": "Journals",
    "memory": "Memories",
    "reference": "References",
    "scratchpad": "Scratchpads",
    "todo": "To-dos",
}

_CONVERSATION_ADAPTERS = {"chatgpt_export", "claude_export"}

_RECORD_PREFIXES = {
    "deep": ("References", "reference"),
    "journal": ("Journals", "journal"),
    "memory": ("Memories", "memory"),
    "reference": ("References", "reference"),
    "todo": ("To-dos", "todo"),
}


@dataclass(frozen=True)
class ExplorerEntry:
    source_id: str
    name: str
    parent_path: tuple[str, ...]
    kind: str
    doc_timestamp: float | None
    chunk_count: int
    tags: tuple[str, ...]
    metadata: dict

    def summary(self) -> dict:
        return {
            "source_id": self.source_id,
            "name": self.name,
            "parent_path": [*self.parent_path],
            "display_path": [*self.parent_path, self.name],
            "kind": self.kind,
            "doc_timestamp": self.doc_timestamp,
            "chunk_count": self.chunk_count,
            "tags": [*self.tags],
        }


class _Directory:
    """Index one level in input order so equal sort keys stay stable."""

    def __init__(self, rows: list[tuple[ExplorerEntry, str]], depth: int):
        self.rows = rows
        self.orders = {}
        self.direct = []
        self.children = {}
        self.latest = {}
        kinds = {}
        tags = {}
        for row in rows:
            entry = row[0]
            kinds[entry.kind] = kinds.get(entry.kind, 0) + 1
            for tag in entry.tags:
                tags[tag] = tags.get(tag, 0) + 1
            if len(entry.parent_path) == depth:
                self.direct.append(entry)
                continue
            child = entry.parent_path[depth]
            group = self.children.get(child)
            if group is None:
                self.children[child] = [row]
                self.latest[child] = entry.doc_timestamp
            else:
                group.append(row)
                timestamp = entry.doc_timestamp
                latest = self.latest[child]
                if timestamp is not None and (latest is None or timestamp > latest):
                    self.latest[child] = timestamp

        self.kinds = dict(sorted(kinds.items()))
        self.tags = dict(sorted(tags.items()))

    def index_orders(self, leaves: dict[tuple[str, ...], _Directory]) -> None:
        # Stable timestamp sorts inherit the name and input-order tie breakers.
        by_name = sorted(self.rows, key=lambda row: row[0].name.casefold())
        dated = []
        undated = []
        for row in by_name:
            timestamp = row[0].doc_timestamp
            if timestamp is None:
                undated.append(row)
            elif math.isnan(timestamp):
                # NaN in manually constructed entries requires sorting each result.
                return
            else:
                dated.append(row)
        newest = sorted(dated, key=lambda row: row[0].doc_timestamp, reverse=True)
        dated.sort(key=lambda row: row[0].doc_timestamp)
        newest.extend(undated)
        dated.extend(undated)
        self.orders = {"name": by_name, "newest": newest, "oldest": dated}

        # A leaf inherits each root ordering by taking its subsequence.
        if leaves:
            for sort, rows in self.orders.items():
                groups = {path: [] for path in leaves}
                for row in rows:
                    group = groups.get(row[0].parent_path)
                    if group is not None:
                        group.append(row)
                for path, leaf in leaves.items():
                    leaf.orders[sort] = groups[path]

    def page(
        self, needle: str, sort: str, offset: int, limit: int,
    ) -> tuple[int, list[ExplorerEntry]]:
        ordered = self.orders.get(sort)
        if needle:
            rows = ordered if ordered is not None else self.rows
            documents = [entry for entry, text in rows if needle in text]
            if ordered is None:
                documents = _sort_entries(documents, sort)
        elif ordered is not None and not self.children:
            return len(ordered), [entry for entry, _ in ordered[offset:offset + limit]]
        else:
            documents = _sort_entries(self.direct, sort)
        return len(documents), documents[offset:offset + limit]

    def subdirectory(self, path: tuple[str, ...]) -> _Directory:
        rows = self.children.get(path[0], [])
        depth = len(path)
        if depth > 1:
            rows = [row for row in rows if row[0].parent_path[:depth] == path]
        return _Directory(rows, depth)


def _leaf_directories(root: _Directory) -> dict[tuple[str, ...], _Directory]:
    """Index populated leaves without replicating every row at every depth."""
    leaves = {}
    # For small folders, a scan is cheaper than keeping a second set of facet maps.
    min_rows = 16
    for rows in root.children.values():
        if len(rows) < min_rows:
            continue
        groups = defaultdict(list)
        for row in rows:
            groups[row[0].parent_path].append(row)
        if max(map(len, groups.values())) < min_rows:
            continue

        # A folder with descendants immediately precedes one of them in path order.
        following = ()
        for path in sorted(groups, reverse=True):
            group = groups[path]
            if len(group) >= min_rows and following[:len(path)] != path:
                leaves[path] = _Directory(group, len(path))
            following = path
    return leaves


@dataclass(frozen=True)
class ExplorerCatalog:
    scheme: str
    entries: tuple[ExplorerEntry, ...]

    def __post_init__(self) -> None:
        # Only immutable entry fields participate in these catalog-local indexes.
        rows = [(entry, _search_text(entry)) for entry in self.entries]
        root = _Directory(rows, 0)
        object.__setattr__(self, "_root", root)
        object.__setattr__(self, "_leaves", _leaf_directories(root))
        root.index_orders(self._leaves)
        if root.orders:
            recent = [entry for entry, _ in root.orders["newest"][:12]]
        else:
            recent = sorted(self.entries, key=_newest_key)[:12]
        object.__setattr__(self, "_recent", recent)

    def find(self, source_id: str) -> ExplorerEntry | None:
        return next((entry for entry in self.entries if entry.source_id == source_id), None)


def build_catalog(records: list[dict]) -> ExplorerCatalog:
    """Build one deterministic document catalog from source-level payloads."""
    scheme = _choose_scheme(records)
    common_root = _common_file_root(records) if scheme == "files" else None
    dates: dict[int, tuple[str, ...]] = {}
    entries = tuple(_entry_from_record(record, scheme, common_root, dates) for record in records)
    return ExplorerCatalog(scheme=scheme, entries=entries)


def list_catalog(
    catalog: ExplorerCatalog,
    *,
    corpus: str,
    path: list[str] | None = None,
    query: str = "",
    sort: str = "name",
    offset: int = 0,
    limit: int = 50,
) -> dict:
    """List immediate folders and paginated documents under a logical path."""
    current = tuple(_clean_path(path or []))
    if sort not in {"name", "newest", "oldest"}:
        raise ValueError("sort must be one of: name, newest, oldest")
    if offset < 0:
        raise ValueError("offset must be >= 0")
    if not 1 <= limit <= 200:
        raise ValueError("limit must be between 1 and 200")

    directory = catalog._root
    if current:
        directory = catalog._leaves.get(current) or directory.subdirectory(current)
    folders = [
        {
            "name": name,
            "path": [*current, name],
            "document_count": len(directory.children[name]),
            "latest_timestamp": directory.latest[name],
        }
        for name in sorted(directory.children, key=str.casefold)
    ]

    needle = query.strip().casefold()
    total_documents, page = directory.page(needle, sort, offset, limit)

    recent = catalog._recent if not current and not needle else ()

    return {
        "corpus": corpus,
        "scheme": catalog.scheme,
        "path": list(current),
        "folders": folders,
        "documents": [entry.summary() for entry in page],
        "recent_documents": [entry.summary() for entry in recent],
        "total_documents": total_documents,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(page) < total_documents,
        "facets": {
            "kinds": directory.kinds.copy(),
            "tags": directory.tags.copy(),
        },
    }


def _choose_scheme(records: list[dict]) -> str:
    if not records:
        return "files"
    total = len(records)
    required = (3 * total + 4) // 5  # Round 60% up to a whole record.
    allowed_misses = total - required

    def dominant(predicate) -> bool:
        hits = misses = 0
        for record in records:
            if predicate(record):
                hits += 1
                if hits >= required:
                    return True
            else:
                misses += 1
                if misses > allowed_misses:
                    return False
        return False

    if dominant(lambda record: bool(_metadata(record).get("source_kind"))):
        return "kinds"
    if dominant(lambda record: bool(_metadata(record).get("channel"))):
        return "channels"
    if dominant(
        lambda record: bool(
            _metadata(record).get("session_id") or _metadata(record).get("client")
        )
    ):
        return "sessions"
    if dominant(
        lambda record: str(_metadata(record).get("adapter") or "")
        in _CONVERSATION_ADAPTERS
    ):
        return "conversations"
    if dominant(lambda record: _is_url(str(record.get("source_id") or ""))):
        return "web"
    if dominant(lambda record: _record_prefix(record) in _RECORD_PREFIXES):
        return "records"
    return "files"


def _entry_from_record(
    record: dict,
    scheme: str,
    common_root: Path | None,
    dates: dict[int, tuple[str, ...]],
) -> ExplorerEntry:
    source_id = str(record.get("source_id") or "")
    metadata = dict.copy(_metadata(record))
    timestamp = _timestamp(record.get("doc_timestamp"))
    parent_path, name, kind = _display_home(
        source_id, metadata, timestamp, scheme, common_root, dates,
    )
    chunks = int(record.get("chunk_count") or 1)
    return ExplorerEntry(
        source_id, name, parent_path, kind, timestamp,
        chunks if chunks > 0 else 1, _tags(metadata.get("tags")), metadata,
    )


def _display_home(
    source_id: str,
    metadata: dict,
    timestamp: float | None,
    scheme: str,
    common_root: Path | None,
    dates: dict[int, tuple[str, ...]],
) -> tuple[tuple[str, ...], str, str]:
    raw_path, _, fragment = source_id.partition("#")
    file_name = _file_name(raw_path) or raw_path or "Untitled"
    if scheme in {"channels", "sessions", "conversations"}:
        date_parts = _date_parts(timestamp, dates)

    if scheme == "kinds":
        kind = str(metadata.get("source_kind") or "record").strip().casefold()
        parent = (_plural_kind(kind),)
        return parent, _preferred_title(metadata, file_name), kind

    if scheme == "channels":
        channel = _label(metadata.get("channel"), "Unknown channel")
        return (channel, *date_parts), file_name, "conversation"

    if scheme == "sessions":
        client = _label(metadata.get("client") or metadata.get("model"), "Sessions")
        name = _preferred_title(metadata, file_name)
        return (client, *date_parts), name, "session"

    if scheme == "conversations":
        return date_parts, _preferred_title(metadata, fragment or file_name), "conversation"

    if scheme == "web":
        parsed = urlparse(source_id)
        pieces = [piece for piece in parsed.path.split("/") if piece]
        name = _preferred_title(metadata, pieces[-1] if pieces else parsed.netloc)
        return (parsed.netloc, *pieces[:-1]), name, "web"

    if scheme == "records":
        prefix = _record_prefix({"source_id": source_id})
        folder, kind = _RECORD_PREFIXES.get(prefix, ("Records", "record"))
        return (folder,), file_name, kind

    parts = _file_parts(raw_path, common_root)
    if fragment:
        return (*parts[:-1], Path(file_name).stem), _preferred_title(metadata, fragment), "conversation"
    if not parts:
        return (), _preferred_title(metadata, file_name), "file"
    return tuple(parts[:-1]), parts[-1], "file"


def _file_name(raw_path: str) -> str:
    if os.sep == "/":
        name = raw_path.rpartition("/")[2]
        if name and name != ".":
            return name
    return Path(raw_path).name


def _common_file_root(records: list[dict]) -> Path | None:
    parents: list[str] = []
    for record in records:
        source_id = str(record.get("source_id") or "")
        if not source_id or _is_url(source_id):
            continue
        raw_path, _ = _split_fragment(source_id)
        if os.sep == "/" and not raw_path.endswith(("/", "/.")):
            if raw_path.startswith("/"):
                parents.append(raw_path.rpartition("/")[0] or "/")
        else:
            path = Path(raw_path)
            if path.is_absolute():
                parents.append(str(path.parent))
    if not parents:
        return None
    try:
        return Path(os.path.commonpath(parents))
    except ValueError:
        return None


def _file_parts(raw_path: str, common_root: Path | None) -> list[str]:
    if os.sep == "/" and not raw_path.startswith("//"):
        norm = posixpath.normpath(raw_path)
        if not raw_path.startswith("/"):
            return [p for p in norm.split("/") if p and p not in {".", ".."}]
        if common_root is not None:
            prefix = posixpath.normpath(str(common_root)).rstrip("/") + "/"
            if norm.startswith(prefix):
                return [p for p in norm[len(prefix):].split("/") if p and p not in {".", ".."}]
        raw_path = norm
    path = Path(raw_path)
    if common_root is not None:
        try:
            return [p for p in path.relative_to(common_root).parts if p and p not in {".", ".."}]
        except ValueError:
            pass
    if path.is_absolute():
        try:
            return [p for p in path.relative_to(Path.home()).parts if p and p not in {".", ".."}]
        except ValueError:
            return [p for p in path.parts[-3:] if p and p not in {".", ".."}]
    return [p for p in path.parts if p and p not in {".", ".."}]


def _date_parts(timestamp: float | None, dates: dict[int, tuple[str, ...]]) -> tuple[str, ...]:
    if timestamp is None:
        return ("Undated",)
    # Whole seconds have an exact UTC day. Let datetime round fractional
    # timestamps itself, including values just before midnight.
    day = None
    if timestamp.is_integer() and 0 <= timestamp <= 2**31 - 1:
        day = int(timestamp) // 86400
        parts = dates.get(day)
        if parts is not None:
            return parts
    value = datetime.fromtimestamp(timestamp, timezone.utc)
    parts = (str(value.year), _MONTHS[value.month])
    if day is not None:
        dates[day] = parts
    return parts


def _plural_kind(kind: str) -> str:
    if kind in _KIND_PLURALS:
        return _KIND_PLURALS[kind]
    label = kind.replace("_", " ").strip().title() or "Records"
    if label.endswith("s"):
        return label
    if label.endswith("y"):
        return f"{label[:-1]}ies"
    return f"{label}s"


def _preferred_title(metadata: dict, fallback: str) -> str:
    for key in ("title", "name"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return fallback or "Untitled"


def _tags(value: object) -> tuple[str, ...]:
    if isinstance(value, list):
        return tuple(sorted({str(item).strip() for item in value if str(item).strip()}))
    if isinstance(value, str):
        return tuple(sorted({tag for item in value.split(",") if (tag := item.strip())}))
    return ()


def _search_text(entry: ExplorerEntry) -> str:
    return "\n".join(
        [
            entry.name,
            entry.source_id,
            "/".join(entry.parent_path),
            entry.kind,
            *entry.tags,
        ]
    ).casefold()


def _newest_key(entry: ExplorerEntry):
    return (entry.doc_timestamp is None, -(entry.doc_timestamp or 0.0), entry.name.casefold())


def _sort_entries(entries: list[ExplorerEntry], sort: str) -> list[ExplorerEntry]:
    if sort == "newest":
        return sorted(entries, key=_newest_key)
    if sort == "oldest":
        return sorted(
            entries,
            key=lambda entry: (
                entry.doc_timestamp is None,
                entry.doc_timestamp or 0.0,
                entry.name.casefold(),
            ),
        )
    return sorted(entries, key=lambda entry: entry.name.casefold())


def _clean_path(path: list[str]) -> list[str]:
    cleaned: list[str] = []
    for raw in path:
        value = str(raw).strip()
        if not value:
            continue
        if value in {".", ".."}:
            raise ValueError("explorer paths cannot contain '.' or '..'")
        cleaned.append(value)
    return cleaned


def _metadata(record: dict) -> dict:
    value = record.get("metadata") or {}
    return value if isinstance(value, dict) else {}


def _timestamp(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str, bytes)):
        try:
            ts = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(ts):
            return None
        if not 0 <= ts <= 2**31 - 1:
            try:
                datetime.fromtimestamp(ts, timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None
        return ts
    return None


def _label(value: object, fallback: str) -> str:
    text = str(value or "").strip().strip("\"'")
    return text or fallback


def _split_fragment(source_id: str) -> tuple[str, str]:
    head, _, fragment = source_id.partition("#")
    return head, fragment


def _record_prefix(record: dict) -> str:
    source_id = str(record.get("source_id") or "")
    raw_path, _ = _split_fragment(source_id)
    name = _file_name(raw_path)
    dot = name.rfind(".")
    stem = (name[:dot] if 0 < dot < len(name) - 1 else name).casefold()
    for separator in ("-", "_", " "):
        if separator in stem:
            stem = stem.split(separator, 1)[0]
    return stem


def _is_url(source_id: str) -> bool:
    return source_id.startswith(("http://", "https://"))
