"""Source inventory guards, search filter parsing/compilation, and payload-to-result conversion."""
from __future__ import annotations

import contextlib
import fnmatch
import logging
import re
import stat
import time
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client.http import models as qm

from .search_types import (
    BM25_DISPLAY_FLOOR,
    BM25_DISPLAY_TOP,
    SearchResult,
    _chunk_id,
    _cosine_to_pct,
    _hit_payload,
    _service_override,
)
from .store import Corpus, StoredHit

logger = logging.getLogger(__name__)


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
    _service_override("logger", logger).warning("%s", message)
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
        ref = _service_override("time", time).time() if now is None else now
        day_start = (
            datetime.fromtimestamp(ref, tz=timezone.utc)
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .timestamp()
        )
        return day_start if low == "today" else day_start - _SECONDS_IN_DAY
    rel = _RELATIVE_TIME_RE.match(low)
    if rel:
        ref = _service_override("time", time).time() if now is None else now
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
        day_start = _service_override("_parse_filter_time", _parse_filter_time)(
            f[len("date:"):], now=now
        )
        if day_start is None:
            return _INVALID
        ts = result.doc_timestamp
        return ts is not None and day_start <= ts < day_start + _SECONDS_IN_DAY
    if f.startswith("after:"):
        cut = _service_override("_parse_filter_time", _parse_filter_time)(
            f[len("after:"):], now=now
        )
        if cut is None:
            return _INVALID
        ts = result.doc_timestamp
        return ts is not None and ts >= cut
    if f.startswith("before:"):
        cut = _service_override("_parse_filter_time", _parse_filter_time)(
            f[len("before:"):], now=now
        )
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


# How much text on each side of a chunk is stored with the chunk itself.
# Sized to what the search path renders per hit; anything wider resolves
# against the carrier point instead (see VecgrepService._source_text_for).
CONTEXT_CHARS = 400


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

    parse_time = _service_override("_parse_filter_time", _parse_filter_time)

    for f in filters:
        if ":" not in f and "=" not in f:
            continue
        negated = f.startswith("-")
        form = f[1:] if negated else f
        target = must_not if negated else must

        if form.startswith(("source:", "source_path:", "corpus:")):
            continue
        if form.startswith("date:"):
            day_start = parse_time(form[len("date:"):], now=now)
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
            cut = parse_time(form[len("after:"):], now=now)
            if cut is not None:
                target.append(
                    qm.FieldCondition(
                        key="doc_timestamp",
                        range=qm.Range(gte=cut),
                    )
                )
        elif form.startswith("before:"):
            cut = parse_time(form[len("before:"):], now=now)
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
    context_chars = _service_override("CONTEXT_CHARS", CONTEXT_CHARS)
    line_start, line_end = _line_anchors(
        source_text, start, end, newline_offsets=newline_offsets
    )
    return {
        "source_length": len(source_text),
        "context_before": source_text[max(0, start - context_chars):start],
        "context_after": source_text[end:end + context_chars],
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

    parse_time = _service_override("_parse_filter_time", _parse_filter_time)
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
            day_start = parse_time(form[len("date:"):], now=now)
            if day_start is None:
                return lambda _payload: False
            checks.append(("date", negated, (day_start, day_start + _SECONDS_IN_DAY)))
        elif form.startswith("after:"):
            cut = parse_time(form[len("after:"):], now=now)
            if cut is None:
                return lambda _payload: False
            checks.append(("after", negated, cut))
        elif form.startswith("before:"):
            cut = parse_time(form[len("before:"):], now=now)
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
        else (_service_override("_chunk_id", _chunk_id)(corpus_name, source_id, chunk_index) if corpus_name and source_id else "")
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
        context_chars = _service_override("CONTEXT_CHARS", CONTEXT_CHARS)
        if before is None:
            before = legacy[max(0, chunk_start - context_chars):chunk_start]
        if after is None:
            after = legacy[chunk_end:chunk_end + context_chars]
        if line_start is None and legacy:
            line_start, line_end = _line_anchors(legacy, chunk_start, chunk_end)
    before = before or ""
    after = after or ""
    result = SearchResult(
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
    search_text = payload.get("search_text")
    if isinstance(search_text, str) and search_text:
        result._search_text = search_text
    return result


def _hit_to_result(h: StoredHit, matched_by: list[str], model: str | None = None) -> SearchResult:
    cosine_to_pct_fn = _service_override("_cosine_to_pct", _cosine_to_pct)
    return _service_override("_payload_to_result", _payload_to_result)(
        _hit_payload(h), h.score, cosine_to_pct_fn(h.score, model=model), matched_by
    )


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
    bm25_floor = _service_override("BM25_DISPLAY_FLOOR", BM25_DISPLAY_FLOOR)
    bm25_top = _service_override("BM25_DISPLAY_TOP", BM25_DISPLAY_TOP)
    if max_score and max_score > 0:
        ratio = max(0.0, min(1.0, score / max_score))
        pct = bm25_floor + (bm25_top - bm25_floor) * ratio
    else:
        pct = min(bm25_top, score / 20 * bm25_top)
    return _service_override("_payload_to_result", _payload_to_result)(payload, score, pct, matched_by)
