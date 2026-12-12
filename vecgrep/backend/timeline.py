"""Timeline reconstruction: contiguous, chronological slices around an incident.

Ranked chunks answer "which passages match?" — a "what happened?" question
needs the EVENT SEQUENCE: who said what, in order, with timestamps. This
module turns the source files behind a search's anchor hits into exactly
that:

    1. the caller's search picks anchor chunks (relevance, dedup, filters
       all apply — the retrieval core is untouched);
    2. anchors are grouped by source file, the best few files are kept;
    3. ONE contiguous slice per file is cut from the source text, spanning
       all of that file's anchors plus padding on each side;
    4. transcript slices are parsed into (speaker, time, text) events using
       the archiver format (`**speaker** · HH:MM` headers + `> ` bodies);
       non-transcript sources keep the raw slice and no events — degrading
       honestly instead of inventing structure.

Within a transcript file, position order IS chronological order, so events
come out time-sorted without any re-sorting heuristics.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

# Archiver speaker header: **name** · HH:MM  (name may contain spaces,
# CJK, or a "[bot]" suffix — anything but '*' and newline). Consume leading
# quote markers and whitespace too, since neither can start the next header.
_EVENT_HEADER = re.compile(
    r"\*\*(?P<speaker>[^*\n]+)\*\*\s*·\s*(?P<time>\d{1,2}:\d{2})[\s>]*"
)

# How many chars of padding to keep on each side of a file's anchor span.
SLICE_PADDING = 1200
# How many source files a timeline may span (the best-scoring ones win).
MAX_GROUPS = 4
# How many anchor hits the underlying search pulls.
ANCHOR_TOP_K = 10


@dataclass(frozen=True)
class Event:
    speaker: str
    time: str
    text: str

    def __init__(self, speaker: str, time: str, text: str) -> None:
        # Initialize the frozen fields together, avoiding three calls to
        # object.__setattr__ for every parsed message.
        fields = self.__dict__
        fields["speaker"] = speaker
        fields["time"] = time
        fields["text"] = text


def parse_events(slice_text: str) -> list[Event]:
    """Parse a transcript slice into ordered events.

    Text before the first speaker header has no attributable speaker (the
    slice may start mid-message) and is dropped rather than misattributed.
    Returns [] for text with no speaker headers at all — callers treat that
    as "not a transcript" and fall back to the raw slice.
    """
    return _parse_events(slice_text, Event)


_EventT = TypeVar("_EventT")


def _parse_events(slice_text: str, make_event: Callable[[str, str, str], _EventT]) -> list[_EventT]:
    # Capturing split yields the unattributed prefix, then speaker/time/body
    # triples. Each body stops at the next header, even if it is empty.
    fields = _EVENT_HEADER.split(slice_text)
    if len(fields) == 1:
        return []
    parts = iter(fields)
    next(parts)
    return [
        make_event(speaker.strip(), raw_time.zfill(5), _normalize_body(body))
        for speaker, raw_time, body in zip(parts, parts, parts)
        if body
    ]


def _normalize_body(body: str) -> str:
    # The header pattern already consumed leading whitespace and quotes.
    text = body.rstrip()
    if ">" in text or "\n" in text:
        return " ".join(text.replace(">", " ").split())
    if "\t" in text:
        text = text.replace("\t", " ").replace("  ", " ")
    # Space is the only printable whitespace. Already normalized lines
    # need no further copies or per-word allocations.
    if "  " not in text and text.isprintable():
        return text
    return " ".join(text.split())


def _event_dict(speaker: str, time: str, text: str) -> dict:
    return {"speaker": speaker, "time": time, "text": text}


def _fill_shared_windows(source: str, groups: list[dict]) -> None:
    """Parse shared spans once, keeping each window's clipped ends separate."""
    # A header cannot straddle a newline followed by **. Only consider
    # cuts near window edges, and verify the full header fits each window.
    cuts = set()
    for group in groups:
        text = group["slice_text"]
        for pos in (text.find("\n**"), text.rfind("\n**")):
            if pos >= 0:
                cuts.add(group["slice_start"] + pos + 1)
    boundaries = sorted(cuts)
    spans: dict[tuple[int, int], list[dict]] = {}
    for group in groups:
        start = group["slice_start"]
        end = start + len(group["slice_text"])
        for i in range(bisect_right(boundaries, start), bisect_right(boundaries, end)):
            cut = boundaries[i]
            if _EVENT_HEADER.match(source, cut, end):
                spans.setdefault((start, cut), []).append(group)
                start = cut
        spans.setdefault((start, end), []).append(group)

    # Distribute spans in source order with independent event dictionaries.
    for (start, end), targets in sorted(spans.items()):
        events = _parse_events(source[start:end], _event_dict)
        if events:
            targets[0]["events"].extend(events)
            for group in targets[1:]:
                group["events"].extend(map(dict.copy, events))
    for group in groups:
        if group["events"]:
            group["slice_text"] = ""


def _anchor_strength(a) -> float:
    explain = getattr(a, "explain", None) or {}
    if "rerank_ranked" in explain:
        return float(explain["rerank_ranked"])
    if "rerank_score" in explain:
        return float(explain["rerank_score"])
    return float(a.score)


def build_timeline(
    anchors: list,
    payload_for: Callable[..., Any],
    max_groups: int = MAX_GROUPS,
    padding: int = SLICE_PADDING,
    source_text_for: Callable[..., Any] | None = None,
) -> list[dict]:
    """Assemble timeline groups from anchor SearchResults.

    `payload_for(result)` must return the stored payload dict for a result's
    chunk, or None. `source_text_for(corpus, source_id)` returns that
    source's full document; slices span a file's anchors plus `padding` on
    each side, which routinely reaches past the bounded context stored with
    any single chunk. When it is not supplied, the payload's own
    `source_text` is used — the pre-v1.1 layout, where every chunk carried
    the document. Groups come back ordered by document date (undated last),
    events chronological within each group.
    """
    max_groups = max(0, max_groups)
    padding = max(0, padding)
    if max_groups == 0:
        return []
    by_file: dict[tuple[str, str], list] = {}
    for r in anchors:
        by_file.setdefault((r.corpus, r.source_id), []).append(r)

    # Keep the best few files, ranked by their strongest anchor.
    ranked = sorted(
        by_file.items(), key=lambda kv: max(_anchor_strength(a) for a in kv[1]), reverse=True
    )[:max_groups]

    groups: list[dict] = []
    # Different source IDs can resolve to the same immutable document.
    # Plan windows by identity without hashing the entire source.
    windows: dict[int, tuple[str, list[dict]]] = {}
    for (corpus, source_id), hits in ranked:
        payload = None
        for h in hits:
            payload = payload_for(h)
            if payload:
                break
        if not payload:
            continue
        source_text = ""
        if source_text_for is not None:
            source_text = source_text_for(corpus, source_id) or ""
        if not source_text:
            source_text = payload.get("source_text", "") or ""
        if not source_text:
            continue
        lo = max(0, min(h.chunk_start for h in hits) - padding)
        hi = min(len(source_text), max(h.chunk_end for h in hits) + padding)
        slice_text = source_text[lo:hi]
        # Keep custom slicing behavior and errors in callback order.
        events = [] if type(source_text) is str else _parse_events(slice_text, _event_dict)
        group = {
            "corpus": corpus,
            "source_id": source_id,
            "doc_timestamp": hits[0].doc_timestamp,
            "slice_start": lo,
            "slice_end": hi,
            "events": events,
            "slice_text": "" if events else slice_text,
        }
        groups.append(group)
        if type(source_text) is str:
            windows.setdefault(id(source_text), (source_text, []))[1].append(group)

    for source_text, batch in windows.values():
        if len(batch) > 1:
            _fill_shared_windows(source_text, batch)
        else:
            group = batch[0]
            group["events"] = _parse_events(group["slice_text"], _event_dict)
            if group["events"]:
                group["slice_text"] = ""

    # Oldest → newest reads as a narrative; undated files go last.
    groups.sort(
        key=lambda g: (g["doc_timestamp"] is None, g["doc_timestamp"] or 0.0)
    )
    return groups
