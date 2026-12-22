"""Turn-window chunker — groups whole chat messages, never splits one.

Transcripts are recorded as `**speaker** · HH:MM` followed by the message
body. The sentence-window chunker cuts every 3 sentences regardless of who
is talking, so a chunk routinely starts mid-answer and ends mid-question,
and the speaker attached to a statement is often absent from its own chunk.

This groups by TURN instead: N messages per chunk with an overlap of one, so
a question and its answer stay together and every chunk begins with a
speaker line. Falls back to the sentence-window behaviour on text that has
no turn markers, so it is safe on a mixed corpus.
"""
from __future__ import annotations

import re
import unicodedata

from .base import Chunk, Chunker
from .sentence_window import SentenceWindowChunker

# `**speaker** · 19:33` at the start of a line. The separator is U+00B7.
# Bot names carry a `[bot]` suffix and speakers can contain CJK, so the name
# class is deliberately permissive — anything up to the closing `**`.
# Lead with the literal prefix so the regex engine can skip non-header text.
# Include trailing whitespace to locate the first possible content character.
# Only match starts determine turn boundaries.
_TURN_RE = re.compile(r"\*\*(?<=^\*\*)(.+?)\*\*\s*·\s*(\d{1,2}:\d{2})\s*", re.MULTILINE)


class _TurnSpans(list[tuple[int, int]]):
    """Keep the first possible content offset alongside each (start, end)."""

    def __init__(self, bounds: list[int], content_starts: list[int]) -> None:
        super().__init__(zip(bounds, bounds[1:]))
        self.content_starts = content_starts


class TurnWindowChunker(Chunker):
    # Upper bound on a chunk. bge-m3 under Ollama accepts 8192 tokens; four
    # bot turns with code blocks blew past that on the first real build
    # ("the input length exceeds the context length"). 4000 chars is
    # ~1000-1500 tokens for English and stays inside every model in the
    # dimensions table with room for CJK, which tokenizes denser.
    def __init__(self, turns: int = 4, stride: int = 3, min_chars: int = 30,
                 max_chars: int = 4000) -> None:
        if stride <= 0 or turns <= 0 or stride > turns:
            raise ValueError("Need 0 < stride <= turns")
        if max_chars <= 0:
            raise ValueError("Need max_chars > 0")
        self.turns = turns
        self.stride = stride
        self.min_chars = min_chars
        self.max_chars = max_chars
        # Used verbatim when a document carries no turn markers at all, and
        # for windows that overflow max_chars, so it must honor that bound too.
        self._fallback = SentenceWindowChunker(min_chars=min_chars,
                                               max_chars=max_chars)

    def _turn_spans(self, text: str) -> list[tuple[int, int]]:
        """(start, end) char offsets of each message, header included."""
        starts = []
        content_starts = []
        for header in _TURN_RE.finditer(text):
            starts.append(header.start())
            content_starts.append(header.end())
        if not starts:
            return []
        if starts[0]:
            # A preamble may itself carry content before the first header.
            starts[0] = content_starts[0] = 0
        starts.append(len(text))
        return _TurnSpans(starts, content_starts)

    def chunk(self, text: str) -> list[Chunk]:
        spans = self._turn_spans(text)
        if not spans:
            return self._fallback.chunk(text)

        # Overrides of _turn_spans can still supply plain (start, end) pairs.
        content_starts = spans.content_starts if isinstance(spans, _TurnSpans) else None
        count = len(spans)
        chunks: list[Chunk] = []
        idx = 0
        cursor = 0
        for i in range(0, count, self.stride):
            stop = i + self.turns
            if stop > count:
                stop = count
            start = spans[i][0]
            end = spans[stop - 1][1]
            # Every turn starts at a header except a possible preamble.
            if not i or content_starts is None:
                while start < end and text[start].isspace():
                    start += 1
            # Use the native whitespace scan for bounded windows. For a
            # large window, avoid holding a second full copy while trimming.
            if end - start <= self.max_chars:
                body = text[start:end].rstrip()
                end = start + len(body)
            else:
                while end > start and text[end - 1].isspace():
                    end -= 1
                body = text[start:end]
            # Windows advance in order. In their overlap we can skip the
            # prefix already known to contain only headers and formatting.
            if content_starts and cursor < content_starts[i]:
                cursor = content_starts[i]
            if cursor < start:
                cursor = start
            while cursor < end:
                ch = text[cursor]
                if ch.isalnum() or unicodedata.category(ch) == "So":
                    break
                if cursor == start or text[cursor - 1] == "\n":
                    # Stripping the preamble can expose an indented header.
                    header = _TURN_RE.match(body, cursor - start)
                    if header:
                        cursor = start + header.end()
                        continue
                cursor += 1
            else:
                continue
            turns = stop - i
            if len(body) > self.max_chars:
                # Too big to embed as one piece: sentence-window this span
                # instead, re-based to document offsets. Loses the
                # whole-message guarantee for this window only.
                for sub in self._fallback.chunk(body):
                    if len(sub.text) > self.max_chars:
                        # a single run-on "sentence" (a code block, a log
                        # dump): hard-split it rather than ship it whole
                        for off in range(0, len(sub.text), self.max_chars):
                            piece = sub.text[off:off + self.max_chars]
                            piece_start = start + sub.start + off
                            chunks.append(Chunk(
                                piece, piece_start, piece_start + len(piece),
                                idx, {"turns": turns, "split": True}))
                            idx += 1
                        continue
                    chunks.append(Chunk(
                        sub.text, start + sub.start, start + sub.end,
                        idx, {"turns": turns, "split": True}))
                    idx += 1
            else:
                chunks.append(Chunk(body, start, end, idx, {"turns": turns}))
                idx += 1
            if stop == count:
                break  # last window already covered the tail
        return chunks
