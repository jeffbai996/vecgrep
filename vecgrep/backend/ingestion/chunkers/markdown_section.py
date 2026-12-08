"""Markdown-section chunker.

Sentence-window chunking that respects markdown heading boundaries: a window
never spans a heading line (# .. ######), so a chunk stays inside one section
and doesn't blend context across topics (e.g. a "Sensors" sentence and an
"Accuracy" sentence from different sections ending up in the same window). The
heading line travels with the section it introduces, giving each chunk its
topical context. Fenced code blocks (``` / ~~~) are opaque: '#' comment lines
inside them are not treated as headings, so a code block stays whole.

Opt-in (chunker name "markdown_section"); the default stays sentence_window.
With no headings present it degrades to plain sentence-window over the whole doc.
"""
from __future__ import annotations

import re

from .base import Chunk, Chunker
from .sentence_window import SentenceWindowChunker

# A markdown ATX heading line: 1-6 '#', then a space/tab, at line start.
_HEADER = re.compile(r"^#{1,6}[ \t]", re.MULTILINE)

# A fenced code block delimiter line: 3+ backticks or 3+ tildes at line start
# with up to 3 spaces of indentation, plus an optional info string. An opening
# backtick fence's info string may not contain a backtick; a closing fence
# repeats the opening char (at least as long) with no info string.
_FENCE = re.compile(r" {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)")


class MarkdownSectionChunker(Chunker):
    def __init__(self, window: int = 3, stride: int = 2, min_chars: int = 30) -> None:
        # Reuse the sentence-window logic; we only add section boundaries.
        self._inner = SentenceWindowChunker(window, stride, min_chars)

    def _sections(self, text: str) -> list[tuple[str, int]]:
        """(section_text, char_offset) per heading-delimited section. The heading
        starts its section; text before the first heading is its own section.
        Lines inside a fenced code block never start a section, so '#' comment
        lines in code stay with the section that contains the block."""
        starts: set[int] = {0}
        pos = 0
        fence_char = ""
        fence_len = 0
        for line in text.split("\n"):
            body = line[:-1] if line.endswith("\r") else line
            fence = _FENCE.fullmatch(body)
            if fence_char:
                # Inside a block: only a matching closing fence ends it.
                if (fence and fence["fence"][0] == fence_char
                        and len(fence["fence"]) >= fence_len
                        and not fence["info"].strip()):
                    fence_char = ""
            elif fence and not (fence["fence"][0] == "`"
                                and "`" in fence["info"]):
                fence_char = fence["fence"][0]
                fence_len = len(fence["fence"])
            elif _HEADER.match(body):
                starts.add(pos)
            pos += len(line) + 1
        boundaries = sorted(starts)
        out: list[tuple[str, int]] = []
        for i, s in enumerate(boundaries):
            e = boundaries[i + 1] if i + 1 < len(boundaries) else len(text)
            if e > s:
                out.append((text[s:e], s))
        return out

    def chunk(self, text: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        ordinal = 0
        for sec_text, off in self._sections(text):
            for c in self._inner.chunk(sec_text):
                # offset the section-relative spans back to the original doc
                chunks.append(Chunk(text=c.text, start=c.start + off,
                                    end=c.end + off, index=ordinal))
                ordinal += 1
        return chunks
