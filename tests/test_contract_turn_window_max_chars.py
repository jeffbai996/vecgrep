from __future__ import annotations

import pytest

from vecgrep.backend.ingestion.chunkers.turn_window import TurnWindowChunker


def test_turn_window_rejects_nonpositive_max_chars() -> None:
    with pytest.raises(ValueError):
        TurnWindowChunker(max_chars=0)
    with pytest.raises(ValueError):
        TurnWindowChunker(max_chars=-50)


def test_fallback_honors_max_chars_for_non_turn_document() -> None:
    sentences = [
        f"Sentence number {i} discusses indexing pipelines and retrieval latency in detail."
        for i in range(1, 12)
    ]
    text = " ".join(sentences)
    assert len(text) > 500

    chunker = TurnWindowChunker(min_chars=20, max_chars=200)
    chunks = chunker.chunk(text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= 200
        assert text[chunk.start : chunk.end] == chunk.text


def test_oversized_turn_uses_sentence_fallback_within_max_chars() -> None:
    sentences = [
        f"Detail {i} explains how the scheduler handles retry queues cleanly."
        for i in range(1, 8)
    ]
    text = "**Alice** · 10:00\n" + " ".join(sentences)
    chunker = TurnWindowChunker(turns=2, stride=1, min_chars=20, max_chars=180)
    chunks = chunker.chunk(text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.text) <= 180
        assert text[chunk.start : chunk.end] == chunk.text
        # Sentence-window splitting should not chop inside a word boundary.
        if chunk.end < len(text) and not text[chunk.end].isspace():
            assert not chunk.text[-1].isalnum(), f"mid-word split: {chunk.text!r}"
