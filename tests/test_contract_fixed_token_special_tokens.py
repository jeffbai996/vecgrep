"""Contract tests for FixedTokenChunker special tokens and argument validation."""
from __future__ import annotations

import pytest

from vecgrep.backend.ingestion.chunkers.fixed_token import FixedTokenChunker


def test_fixed_token_chunker_handles_tiktoken_special_tokens():
    chunker = FixedTokenChunker(tokens=32, overlap=4)
    text = (
        "Prompt template header.\n"
        "Model separator <|endoftext|> and fill marker <|fim_prefix|> inside docs.\n"
        "Trailing text after <|endofprompt|>."
    )
    chunks = chunker.chunk(text)
    assert len(chunks) >= 1
    combined = " ".join(c.text for c in chunks)
    assert "<|endoftext|>" in combined
    assert "<|endofprompt|>" in combined
    for c in chunks:
        assert text[c.start:c.end] == c.text


def test_fixed_token_chunker_rejects_non_positive_tokens_or_negative_overlap():
    with pytest.raises(ValueError):
        FixedTokenChunker(tokens=0, overlap=0)
    with pytest.raises(ValueError):
        FixedTokenChunker(tokens=-10, overlap=0)
    with pytest.raises(ValueError):
        FixedTokenChunker(tokens=32, overlap=-1)
    with pytest.raises(ValueError):
        FixedTokenChunker(tokens=32, overlap=32)
