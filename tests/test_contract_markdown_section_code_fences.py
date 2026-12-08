"""Contract tests: MarkdownSectionChunker must not split inside fenced code blocks."""
from __future__ import annotations

from vecgrep.backend.ingestion.chunkers.markdown_section import MarkdownSectionChunker


def test_markdown_section_chunker_ignores_hash_comments_inside_backtick_fences():
    doc = (
        "# Setup\n"
        "Run the script below to initialize the local index cleanly.\n\n"
        "```python\n"
        "# Initialize the client with default timeout\n"
        "client = make_client()\n"
        "## Configure retry backoff\n"
        "client.connect()\n"
        "```\n\n"
        "# Verification\n"
        "Check that the status endpoint returns ok after startup.\n"
    )
    chunker = MarkdownSectionChunker(window=10, stride=5, min_chars=10)
    sections = chunker._sections(doc)
    assert len(sections) == 2, (
        f"expected 2 sections (# Setup and # Verification), got {len(sections)}: "
        f"{[s[0].splitlines()[0] for s in sections]}"
    )
    assert sections[0][0].startswith("# Setup")
    assert "# Initialize the client" in sections[0][0]
    assert "## Configure retry backoff" in sections[0][0]
    assert sections[1][0].startswith("# Verification")

    chunks = chunker.chunk(doc)
    for c in chunks:
        assert doc[c.start:c.end] == c.text


def test_markdown_section_chunker_ignores_hash_comments_inside_tilde_fences():
    doc = (
        "## Deploy\n"
        "Execute the shell commands carefully.\n\n"
        "~~~bash\n"
        "# Restart the worker\n"
        "systemctl restart worker\n"
        "~~~\n\n"
        "## Rollback\n"
        "Revert to the previous release tag if health checks fail.\n"
    )
    chunker = MarkdownSectionChunker(window=10, stride=5, min_chars=10)
    sections = chunker._sections(doc)
    assert len(sections) == 2, (
        f"expected 2 sections (## Deploy and ## Rollback), got {len(sections)}"
    )
    assert "# Restart the worker" in sections[0][0]
    assert sections[1][0].startswith("## Rollback")
