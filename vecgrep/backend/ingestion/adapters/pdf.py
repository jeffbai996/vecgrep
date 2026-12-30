from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from ..visual_queue import VisualQueue, enabled
from .base import Adapter, AdapterError, Document
from .registry import register_adapter


@register_adapter
class PDFAdapter(Adapter):
    name = "pdf"

    @classmethod
    def matches(cls, source: str) -> bool:
        if source.startswith(("http://", "https://")):
            return False
        p = Path(source)
        return p.is_file() and p.suffix.lower() == ".pdf"

    def load(self, source: str) -> Iterator[Document]:
        p = Path(source)
        try:
            reader = PdfReader(str(p))
            pages = list(reader.pages)
        except (OSError, PdfReadError, ValueError, KeyError, TypeError) as e:
            raise AdapterError(f"Could not open PDF {source}: {e}") from e

        # Concatenate page text with page markers. Stays as one Document so
        # the chunker decides chunk boundaries — page-per-doc fragmented too
        # aggressively in testing.
        parts: list[str] = []
        for i, page in enumerate(pages, start=1):
            try:
                txt = page.extract_text() or ""
            except Exception:  # noqa: BLE001 -- One unreadable PDF page must not discard text from the other pages.
                txt = ""
            if txt.strip():
                parts.append(f"[page {i}]\n{txt.strip()}")

        full = "\n\n".join(parts)
        visual_metadata = {}
        if enabled():
            try:
                queue = VisualQueue.default()
                enrichment, visual_state = queue.lookup(p)
                visual_metadata = {
                    "visual_state": visual_state,
                    "visual_original": str(p.resolve()),
                    "visual_generated": bool(enrichment),
                }
                if enrichment:
                    full += "\n\n[visual enrichment]\n" + enrichment
            except (OSError, ValueError, sqlite3.Error) as exc:
                # Enrichment is optional: its limits or queue failure must not
                # make already-extracted native text unavailable.
                if not full.strip():
                    raise AdapterError(f"Could not queue PDF {source}: {exc}") from exc
                visual_metadata = {"visual_state": "unavailable", "visual_error": str(exc)}
        if not full.strip() and not visual_metadata:
            raise AdapterError(
                f"PDF {source} produced no extractable text. "
                "It may be scanned/image-only — vecgrep does not OCR."
            )

        yield Document(
            source_id=str(p.resolve()),
            text=full,
            metadata={
                "adapter": self.name,
                "path": str(p.resolve()),
                "pages": len(pages),
                **visual_metadata,
            },
        )
