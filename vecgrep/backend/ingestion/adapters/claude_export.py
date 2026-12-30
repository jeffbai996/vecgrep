"""Claude export adapter.

Anthropic's data export ships as `conversations.json`: a top-level array
of conversation objects. Each conversation has `name`, `created_at`,
`chat_messages` (or `messages`), each with `sender` ("human" or "assistant")
and `content` (string or list of content blocks).

We emit ONE Document per conversation so search returns whole-conversation
hits, and the chunker slices within. Conversation title goes in metadata.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from ..dates import parse_timestamp
from .base import (
    Adapter,
    AdapterError,
    Document,
    load_json_file,
    try_load_json_file,
)
from .registry import register_adapter


def _looks_like_claude_export(obj) -> bool:
    if not isinstance(obj, list) or not obj:
        return False
    first = obj[0]
    if not isinstance(first, dict):
        return False
    has_messages = any(k in first for k in ("chat_messages", "messages"))
    has_meta = any(k in first for k in ("uuid", "name", "created_at"))
    return has_messages and has_meta


def _block_text(block) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        # Claude content blocks: {"type": "text", "text": "..."}
        if block.get("text"):
            return str(block["text"])
        if block.get("content"):
            return _content_text(block["content"])
    return ""


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p for p in (_block_text(b) for b in content) if p)
    return ""


@register_adapter
class ClaudeExportAdapter(Adapter):
    name = "claude_export"

    @classmethod
    def matches(cls, source: str) -> bool:
        if source.startswith(("http://", "https://")):
            return False
        p = Path(source)
        if not p.is_file() or p.suffix.lower() != ".json":
            return False
        obj = try_load_json_file(p)
        if obj is None:
            return False
        return _looks_like_claude_export(obj)

    def load(self, source: str) -> Iterator[Document]:
        p = Path(source)
        data = load_json_file(p, source)
        if not isinstance(data, list):
            raise AdapterError(f"{source}: expected top-level JSON list")

        resolved = str(p.resolve())
        seen_source_ids: set[str] = set()
        for idx, conv in enumerate(data):
            if not isinstance(conv, dict):
                continue
            messages = conv.get("chat_messages")
            if not isinstance(messages, list):
                messages = conv.get("messages")
            if not isinstance(messages, list):
                continue
            lines: list[str] = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                sender = msg.get("sender") or msg.get("role") or "?"
                content = _content_text(msg.get("content"))
                if not content:
                    fallback_text = msg.get("text")
                    if isinstance(fallback_text, str):
                        content = fallback_text
                if content.strip():
                    lines.append(f"{sender}: {content}")
            if not lines:
                continue

            raw_id = conv.get("uuid") or conv.get("id")
            raw_title = conv.get("name") or conv.get("title")
            title = str(raw_title) if raw_title else (str(raw_id) if raw_id else "untitled")
            if raw_id:
                base_cid = str(raw_id)
            elif raw_title:
                base_cid = str(raw_title)
            else:
                base_cid = f"untitled-{idx}"
            source_id = f"{resolved}#{base_cid}"
            if source_id in seen_source_ids:
                suffix = idx
                candidate = f"{resolved}#{base_cid}-{suffix}"
                while candidate in seen_source_ids:
                    suffix += 1
                    candidate = f"{resolved}#{base_cid}-{suffix}"
                source_id = candidate
            seen_source_ids.add(source_id)

            created_at = conv.get("created_at")
            yield Document(
                source_id=source_id,
                text="\n\n".join(lines),
                metadata={
                    "adapter": self.name,
                    "path": resolved,
                    "title": title,
                    "created_at": created_at or "",
                    "message_count": len(lines),
                },
                timestamp=parse_timestamp(created_at),
            )
