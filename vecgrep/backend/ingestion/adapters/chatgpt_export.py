"""ChatGPT export adapter.

OpenAI's data export ships `conversations.json`: a top-level array of
conversations. Each conversation has `title`, `create_time`, and a `mapping`
field — a dict keyed by node UUID forming a tree of messages. We linearize
the tree following each node's `parent` chain to the root, then traverse
top-down to produce a flat transcript.

One Document per conversation, like the Claude adapter. Title in metadata.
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


def _looks_like_chatgpt_export(obj) -> bool:
    if not isinstance(obj, list) or not obj:
        return False
    first = obj[0]
    if not isinstance(first, dict):
        return False
    return "mapping" in first and ("title" in first or "create_time" in first)


def _linearize(mapping: dict, current_node: str | None = None) -> list[dict]:
    """Walk the mapping tree, returning messages in conversation order.

    When `current_node` is present and in `mapping`, walks `parent` pointers
    back to the root so edits/regenerations preserve the active branch. Falls
    back to walking from the root along `children[0]` when `current_node` is
    absent. Cycle detection (`visited`) prevents cyclic graphs from looping.
    """
    if not isinstance(mapping, dict) or not mapping:
        return []
    if isinstance(current_node, str) and current_node in mapping:
        chain: list[dict] = []
        visited: set[str] = set()
        cursor: str | None = current_node
        while isinstance(cursor, str) and cursor not in visited:
            visited.add(cursor)
            node = mapping.get(cursor)
            if not isinstance(node, dict):
                break
            msg = node.get("message")
            if isinstance(msg, dict):
                chain.append(msg)
            parent = node.get("parent")
            cursor = parent if isinstance(parent, str) else None
        chain.reverse()
        return chain

    # Find root
    root_id = None
    for nid, node in mapping.items():
        if isinstance(node, dict) and not node.get("parent"):
            root_id = nid
            break
    if root_id is None:
        return []
    out: list[dict] = []
    visited = set()
    cursor = root_id
    while isinstance(cursor, str) and cursor not in visited:
        visited.add(cursor)
        node = mapping.get(cursor)
        if not isinstance(node, dict):
            break
        msg = node.get("message")
        if isinstance(msg, dict):
            out.append(msg)
        children = node.get("children")
        if isinstance(children, list) and children and isinstance(children[0], str):
            cursor = children[0]
        else:
            cursor = None
    return out


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        # ChatGPT content blocks: {"content_type": "text", "parts": ["..."]}
        parts = content.get("parts")
        if not isinstance(parts, list):
            return ""
        return "\n".join(
            str(p) for p in parts
            if isinstance(p, (str, int, float)) and not isinstance(p, bool)
        )
    return ""


@register_adapter
class ChatGPTExportAdapter(Adapter):
    name = "chatgpt_export"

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
        return _looks_like_chatgpt_export(obj)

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
            mapping = conv.get("mapping")
            if not isinstance(mapping, dict):
                continue
            current_node = conv.get("current_node")
            messages = _linearize(
                mapping,
                current_node=current_node if isinstance(current_node, str) else None,
            )
            lines: list[str] = []
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                author = msg.get("author")
                role = (author.get("role") if isinstance(author, dict) else None) or "?"
                content = _content_to_text(msg.get("content"))
                if content.strip():
                    lines.append(f"{role}: {content}")
            if not lines:
                continue

            raw_id = conv.get("id")
            raw_title = conv.get("title")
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

            create_time = conv.get("create_time")
            yield Document(
                source_id=source_id,
                text="\n\n".join(lines),
                metadata={
                    "adapter": self.name,
                    "path": resolved,
                    "title": title,
                    "create_time": create_time or "",
                    "message_count": len(lines),
                },
                timestamp=parse_timestamp(create_time),
            )
