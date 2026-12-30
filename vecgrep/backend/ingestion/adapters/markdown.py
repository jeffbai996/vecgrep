from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ...write.proposal import FRONTMATTER_FIELDS
from ..dates import extract_timestamp
from .base import Adapter, AdapterError, Document
from .registry import register_adapter

_MD_EXTS = {".md", ".markdown", ".mdx"}

_FM_OPEN = re.compile(r"\A---\r?\n")
_FM_CLOSE = re.compile(r"^---\r?$", re.MULTILINE)
_FM_LINE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):\s*(.*)$")
_FM_LIST_ITEM = re.compile(r"^\s*-\s+(.+)$")
_RESERVED_FRONTMATTER_FIELDS = frozenset(FRONTMATTER_FIELDS)


def _unquote_scalar(value: str) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, str):
            return decoded
        if '"' not in value[1:-1]:
            return value[1:-1]
        return value
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        inner = value[1:-1]
        if "'" not in inner.replace("''", ""):
            return inner.replace("''", "'")
    return value


def _parse_flow_list(raw: str) -> list[str]:
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError:
        decoded = None
    if isinstance(decoded, list) and all(isinstance(item, str) for item in decoded):
        return decoded
    inner = raw[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if quote == '"' and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if quote is not None:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            part = "".join(buf).strip()
            if part:
                items.append(_unquote_scalar(part))
            buf = []
        else:
            buf.append(ch)
    part = "".join(buf).strip()
    if part:
        items.append(_unquote_scalar(part))
    return items


def parse_frontmatter(text: str) -> dict:
    """Parse a leading YAML-ish frontmatter block into a flat dict.

    Recognises only the shape vecgrep itself renders (write/proposal.py): a
    standalone `---` fence, then unindented `key: value` lines, with `[a, b, c]`
    flow lists or YAML block-list continuations (`  - item`). No nested maps,
    no anchors — deliberately tiny so it needs no YAML dependency and can't be
    surprised by arbitrary markdown that merely contains `---` rules.
    Returns {} when there's no frontmatter block at the very top.

    Why this matters: without it, a markdown doc's frontmatter (status, tier,
    source_kind on confirmed write-tool docs) stays as opaque body text and
    never reaches Document.metadata — so status/tier filters silently match
    nothing and superseded docs leak into default search.
    """
    text = text.lstrip("\ufeff")
    open_match = _FM_OPEN.match(text)
    if not open_match:
        return {}
    close_match = _FM_CLOSE.search(text, open_match.end())
    if not close_match:
        return {}
    block = text[open_match.end():close_match.start()]
    meta: dict = {}
    active_list_key: str | None = None
    for raw_line in block.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw_line[0].isspace():
            if active_list_key is not None:
                lm = _FM_LIST_ITEM.match(raw_line)
                if lm:
                    item_raw = lm.group(1).strip()
                    if item_raw:
                        item = _unquote_scalar(item_raw)
                        cur = meta.get(active_list_key)
                        if isinstance(cur, list):
                            cur.append(item)
                        else:
                            meta[active_list_key] = [item]
                    continue
            active_list_key = None
            continue
        if active_list_key is not None:
            lm = _FM_LIST_ITEM.match(raw_line)
            if lm:
                item_raw = lm.group(1).strip()
                if item_raw:
                    item = _unquote_scalar(item_raw)
                    cur = meta.get(active_list_key)
                    if isinstance(cur, list):
                        cur.append(item)
                    else:
                        meta[active_list_key] = [item]
                continue
        active_list_key = None
        m = _FM_LINE.match(raw_line.rstrip())
        if not m:
            continue
        key, raw = m.group(1), m.group(2).strip()
        if key in meta and key in _RESERVED_FRONTMATTER_FIELDS:
            raise AdapterError(f"duplicate reserved frontmatter field: {key}")
        if not raw:
            meta[key] = ""
            active_list_key = key
        elif raw.startswith("[") and raw.endswith("]"):
            meta[key] = _parse_flow_list(raw)
        else:
            meta[key] = _unquote_scalar(raw)
    return meta


@register_adapter
class MarkdownAdapter(Adapter):
    name = "markdown"

    @classmethod
    def matches(cls, source: str) -> bool:
        if source.startswith(("http://", "https://")):
            return False
        p = Path(source)
        return p.is_file() and p.suffix.lower() in _MD_EXTS

    def load(self, source: str) -> Iterator[Document]:
        p = Path(source)
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as e:
            raise AdapterError(f"Could not read {source}: {e}") from e
        # Markdown is mostly plaintext for embedding purposes — preserving
        # headers and prose verbatim gives the model maximum signal. We
        # deliberately don't strip markup.
        #
        # Frontmatter, if present, is lifted into metadata so search filters
        # (meta.status, meta.tier, meta.source_kind) work on write-tool docs.
        # adapter/path stay authoritative — frontmatter can't override them.
        meta = {"adapter": self.name, "path": str(p.resolve())}
        meta = {**parse_frontmatter(text), **meta}
        yield Document(
            source_id=str(p.resolve()),
            text=text,
            metadata=meta,
            timestamp=extract_timestamp(text, str(p)),
        )
