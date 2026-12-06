"""Rank a symbol's definition above the places that merely mention it.

A query shaped like an identifier (`run`, `Importer.run`, `Outer.Inner.method`)
usually asks for a definition. Lexical and vector scores cannot tell a
definition from a call site that repeats the same words, so `orders =
importer.run(lines)` could outrank `def run` inside `class Importer`. Chunks
from the parser-backed code chunker carry `qualname` and `symbol` metadata;
this multiplies the fused score of a candidate whose metadata names the
queried symbol. It only reorders candidates the retrievers already found, so
it adds no index lookups, and it is a no-op for prose queries and for chunks
without symbol metadata.
"""
from __future__ import annotations

from collections.abc import Sequence
import re

_IDENTIFIER_PATH = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*$")
# Embedded qualified symbol paths (`Class.method`, `Mod.Class.method`, `Ns::fn()`):
# require each segment to be at least 2 chars so prose abbreviations like `e.g.`
# or `i.e.` never match.
_EMBEDDED_DOTTED = re.compile(
    r"(?<![A-Za-z0-9_$.])"
    r"([A-Za-z_$][A-Za-z0-9_$]+(?:(?:\.|::)[A-Za-z_$][A-Za-z0-9_$]+)+)"
    r"(?:\(\))?(?![A-Za-z0-9_$])"
)
_EMBEDDED_CODE_IDENT = re.compile(
    r"(?<![A-Za-z0-9_$.])"
    r"([A-Za-z_$][A-Za-z0-9_$]{2,})"
    r"(?:\(\))?(?![A-Za-z0-9_$])"
)
_HAS_CAMEL = re.compile(r"[a-z][A-Z]")
_FILE_EXTENSIONS = frozenset({
    "py", "pyi", "js", "jsx", "ts", "tsx", "md", "rst", "txt", "json", "jsonl",
    "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "xml", "html", "htm",
    "css", "scss", "sql", "csv", "tsv", "db", "sqlite", "pkl", "sh", "bash",
    "zsh", "go", "rs", "java", "kt", "c", "h", "cpp", "hpp", "cc", "rb", "php",
    "swift", "scala", "lua", "pdf", "png", "jpg", "jpeg", "gif", "svg", "webp",
    "zip", "tar", "gz", "lock", "com", "org", "net", "io",
})

EXACT_QUALNAME = 4.0     # the query is the chunk's full qualified name
QUALNAME_TAIL = 3.0      # the query is a dotted suffix: `Stats.run` for `Importer.Stats.run`
SIMPLE_NAME = 2.0        # a bare name matching the chunk's own symbol


def symbol_query(query: str) -> str | None:
    """The identifier path a query asks for, or None for an ordinary query."""
    q = query.strip()
    return q if _IDENTIFIER_PATH.match(q) else None


def extract_query_symbols(query: str) -> list[str]:
    """Extract code-shaped symbol references from bare or natural-language queries.

    Bare identifier queries return `[symbol]` identically to `symbol_query()`.
    Natural-language queries return embedded qualified paths (`Class.method`,
    each segment >= 2 chars, excluding lowercase filenames) followed by
    standalone CamelCase (`len >= 4`) and snake_case (`len >= 3`) identifiers
    for score boosting via `definition_boost()`.
    """
    exact = symbol_query(query)
    if exact is not None:
        return [exact]

    dotted: list[str] = []
    covered_spans: list[tuple[int, int]] = []
    for m in _EMBEDDED_DOTTED.finditer(query):
        raw = m.group(1).replace("::", ".")
        parts = raw.split(".")
        if len(parts) == 2 and parts[0].islower() and parts[1].lower() in _FILE_EXTENSIONS:
            continue
        if raw not in dotted:
            dotted.append(raw)
        covered_spans.append((m.start(), m.end()))

    standalone: list[str] = []
    for m in _EMBEDDED_CODE_IDENT.finditer(query):
        s, e = m.start(), m.end()
        if any(cs <= s and e <= ce for cs, ce in covered_spans):
            continue
        tok = m.group(1)
        is_snake = "_" in tok and any(c.isalpha() for c in tok)
        is_camel = len(tok) >= 4 and bool(_HAS_CAMEL.search(tok))
        if (is_snake or is_camel) and tok not in standalone and tok not in dotted:
            standalone.append(tok)

    return dotted + standalone


def _single_definition_boost(symbol: str, payload: dict) -> float:
    meta = payload.get("metadata") or {}
    qualname = meta.get("qualname")
    if not qualname:
        return 1.0
    if qualname == symbol:
        return EXACT_QUALNAME
    if "." in symbol and qualname.endswith("." + symbol):
        return QUALNAME_TAIL
    if "." not in symbol and meta.get("symbol") == symbol:
        return SIMPLE_NAME
    return 1.0


def definition_boost(
    symbol: str | Sequence[str] | None,
    payload: dict,
) -> float:
    """Score multiplier for one candidate (1.0 means no change)."""
    if not symbol:
        return 1.0
    if isinstance(symbol, str):
        return _single_definition_boost(symbol, payload)
    best = 1.0
    for s in symbol:
        if s:
            b = _single_definition_boost(s, payload)
            if b > best:
                best = b
    return best


def pin_definitions(selected: list, pool: list, symbol: str | None, top_k: int) -> list:
    """Put candidates that define the queried symbol first, keeping the rest in order.

    `pool` is everything the retrievers returned before top_k selection, so a
    definition the reranker or diversity selection left out is not lost. Each
    item needs a `metadata` dict and a `chunk_id`.
    """
    if not symbol:
        return selected
    defs = [r for r in pool if definition_boost(symbol, {"metadata": r.metadata}) > 1.0]
    if not defs:
        return selected
    any_reranked = any(
        "rerank" in (getattr(r, "matched_by", None) or ()) for r in defs
    )
    defs.sort(
        key=lambda r: (
            -definition_boost(symbol, {"metadata": r.metadata}),
            (0 if "rerank" in (getattr(r, "matched_by", None) or ()) else 1)
            if any_reranked
            else 0,
            -float(getattr(r, "score", 0.0) or 0.0),
            -float(getattr(r, "similarity_pct", 0.0) or 0.0),
        )
    )
    ids = {r.chunk_id for r in defs}
    return (defs + [r for r in selected if r.chunk_id not in ids])[:top_k]
