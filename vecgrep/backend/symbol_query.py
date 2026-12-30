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

import re
from collections.abc import Sequence

_IDENTIFIER_PATH = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*$")
# Embedded qualified symbol paths (`Class.method`, `Mod.Class.method`, `Ns::fn()`):
# require each segment to be at least 2 chars so prose abbreviations like `e.g.`
# or `i.e.` never match.
_EMBEDDED_SYMBOL = re.compile(
    r"[^A-Za-z0-9_$.]"
    r"(?=[a-z0-9$]*+[A-Z_.:])"  # Skip ordinary lowercase words.
    r"([A-Za-z_$][A-Za-z0-9_$]+(?:(?:\.|::)[A-Za-z_$][A-Za-z0-9_$]+)*)"
)
_HAS_CAMEL = re.compile(r"[a-z][A-Z]")
_HAS_LETTER = re.compile(r"[A-Za-z]")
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
    if not q.isascii() or " " in q:
        return None
    return q if _IDENTIFIER_PATH.match(q) else None


def _is_standalone(token: str) -> bool:
    if len(token) < 3:
        return False
    if "_" in token:
        return bool(_HAS_LETTER.search(token))
    return len(token) >= 4 and bool(_HAS_CAMEL.search(token))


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

    # Match whole paths before considering standalone names. Separate ordered
    # dicts keep first occurrences and put all paths before standalone names.
    dotted = {}
    standalone = {}
    # Supply the leading delimiter so the regex can scan for boundaries
    # with a single character class, including at the start of the query.
    for token in _EMBEDDED_SYMBOL.findall(" " + query):
        raw = token.replace("::", ".")
        if "." not in raw:
            if _is_standalone(raw):
                standalone[raw] = None
            continue
        if not raw[0].isupper():
            base, _, ext = raw.partition(".")
            if base.islower() and ext.lower() in _FILE_EXTENSIONS:
                # A lowercase filename can still contain a snake_case name.
                if _is_standalone(base):
                    standalone[base] = None
                if "::" in token and _is_standalone(ext):
                    standalone[ext] = None
                continue
        dotted[raw] = None
    return [*dotted, *standalone]


def definition_boost(
    symbol: str | Sequence[str] | None,
    payload: dict,
) -> float:
    """Score multiplier for one candidate (1.0 means no change)."""
    if not symbol:
        return 1.0
    meta = payload.get("metadata") or {}
    qualname = meta.get("qualname")
    if not qualname:
        return 1.0
    if isinstance(symbol, str):
        if qualname == symbol:
            return EXACT_QUALNAME
        if "." in symbol:
            return QUALNAME_TAIL if qualname.endswith("." + symbol) else 1.0
        return SIMPLE_NAME if meta.get("symbol") == symbol else 1.0

    # Test matches in descending boost order. Only suffixes that still
    # contain a dot are eligible for the qualified-name boost.
    if qualname in symbol:
        return EXACT_QUALNAME
    if qualname.count(".") >= 2:
        for s in symbol:
            if s and "." in s and s in qualname and qualname.endswith("." + s):
                return QUALNAME_TAIL
    name = meta.get("symbol")
    return SIMPLE_NAME if name and "." not in name and name in symbol else 1.0


def _definition_order(r):
    return (
        "rerank" not in (getattr(r, "matched_by", None) or ()),
        -float(getattr(r, "score", 0.0) or 0.0),
        -float(getattr(r, "similarity_pct", 0.0) or 0.0),
    )


def pin_definitions(selected: list, pool: list, symbol: str | None, top_k: int) -> list:
    """Put candidates that define the queried symbol first, keeping the rest in order.

    `pool` is everything the retrievers returned before top_k selection, so a
    definition the reranker or diversity selection left out is not lost. Each
    item needs a `metadata` dict and a `chunk_id`.
    """
    if top_k is not None and top_k <= 0:
        return []
    if not symbol:
        return selected
    single = isinstance(symbol, str)
    suffix = "." + symbol if single and "." in symbol else None
    # Boost is the primary sort key. Keep pool order within each group so
    # stable sorting resolves ties without comparing the candidates.
    exact = []
    tails = []
    simple = []
    for r in pool:
        meta = r.metadata
        if single:
            qualname = meta and meta.get("qualname")
            if not qualname:
                continue
            if qualname == symbol:
                exact.append(r)
            elif suffix:
                if suffix in qualname and qualname.endswith(suffix):
                    tails.append(r)
            elif meta.get("symbol") == symbol:
                simple.append(r)
        else:
            boost = definition_boost(symbol, {"metadata": meta})
            if boost == EXACT_QUALNAME:
                exact.append(r)
            elif boost == QUALNAME_TAIL:
                tails.append(r)
            elif boost == SIMPLE_NAME:
                simple.append(r)

    if not (exact or tails or simple):
        return selected
    defs = []
    for group in (exact, tails, simple):
        if group:
            group.sort(key=_definition_order)
            defs.extend(group)
            if top_k is not None and 0 <= top_k <= len(defs):
                return defs[:top_k]
    ids = {r.chunk_id for r in defs}
    return (defs + [r for r in selected if r.chunk_id not in ids])[:top_k]
