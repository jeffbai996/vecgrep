"""Read-only MCP tool execution, serialization, and auto-rerank/budget policy."""
from __future__ import annotations

import contextvars
import json
import sys
from typing import Any

from ..backend.mutation import LockTimeout
from ..backend.privacy import private_audience as _private_audience
from ..backend.write.temp import time_left as _time_left
from .search_policy import (
    DEFAULT_RESPONSE_TOKEN_CEILING as _DEFAULT_RESPONSE_TOKEN_CEILING,
)
from .search_policy import bounded_payload as _bounded_payload
from .search_policy import lookup_evidence_status as _lookup_evidence_status
from .search_policy import resolve_search as _resolve_search


def _server_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    return getattr(mod, name, default) if mod is not None else default


def _get_svc() -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    if mod is None:
        from . import server as mod
    return mod._svc()


BATCH_READ_TOOLS: tuple[str, ...] = (
    "browse",
    "compare",
    "get_chunk",
    "get_corpus",
    "get_source",
    "incident",
    "list_aliases",
    "list_corpora",
    "related",
    "search",
    "stats",
    "summarize_corpus",
    "timeline",
)

_BATCH_READ_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "calls": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(BATCH_READ_TOOLS)},
                    "arguments": {"type": "object", "additionalProperties": True},
                },
                "required": ["tool"],
                "additionalProperties": False,
            },
            "description": (
                "1 to 10 read-only tool calls executed in order. Each item has "
                "'tool' (one of list_corpora, search, get_chunk, browse, "
                "get_source, get_corpus, timeline, incident, related, compare, "
                "stats, summarize_corpus, list_aliases) and optional 'arguments'."
            ),
        },
    },
    "required": ["calls"],
    "additionalProperties": False,
}


def _result_payload(r) -> dict:
    payload = {
        "similarity_pct": round(r.similarity_pct, 1),  # compat alias
        "relevance_pct": round(r.relevance_pct, 1),
        "relevance_label": r.relevance_label,
        "source_label": r.source_label,
        "corpus": r.corpus,
        "source_id": r.source_id,
        "matched_by": r.matched_by,
        "chunk": r.chunk,
        "chunk_id": r.chunk_id,
        "doc_timestamp": r.doc_timestamp,
        "anchor": r.anchor,
        "line_start": r.line_start,
        "line_end": r.line_end,
        "context_before": r.context_before,
        "context_after": r.context_after,
        # Raw retriever scores for downstream re-calibration.
        "scores": r.explain or {},
    }
    # Only temp docs carry an expiry; everything else keeps the old shape.
    left = _time_left(r.metadata or {})
    if left is not None:
        payload["expires_in"] = left
        if r.metadata.get("until"):
            payload["until"] = r.metadata["until"]
    return payload


# Corpora at or above this many points get cross-encoder rerank by default.
# Below it the candidate pool is small enough that RRF already ranks well and
# the extra latency buys nothing. See the module docstring on _run_search.
RERANK_AUTO_MIN_POINTS = 10_000


def _corpus_chunk_counts(svc, corpus: str | None = None) -> dict[str, int]:
    """name -> chunk_count for every corpus, from whichever shape svc returns.

    list_corpora() yields Corpus objects locally and dicts through the API
    mirror. chunk_count is the field that actually exists — `points`/`chunks`
    do not, and guessing them would make every size gate silently read zero.
    Pass include_sources=False so MCP searches never clone the 4.7 MB sources
    and source_hashes dictionaries.
    """
    out: dict[str, int] = {}
    if corpus and hasattr(svc, "registry"):
        try:
            c = svc.registry.get(corpus, include_sources=False)
            cn = getattr(c, "name", None)
            n = getattr(c, "chunk_count", None)
            if cn:
                out[str(cn)] = int(n or 0)
            return out
        except Exception:  # noqa: BLE001, S110
            pass
    if hasattr(svc, "registry"):
        try:
            corpora = svc.registry.list(include_sources=False)
        except TypeError:
            corpora = svc.registry.list()
    elif hasattr(svc, "list_corpora"):
        corpora = svc.list_corpora()
    else:
        corpora = []

    for c in corpora:
        if isinstance(c, dict):
            cn, n = c.get("name"), c.get("chunk_count")
        else:
            cn, n = getattr(c, "name", None), getattr(c, "chunk_count", None)
        if cn:
            out[str(cn)] = int(n or 0)
    return out


def _fanout_chunk_count(svc, args: dict, counts: list[int] | dict[str, int] | None = None) -> int:
    """Total chunks an unscoped/multi-corpus search will actually fan out over.

    Mirrors service.search_with_diagnostics's scope resolution: an explicit
    `corpora` list is searched as given, and an omitted scope resolves to
    _searchable_corpora() — the registry minus cross_corpus_exclude and
    unscoped_exclude, so a corpus the fan-out skips never inflates the estimate. Falls back to list_corpora()
    for service objects that predate the helper (and for the API dict mirror).
    """
    names = args.get("corpora")
    if counts is None and not names:
        searchable = getattr(svc, "_searchable_corpora", None)
        if callable(searchable):
            corpora = searchable()
            if isinstance(corpora, (list, tuple)) and all(
                ("chunk_count" in c) if isinstance(c, dict) else hasattr(c, "chunk_count")
                for c in corpora
            ):
                return sum(
                    int((c.get("chunk_count") if isinstance(c, dict) else c.chunk_count) or 0)
                    for c in corpora
                )
    if counts is None:
        counts = _server_attr("_corpus_chunk_counts", _corpus_chunk_counts)(svc)
    if isinstance(counts, dict):
        if names:
            return sum(counts.get(str(n), 0) for n in names)
        searchable = getattr(svc, "_searchable_corpora", None)
        if callable(searchable):
            corpora = searchable()
            if isinstance(corpora, (list, tuple)):
                total = 0
                for c in corpora:
                    name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
                    if name:
                        total += counts.get(str(name), 0)
                return total
        return sum(counts.values())
    if isinstance(counts, (list, tuple)):
        return sum(counts)
    return 0


def _should_rerank(
    svc, args: dict, counts: dict[str, int] | None = None
) -> bool:
    """Explicit `rerank` in the call always wins; otherwise decide on size.

    Scoped to one corpus, size that corpus. Unscoped (the default
    call) or given a `corpora` list, size the SUM over the corpora the fan-out
    will search: service.search_with_diagnostics merges every corpus into one
    candidate list and only then filters, dedups and reranks, so a cross-corpus
    rerank is a single cross-encoder pass over the fused top-50 — the same unit
    of work the single-corpus rule was priced against, not one pass per corpus.
    The old rule skipped it here ("don't pay it blind"), which left the highest
    -traffic call path unreranked and therefore uncalibrated: the eval measured
    unreranked hybrid returning a confident top hit for 92% of negatives vs 4%
    with the reranker on.

    An explicit empty `corpora` list is a caller error the service raises on;
    it is not "search everything", so it must not opt into rerank here.

    Never raises: if corpus sizes can't be read for any reason, fall back to
    the old default (off) rather than failing the search.
    """
    explicit = args.get("rerank")
    if explicit is not None:
        return bool(explicit)
    try:
        if args.get("corpora") == []:
            return False
        min_points = _server_attr("RERANK_AUTO_MIN_POINTS", RERANK_AUTO_MIN_POINTS)
        name = args.get("corpus")
        if not name:
            return _server_attr("_fanout_chunk_count", _fanout_chunk_count)(svc, args, counts=counts) >= min_points
        resolved = (
            counts
            if counts is not None
            else _server_attr("_corpus_chunk_counts", _corpus_chunk_counts)(svc, name)
        )
        return resolved.get(name, 0) >= min_points
    except Exception:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return False


def _should_budget(
    svc, args: dict, counts: dict[str, int] | None = None
) -> bool:
    """Breadth mode by default on large corpora; explicit `budget` wins.

    Same size rule as rerank, for the same reason: on a small corpus the
    candidate pool IS the haystack, so a stub tail adds nothing. On a big one
    the head fills with near-duplicates and the tail is where the distinct
    sources are.

    Deliberately NOT extended to unscoped/multi-corpus search the way rerank
    was. Rerank only reorders a result list the caller already receives; budget
    changes the response SHAPE (full hits plus a `stubs` tail), so auto-firing
    it on every unscoped call would silently rewrite what every existing
    consumer parses. Same arithmetic, very different blast radius — an unscoped
    caller who wants breadth passes `budget=true`.

    Never raises — an unreadable corpus size falls back to the old default
    (off) rather than failing the search.
    """
    explicit = args.get("budget")
    if explicit is not None:
        return bool(explicit)
    try:
        name = args.get("corpus")
        if not name:
            return False
        min_points = _server_attr("RERANK_AUTO_MIN_POINTS", RERANK_AUTO_MIN_POINTS)
        resolved = (
            counts
            if counts is not None
            else _server_attr("_corpus_chunk_counts", _corpus_chunk_counts)(svc, name)
        )
        return resolved.get(name, 0) >= min_points
    except Exception:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return False


def _vector_status(mode: str, warnings: list[Any]) -> str:
    if mode == "bm25":
        return "skipped"
    if any(getattr(w, "code", None) == "vector_unavailable" for w in warnings):
        return "unavailable"
    return "ok"


def _build_search_info(
    *,
    args: dict[str, Any],
    common: dict[str, Any],
    results: list[Any],
    vector_status: str,
    diag: dict[str, Any],
    ignored_parameters: list[str],
) -> dict[str, Any]:
    is_priv = _private_audience()
    info: dict[str, Any] = {
        "profile": args.get("profile"),
        "mode": common["mode"],
        "audience": "private" if is_priv else "shared",
        "vector_status": vector_status,
        "ignored_parameters": ignored_parameters,
        "rerank_requested": common["rerank"],
        "reranked_results": sum("rerank" in r.matched_by for r in results),
        "scope": {
            "corpus": common["corpus_name"],
            "corpora": common["corpus_names"],
            "filters": common["filters"],
        },
    }
    # Exclusion counts and below-floor flags are returned only to private
    # callers so shared audiences cannot use them as an existence oracle for
    # quarantined or retired documents.
    if is_priv:
        for key in ("retired_excluded", "expired_excluded", "vector_below_floor_only"):
            if key in diag:
                info[key] = diag[key]
    return info


def _run_search(args: dict) -> str:
    explicit_top_k = args.get("top_k") is not None
    args = _resolve_search(args)
    svc = _get_svc()
    counts: dict[str, int] | None = None
    corpus_arg = args.get("corpus")
    corpora_arg = args.get("corpora")
    need_rerank_auto = args.get("rerank") is None and corpora_arg != []
    need_budget_auto = args.get("budget") is None and bool(corpus_arg)
    if need_budget_auto or (need_rerank_auto and (corpus_arg or corpora_arg)):
        try:
            counts = _server_attr("_corpus_chunk_counts", _corpus_chunk_counts)(svc, corpus_arg)
        except Exception:  # noqa: BLE001 -- fallback inside _should_* handles missing counts
            counts = None
    common = {
        'corpus_name': args.get("corpus"),
        'corpus_names': args.get("corpora"),
        'mode': args.get("mode", "hybrid"),
        'rerank': _server_attr('_should_rerank', _should_rerank)(svc, args, counts=counts),
        'filters': args.get("filters") or None,
        # Superseded versions are hidden by default (a stale revision is not
        # current truth). Reading history is the one legitimate reason to want
        # them, and it was the only search flag the MCP layer never exposed.
        'include_superseded': bool(args.get("include_superseded") or False),
        # Bots use the raw retriever breakdown to interpret a blended display
        # score. It is assembled from scores already in hand; no extra search.
        'explain': True,
    }
    if _server_attr('_should_budget', _should_budget)(svc, args, counts=counts):
        # Breadth mode: full head + one-line stub tail under a token ceiling.
        # Stubs carry chunk_id — expand any of them with the get_chunk tool.
        if hasattr(svc, "search_budgeted_outcome"):
            full, stubs, outcome = svc.search_budgeted_outcome(
                args["query"],
                full_k=int(args.get("full_k") or 8),
                token_ceiling=int(args.get("token_ceiling") or 4000),
                **common,
            )
            warnings = outcome.warnings
            diag = getattr(outcome, "diagnostics", None) or {}
        else:
            full, stubs, warnings = svc.search_budgeted_with_diagnostics(
                args["query"],
                full_k=int(args.get("full_k") or 8),
                token_ceiling=int(args.get("token_ceiling") or 4000),
                **common,
            )
            diag = {}
        payload = {
            "full": [_server_attr("_result_payload", _result_payload)(r) for r in full],
            "stubs": [
                {
                    "chunk_id": s.chunk_id,
                    "corpus": s.corpus,
                    "source_id": s.source_id,
                    "doc_timestamp": s.doc_timestamp,
                    "snippet": s.snippet,
                    "similarity_pct": round(s.similarity_pct, 1),
                    "relevance_pct": round(s.relevance_pct, 1),
                    "relevance_label": s.relevance_label,
                    "matched_by": list(s.matched_by),
                    "scores": s.scores,
                }
                for s in stubs
            ],
            "warnings": [
                {"corpus": w.corpus, "code": w.code, "message": w.message}
                for w in warnings
            ],
        }
        if args.get("profile") == "lookup":
            payload["evidence_status"] = _lookup_evidence_status(payload["full"] + payload["stubs"])
        info = _server_attr("_build_search_info", _build_search_info)(
            args=args,
            common=common,
            results=[*full, *stubs],
            vector_status=diag.get("vector_status") or _server_attr("_vector_status", _vector_status)(common["mode"], warnings),
            diag=diag,
            ignored_parameters=["top_k"] if explicit_top_k else [],
        )
        return _bounded_payload(
            payload, args.get("response_token_ceiling", _DEFAULT_RESPONSE_TOKEN_CEILING), info,
        )
    outcome = svc.search_with_diagnostics(
        args["query"], top_k=args.get("top_k"), **common
    )
    diag = getattr(outcome, "diagnostics", None) or {}
    hits = [_server_attr("_result_payload", _result_payload)(r) for r in outcome.results]
    info = _server_attr("_build_search_info", _build_search_info)(
        args=args,
        common=common,
        results=outcome.results,
        vector_status=diag.get("vector_status") or _server_attr("_vector_status", _vector_status)(common["mode"], outcome.warnings),
        diag=diag,
        ignored_parameters=[],
    )
    payload = {
        "hits": hits,
        "stubs": [],
        "warnings": [
            {"corpus": w.corpus, "code": w.code, "message": w.message}
            for w in outcome.warnings
        ],
    }
    if args.get("profile") == "lookup":
        payload["evidence_status"] = _lookup_evidence_status(hits)
    if args.get("response_token_ceiling") is not None:
        return _bounded_payload(payload, args["response_token_ceiling"], info)
    payload["search_info"] = {
        **info,
        "available_results": len(hits),
        "returned_results": len(hits),
        "truncated": False,
    }
    return json.dumps(payload, indent=2)


def _run_get_chunk(
    corpus: str, chunk_id: str, window: int = 400, *, include_retired: bool = False,
) -> str:
    """Expand a chunk (typically from a budget-search stub) to its full
    context window. window: chars each side, -1 = whole source."""
    svc = _get_svc()
    win = (
        svc.get_chunk_window(corpus, chunk_id, window, include_retired=True)
        if include_retired
        else svc.get_chunk_window(corpus, chunk_id, window)
    )
    if win is None:
        return json.dumps({"error": f"chunk not found: {corpus}/{chunk_id}"})
    return json.dumps(win, indent=2)


def _run_timeline(args: dict) -> str:
    """'What happened?' mode — contiguous chronological slices grouped by
    source file, transcript slices parsed into speaker/time/text events."""
    svc = _get_svc()
    groups = svc.timeline(
        args["query"],
        args.get("corpus"),
        top_k=int(args.get("top_k") or 10),
        max_groups=int(args.get("max_groups") or 4),
        mode=args.get("mode", "hybrid"),
        filters=args.get("filters") or None,
    )
    return json.dumps(groups, indent=2, ensure_ascii=False)


def _run_incident(args: dict) -> str:
    """Structured incident answer assembled from search + timeline."""
    svc = _get_svc()
    inc = svc.incident(
        args["query"],
        args.get("corpus"),
        mode=args.get("mode", "hybrid"),
        filters=args.get("filters") or None,
    )
    if inc is None:
        return json.dumps({"error": "nothing found for that query"})
    return json.dumps(inc, indent=2, ensure_ascii=False)


def _run_browse(args: dict) -> str:
    """Location-first reading: full event sequence for channel/date/path —
    no query, no ranking. At least one selector required."""
    svc = _get_svc()
    try:
        browse_kw: dict[str, Any] = {
            "channel": args.get("channel"),
            "date": args.get("date"),
            "source_path": args.get("source_path"),
            "since": args.get("since"),
            "until": args.get("until"),
            "tail": args.get("tail"),
        }
        if args.get("include_retired"):
            browse_kw["include_retired"] = True
        groups = svc.browse(args["corpus"], **browse_kw)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    return json.dumps(groups, indent=2, ensure_ascii=False)


def _run_get_source(
    corpus: str, source_id: str, *, include_retired: bool = False,
) -> str:
    """Whole source document by source_id (text + parsed events)."""
    svc = _get_svc()
    doc = (
        svc.get_source(corpus, source_id, include_retired=True)
        if include_retired
        else svc.get_source(corpus, source_id)
    )
    if doc is None:
        return json.dumps({"error": f"source not indexed: {source_id}"})
    return json.dumps(doc, indent=2, ensure_ascii=False)


def _run_related(args: dict) -> str:
    """Nearest neighbours of an existing chunk (query-by-example)."""
    svc = _get_svc()
    try:
        results = svc.related(
            args["chunk_id"], args["corpus"], top_k=int(args.get("top_k") or 8)
        )
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})
    return json.dumps(
        [_server_attr("_result_payload", _result_payload)(r) for r in results], indent=2, ensure_ascii=False
    )


def _run_compare(args: dict) -> str:
    """Temporal diff: one query, two time windows, source-level delta."""
    svc = _get_svc()
    try:
        out = svc.compare(
            args["query"],
            args["corpus"],
            a_after=args.get("a_after"),
            a_before=args.get("a_before"),
            b_after=args.get("b_after"),
            b_before=args.get("b_before"),
            top_k=int(args.get("top_k") or 8),
        )
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})
    payload_fn = _server_attr("_result_payload", _result_payload)
    out["a"]["results"] = [payload_fn(r) for r in out["a"]["results"]]
    out["b"]["results"] = [payload_fn(r) for r in out["b"]["results"]]
    return json.dumps(out, indent=2, ensure_ascii=False)


def _run_stats(args: dict) -> str:
    """Corpus health snapshot: counts, date coverage, gaps, source sizes."""
    svc = _get_svc()
    try:
        return json.dumps(svc.corpus_stats(args["corpus"]), indent=2,
                          ensure_ascii=False)
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})


def _run_summarize(args: dict) -> str:
    """Boot-context rollup: speakers, span, sources, sampled chunks."""
    svc = _get_svc()
    try:
        return json.dumps(
            svc.summarize_corpus(
                args["corpus"],
                after=args.get("after"),
                before=args.get("before"),
                sample=int(args.get("sample") or 40),
            ),
            indent=2, ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})


def _run_list_aliases() -> str:
    """Read-only view of the active alias-expansion map."""
    from ..backend.aliases import describe_aliases

    return json.dumps(describe_aliases(), indent=2, ensure_ascii=False)


def _run_list_corpora(include_hidden: bool = False) -> str:
    svc = _get_svc()
    corpora = [
        {
            "name": c.name,
            "embed_backend": c.embed_backend,
            "embed_model": c.embed_model,
            "doc_count": c.doc_count,
            "chunk_count": c.chunk_count,
            "chunker": c.chunker,
            "description": getattr(c, "description", ""),
            "use_for": getattr(c, "use_for", []),
            "avoid_for": getattr(c, "avoid_for", []),
            # False means a search that omits `corpus` skips it: name it.
            "in_default_search": _server_attr("_in_default_search", _in_default_search)(svc, c.name),
        }
        for c in getattr(svc, "corpus_summaries", svc.list_corpora)()
        if include_hidden or not svc.is_hidden_corpus(c.name)
    ]
    return json.dumps(corpora, indent=2)


def _in_default_search(svc, name: str) -> bool:
    check = getattr(svc, "in_default_search", None)
    if callable(check):
        return bool(check(name))
    return not svc.is_hidden_corpus(name)


def _run_get_corpus(name: str) -> str:
    svc = _get_svc()
    if hasattr(svc, "discovery_corpus"):
        from ..backend.store.corpora import CorpusError
        try:
            corpora = [svc.discovery_corpus(name)]
        except CorpusError:
            corpora = []
    else:
        corpora = svc.list_corpora()
    for c in corpora:
        if c.name == name:
            detail = {
                "name": c.name,
                "embed_backend": c.embed_backend,
                "embed_model": c.embed_model,
                "dim": c.dim,
                "chunker": c.chunker,
                "doc_count": c.doc_count,
                "chunk_count": c.chunk_count,
                "sources": c.sources,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "decay_half_life_days": c.decay_half_life_days,
                "rank_weight": getattr(c, "rank_weight", 1.0),
                "description": getattr(c, "description", ""),
                "use_for": getattr(c, "use_for", []),
                "avoid_for": getattr(c, "avoid_for", []),
                # What `filters` the caller can pass to search — surfaced so
                # filtering by actor/channel/date isn't a guessing game.
                "filterable": svc.filterable_fields(c.name)["filters"],
            }
            return json.dumps(detail, indent=2)
    return json.dumps({"error": f"corpus not found: {name}"})


def _dispatch_read_tool(name: str, args: dict[str, Any]) -> str:
    if name == "search":
        return _server_attr('_run_search', _run_search)(args)
    if name == "timeline":
        return _server_attr('_run_timeline', _run_timeline)(args)
    if name == "incident":
        return _server_attr('_run_incident', _run_incident)(args)
    if name == "get_chunk":
        return _server_attr('_run_get_chunk', _run_get_chunk)(
            args.get("corpus", ""),
            args.get("chunk_id", ""),
            int(args.get("window", 400)),
            include_retired=bool(args.get("include_retired") or False),
        )
    if name == "browse":
        return _server_attr('_run_browse', _run_browse)(args)
    if name == "get_source":
        return _server_attr('_run_get_source', _run_get_source)(
            args.get("corpus", ""),
            args.get("source_id", ""),
            include_retired=bool(args.get("include_retired") or False),
        )
    if name == "related":
        return _server_attr('_run_related', _run_related)(args)
    if name == "compare":
        return _server_attr('_run_compare', _run_compare)(args)
    if name == "stats":
        return _server_attr('_run_stats', _run_stats)(args)
    if name == "summarize_corpus":
        return _server_attr('_run_summarize', _run_summarize)(args)
    if name == "list_aliases":
        return _server_attr('_run_list_aliases', _run_list_aliases)()
    if name == "list_corpora":
        return _server_attr('_run_list_corpora', _run_list_corpora)(include_hidden=bool(args.get("include_hidden", False)))
    if name == "get_corpus":
        return _server_attr('_run_get_corpus', _run_get_corpus)(args.get("name", ""))
    raise ValueError(f"Unsupported batch_read tool: {name!r}")


def _run_batch_read(calls: list[dict[str, Any]] | Any) -> str:
    """Run up to 10 read-only vecgrep tools in one round-trip and return their results in order."""
    from ..backend.store.corpora import CorpusError

    if not isinstance(calls, list) or not (1 <= len(calls) <= 10):
        return json.dumps({
            "error": "batch_read 'calls' must be a list of 1 to 10 read-only tool calls."
        })
    allowed_tools = _server_attr("BATCH_READ_TOOLS", BATCH_READ_TOOLS)
    for idx, item in enumerate(calls):
        if not isinstance(item, dict):
            return json.dumps({"error": f"calls[{idx}] must be an object."})
        tool_name = item.get("tool")
        if tool_name not in allowed_tools:
            return json.dumps({
                "error": (
                    f"calls[{idx}].tool {tool_name!r} is not allowed in batch_read. "
                    f"Allowed read-only tools: {list(allowed_tools)}."
                )
            })
        raw_args = item.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return json.dumps({"error": f"calls[{idx}].arguments must be an object."})
    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        tool_name = item["tool"]
        raw_args = dict(item.get("arguments") or {})
        try:
            raw_text = _server_attr("_dispatch_read_tool", _dispatch_read_tool)(tool_name, raw_args)
        except (KeyError, TypeError, ValueError, LockTimeout, CorpusError) as exc:
            # One malformed sub-call must not abort the batch: record the error
            # for this entry and let the sibling calls still return results.
            return {"tool": tool_name, "result": {"error": str(exc)}}
        except Exception as exc:
            from ..backend.embed.base import EmbedBackendError
            from ..backend.store.qdrant_store import SearchBackendError

            if isinstance(exc, (EmbedBackendError, SearchBackendError)):
                return {
                    "tool": tool_name,
                    "result": {
                        "error": "Search dependency unavailable; retry the request.",
                        "code": "search_unavailable",
                    },
                }
            raise
        try:
            parsed: Any = json.loads(raw_text)
        except Exception:  # noqa: BLE001
            parsed = raw_text
        return {"tool": tool_name, "result": parsed}

    if len(calls) == 1:
        results = [_run_one(calls[0])]
    else:
        from concurrent.futures import ThreadPoolExecutor

        # ThreadPoolExecutor does not propagate ContextVars; copy a fresh
        # context per call so OAuth auth_context, privacy audience and
        # read-only flags stay intact across every concurrent sub-call.
        with ThreadPoolExecutor(max_workers=min(4, len(calls)), thread_name_prefix="vecgrep-batch") as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, _run_one, item)
                for item in calls
            ]
            results = [future.result() for future in futures]
    return json.dumps({"results": results}, indent=2, ensure_ascii=False)
