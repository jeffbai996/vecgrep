"""MCP server: expose vecgrep as a tool for Claude / Cursor / any MCP client.

Two transports share the same tool logic:

* stdio  — `vecgrep mcp` (default for desktop/CLI MCP clients)
* HTTP   — mounted at /mcp by `vecgrep serve` for remote MCP clients

The MCP SDK is gated behind the `vecgrep[mcp]` extra so the base install
stays slim. Imports stay lazy here on purpose: importing this module must
not require the extra to be installed (the CLI catches the RuntimeError
at the call site).

Tools:
    search          — semantic search across one or all corpora
    list_corpora    — list every persisted corpus and its stats
    get_corpus      — get details for one corpus by name

HTTP transport notes
--------------------
The HTTP path uses FastMCP with json_response=True + stateless_http=True.
This makes the server respond with plain JSON (not SSE) so remote clients
like claude.ai work correctly. Their initial probe sends only
"Accept: application/json"; the StreamableHTTPSessionManager-based
approach returned text/event-stream and the client got either a 406 or
a stalled connection.

    json_response=True    → respond with application/json, not SSE
    stateless_http=True   → no server-side session state; each request
                            is independent. Prevents stale session ID
                            bugs and avoids tying up resources when a
                            client disconnects without sending DELETE.
    dns rebinding off     → requests arrive through Tailscale Funnel with
                            a non-localhost Host header; the default
                            allowlist would reject them.
"""
from __future__ import annotations

import base64
import contextvars
import ipaddress
import json
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal
from urllib.parse import parse_qsl

from ..backend.auth.scopes import MCP_READ_ONLY as _MCP_READ_ONLY
from ..backend.mutation import LockTimeout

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

# --- MCP server icon (SEP-973) ------------------------------------------
# A lens over scattered points: nearest-neighbour search in a vector space.
# Teal #56d4bc, chosen to stay legible on both light and dark (this SDK
# revision has no per-theme icon field). Base64 into a data URI so no client
# has to fetch anything to draw it.
_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
    '<circle cx="5" cy="6" r="1.8" fill="#56d4bc" opacity=".55"/>'
    '<circle cx="12" cy="4" r="1.8" fill="#56d4bc" opacity=".55"/>'
    '<circle cx="6" cy="15" r="1.8" fill="#56d4bc" opacity=".55"/>'
    '<circle cx="19" cy="9" r="1.8" fill="#56d4bc" opacity=".55"/>'
    '<circle cx="13" cy="13" r="4" fill="none" stroke="#56d4bc" '
    'stroke-width="2"/>'
    '<path d="M16 16l4 4" stroke="#56d4bc" stroke-width="2" '
    'stroke-linecap="round"/>'
    '</svg>'
)


def _server_icons() -> list:
    """SEP-973 icons for the server's Implementation metadata.

    The mcp import stays inside the function on purpose: importing this module
    must not require the optional `vecgrep[mcp]` extra (see module docstring).
    """
    from mcp.types import Icon
    return [Icon(
        src="data:image/svg+xml;base64,"
            + base64.b64encode(_ICON_SVG.encode()).decode(),
        mimeType="image/svg+xml",
        sizes=["any"],
    )]

from ..backend.config import get_settings as _get_settings
from ..backend.service import VecgrepService
from ..backend.write.temp import time_left as _time_left
from .search_policy import (
    DEFAULT_RESPONSE_TOKEN_CEILING as _DEFAULT_RESPONSE_TOKEN_CEILING,
    bounded_payload as _bounded_payload,
    lookup_evidence_status as _lookup_evidence_status,
    resolve_search as _resolve_search,
)


def _require_mcp() -> None:
    """Check that the mcp SDK is installed. Raises RuntimeError with an
    actionable message when the optional extra is missing.
    """
    try:
        import mcp  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "MCP server requires the 'mcp' extra. "
            "Install with `pip install vecgrep[mcp]`."
        ) from e


def _tool_annotations(name: str) -> Any:
    from mcp.types import ToolAnnotations

    writes = {"write", "edit", "write_temp", "renew_temp", "retire", "unretire",
              "propose_write", "propose_edit", "propose_delete", "propose_merge"}
    # These tools query registered corpora; source URLs are evidence metadata,
    # not arbitrary destinations fetched or acted on during the tool call.
    # Keep unknown tools conservative until their interaction scope is reviewed.
    closed_world_reads = {
        "search", "timeline", "incident", "browse", "get_chunk", "get_source",
        "list_aliases", "list_corpora", "get_corpus", "related", "compare",
        "stats", "summarize_corpus", "batch_read",
    }
    return ToolAnnotations(
        readOnlyHint=name not in writes,
        destructiveHint=name == "edit",
        idempotentHint=name not in writes,
        openWorldHint=name not in closed_world_reads,
    )


# ---------------------------------------------------------------------------
# Shared tool logic — called by both the stdio and HTTP handlers.
# ---------------------------------------------------------------------------

# One service per settings generation. Tool calls used to build a fresh
# VecgrepService each (registry read + store handles + cache handle per
# call); the REST routes already kept a singleton. Keyed on the Settings
# object identity so a config reload (tests, env change) rebuilds cleanly.
_SVC: tuple[int, VecgrepService] | None = None


def _close_svc(svc: VecgrepService) -> None:
    """Best-effort flush and close of a service's handles — matters for embedded
    qdrant (holds a dir lock + noisy destructor at interpreter shutdown)."""
    close_fn = getattr(svc, "close", None)
    if callable(close_fn):
        try:
            close_fn()
            return
        except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
            pass
    if hasattr(svc, "flush_embed_cache"):
        try:
            svc.flush_embed_cache()
        except Exception:  # noqa: BLE001, S110 -- Best-effort flush on teardown.
            pass
    for closer in (
        lambda: svc.store.client.close(),
        lambda: svc.bm25.close_all(),
        lambda: svc.explorer_store.close(),
    ):
        try:
            closer()
        except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
            pass


def _svc() -> VecgrepService:
    global _SVC
    from ..backend.api import routes as _routes

    settings = _get_settings()
    key = id(settings)
    if (
        _SVC is None
        or _SVC[0] != key
        or (
            _routes._SERVICE is not None
            and _routes._SERVICE.settings is settings
            and _SVC[1] is not _routes._SERVICE
        )
    ):
        if _SVC is not None and (_routes._SERVICE is None or _SVC[1] is not _routes._SERVICE):
            _close_svc(_SVC[1])  # settings changed — release the old handles
        if _routes._SERVICE is not None and _routes._SERVICE.settings is settings:
            service = _routes._SERVICE
        else:
            service = VecgrepService()
        _SVC = (key, service)
    return _SVC[1]


def _reset_service_cache() -> None:
    global _SVC
    if _SVC is not None:
        from ..backend.api import routes as _routes

        if _routes._SERVICE is None or _SVC[1] is not _routes._SERVICE:
            _close_svc(_SVC[1])
    _SVC = None


def shutdown_service_if_started() -> None:
    """Flush and close the cached MCP service without constructing one."""
    _reset_service_cache()


def _require_remote_scope(required: str) -> str | None:
    """Enforce a tool-specific OAuth scope without changing trusted stdio MCP.

    The SDK's HTTP middleware authenticates the request and places its access
    token in a context variable. Local stdio calls have no token and retain the
    existing machine-local trust model.
    """
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:  # optional MCP dependency / stdio-only installation
        return None
    token = get_access_token()
    if token is not None and required not in token.scopes:
        return json.dumps({
            "error": f"OAuth token requires the {required!r} scope for this tool."
        })
    return None


def _private_oauth_caller() -> bool:
    """True when this MCP request carries a token for one of the owner's own
    OAuth clients. VECGREP_PRIVATE_OAUTH_CLIENTS lists client ids, or
    `redirect:<host>` for every client whose redirect URIs all point at that
    host, so a connector that registers again keeps its audience. Anything
    else is a shared audience, except a direct loopback request that carries
    `X-Vecgrep-Audience: private` (see `_claims_private_audience`)."""
    allowed = [a.strip() for a in _os.environ.get("VECGREP_PRIVATE_OAUTH_CLIENTS", "").split(",")
               if a.strip()]
    if not allowed:
        return False
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:
        return False
    token = get_access_token()
    if token is None:
        return False
    if token.client_id in allowed:
        return True
    hosts = {a[len("redirect:"):].lower() for a in allowed if a.startswith("redirect:")}
    if not hosts or _PROVIDER is None:
        return False
    client = _PROVIDER.store.get_client(token.client_id)
    uris = [str(u) for u in (getattr(client, "redirect_uris", None) or [])]
    from urllib.parse import urlparse
    return bool(uris) and all((urlparse(u).hostname or "").lower() in hosts for u in uris)


from ..backend.privacy import private_audience as _private_audience
from ..backend.privacy import (
    register_audience_resolver as _register_audience_resolver,
)

_register_audience_resolver(_private_oauth_caller)


import atexit as _atexit

_atexit.register(lambda: _reset_service_cache())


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
        counts = _corpus_chunk_counts(svc)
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
    elif isinstance(counts, (list, tuple)):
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
        name = args.get("corpus")
        if not name:
            return _fanout_chunk_count(svc, args, counts=counts) >= RERANK_AUTO_MIN_POINTS
        resolved = counts if counts is not None else _corpus_chunk_counts(svc, name)
        return resolved.get(name, 0) >= RERANK_AUTO_MIN_POINTS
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
        resolved = counts if counts is not None else _corpus_chunk_counts(svc, name)
        return resolved.get(name, 0) >= RERANK_AUTO_MIN_POINTS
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
    svc = _svc()
    counts: dict[str, int] | None = None
    corpus_arg = args.get("corpus")
    corpora_arg = args.get("corpora")
    need_rerank_auto = args.get("rerank") is None and corpora_arg != []
    need_budget_auto = args.get("budget") is None and bool(corpus_arg)
    if need_budget_auto or (need_rerank_auto and (corpus_arg or corpora_arg)):
        try:
            counts = _corpus_chunk_counts(svc, corpus_arg)
        except Exception:  # noqa: BLE001 -- fallback inside _should_* handles missing counts
            counts = None
    common = {
        'corpus_name': args.get("corpus"),
        'corpus_names': args.get("corpora"),
        'mode': args.get("mode", "hybrid"),
        'rerank': _should_rerank(svc, args, counts=counts),
        'filters': args.get("filters") or None,
        # Superseded versions are hidden by default (a stale revision is not
        # current truth). Reading history is the one legitimate reason to want
        # them, and it was the only search flag the MCP layer never exposed.
        'include_superseded': bool(args.get("include_superseded") or False),
        # Bots use the raw retriever breakdown to interpret a blended display
        # score. It is assembled from scores already in hand; no extra search.
        'explain': True,
    }
    if _should_budget(svc, args, counts=counts):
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
            "full": [_result_payload(r) for r in full],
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
        info = _build_search_info(
            args=args,
            common=common,
            results=[*full, *stubs],
            vector_status=diag.get("vector_status") or _vector_status(common["mode"], warnings),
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
    hits = [_result_payload(r) for r in outcome.results]
    info = _build_search_info(
        args=args,
        common=common,
        results=outcome.results,
        vector_status=diag.get("vector_status") or _vector_status(common["mode"], outcome.warnings),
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
    svc = _svc()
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
    svc = _svc()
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
    svc = _svc()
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
    svc = _svc()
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
    svc = _svc()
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
    svc = _svc()
    try:
        results = svc.related(
            args["chunk_id"], args["corpus"], top_k=int(args.get("top_k") or 8)
        )
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})
    return json.dumps(
        [_result_payload(r) for r in results], indent=2, ensure_ascii=False
    )


def _run_compare(args: dict) -> str:
    """Temporal diff: one query, two time windows, source-level delta."""
    svc = _svc()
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
    out["a"]["results"] = [_result_payload(r) for r in out["a"]["results"]]
    out["b"]["results"] = [_result_payload(r) for r in out["b"]["results"]]
    return json.dumps(out, indent=2, ensure_ascii=False)


def _run_stats(args: dict) -> str:
    """Corpus health snapshot: counts, date coverage, gaps, source sizes."""
    svc = _svc()
    try:
        return json.dumps(svc.corpus_stats(args["corpus"]), indent=2,
                          ensure_ascii=False)
    except Exception as e:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
        return json.dumps({"error": str(e)})


def _run_summarize(args: dict) -> str:
    """Boot-context rollup: speakers, span, sources, sampled chunks."""
    svc = _svc()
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
    svc = _svc()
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
            "in_default_search": _in_default_search(svc, c.name),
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
    svc = _svc()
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
        return _run_search(args)
    if name == "timeline":
        return _run_timeline(args)
    if name == "incident":
        return _run_incident(args)
    if name == "get_chunk":
        return _run_get_chunk(
            args.get("corpus", ""),
            args.get("chunk_id", ""),
            int(args.get("window", 400)),
            include_retired=bool(args.get("include_retired") or False),
        )
    if name == "browse":
        return _run_browse(args)
    if name == "get_source":
        return _run_get_source(
            args.get("corpus", ""),
            args.get("source_id", ""),
            include_retired=bool(args.get("include_retired") or False),
        )
    if name == "related":
        return _run_related(args)
    if name == "compare":
        return _run_compare(args)
    if name == "stats":
        return _run_stats(args)
    if name == "summarize_corpus":
        return _run_summarize(args)
    if name == "list_aliases":
        return _run_list_aliases()
    if name == "list_corpora":
        return _run_list_corpora(include_hidden=bool(args.get("include_hidden", False)))
    if name == "get_corpus":
        return _run_get_corpus(args.get("name", ""))
    raise ValueError(f"Unsupported batch_read tool: {name!r}")


def _run_batch_read(calls: list[dict[str, Any]] | Any) -> str:
    """Run up to 10 read-only vecgrep tools in one round-trip and return their results in order."""
    from ..backend.store.corpora import CorpusError

    if not isinstance(calls, list) or not (1 <= len(calls) <= 10):
        return json.dumps({
            "error": "batch_read 'calls' must be a list of 1 to 10 read-only tool calls."
        })
    for idx, item in enumerate(calls):
        if not isinstance(item, dict):
            return json.dumps({"error": f"calls[{idx}] must be an object."})
        tool_name = item.get("tool")
        if tool_name not in BATCH_READ_TOOLS:
            return json.dumps({
                "error": (
                    f"calls[{idx}].tool {tool_name!r} is not allowed in batch_read. "
                    f"Allowed read-only tools: {list(BATCH_READ_TOOLS)}."
                )
            })
        raw_args = item.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return json.dumps({"error": f"calls[{idx}].arguments must be an object."})
    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        tool_name = item["tool"]
        raw_args = dict(item.get("arguments") or {})
        try:
            raw_text = _dispatch_read_tool(tool_name, raw_args)
        except (KeyError, TypeError, ValueError, LockTimeout, CorpusError) as exc:
            # One malformed sub-call must not abort the batch: record the error
            # for this entry and let the sibling calls still return results.
            return {"tool": tool_name, "result": {"error": str(exc)}}
        except Exception as exc:  # noqa: BLE001 -- backend outages stay scoped to the failing sub-call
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


# Where an agent's proposals land when it doesn't name a corpus. A dedicated
# corpus for agent-contributed entries keeps them separate from human-authored
# and ingested corpora. Override with VECGREP_DEFAULT_PROPOSE_CORPUS.
import os as _os

DEFAULT_PROPOSE_CORPUS = _os.environ.get(
    "VECGREP_DEFAULT_PROPOSE_CORPUS", "claude-ai")


def _allowed_propose_corpora() -> set[str]:
    """The corpora an agent is permitted to propose into. DEFAULT-DENY: only the
    dedicated propose corpus is allowed unless the operator explicitly widens the
    set via VECGREP_PROPOSE_ALLOWED_CORPORA (comma-separated). This is the wall
    that keeps an agent -- or a prompt injection in the untrusted content it
    ingested -- from landing a proposal in a shared/human corpus that a confirm
    would then publish. The default corpus is always allowed."""
    raw = _os.environ.get("VECGREP_PROPOSE_ALLOWED_CORPORA", "").strip()
    allowed = {c.strip() for c in raw.split(",") if c.strip()}
    allowed.add(DEFAULT_PROPOSE_CORPUS)
    return allowed


# Cap on a single proposal's content. Without it an oversized blob is accepted,
# then OOMs/times-out the embed at confirm time AFTER the file is already on disk
# (a ghost entry). Reject it up front. Override with VECGREP_MAX_PROPOSAL_BYTES.
MAX_PROPOSAL_CONTENT_BYTES = int(
    _os.environ.get("VECGREP_MAX_PROPOSAL_BYTES", str(1_000_000)))

# How much of the rendered proposal to echo back for review. Long enough to see
# the whole of a normal entry (the old 500 cap hid the body of anything real).
PROPOSE_PREVIEW_CHARS = int(
    _os.environ.get("VECGREP_PROPOSE_PREVIEW_CHARS", str(4000)))


def _write_dir(corpus: str):
    from ..backend.config import get_settings
    return get_settings().home / "write" / corpus


def _corpus_doc_dir(corpus: str, doc_id: str | None = None):
    """Where THIS corpus's doc files physically live — for the propose
    existence/id checks. A native agent-write corpus (claude-ai, scratch) keeps
    its docs under the write dir. A MIRROR corpus's docs live wherever its
    sources were ingested from (e.g. a dump dir); resolve that from the registry
    so an edit/delete of an existing mirror doc validates against real files,
    not the empty write dir. Generic — derived from the corpus's own sources, no
    per-corpus hardcoding. Falls back to the write dir when there are no sources
    (a brand-new write-only corpus)."""
    from pathlib import Path
    wd = _write_dir(corpus)
    if doc_id and (wd / f"{doc_id}.md").is_file():
        return wd
    try:
        for c in _svc().list_corpora():
            if c.name == corpus and getattr(c, "sources", None):
                if doc_id:
                    for src in c.sources:
                        d = Path(src).parent
                        if d.is_dir() and (d / f"{doc_id}.md").is_file():
                            return d
                d = Path(c.sources[0]).parent
                if d.is_dir():
                    return d
    except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
        pass
    return wd


def _pending_store():
    from ..backend.config import get_settings
    from ..backend.write import confirm as _C
    return _C.ProposalStore(get_settings().home / "write" / "_pending")


def _doc_body(corpus: str, doc_id: str) -> str | None:
    """The current BODY (content minus frontmatter) of an existing doc, or None
    if it isn't on disk. Used by propose_edit's patch mode to str-replace the
    body without the caller re-sending it. Reads from where the corpus's docs
    physically live (same resolver the edit existence-check uses)."""
    from ..backend.ingestion.adapters.markdown import parse_frontmatter
    from ..backend.write import proposal as _P

    # Patch and metadata-only modes read before Proposal construction, so they
    # must enforce the same ID and corpus boundary here. Reuse the direct-edit
    # target resolver to reject traversal, absolute paths, and symlink aliases;
    # the no-follow open closes the check-to-read race at the final component.
    _P.validate_edit_id(doc_id)
    try:
        path = _direct_edit_target(_corpus_doc_dir(corpus, doc_id), doc_id)
        text = _read_nofollow(path)
    except FileNotFoundError:
        return None
    # Strip a leading frontmatter block the same way parse_frontmatter detects
    # one, so the patch operates on body only (propose() carries the existing
    # frontmatter forward on render). No frontmatter → the whole file is body.
    if text.startswith("---") and parse_frontmatter(text):
        end = text[3:].find("\n---")
        if end != -1:
            after = text[3 + end + 4:]        # past the closing '---'
            after = after.split("\n", 1)[1] if "\n" in after else ""
            return after.strip("\n")
    return text.strip("\n")


def _apply_patch(body: str, old_str: str, new_str: str) -> str:
    """Strict single-occurrence str-replace (mirrors the str_replace contract:
    a non-unique match is a hard error, never a silent wrong-edit). Raises
    ValueError on 0 or >1 matches."""
    n = body.count(old_str)
    if n == 0:
        raise ValueError("old_str not found in the doc body")
    if n > 1:
        raise ValueError(
            f"old_str not unique ({n} matches) — add surrounding context so it "
            f"identifies exactly one location")
    return body.replace(old_str, new_str, 1)


def _run_propose(corpus: str, content: str | None, edit_id: str | None = None,
                 source_kind: str | None = None, tags: list[str] | None = None,
                 origin: str = "bot-suggested",
                 old_str: str | None = None, new_str: str | None = None) -> str:
    """PROPOSE an entry (or edit) — WRITES NOTHING. Stores a pending proposal a
    human confirms later (`vecgrep confirm <id>`).

    This is the MCP-facing path: an agent (claude.ai) ingests untrusted content,
    so a direct write would be a prompt-injection → memory-poisoning vector. A
    proposal is inert until a human reviews + confirms it off-protocol. origin
    is 'bot-suggested' here (the wall: bots propose, humans authorize). Returns
    JSON {proposal_id, doc_id, is_edit, preview} or {error}.

    PATCH mode (edit only): pass old_str + new_str INSTEAD of content to fix one
    span without re-sending the whole body. The current body is loaded, the
    single unique occurrence of old_str is replaced, and the result flows
    through this exact same path (same corpus gate, size cap, proposal, confirm
    step). Body-only; frontmatter is preserved. A non-unique old_str is a hard
    error, never a silent mis-edit."""
    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.write import proposal as _P

    denied = _require_remote_scope("propose")
    if denied:
        return denied

    # Enforce the wall at the TOOL boundary, BEFORE creating any directory or
    # pending proposal: the corpus must be agent-writable, and the content must
    # be within the size cap. A rejected proposal leaves nothing on disk.
    allowed = _allowed_propose_corpora()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}. An operator widens this with "
            f"VECGREP_PROPOSE_ALLOWED_CORPORA. This guard keeps an agent from "
            f"landing a proposal in a shared corpus.")})

    # Patch mode: old_str/new_str (edit only, mutually exclusive with content).
    # Resolve `content` to the patched body here, then fall through to the exact
    # same proposal path a full edit takes — no forked approval logic.
    meta_only = False
    is_patch = old_str is not None or new_str is not None
    if is_patch:
        if content is not None:
            return json.dumps({"error": (
                "pass EITHER content (full overwrite) OR old_str+new_str "
                "(surgical patch), not both.")})
        if not edit_id:
            return json.dumps({"error": "patch mode (old_str/new_str) requires "
                                        "an edit target (doc_id)."})
        if old_str is None or new_str is None:
            return json.dumps({"error": "patch mode needs both old_str and "
                                        "new_str."})
        try:
            body = _doc_body(corpus, edit_id)
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        except (OSError, ValueError) as exc:
            return json.dumps({"error": str(exc)})
        if body is None:
            return json.dumps({"error": (
                f"doc {edit_id!r} not found in corpus {corpus!r} — can't patch "
                f"a doc that doesn't exist.")})
        try:
            content = _apply_patch(body, old_str, new_str)
        except ValueError as e:
            return json.dumps({"error": str(e)})
    elif content is None:
        # META-ONLY mode: no content, no patch — but tags/source_kind present.
        # The doc's current body is reused untouched; only frontmatter changes.
        if not (tags or source_kind):
            return json.dumps({"error": "propose needs content (or old_str/"
                                        "new_str for a patch, or tags/"
                                        "source_kind for a meta-only edit)."})
        if not edit_id:
            return json.dumps({"error": "a meta-only edit (tags/source_kind "
                                        "without content) requires an edit "
                                        "target (doc_id)."})
        try:
            body = _doc_body(corpus, edit_id)
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        except (OSError, ValueError) as exc:
            return json.dumps({"error": str(exc)})
        if body is None:
            return json.dumps({"error": (
                f"doc {edit_id!r} not found in corpus {corpus!r} — can't retag "
                f"a doc that doesn't exist.")})
        content = body
        meta_only = True

    n_bytes = len(content.encode("utf-8"))
    if n_bytes > MAX_PROPOSAL_CONTENT_BYTES:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {MAX_PROPOSAL_CONTENT_BYTES}"
            f"-byte proposal cap. Split it into smaller entries.")})

    # An EDIT validates its target against where the corpus's docs actually live
    # (a mirror corpus keeps them in its source dir, not the write dir); a NEW
    # write picks its next id from the write dir.
    corpus_dir = _corpus_doc_dir(corpus, edit_id) if edit_id else _write_dir(corpus)
    corpus_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        corpus_dir.chmod(0o700)
    except OSError:
        pass
    meta: dict[str, Any] = {"origin": origin}
    if source_kind:
        meta["source_kind"] = source_kind
    if tags:
        meta["tags"] = list(tags)
    if meta_only:
        # Internal routing marker: render_doc's whitelist keeps it out of the
        # written file; the writethrough payload's meta carries it upstream.
        meta["meta_only"] = True
    try:
        pr = _P.propose(corpus, content, corpus_dir, meta=meta, edit_id=edit_id)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    _pending_store().put(pr)
    from ..backend.write.change_diff import change_diff
    previous = body if is_patch else (_doc_body(corpus, edit_id) or "") if edit_id else ""
    result = {
        **change_diff(previous, content),
        "line_number_scope": "body",
        "proposal_id": pr.proposal_id, "doc_id": pr.doc_id,
        "is_edit": pr.is_edit, "corpus": corpus,
        "status": "pending — a human must run `vecgrep confirm "
                  f"{pr.proposal_id}` to write it",
        "preview": (pr.rendered if len(pr.rendered) <= PROPOSE_PREVIEW_CHARS
                    else pr.rendered[:PROPOSE_PREVIEW_CHARS] + "\n... (truncated)"),
    }
    _fire_propose_hook(pr)
    return json.dumps(result)


def _run_propose_delete(corpus: str, delete_id: str,
                        origin: str = "bot-suggested") -> str:
    """PROPOSE a deletion — REMOVES NOTHING. Stores a pending delete-proposal a
    human confirms later (`vecgrep confirm <id>`). Same default-deny corpus wall
    as _run_propose: an agent can only propose deletes in an agent-writable
    corpus, and nothing is removed until a human authorizes it off-protocol."""
    from ..backend.write import proposal as _P

    denied = _require_remote_scope("propose")
    if denied:
        return denied

    allowed = _allowed_propose_corpora()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}. An operator widens this with "
            f"VECGREP_PROPOSE_ALLOWED_CORPORA. This guard keeps an agent from "
            f"proposing a delete in a shared corpus.")})
    corpus_dir = _corpus_doc_dir(corpus, delete_id)  # validate against real doc location
    try:
        pr = _P.propose_delete(corpus, delete_id, corpus_dir,
                               meta={"origin": origin})
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    _pending_store().put(pr)
    result = {
        "proposal_id": pr.proposal_id, "doc_id": pr.doc_id,
        "is_delete": True, "corpus": corpus,
        "status": "pending — a human must run `vecgrep confirm "
                  f"{pr.proposal_id}` to delete it",
        "preview": (pr.rendered if len(pr.rendered) <= PROPOSE_PREVIEW_CHARS
                    else pr.rendered[:PROPOSE_PREVIEW_CHARS] + "\n... (truncated)"),
    }
    _fire_propose_hook(pr)
    return json.dumps(result)


def _run_propose_merge(corpus: str, doc_ids: list, content: str,
                       tags: list | None = None) -> str:
    """PROPOSE merging N docs into doc_ids[0] — WRITES NOTHING. Same wall as
    the other propose tools: allowlisted corpus, size cap, human confirm."""
    from ..backend.write import proposal as _P

    denied = _require_remote_scope("propose")
    if denied:
        return denied

    allowed = _allowed_propose_corpora()
    if corpus not in allowed:
        return json.dumps({"error": (
            f"corpus {corpus!r} is not agent-writable (default-deny). "
            f"Allowed: {sorted(allowed)}.")})
    if not content or not content.strip():
        return json.dumps({"error": "merge needs the canonical merged content "
                                    "— no auto-concat; a human reviews a real "
                                    "synthesis."})
    n_bytes = len(content.encode("utf-8"))
    if n_bytes > MAX_PROPOSAL_CONTENT_BYTES:
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {MAX_PROPOSAL_CONTENT_BYTES}"
            f"-byte proposal cap.")})
    corpus_dir = _corpus_doc_dir(corpus)
    meta: dict[str, Any] = {"origin": "bot-suggested"}
    if tags:
        meta["tags"] = list(tags)
    try:
        pr = _P.propose_merge(corpus, list(doc_ids), content, corpus_dir,
                              meta=meta)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})
    _pending_store().put(pr)
    result = {
        "proposal_id": pr.proposal_id, "doc_id": pr.doc_id,
        "absorbs": pr.merge_absorbs, "corpus": corpus,
        "status": "pending — a human must run `vecgrep confirm "
                  f"{pr.proposal_id}` to merge",
        "preview": (pr.rendered if len(pr.rendered) <= PROPOSE_PREVIEW_CHARS
                    else pr.rendered[:PROPOSE_PREVIEW_CHARS] + "\n... (truncated)"),
    }
    _fire_propose_hook(pr)
    return json.dumps(result)


# ── Direct write: the ONE unconfirmed write surface ──────────────────────────
# Everything above is propose-only for a reason (an agent ingesting untrusted
# content must not be able to write). This is the operator's deliberate exception
# for the opposite case: the operator themselves saying "save this", where a
# confirm tap per note is pure friction. It is narrow by construction --
# single corpus, append-only, capped -- so the worst case is junk docs in one
# searchable corpus, never a mutation of anything else.
# Read at CALL time, not import time: the MCP server is long-lived, so an
# operator changing a cap should take effect on service restart without a code
# change -- and import-time capture would also make these untestable.
def _direct_write_max_bytes() -> int:
    return int(_os.environ.get("VECGREP_DIRECT_WRITE_MAX_BYTES", str(256_000)))


def _direct_write_max_per_hour() -> int:
    return int(_os.environ.get("VECGREP_DIRECT_WRITE_MAX_PER_HOUR", str(60)))


def _direct_write_corpus() -> str | None:
    """The single corpus direct writes land in, or None (feature off).

    DEFAULT-OFF: vecgrep is public OSS, so a fresh clone must expose no
    unconfirmed write path at all. The operator opts in per-deployment."""
    return _os.environ.get("VECGREP_DIRECT_WRITE_CORPUS", "").strip() or None


def _direct_write_rate_ok(corpus_dir) -> bool:
    """True if fewer than the hourly cap of direct writes exist in the last hour.

    Counts mtimes in the corpus dir rather than keeping a counter file -- the docs
    ARE the ledger, so the cap survives a restart and can't drift out of sync.
    Runaway-loop protection only; a human note-taker never approaches it."""
    import time as _t
    if not corpus_dir.exists():
        return True
    cutoff = _t.time() - 3600
    recent = sum(1 for p in corpus_dir.glob("*.md")
                 if p.stat().st_mtime >= cutoff)
    return recent < _direct_write_max_per_hour()


def _run_direct_write(content: str, source_kind: str | None = None,
                      tags: list[str] | None = None,
                      title: str | None = None) -> str:
    """WRITE an entry immediately, no human confirm, into the ONE corpus the
    operator designated via VECGREP_DIRECT_WRITE_CORPUS.

    NOTE THE SIGNATURE: there is deliberately no `corpus` parameter, and no
    edit/delete/patch target. A blocked parameter can be argued around by a
    determined caller; an absent one cannot be expressed at all. So this tool
    can only ever append to one corpus, and can never modify or remove anything.

    Everything else stays propose-only (see _run_propose): for any other corpus,
    an agent proposes and a human confirms. This path exists because the operator
    is the one asking -- 'save this note' -- not because writes became safe.

    Stamped `origin: agent-direct` so an audit can always tell an unreviewed
    write from a human-confirmed one."""

    denied = _require_remote_scope("propose")
    if denied:
        return denied

    corpus = _direct_write_corpus()
    if not corpus:
        return json.dumps({"error": (
            "direct write is not enabled. An operator enables it for exactly one "
            "corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. Use propose_write "
            "instead — it works for any agent-writable corpus and lands after a "
            "human confirm.")})

    conflict = _temp_corpus_conflict(corpus)
    if conflict:
        return conflict

    # A write-through routes a CONFIRMED op into an upstream store of record.
    # Pairing that with an unconfirmed write would let an agent mutate that
    # upstream with no human in the loop -- exactly the wall this whole module
    # exists to hold. Refuse before touching anything.
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so an "
            f"unconfirmed write would mutate an upstream store with no human "
            f"review. Direct write refuses such a corpus. Point "
            f"VECGREP_DIRECT_WRITE_CORPUS at a plain local corpus, or use "
            f"propose_write for this one.")})

    if not content or not content.strip():
        return json.dumps({"error": "direct write needs non-empty content."})

    n_bytes = len(content.encode("utf-8"))
    if n_bytes > _direct_write_max_bytes():
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {_direct_write_max_bytes()}-byte "
            f"direct-write cap. Split it, or use propose_write for a large entry.")})

    return _commit_direct_write(corpus, content, title, source_kind, tags)


def _commit_direct_write(corpus: str, content: str, title: str | None,
                         source_kind: str | None, tags: list[str] | None,
                         extra_meta: dict | None = None) -> str:
    """Commit file creation + indexing under the corpus admission lock."""
    from ..backend.write import proposal as _P
    svc = _svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)
        corpus_dir = _write_dir(corpus)
        if not _direct_write_rate_ok(corpus_dir):
            return json.dumps({"error": (
                f"rate cap reached ({_direct_write_max_per_hour()} direct writes/hour "
                f"for {corpus!r}). This is runaway-loop protection; wait, or raise "
                f"VECGREP_DIRECT_WRITE_MAX_PER_HOUR.")})

        from datetime import datetime as _datetime
        from datetime import timezone as _timezone

        corpus_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            corpus_dir.chmod(0o700)
        except OSError:
            pass
        doc_id = _P.next_doc_id(corpus_dir, corpus)
        meta: dict[str, Any] = {
            "origin": "agent-direct",
            "status": "active",
            "tier": "normal",
            "corpus": corpus,
            "created_at": _datetime.now(_timezone.utc).isoformat(timespec="seconds"),
        }
        if title:
            meta["title"] = title
        if source_kind:
            meta["source_kind"] = source_kind
        if tags:
            meta["tags"] = list(tags)
        meta.update(extra_meta or {})
        try:
            _P._validate_meta(meta)
            rendered = _P.render_doc(doc_id, content, meta)
        except _P.ProposalError as e:
            return json.dumps({"error": str(e)})
        target = corpus_dir / f"{doc_id}.md"
        _atomic_write_private(target, rendered)

        # Embed immediately so the entry is searchable now -- the whole point is
        # "save this and be able to find it". Same incremental single-file index
        # the confirm path uses. The service lock is re-entrant here.
        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - never lose the write over an embed
            index_note = (f" (not yet searchable: {e}; "
                          f"`vecgrep index` will reconcile)")

        return json.dumps({
            "committed": True, "doc_id": doc_id, "corpus": corpus,
            "path": str(target),
            "status": f"written and indexed{index_note}",
        })


def _temp_corpus_conflict(corpus: str) -> str | None:
    """Refuse a direct write/edit into the temp corpus: those paths carry no
    expiry, and every temp doc must have one. Use write_temp there."""
    from ..backend.write.temp import temp_corpus
    if corpus == temp_corpus():
        return json.dumps({"error": (
            f"corpus {corpus!r} is the temp corpus, where every doc needs an "
            f"expiry. Use write_temp, or point VECGREP_DIRECT_WRITE_CORPUS at "
            f"a different corpus.")})
    return None


# ── Temp corpus: direct writes that expire ───────────────────────────────────
# Same unconfirmed, single-corpus, capped shape as `write`, aimed at the
# operator-designated temp corpus (VECGREP_TEMP_CORPUS). The one difference is
# the required expiry; see backend/write/temp.py for the contract.
def _temp_preflight(corpus: str | None) -> str | None:
    denied = _require_remote_scope("propose")
    if denied:
        return denied
    if not corpus:
        return json.dumps({"error": (
            "temp writes are not enabled. An operator enables them for one "
            "corpus with VECGREP_TEMP_CORPUS=<corpus>.")})
    if corpus == _direct_write_corpus():
        return json.dumps({"error": (
            f"corpus {corpus!r} is set as both the temp corpus and the direct "
            f"write corpus. Give VECGREP_TEMP_CORPUS its own corpus.")})
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured; the temp "
            f"corpus must be a plain local corpus.")})
    return None


def _run_temp_write(content: str, expires: str | None,
                    until: str | None = None, title: str | None = None,
                    tags: list[str] | None = None) -> str:
    """WRITE a doc into the temp corpus with a required expiry, no confirm.

    Sweeps the corpus's expired docs first, so the corpus stays small without
    a separate timer."""
    from ..backend.write import temp as _T
    from ..backend.write.proposal import ProposalError

    corpus = _T.temp_corpus()
    refused = _temp_preflight(corpus)
    if refused:
        return refused
    assert corpus is not None
    if not content or not content.strip():
        return json.dumps({"error": "write_temp needs non-empty content."})
    n_bytes = len(content.encode("utf-8"))
    if n_bytes > _direct_write_max_bytes():
        return json.dumps({"error": (
            f"content is {n_bytes} bytes, over the {_direct_write_max_bytes()}-byte "
            f"cap. Split it.")})
    try:
        at = _T.parse_expiry(expires)
    except ProposalError as e:
        return json.dumps({"error": str(e)})

    extra = {"expires_at": at.isoformat()}
    if until and until.strip():
        extra["until"] = until.strip()
    swept = _T.sweep_expired(_svc(), _write_dir(corpus))
    result = json.loads(_commit_direct_write(
        corpus, content, title, None, tags, extra_meta=extra))
    if "error" in result:
        return json.dumps(result)
    result.update({"expires_at": extra["expires_at"],
                   "expires_in": _T.time_left(extra), "swept": len(swept)})
    return json.dumps(result)


def _run_temp_renew(doc_id: str, expires: str | None) -> str:
    """Move a temp doc's expiry to a new time (from now, under the same cap)."""
    import errno

    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.ingestion.adapters.markdown import parse_frontmatter
    from ..backend.write import proposal as _P
    from ..backend.write import temp as _T

    corpus = _T.temp_corpus()
    refused = _temp_preflight(corpus)
    if refused:
        return refused
    assert corpus is not None
    # The id regex admits only one path-safe token, so no traversal out of
    # the temp corpus's own directory.
    if not _P._ID_RE.fullmatch(doc_id or ""):
        return json.dumps({"error": f"{doc_id!r} is not a doc id."})
    try:
        at = _T.parse_expiry(expires)
    except _P.ProposalError as e:
        return json.dumps({"error": str(e)})

    svc = _svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)
        try:
            target = _direct_edit_target(_write_dir(corpus), doc_id)
            text = _read_nofollow(target)
        except (OSError, ValueError) as exc:
            if getattr(exc, "errno", None) == errno.ENOENT:
                return json.dumps({"error": f"{doc_id!r} not found in the temp corpus."})
            return json.dumps({
                "error": f"{doc_id!r} is not an editable file in the temp corpus: {exc}"
            })
        try:
            meta = dict(parse_frontmatter(text) or {})
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        meta["expires_at"] = at.isoformat()
        try:
            rendered = _P.render_doc(doc_id, _P._body_of(text), meta)
        except _P.ProposalError as e:
            return json.dumps({"error": str(e)})
        _atomic_write_private(target, rendered)
        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - the file is the source of truth
            index_note = f" (index not refreshed: {e}; `vecgrep index` will reconcile)"
    return json.dumps({
        "renewed": True, "doc_id": doc_id, "corpus": corpus,
        "expires_at": meta["expires_at"],
        "expires_in": _T.time_left(meta), "status": f"renewed{index_note}",
    })


def _run_direct_edit(doc_id: str, content: str | None = None,
                     old_str: str | None = None,
                     new_str: str | None = None, change_summary: str | None = None) -> str:
    """EDIT an existing entry immediately, no human confirm, in the ONE corpus the
    operator designated. Counterpart to propose_edit.

    Two modes, same as propose_edit: `content` replaces the whole body, or
    old_str + new_str patches one unique span.

    An edit is more dangerous than an append -- an append is noise, an overwrite
    DESTROYS. So this path keeps two guards the write path doesn't need:
      1. a `.bak` of the previous file before every edit, so an unreviewed
         overwrite is always recoverable
      2. `tier: protected` docs are refused outright (human-only, even here)

    Deletes are deliberately absent: propose_delete stays the only route, for
    every corpus. Losing an entry should always cross a human."""

    if change_summary is not None and (not isinstance(change_summary,str) or not change_summary.strip() or len(change_summary)>300 or '\n' in change_summary):
        return json.dumps({"error":"change_summary must be one plain-language sentence up to 300 characters"})
    denied = _require_remote_scope("propose")
    if denied:
        return denied

    corpus = _direct_write_corpus()
    if not corpus:
        return json.dumps({"error": (
            "direct edit is not enabled. An operator enables it for exactly one "
            "corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. Use propose_edit "
            "instead — it works for any agent-writable corpus and lands after a "
            "human confirm.")})

    conflict = _temp_corpus_conflict(corpus)
    if conflict:
        return conflict

    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so an "
            f"unconfirmed edit would mutate an upstream store with no human "
            f"review. Direct edit refuses such a corpus; use propose_edit.")})

    is_patch = old_str is not None or new_str is not None
    if is_patch and content is not None:
        return json.dumps({"error": (
            "pass EITHER content (full overwrite) OR old_str+new_str "
            "(surgical patch), not both.")})
    if is_patch and (old_str is None or new_str is None):
        return json.dumps({"error": "patch mode needs both old_str and new_str."})
    if not is_patch and content is None:
        return json.dumps({"error": (
            "direct edit needs content (or old_str/new_str for a patch).")})

    result=json.loads(_commit_direct_edit(corpus, doc_id, content, old_str, new_str, is_patch))
    if result.get('committed') and change_summary:result['change_summary']=change_summary.strip()
    return json.dumps(result)


def _commit_direct_edit(corpus: str, doc_id: str, content: str | None,
                        old_str: str | None, new_str: str | None,
                        is_patch: bool) -> str:
    """Commit backup + local edit + re-index as one admitted mutation."""
    from ..backend.write import proposal as _P
    svc = _svc()
    with svc.locks.write(corpus):
        svc._recover_corpus_locked(corpus)

        # Validate the id before touching the filesystem, reject file symlinks,
        # and resolve containment against the canonical corpus directory. The
        # old lexical join accepted ../../ paths and followed symlinks.
        try:
            target = _direct_edit_target(_write_dir(corpus), doc_id)
            on_disk = _read_nofollow(target)
        except (OSError, ValueError) as exc:
            import errno
            reason = "not found" if getattr(exc, "errno", None) == errno.ENOENT else str(exc)
            return json.dumps({"error": (
                f"doc {doc_id!r} is not an editable file in corpus {corpus!r}: "
                f"{reason}. (Nothing was changed.)")})
        from ..backend.ingestion.adapters.base import AdapterError
        from ..backend.ingestion.adapters.markdown import parse_frontmatter
        try:
            meta = dict(parse_frontmatter(on_disk) or {})
        except AdapterError as exc:
            return json.dumps({"error": f"invalid frontmatter: {exc}"})
        if meta.get("tier") == "protected":
            return json.dumps({"error": (
                f"{doc_id} is tier: protected — human-only. Use propose_edit so a "
                f"human confirms it with the exact-id ack.")})

        body = on_disk
        if body.startswith("---") and meta:
            end = body[3:].find("\n---")
            if end != -1:
                body = body[3 + end + 4:]
                body = body.split("\n", 1)[1] if "\n" in body else ""
        body = body.strip("\n")

        if is_patch:
            if old_str is None or new_str is None:
                return json.dumps({"error": "patch mode needs both old_str and new_str."})
            try:
                new_body = _apply_patch(body, old_str, new_str)
            except ValueError as e:
                return json.dumps({"error": str(e)})
        else:
            if content is None:
                return json.dumps({"error": "direct edit needs content."})
            new_body = content

        n_bytes = len(new_body.encode("utf-8"))
        if n_bytes > _direct_write_max_bytes():
            return json.dumps({"error": (
                f"result is {n_bytes} bytes, over the {_direct_write_max_bytes()}-byte "
                f"direct-write cap.")})

        # Preserve the existing frontmatter, swap only the body, and record that
        # an unreviewed edit touched it (and when) for audit. Render before the
        # backup so invalid legacy metadata leaves no mutation or backup debris.
        meta.update({"corpus": corpus, "origin": "agent-direct"})
        from datetime import datetime as _datetime
        from datetime import timezone as _timezone
        meta["edited_at"] = _datetime.now(_timezone.utc).isoformat(timespec="seconds")
        try:
            rendered = _P.render_doc(doc_id, new_body, meta)
        except _P.ProposalError as exc:
            return json.dumps({"error": str(exc)})

        # Back up BEFORE mutating: this write had no human review, so the
        # previous body must stay recoverable. Timestamped so repeated edits
        # don't clobber each other's history.
        import time as _t
        bak = target.with_suffix(f".md.bak-{_t.time_ns()}")
        _atomic_write_private(bak, on_disk)
        _atomic_write_private(target, rendered)

        index_note = ""
        try:
            _index_corpus_file(svc, str(target), corpus)
        except Exception as e:  # noqa: BLE001 - the file on disk is the truth
            index_note = (f" (index stale: {e}; `vecgrep index` will reconcile)")

        from ..backend.write.change_diff import change_diff
        return json.dumps({
            **change_diff(body, _P._body_of(rendered),
                          before_offset=on_disk[:len(on_disk.rstrip("\n"))-len(body)].count("\n"),
                          after_offset=rendered[:len(rendered.rstrip("\n"))-len(_P._body_of(rendered))].count("\n")),
            "line_number_scope": "file",
            "title": str(meta.get("title") or ""),
            "committed": True, "doc_id": doc_id, "corpus": corpus,
            "path": str(target), "backup": str(bak),
            "mode": "patch" if is_patch else "overwrite",
            "status": f"edited and re-indexed{index_note}",
        })


def _direct_edit_target(corpus_dir, doc_id: str):
    """Return one canonical, regular, non-symlink Markdown doc in corpus_dir."""
    from pathlib import Path

    from ..backend.write.proposal import _ID_RE

    if not _ID_RE.fullmatch(doc_id):
        raise ValueError("invalid doc id")
    base = Path(corpus_dir).resolve()
    candidate = Path(corpus_dir) / f"{doc_id}.md"
    if candidate.is_symlink():
        raise ValueError("symbolic links are not editable")
    target = candidate.resolve(strict=True)
    if target.parent != base or not target.is_file():
        raise ValueError("target escapes the corpus directory")
    return target


def _read_nofollow(path) -> str:
    """Read a checked file descriptor without following a last-component link."""
    import os

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _atomic_write_private(path, text: str) -> None:
    """Write mode-0600 text beside its target, then atomically replace it."""
    import os
    import tempfile
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


# ── Retire: stale docs leave search, no confirm, reversible ─────────────────
# Same single corpus and guards as direct edit. Retiring changes frontmatter
# only, so search drops the doc while the body stays; see
# backend/write/retire.py for the retention sweep.
def _retire_preflight() -> tuple[str | None, str | None]:
    """(corpus, None) when retire may run, else (None, error JSON)."""
    denied = _require_remote_scope("propose")
    if denied:
        return None, denied
    corpus = _direct_write_corpus()
    if not corpus:
        return None, json.dumps({"error": (
            "retire is not enabled. An operator enables it, with direct write "
            "and edit, for one corpus with VECGREP_DIRECT_WRITE_CORPUS=<corpus>. "
            "Use propose_delete instead.")})
    conflict = _temp_corpus_conflict(corpus)
    if conflict:
        return None, conflict
    from ..backend.write.confirm import _writethrough_cmd
    if _writethrough_cmd(corpus) is not None:
        return None, json.dumps({"error": (
            f"corpus {corpus!r} has a write-through configured, so its docs are "
            f"retired in the upstream store. Use propose_delete.")})
    return corpus, None


def _load_direct_doc(svc, corpus: str, doc_id: str):
    """(target, text, meta) for a non-protected doc in the direct-write corpus,
    or an error JSON string. Call with the corpus write lock held."""
    import errno

    from ..backend.ingestion.adapters.base import AdapterError
    from ..backend.ingestion.adapters.markdown import parse_frontmatter

    svc._recover_corpus_locked(corpus)
    try:
        target = _direct_edit_target(_write_dir(corpus), doc_id)
        text = _read_nofollow(target)
    except (OSError, ValueError) as exc:
        reason = "not found" if getattr(exc, "errno", None) == errno.ENOENT else str(exc)
        return json.dumps({"error": (
            f"doc {doc_id!r} is not a file in corpus {corpus!r}: {reason}. "
            f"(Nothing was changed.)")})
    try:
        meta = dict(parse_frontmatter(text) or {})
    except AdapterError as exc:
        return json.dumps({"error": f"invalid frontmatter: {exc}"})
    if meta.get("tier") == "protected":
        return json.dumps({"error": (
            f"{doc_id} is tier: protected, which only a human may change.")})
    return target, text, meta


def _index_corpus_file(svc, target_path: str, corpus: str) -> None:
    """Re-index one file while preserving the corpus's configured chunker."""
    registry = getattr(svc, "registry", None)
    chunker: str | None = None
    if registry is not None and registry.has(corpus):
        try:
            chunker = registry.get(corpus, include_sources=False).chunker
        except TypeError:
            chunker = registry.get(corpus).chunker
    if chunker:
        svc.index(target_path, corpus, chunker_name=chunker)
    else:
        svc.index(target_path, corpus)


def _save_direct_doc(svc, corpus: str, target, doc_id: str, text: str,
                     meta: dict) -> str:
    """Rewrite the doc's frontmatter, keep its body, re-index. Returns a note
    for the response when the index could not be refreshed."""
    from ..backend.write import proposal as _P

    _atomic_write_private(target, _P.render_doc(doc_id, _P._body_of(text), meta))
    try:
        _index_corpus_file(svc, str(target), corpus)
    except Exception as e:  # noqa: BLE001 - the file on disk is the truth
        return f" (index not refreshed: {e}; `vecgrep index` will reconcile)"
    return ""


def _run_retire(doc_id: str, reason: str | None,
                superseded_by: str | None = None) -> str:
    """RETIRE a doc in the direct-write corpus: search stops returning it, the
    file stays, and unretire undoes it until the retention sweep purges it."""
    from ..backend.write import retire as _R
    from ..backend.write.proposal import ProposalError

    corpus, refused = _retire_preflight()
    if refused:
        return refused
    assert corpus is not None
    svc = _svc()
    swept = _R.sweep_retired(svc, _write_dir(corpus))
    with svc.locks.write(corpus):
        loaded = _load_direct_doc(svc, corpus, doc_id)
        if isinstance(loaded, str):
            return loaded
        target, text, meta = loaded
        if meta.get("status") == _R.RETIRED:
            return json.dumps({
                "retired": True, "doc_id": doc_id, "corpus": corpus,
                "retired_at": meta.get("retired_at"), "swept": len(swept),
                "status": "already retired; nothing changed",
            })
        if not _direct_write_rate_ok(target.parent):
            return json.dumps({"error": (
                f"rate cap reached ({_direct_write_max_per_hour()} direct writes/hour "
                f"into {corpus!r}). Nothing was retired. Raise it with "
                f"VECGREP_DIRECT_WRITE_MAX_PER_HOUR.")})
        try:
            new_meta = _R.retire_meta(meta, reason, superseded_by)
        except ProposalError as e:
            return json.dumps({"error": str(e)})
        note = _save_direct_doc(svc, corpus, target, doc_id, text, new_meta)
    at = _R.retired_at_of(new_meta)
    assert at is not None
    return json.dumps({
        "retired": True, "doc_id": doc_id, "corpus": corpus,
        "retired_at": new_meta["retired_at"],
        "purge_after": (at + _R.retention()).isoformat(timespec="seconds"),
        "swept": len(swept),
        "status": f"retired; search no longer returns it{note}",
    })


def _run_unretire(doc_id: str) -> str:
    """Return a retired doc to search. Not rate-capped: an undo must always
    be available."""
    from ..backend.write import retire as _R

    corpus, refused = _retire_preflight()
    if refused:
        return refused
    assert corpus is not None
    svc = _svc()
    with svc.locks.write(corpus):
        loaded = _load_direct_doc(svc, corpus, doc_id)
        if isinstance(loaded, str):
            return loaded
        target, text, meta = loaded
        if meta.get("status") != _R.RETIRED:
            return json.dumps({"error": f"{doc_id} is not retired. (Nothing was changed.)"})
        note = _save_direct_doc(svc, corpus, target, doc_id, text,
                                _R.unretire_meta(meta))
    return json.dumps({
        "unretired": True, "doc_id": doc_id, "corpus": corpus,
        "status": f"active; search returns it again{note}",
    })


def _fire_propose_hook(pr) -> None:
    """Optionally notify an external command that a proposal was created.

    If VECGREP_PROPOSE_HOOK is set, run it with the proposal JSON on stdin so a
    deployment can surface pending proposals out-of-band (a Discord card, a
    desktop notification, etc.) without vecgrep itself knowing anything about
    those channels — it stays generic. Strictly best-effort: the proposal is
    already safely stored, so a missing/failing hook must never break propose.
    """
    import os
    hook = os.environ.get("VECGREP_PROPOSE_HOOK", "").strip()
    if not hook:
        return
    import subprocess
    payload = json.dumps({
        "proposal_id": pr.proposal_id, "doc_id": pr.doc_id,
        "corpus": pr.corpus, "is_edit": pr.is_edit,
        "target_path": pr.target_path, "preview": pr.rendered[:1000],
        "meta": pr.meta,
    })
    try:
        subprocess.run(
            hook, shell=True, input=payload, text=True,
            timeout=10, capture_output=True,
         check=False)
    except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
        # Notification is a nicety; the write path's correctness does not
        # depend on it. Swallow everything.
        pass


# ---------------------------------------------------------------------------
# stdio transport — low-level Server (well-tested, leave as-is)
# ---------------------------------------------------------------------------

def build_mcp_server() -> Any:
    """Construct the configured MCP Server with the three tools registered.

    Used by the stdio transport. The HTTP transport uses build_http_app()
    which builds a FastMCP instance independently.
    """
    _require_mcp()
    from mcp.server import Server
    from mcp.types import (
        CallToolRequestParams,
        CallToolResult,
        ListToolsResult,
        PaginatedRequestParams,
        TextContent,
        Tool,
    )

    async def list_tools(
        _ctx: Any = None, _params: PaginatedRequestParams | None = None
    ) -> ListToolsResult:
        tools = [
            Tool(
                name="search",
                description=(
                    "Semantic search across vecgrep corpora. Returns ranked chunks with "
                    "surrounding context. Use this instead of dumping documents into "
                    "context — index once, search per question. Do not guess corpus "
                    "names: call list_corpora when scope is uncertain, then search the "
                    "smallest relevant set. Large code and terminal-history corpora sit "
                    "outside the default search (in_default_search: false); name them "
                    "for questions about code or past commands."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Natural-language query.",
                        },
                        "corpus": {
                            "type": "string",
                            "description": (
                                "Limit to one corpus. Omit to search the default set: "
                                "list_corpora marks each corpus with in_default_search, "
                                "and one marked false is searched only when named."
                            ),
                        },
                        "corpora": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "description": (
                                "Exact corpus subset. Mutually exclusive with corpus; "
                                "use names returned by list_corpora."
                            ),
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Max results outside budget mode (default 5); ignored in budget mode, which retrieves up to 100.",
                            "default": 5,
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "vector", "bm25"],
                            "description": "Retrieval strategy. Default: hybrid (BM25+vector via RRF).",
                            "default": "hybrid",
                        },
                        "rerank": {
                            "type": "boolean",
                            "description": (
                                "Cross-encoder rerank of the top candidates — "
                                "markedly better on long, fuzzy queries. Omit "
                                "to auto-enable on large corpora (>=10k "
                                "chunks) and skip it on small ones; pass "
                                "true/false to force."
                            ),
                        },
                        "include_superseded": {
                            "type": "boolean", "default": False,
                            "description": "Include replaced versions only when researching history.",
                        },
                        "filters": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Optional HARD-constraint filters. Forms: "
                                "'source:<glob>', 'source_path:<glob>', "
                                "'corpus:<name>', 'meta.<key>=<value>', "
                                "'date:YYYY-MM-DD|today|yesterday', "
                                "'after:<iso>|7d|24h|2w', 'before:<iso>|today', "
                                "'channel:<name>', 'speaker:<name>' (alias "
                                "author:), 'bot:true|false', "
                                "'has:code|table|link'. Prefix any with '-' to "
                                "EXCLUDE (-corpus:scratch). All ANDed. Use "
                                "time filters for 'today'-style questions so "
                                "old lore can't leak in; speaker: for 'what "
                                "did X say' questions."
                            ),
                        },
                        "budget": {
                            "type": "boolean",
                            "description": (
                                "Breadth mode: top full_k results WITH context "
                                "plus a one-line stub tail (up to a token "
                                "ceiling) — far more distinct sources per token "
                                "than a bigger top_k, whose tail is usually "
                                "near-duplicates of the head. ON BY DEFAULT for "
                                "large corpora; omit unless you specifically "
                                "want it forced on or off. ALWAYS read the "
                                "stubs — they are real results, and get_chunk "
                                "expands any of them in full."
                            ),
                        },
                        "profile": {
                            "type": "string",
                            "enum": ["lookup", "explore", "deep"],
                            "description": "Optional intent preset; explicit knobs override it. Scope is never broadened. Presets are starting policies, not measured optima.",
                        },
                        "response_token_ceiling": {
                            "type": "integer", "minimum": 512,
                            "description": "Whole JSON text cap in cl100k_base tokens, including metadata. Budget-mode default 12000; presets choose 4000/8000/16000. Excludes MCP transport wrappers; other model tokenizers differ.",
                        },
                        "full_k": {
                            "type": "integer",
                            "description": "Budget mode: results with full context (default 8).",
                            "default": 8,
                        },
                        "token_ceiling": {
                            "type": "integer",
                            "description": "Budget mode: approx token cap for the stub tail (default 4000).",
                            "default": 4000,
                        },
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="timeline",
                description=(
                    "'What happened?' mode: reconstructs the event sequence "
                    "around an incident — contiguous chronological slices "
                    "grouped by source file, with speakers + timestamps "
                    "preserved. Use for narrative/incident questions instead "
                    "of piecing together ranked chunks. Supports the same "
                    "hard filters as search (date:/after:/before:/channel:)."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "corpus": {"type": "string"},
                        "top_k": {"type": "integer", "default": 10},
                        "max_groups": {"type": "integer", "default": 4},
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "vector", "bm25"],
                            "default": "hybrid",
                        },
                        "filters": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="incident",
                description=(
                    "One structured answer for an incident question: title, "
                    "sources, participants, time range, the primary "
                    "chronological timeline, related context kept separate, "
                    "and a confidence label. Assembled from search + "
                    "timeline; same hard filters as search."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "corpus": {"type": "string"},
                        "mode": {
                            "type": "string",
                            "enum": ["hybrid", "vector", "bm25"],
                            "default": "hybrid",
                        },
                        "filters": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            ),
            Tool(
                name="get_chunk",
                description=(
                    "Expand a chunk to its surrounding context by chunk_id "
                    "(e.g. from a budget-search stub). window = chars each "
                    "side, -1 for the whole source document."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "corpus": {"type": "string"},
                        "chunk_id": {"type": "string"},
                        "window": {"type": "integer", "default": 400},
                        "include_retired": {
                            "type": "boolean",
                            "default": False,
                            "description": "Allow reading a retired doc on a private audience; ignored for shared audiences.",
                        },
                    },
                    "required": ["corpus", "chunk_id"],
                },
            ),
            Tool(
                name="browse",
                description=(
                    "Location-first reading, no query: the full event "
                    "sequence for a channel and/or day / date-range / path "
                    "glob. Use when you know WHERE/WHEN rather than what "
                    "words to search for. tail=N returns only the newest N "
                    "events of the selection (the 'last N messages' view). "
                    "Requires at least one selector."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "corpus": {"type": "string"},
                        "channel": {"type": "string"},
                        "date": {"type": "string", "description": "YYYY-MM-DD (UTC day)"},
                        "since": {"type": "string", "description": "YYYY-MM-DD — first day included"},
                        "until": {"type": "string", "description": "YYYY-MM-DD — last day included"},
                        "tail": {"type": "integer", "description": "keep only the newest N events"},
                        "source_path": {"type": "string", "description": "fnmatch glob on source_id"},
                        "include_retired": {
                            "type": "boolean",
                            "default": False,
                            "description": "Include retired docs on a private audience; ignored for shared audiences.",
                        },
                    },
                    "required": ["corpus"],
                },
            ),
            Tool(
                name="get_source",
                description=(
                    "Whole source document by source_id (raw text + parsed "
                    "transcript events). Use after a stub or corpus listing "
                    "hands you a source_id; get_chunk is the by-chunk_id "
                    "variant."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "corpus": {"type": "string"},
                        "source_id": {"type": "string"},
                        "include_retired": {
                            "type": "boolean",
                            "default": False,
                            "description": "Allow reading a retired doc on a private audience; ignored for shared audiences.",
                        },
                    },
                    "required": ["corpus", "source_id"],
                },
            ),
            Tool(
                name="list_aliases",
                description=(
                    "Read-only view of the active alias-expansion map (which "
                    "entity surface forms expand into which). Explains why a "
                    "search matched terms you didn't type."
                ),
                inputSchema={"type": "object", "properties": {}},
            ),
            Tool(
                name="related",
                description=(
                    "Nearest neighbours of an EXISTING chunk by its stored "
                    "vector (query-by-example). Feed it a chunk_id from any "
                    "search/stub hit to pull more evidence like it."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "corpus": {"type": "string"},
                        "chunk_id": {"type": "string"},
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["corpus", "chunk_id"],
                },
            ),
            Tool(
                name="compare",
                description=(
                    "Temporal diff: run one query in TWO time windows and get "
                    "both result sets plus the source-level delta. Answers "
                    "'how did we talk about X then vs now'. Window values "
                    "accept ISO dates or relative forms (30d, 2w, today)."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "corpus": {"type": "string"},
                        "a_after": {"type": "string"},
                        "a_before": {"type": "string"},
                        "b_after": {"type": "string"},
                        "b_before": {"type": "string"},
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["query", "corpus"],
                },
            ),
            Tool(
                name="stats",
                description=(
                    "Corpus health snapshot: chunk/doc counts, date coverage "
                    "span, gap days (zero-chunk days inside the span — a "
                    "broken archiver shows here), per-source chunk counts."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {"corpus": {"type": "string"}},
                    "required": ["corpus"],
                },
            ),
            Tool(
                name="summarize_corpus",
                description=(
                    "Rollup of a corpus (optionally time-windowed): speaker "
                    "tally, date span, top sources, and an evenly-spaced "
                    "sample of chunks to theme. Sampling is explicit in the "
                    "output, never silent."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "corpus": {"type": "string"},
                        "after": {"type": "string"},
                        "before": {"type": "string"},
                        "sample": {"type": "integer", "default": 40},
                    },
                    "required": ["corpus"],
                },
            ),
            Tool(
                name="write",
                description=(
                    "WRITE a new entry immediately — no human confirm. Only "
                    "available for the single corpus the operator opened up "
                    "(VECGREP_DIRECT_WRITE_CORPUS); there is no corpus "
                    "parameter, and it cannot edit or delete anything. Use this "
                    "when the USER asks you to save something. For any other "
                    "corpus use propose_write."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "title": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["content"],
                },
            ),
            Tool(
                name="write_temp",
                description=(
                    "WRITE a short-lived entry that expires on its own -- no "
                    "human confirm. Lands in the operator's temp corpus "
                    "(VECGREP_TEMP_CORPUS). `expires` is required: 3d, 12h, 2w "
                    "or an ISO date, capped by the operator (default 90 days). "
                    "`until` optionally names the event that would make it "
                    "stale. Search drops the entry once it expires. Use it for "
                    "facts that are true for now; durable facts go elsewhere."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "expires": {"type": "string"},
                        "until": {"type": "string"},
                        "title": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["content", "expires"],
                },
            ),
            Tool(
                name="renew_temp",
                description=(
                    "Move a temp entry's expiry to a new time, counted from "
                    "now and under the same cap. Body and metadata are kept."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "expires": {"type": "string"},
                    },
                    "required": ["doc_id", "expires"],
                },
            ),
            Tool(
                name="edit",
                description=(
                    "EDIT an existing entry immediately — no human confirm. Same "
                    "single operator-designated corpus as `write`; no corpus "
                    "parameter. Two modes: `content` replaces the whole body, or "
                    "`old_str`+`new_str` patches one unique span. The previous "
                    "body is backed up automatically. Protected entries are "
                    "refused. Cannot delete — use propose_delete."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "content": {"type": "string"},
                        "old_str": {"type": "string"},
                        "new_str": {"type": "string"},
                        "change_summary": {"type":"string","maxLength":300,"description":"One short human-readable sentence explaining what changed, not an edited excerpt. Included in the edit card without another call."},
                    },
                    "required": ["doc_id"],
                },
            ),
            Tool(
                name="retire",
                description=(
                    "RETIRE an entry that is out of date, with no human confirm. "
                    "Same single operator-designated corpus as `write` and `edit`. "
                    "Search stops returning it at once; the file stays, and "
                    "`unretire` brings it back. After the retention period "
                    "(default 30 days) it leaves the index and its file is kept "
                    "as a backup. `reason` is required: say what made it stale. "
                    "`superseded_by` optionally names the entry that replaces it. "
                    "Use it for stale, retracted or duplicated entries; use "
                    "propose_delete when content must be removed now."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "reason": {"type": "string"},
                        "superseded_by": {"type": "string"},
                    },
                    "required": ["doc_id", "reason"],
                },
            ),
            Tool(
                name="unretire",
                description=(
                    "Return a retired entry to search. Clears the retirement "
                    "and keeps the body. Works until the retention sweep "
                    "removes it."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"],
                },
            ),
            Tool(
                name="propose_write",
                description=(
                    "PROPOSE a new entry for a corpus. Writes NOTHING — "
                    "creates a pending proposal a human reviews + confirms "
                    "before it's saved. Returns the proposal_id."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "corpus": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["content"],
                },
            ),
            Tool(
                name="propose_edit",
                description=(
                    "PROPOSE an edit to an existing entry by id. Writes "
                    "NOTHING until a human confirms. Returns the proposal_id. "
                    "Pass `content` to overwrite the whole body, OR "
                    "`old_str`+`new_str` for a surgical str-replace patch of one "
                    "unique span (fails if old_str is absent or non-unique)."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "content": {"type": "string",
                                    "description": "full new body (overwrite mode)"},
                        "old_str": {"type": "string",
                                    "description": "patch mode: the unique span to replace"},
                        "new_str": {"type": "string",
                                    "description": "patch mode: its replacement"},
                        "corpus": {"type": "string"},
                        "source_kind": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["doc_id"],
                },
            ),
            Tool(
                name="propose_delete",
                description=(
                    "PROPOSE deleting an existing entry by id. Removes "
                    "NOTHING until a human confirms. Returns the proposal_id."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string"},
                        "corpus": {"type": "string"},
                    },
                    "required": ["doc_id"],
                },
            ),
            Tool(
                name="propose_merge",
                description="Propose merging entries. Creates a pending proposal; confirmation is required.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "doc_ids": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                        "content": {"type": "string"},
                        "corpus": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["doc_ids", "content"],
                },
            ),
            Tool(
                name="list_corpora",
                description=(
                    "List vecgrep corpora with routing descriptions, use_for, "
                    "avoid_for, counts, and embedding models. Call this before "
                    "search when the right corpus scope is unclear."
                ),
                inputSchema={"type": "object", "properties": {
                    "include_hidden": {"type": "boolean", "default": False},
                }},
            ),
            Tool(
                name="get_corpus",
                description="Get full metadata for one corpus including its source list.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                    },
                    "required": ["name"],
                },
            ),
            Tool(
                name="batch_read",
                description=(
                    "Run up to 10 read-only vecgrep tools in one call and return "
                    "their results in order. Prefer batch_read when a turn needs "
                    "multiple reads (for example list_corpora plus several search, "
                    "get_chunk, browse, or timeline calls) to complete in a single "
                    "round-trip."
                ),
                inputSchema=_BATCH_READ_INPUT_SCHEMA,
            ),
        ]
        for tool in tools:
            tool.annotations = _tool_annotations(tool.name)
        return ListToolsResult(tools=tools)

    async def call_tool(
        _ctx: Any, params: CallToolRequestParams
    ) -> CallToolResult:
        name = params.name
        args = params.arguments or {}
        try:
            if name == "search":
                text = _run_search(args)
            elif name == "timeline":
                text = _run_timeline(args)
            elif name == "incident":
                text = _run_incident(args)
            elif name == "get_chunk":
                text = _run_get_chunk(
                    args.get("corpus", ""),
                    args.get("chunk_id", ""),
                    int(args.get("window", 400)),
                    include_retired=bool(args.get("include_retired") or False),
                )
            elif name == "browse":
                text = _run_browse(args)
            elif name == "get_source":
                text = _run_get_source(
                    args.get("corpus", ""),
                    args.get("source_id", ""),
                    include_retired=bool(args.get("include_retired") or False),
                )
            elif name == "related":
                text = _run_related(args)
            elif name == "compare":
                text = _run_compare(args)
            elif name == "stats":
                text = _run_stats(args)
            elif name == "summarize_corpus":
                text = _run_summarize(args)
            elif name == "list_aliases":
                text = _run_list_aliases()
            elif name == "write":
                text = _run_direct_write(
                    args.get("content", ""),
                    source_kind=args.get("source_kind"),
                    tags=args.get("tags"), title=args.get("title"),
                )
            elif name == "write_temp":
                text = _run_temp_write(
                    args.get("content", ""), args.get("expires"),
                    until=args.get("until"), title=args.get("title"),
                    tags=args.get("tags"),
                )
            elif name == "renew_temp":
                text = _run_temp_renew(args.get("doc_id", ""), args.get("expires"))
            elif name == "edit":
                text = _run_direct_edit(
                    args.get("doc_id", ""), content=args.get("content"),
                    old_str=args.get("old_str"), new_str=args.get("new_str"),change_summary=args.get("change_summary"),
                )
            elif name == "retire":
                text = _run_retire(
                    args.get("doc_id", ""), args.get("reason"),
                    superseded_by=args.get("superseded_by"),
                )
            elif name == "unretire":
                text = _run_unretire(args.get("doc_id", ""))
            elif name == "propose_write":
                text = _run_propose(
                    args.get("corpus") or DEFAULT_PROPOSE_CORPUS,
                    args.get("content", ""), None,
                    args.get("source_kind"), args.get("tags"),
                )
            elif name == "propose_edit":
                doc_id = args.get("doc_id", "")
                corpus = args.get("corpus") or (
                    doc_id.rsplit("-", 1)[0] if "-" in doc_id else doc_id
                )
                text = _run_propose(
                    corpus, args.get("content"), doc_id,
                    args.get("source_kind"), args.get("tags"),
                    old_str=args.get("old_str"), new_str=args.get("new_str"),
                )
            elif name == "propose_delete":
                doc_id = args.get("doc_id", "")
                corpus = args.get("corpus") or (
                    doc_id.rsplit("-", 1)[0] if "-" in doc_id else doc_id
                )
                text = _run_propose_delete(corpus, doc_id)
            elif name == "propose_merge":
                doc_ids = args.get("doc_ids") or []
                corpus = args.get("corpus")
                if corpus is None and doc_ids:
                    first = doc_ids[0]
                    corpus = first.rsplit("-", 1)[0] if "-" in first else first
                text = _run_propose_merge(corpus or "", list(doc_ids),
                                          args.get("content", ""), args.get("tags"))
            elif name == "list_corpora":
                text = _run_list_corpora(include_hidden=bool(args.get("include_hidden", False)))
            elif name == "get_corpus":
                text = _run_get_corpus(args.get("name", ""))
            elif name == "batch_read":
                text = _run_batch_read(args.get("calls"))
            else:
                text = json.dumps({"error": f"unknown tool: {name}"})
        except Exception as exc:  # noqa: BLE001 -- Tool and optional metadata failures are converted to their established protocol results.
            from ..backend.embed.base import EmbedBackendError
            from ..backend.store.qdrant_store import SearchBackendError
            if isinstance(exc, (EmbedBackendError, SearchBackendError, LockTimeout)):
                text = json.dumps({"error": "Search dependency unavailable; retry the request.",
                                   "code": "search_unavailable"})
            else:
                text = json.dumps({"error": str(exc)})
        return CallToolResult(content=[TextContent(type="text", text=text)])

    return Server("vecgrep", on_list_tools=list_tools, on_call_tool=call_tool)


# ---------------------------------------------------------------------------
# Tool dispatch — off the event loop
# ---------------------------------------------------------------------------

class ToolBusyError(RuntimeError):
    """Raised when a tool call cannot get the single tool slot in time.

    An agent can read this and retry or narrow its query. The alternative --
    what this replaces -- was queueing behind the stuck call until the client
    gave up, which every MCP caller experienced as a dead server while REST
    kept answering normally.
    """


# How long a tool call waits for the slot before saying so. Long enough that
# an ordinary search ahead of it finishes, short enough to stay inside a
# client's tool timeout.
MCP_GATE_WAIT_S = float(_os.environ.get("VECGREP_MCP_GATE_WAIT_S", "20"))
MCP_GATE_SLOTS = max(1, int(_os.environ.get("VECGREP_MCP_GATE_SLOTS", "1")))
MCP_READ_GATE_SLOTS = max(
    1,
    int(
        _os.environ.get(
            "VECGREP_MCP_READ_GATE_SLOTS",
            _os.environ.get("VECGREP_MCP_GATE_SLOTS", "6"),
        )
    ),
)
_READ_ONLY_MCP_TOOLS = frozenset({
    "search",
    "timeline",
    "incident",
    "browse",
    "get_source",
    "list_aliases",
    "related",
    "compare",
    "stats",
    "summarize_corpus",
    "get_chunk",
    "list_corpora",
    "get_corpus",
    "batch_read",
})


def _offload_sync_tools(fmcp: Any, *, translate_errors: bool = False) -> None:
    """Make `@fmcp.tool` register synchronous bodies as coroutines.

    The MCP SDK runs a tool that is not a coroutine INLINE on the asyncio
    event loop (mcp/server/fastmcp/utilities/func_metadata.py:
    `if fn_is_async: await fn(...) else: return fn(...)`). Every tool here has
    a synchronous body, and a search is seconds of embed + qdrant + sqlite +
    cross-encoder, so for that whole time uvicorn could not accept a
    connection or answer anything -- including /api/health, whose entire body
    is `return {"status": "ok"}`.

    Measured against the live server on 2026-09-12: one MCP search took
    17.90s and /api/health was blocked for 17.89s of it, against a 2ms
    baseline. A watchdog probes that endpoint with a 5s timeout and
    restarts after three strikes, so a few slow searches in a row bounced the
    service and everything in flight got a 504.

    Why it started biting on 2026-09-11 and not before: the blocking call had
    always been there, but cf21ce9 (2026-09-10) turned cross-encoder rerank on
    by default for cross-corpus fan-out, which pushed a routine search past
    the 5s probe budget.

    Write/mutating tools stay serialized behind a 1-slot gate, while known
    read-only MCP tools share a bounded read gate (`MCP_READ_GATE_SLOTS`,
    default 6) so a slow cross-corpus search does not block `list_corpora`,
    `get_chunk`, or concurrent searches.

    When `translate_errors=True` (used by `build_http_app`), expected domain
    and backend errors (`CorpusError`, `ValueError`, `EmbedBackendError`,
    `SearchBackendError`, `LockTimeout`, and gate timeouts) are converted to
    MCP `ToolError` so MCP 2.1.1 preserves actionable error details instead of
    wrapping them in opaque `UnexpectedToolError` tracebacks.
    """
    import functools
    import inspect as _inspect

    import anyio

    register = fmcp.tool
    write_gate = anyio.Semaphore(
        max(1, int(_os.environ.get("VECGREP_MCP_GATE_SLOTS", str(MCP_GATE_SLOTS))))
    )
    read_gate = anyio.Semaphore(
        max(
            1,
            int(
                _os.environ.get(
                    "VECGREP_MCP_READ_GATE_SLOTS",
                    _os.environ.get("VECGREP_MCP_GATE_SLOTS", str(MCP_READ_GATE_SLOTS)),
                )
            ),
        )
    )

    def tool(*args: Any, **kwargs: Any):
        decorate = register(*args, **kwargs)

        def apply(fn):
            if _inspect.iscoroutinefunction(fn):
                return decorate(fn)

            tool_name = kwargs.get("name") or getattr(fn, "__name__", "")
            gate = read_gate if tool_name in _READ_ONLY_MCP_TOOLS else write_gate

            @functools.wraps(fn)          # keeps __wrapped__, so the schema
            async def offloaded(**call):  # FastMCP derives from the signature
                                          # is the original function's
                # Bounded: one tool body stuck on a saturated disk used to
                # hold this slot indefinitely, and every later call -- even
                # ones whose body does nothing -- waited behind it forever.
                with anyio.move_on_after(MCP_GATE_WAIT_S) as scope:
                    await gate.acquire()
                if scope.cancelled_caught:
                    busy_msg = (
                        f"vecgrep is busy: no tool slot within "
                        f"{MCP_GATE_WAIT_S:.0f}s. Retry, or scope the call to "
                        f"one corpus."
                    )
                    if translate_errors:
                        from mcp.server.mcpserver.exceptions import ToolError

                        raise ToolError(busy_msg)
                    raise ToolBusyError(busy_msg)
                try:
                    return await anyio.to_thread.run_sync(
                        functools.partial(fn, **call))
                except Exception as exc:
                    if not translate_errors:
                        raise
                    from mcp.server.mcpserver.exceptions import ToolError

                    from ..backend.embed.base import EmbedBackendError
                    from ..backend.store.corpora import CorpusError
                    from ..backend.store.qdrant_store import SearchBackendError

                    if isinstance(exc, (EmbedBackendError, SearchBackendError, LockTimeout)):
                        raise ToolError(
                            "Search dependency unavailable; retry the request."
                        ) from exc
                    if isinstance(exc, (CorpusError, ValueError)):
                        raise ToolError(str(exc)) from exc
                    raise
                finally:
                    gate.release()

            return decorate(offloaded)

        return apply

    fmcp.tool = tool


# ---------------------------------------------------------------------------
# HTTP transport — FastMCP with json_response + stateless_http
# ---------------------------------------------------------------------------

# ── OAuth helpers ───────────────────────────────────────────────────────────
# The MCP endpoint lives at <root>/mcp, but OAuth/RFC put discovery .well-known
# at the ORIGIN ROOT. So the auth-SERVER issuer is the root (well-known +
# /authorize + /token + /register land at root, where the SPA-free funnel root
# serves them), while the protected RESOURCE is <root>/mcp (the thing being
# guarded). One shared provider instance backs both the /mcp bearer gate (via
# the sub-app's AuthSettings) and the root discovery routes (mounted by main.py)
# so tokens issued at root validate on /mcp.

_PROVIDER = None  # singleton — same token store for the gate + the root routes

_REGISTRATION_MAX_BODY_BYTES = 64 * 1024
# A connector registers once. Six an hour per caller covers retries while
# setting one up, and keeps a single address from churning registrations.
_REGISTRATION_RATE_LIMIT = 6
_REGISTRATION_RATE_WINDOW_S = 3600


def _shared_provider(oauth_issuer_url: str | None = None):
    global _PROVIDER
    if _PROVIDER is None:
        from ..backend.auth.provider import VecgrepOAuthProvider
        _PROVIDER = VecgrepOAuthProvider(
            resource=str(_oauth_resource(oauth_issuer_url)) if oauth_issuer_url else None,
        )
    return _PROVIDER


def _oauth_issuer(issuer_url: str):
    """Auth-server issuer = the ORIGIN ROOT (strip any /mcp path)."""
    from urllib.parse import urlsplit

    from pydantic import AnyHttpUrl
    p = urlsplit(issuer_url)
    return AnyHttpUrl(f"{p.scheme}://{p.netloc}")


def _oauth_resource(issuer_url: str):
    """Protected resource = the exact public MCP endpoint, prefix included."""
    from urllib.parse import urlsplit

    from pydantic import AnyHttpUrl
    p = urlsplit(issuer_url)
    path = p.path.rstrip("/") or "/mcp"
    return AnyHttpUrl(f"{p.scheme}://{p.netloc}{path}")


def _mcp_transport_security(
    oauth_issuer_url: str | None,
    additional_hosts: list[str] | None,
    additional_origins: list[str] | None,
):
    from urllib.parse import urlsplit

    from mcp.server.transport_security import TransportSecuritySettings

    local_hosts = [
        "localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*",
        "[::1]", "[::1]:*",
    ]
    local_origins = [
        f"{scheme}://{host}{port}"
        for scheme in ("http", "https")
        for host in ("localhost", "127.0.0.1", "[::1]")
        for port in ("", ":*")
    ]
    allowed_hosts = [*local_hosts, *(additional_hosts or [])]
    allowed_origins = [*local_origins, *(additional_origins or [])]
    if oauth_issuer_url:
        issuer = urlsplit(oauth_issuer_url)
        allowed_hosts.append(issuer.netloc)
        allowed_origins.append(f"{issuer.scheme}://{issuer.netloc}")
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(dict.fromkeys(value.lower() for value in allowed_hosts)),
        allowed_origins=list(dict.fromkeys(value.lower() for value in allowed_origins)),
    )


def _oauth_client_reg():
    """Dynamic Client Registration (RFC 7591): claude.ai self-registers instead
    of needing a pre-shared client_id."""
    from mcp.server.auth.settings import ClientRegistrationOptions

    from ..backend.auth.scopes import VALID_SCOPES
    return ClientRegistrationOptions(
        enabled=True,
        valid_scopes=list(VALID_SCOPES),
        # Registration lists what a client may later ask the owner to approve;
        # it grants nothing. Authorization still defaults to read-only.
        default_scopes=list(VALID_SCOPES),
    )


def build_oauth_root_routes(oauth_issuer_url: str) -> list:
    """Return the OAuth discovery + auth routes to mount at the PARENT app ROOT
    (ahead of the SPA catch-all). These serve the .well-known JSON, /authorize,
    /token, /register at the origin root where the SDK advertises them and where
    claude.ai looks. Shares the provider with the /mcp bearer gate."""
    _require_mcp()
    from mcp.server.auth.routes import (
        create_auth_routes,
        create_protected_resource_routes,
    )

    from pydantic import AnyHttpUrl
    from ..backend.auth.scopes import VALID_SCOPES
    issuer = _oauth_issuer(oauth_issuer_url)
    resource = _oauth_resource(oauth_issuer_url)
    ro_resource = AnyHttpUrl(str(resource).rstrip("/") + "/ro")
    routes = create_auth_routes(
        provider=_shared_provider(oauth_issuer_url),
        issuer_url=issuer,
        client_registration_options=_oauth_client_reg(),
    )
    routes += create_protected_resource_routes(
        resource_url=resource,
        authorization_servers=[issuer],
        scopes_supported=list(VALID_SCOPES),
    )
    routes += create_protected_resource_routes(
        resource_url=ro_resource,
        authorization_servers=[issuer],
        scopes_supported=["read"],
    )
    return [
        _guard_oauth_registration(_trace_oauth(advertise_loopback_resource(advertise_public_clients(r))))
        for r in routes
    ]


def advertise_loopback_resource(route):
    """A direct loopback caller never needs OAuth to use /mcp -- but this
    metadata route is built once at startup with the public Funnel URL baked
    in as `resource`, since that's the correct identity for the claude.ai/
    ChatGPT connectors this same route also serves.
    An SDK client that dials the loopback URL directly then fetches this
    metadata sees a `resource` that doesn't match the origin it connected to
    and refuses to proceed as a spec-compliance check (2026-09-18) -- even
    though that peer was never going to be challenged for a token anyway.
    Rewrite `resource` to the literal loopback origin for a request that
    passes the same trust check used to bypass bearer-token enforcement
    elsewhere in this file (peer is loopback, no proxy/Tailscale headers);
    every other caller keeps seeing the public identity unchanged."""
    from starlette.routing import Route
    if not isinstance(route, Route) or not route.path.startswith("/.well-known/oauth-protected-resource"):
        return route
    return Route(route.path, endpoint=_LoopbackResourceMetadata(route.endpoint),
                 methods=list(route.methods or ["GET", "OPTIONS"]))


def advertise_public_clients(route):
    """The SDK's metadata says the token endpoint only takes secret-bearing
    clients, yet dynamic registration hands public clients (claude.ai asks for
    token_endpoint_auth_method=none) exactly that. A client that checks the
    advertised methods before exchanging its code finds nothing it can use
    and gives up without ever calling /token (2026-08-22). Say what we accept.
    The SDK endpoint is a raw ASGI app (CORS-wrapped), so this wraps at the
    ASGI layer and rewrites the JSON body on the way out."""
    from starlette.routing import Route
    if not isinstance(route, Route) or route.path != "/.well-known/oauth-authorization-server":
        return route
    return Route(route.path, endpoint=_PublicClientMetadata(route.endpoint),
                 methods=list(route.methods or ["GET", "OPTIONS"]))


def _trace_oauth(route):
    """Log what an OAuth client sends to /register, /authorize and /token and
    what it gets back (secrets redacted). On by VECGREP_OAUTH_TRACE=1 — the
    only way to see why a remote client's handshake dies after a 2xx from us.
    The SDK mixes endpoint shapes: /authorize is a plain `handle(request)`
    handler, /register and /token are CORS-wrapped raw ASGI apps; a wrapper of
    the wrong shape 500s the route (it did, 2026-08-22)."""
    import inspect
    import os

    from starlette.routing import Route
    if os.environ.get("VECGREP_OAUTH_TRACE", "").strip() != "1":
        return route
    if not isinstance(route, Route) or route.path not in ("/register", "/authorize", "/token"):
        return route
    methods = list(route.methods or ["GET", "POST"])
    inner = route.endpoint
    if inspect.isfunction(inner) or inspect.ismethod(inner):
        tracer = _OAuthTrace(inner, route.path)

        async def handle(request):
            return await tracer(request)

        return Route(route.path, endpoint=handle, methods=methods)
    return Route(route.path, endpoint=_OAuthTraceASGI(inner, route.path), methods=methods)


_TRACE_SAFE_REQUEST_FIELDS = {
    "client_id", "client_name", "redirect_uri", "redirect_uris",
    "response_type", "response_types", "grant_type", "grant_types",
    "scope", "token_endpoint_auth_method", "code_challenge_method",
}
_TRACE_SAFE_RESPONSE_FIELDS = {
    "client_id", "client_id_issued_at", "client_name", "redirect_uris",
    "response_types", "grant_types", "scope", "token_endpoint_auth_method",
    "client_secret_expires_at", "token_type", "expires_in", "error",
    "error_description",
}


def _safe_trace_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [
            item if item is None or isinstance(item, (str, int, float, bool))
            else "<redacted>"
            for item in value
        ]
    return "<redacted>"


def _redact_mapping(value, safe_fields: set[str]):
    if not isinstance(value, dict):
        return "<redacted>"
    return {
        str(key): _safe_trace_value(item)
        if str(key) in safe_fields else "<redacted>"
        for key, item in value.items()
    }


def _sanitize_trace_pairs(raw: str, safe_fields: set[str]) -> str:
    from urllib.parse import parse_qsl, urlencode

    try:
        pairs = parse_qsl(raw, keep_blank_values=True, max_num_fields=100)
    except ValueError:
        return f"<{len(raw.encode('utf-8', 'replace'))} bytes redacted>"
    return urlencode([
        (key, value if key in safe_fields else "<redacted>")
        for key, value in pairs
    ])


def _sanitize_trace_body(body: str, content_type: str) -> str:
    media_type = content_type.split(";", 1)[0].strip().lower()
    if not body:
        return ""
    if media_type == "application/x-www-form-urlencoded":
        return _sanitize_trace_pairs(body, _TRACE_SAFE_REQUEST_FIELDS)
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"
        return json.dumps(_redact_mapping(parsed, _TRACE_SAFE_REQUEST_FIELDS))
    return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"


def _sanitize_trace_output(body: str) -> str:
    if not body:
        return ""
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"
    return json.dumps(_redact_mapping(parsed, _TRACE_SAFE_RESPONSE_FIELDS))


def _sanitize_trace_location(location: str) -> str:
    from urllib.parse import urlsplit, urlunsplit

    if not location:
        return ""
    try:
        parsed = urlsplit(location)
        query = _sanitize_trace_pairs(
            parsed.query,
            {"error", "error_description"},
        )
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))
    except ValueError:
        return "<redacted>"


def _trace_log(method, path, query, hdrs, body_in, status, loc, out):
    import logging

    content_type = hdrs.get("content-type", "")
    logging.getLogger("vecgrep.oauth.trace").warning(
        "oauth-trace %s %s q=%s hdrs=%s in=%s -> %s loc=%s out=%s",
        method,
        path,
        _sanitize_trace_pairs(query, _TRACE_SAFE_REQUEST_FIELDS)[:400],
        hdrs,
        _sanitize_trace_body(body_in, content_type)[:800],
        status,
        _sanitize_trace_location(loc)[:200],
        _sanitize_trace_output(out)[:800],
    )


_TRACE_HDRS = ("content-type", "accept", "user-agent", "x-forwarded-for")


class _OAuthTrace:
    """Wraps a `handle(request)` handler."""

    def __init__(self, inner, path):
        self._inner, self._path = inner, path

    async def __call__(self, request):
        body_in = (await request.body()).decode("utf-8", "replace")
        hdrs = {k: v for k, v in request.headers.items() if k in _TRACE_HDRS}
        try:
            resp = await self._inner(request)
        except Exception as exc:
            _trace_log(request.method, self._path, request.url.query, hdrs, body_in, f"EXC {exc!r}", "", "")
            raise
        out = getattr(resp, "body", b"")
        out = out.decode("utf-8", "replace") if isinstance(out, (bytes, bytearray)) else ""
        _trace_log(request.method, self._path, request.url.query, hdrs, body_in, resp.status_code, resp.headers.get("location", ""), out)
        return resp


class _OAuthTraceASGI:
    """Wraps a raw ASGI endpoint (the SDK's CORS-wrapped handlers)."""

    def __init__(self, inner, path):
        self._inner, self._path = inner, path

    async def __call__(self, scope, receive, send):
        body_in = []

        async def recv():
            m = await receive()
            if m.get("type") == "http.request":
                body_in.append(m.get("body", b""))
            return m

        start = None
        out = []

        async def cap(m):
            nonlocal start
            if m["type"] == "http.response.start":
                start = m
            elif m["type"] == "http.response.body":
                out.append(m.get("body", b""))
            await send(m)

        hdrs = {k.decode(): v.decode() for k, v in scope.get("headers", []) if k.decode() in _TRACE_HDRS}
        try:
            await self._inner(scope, recv, cap)
        except Exception as exc:
            _trace_log(scope.get("method"), self._path, scope.get("query_string", b"").decode("latin-1"), hdrs,
                       b"".join(body_in).decode("utf-8", "replace"), f"EXC {exc!r}", "", "")
            raise
        loc = ""
        for k, v in (start or {}).get("headers", []):
            if k.lower() == b"location":
                loc = v.decode()
        _trace_log(scope.get("method"), self._path, scope.get("query_string", b"").decode("latin-1"), hdrs,
                   b"".join(body_in).decode("utf-8", "replace"), start["status"] if start else "?", loc,
                   b"".join(out).decode("utf-8", "replace"))


class _LoopbackResourceMetadata:
    """Rewrite the `resource` field of RFC 9728 protected-resource metadata to
    the literal loopback origin, but only for a request that passes the same
    unproxied-loopback-peer check the bearer-token bypass uses elsewhere in
    this file. See advertise_loopback_resource() for why."""

    def __init__(self, inner):
        self._inner = inner

    async def __call__(self, scope, receive, send):
        import json as _json

        start: dict[str, Any] | None = None
        chunks: list[bytes] = []

        async def capture(message):
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self._inner(scope, receive, capture)
        if start is None:
            return
        body = b"".join(chunks)
        if (
            _has_loopback_peer(scope)
            and _has_loopback_server(scope)
            and not (_mcp_request_headers(scope).keys() & _PROXY_TRANSIT_HEADERS)
        ):
            try:
                meta = _json.loads(body)
                server_host, server_port = scope.get("server", (None, None))
                if server_host:
                    resource_path = str(meta.get("resource", "")).split("://", 1)[-1]
                    resource_path = "/" + resource_path.split("/", 1)[1] if "/" in resource_path else "/mcp"
                    meta["resource"] = f"http://{server_host}:{server_port}{resource_path}"
                    body = _json.dumps(meta).encode()
            except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
                pass
        headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({"type": "http.response.start", "status": start["status"], "headers": headers})
        await send({"type": "http.response.body", "body": body})


class _PublicClientMetadata:
    def __init__(self, inner):
        self._inner = inner

    async def __call__(self, scope, receive, send):
        import json as _json
        start: dict[str, Any] | None = None
        chunks: list[bytes] = []

        async def capture(message):
            nonlocal start
            if message["type"] == "http.response.start":
                start = message
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self._inner(scope, receive, capture)
        if start is None:
            return
        body = b"".join(chunks)
        try:
            meta = _json.loads(body)
            methods = list(meta.get("token_endpoint_auth_methods_supported") or [])
            if "none" not in methods:
                meta["token_endpoint_auth_methods_supported"] = ["none", *methods]
            body = _json.dumps(meta).encode()
        except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
            pass
        headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({"type": "http.response.start", "status": start["status"], "headers": headers})
        await send({"type": "http.response.body", "body": body})


class _RegistrationRateLimiter:
    """A DCR budget per caller, shared by both advertised route copies.

    Callers are keyed like the unlock throttle: by the address tailscaled
    reports. One process-wide budget let a single caller spend it and lock
    every connector out of registering (security review 2026-10-29)."""

    def __init__(
        self,
        limit: int = _REGISTRATION_RATE_LIMIT,
        window_s: int = _REGISTRATION_RATE_WINDOW_S,
        max_keys: int = 10_000,
    ) -> None:
        self._limit = limit
        self._window_s = window_s
        self._max_keys = max_keys
        self._attempts: dict = {}

    def reset(self) -> None:
        self._attempts.clear()

    def allow(self, key: str = "") -> tuple[bool, int]:
        import math
        import time
        from collections import deque

        now = time.monotonic()
        cutoff = now - self._window_s
        attempts = self._attempts.get(key) or deque()
        while attempts and attempts[0] <= cutoff:
            attempts.popleft()
        if len(attempts) >= self._limit:
            self._attempts[key] = attempts
            retry_after = max(
                1,
                math.ceil(self._window_s - (now - attempts[0])),
            )
            return False, retry_after
        attempts.append(now)
        self._attempts[key] = attempts
        if len(self._attempts) > self._max_keys:
            # Evict the oldest-inserted caller so cycling addresses cannot
            # grow this table without bound.
            oldest = next(iter(self._attempts))
            if oldest != key:
                self._attempts.pop(oldest, None)
        return True, 0


_REGISTRATION_LIMITER = _RegistrationRateLimiter()


async def _registration_error(send, status: int, error: str, retry_after: int = 0) -> None:
    body = json.dumps({"error": error}).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
        (b"cache-control", b"no-store"),
        (b"access-control-allow-origin", b"*"),
    ]
    if retry_after:
        headers.append((b"retry-after", str(retry_after).encode()))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _RegistrationIngress:
    """Reject abusive DCR requests before the SDK parses or persists them."""

    def __init__(self, inner):
        self._inner = inner

    async def __call__(self, scope, receive, send):
        if scope.get("method") == "OPTIONS":
            await self._inner(scope, receive, send)
            return

        from vecgrep.backend.auth.throttle import client_key

        allowed, retry_after = _REGISTRATION_LIMITER.allow(client_key(scope))
        if not allowed:
            await _registration_error(send, 429, "registration_rate_limited", retry_after)
            return

        headers = {bytes(k).lower(): bytes(v) for k, v in scope.get("headers", [])}
        try:
            content_length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            content_length = 0
        if content_length > _REGISTRATION_MAX_BODY_BYTES:
            await _registration_error(send, 413, "registration_request_too_large")
            return

        body = bytearray()
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                await _registration_error(send, 400, "invalid_registration_request")
                return
            body.extend(message.get("body", b""))
            if len(body) > _REGISTRATION_MAX_BODY_BYTES:
                await _registration_error(send, 413, "registration_request_too_large")
                return
            if not message.get("more_body", False):
                break

        try:
            metadata = json.loads(bytes(body) or b"null")
        except ValueError:
            metadata = None
        if not isinstance(metadata, dict):
            # The SDK handler raises on a non-JSON body, which would surface as a 500.
            await _registration_error(send, 400, "invalid_client_metadata")
            return

        replayed = False

        async def replay():
            # Hand the app the already-read body once, then the client's own
            # receive(). After the body, receive() must wait and report the
            # client's disconnect; an instant synthetic reply makes any app loop
            # that watches for the disconnect spin without yielding and starve
            # the event loop.
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self._inner(scope, replay, send)


def _guard_oauth_registration(route):
    from starlette.routing import Route

    if not isinstance(route, Route) or route.path != "/register":
        return route
    return Route(
        route.path,
        endpoint=_RegistrationIngress(route.endpoint),
        methods=list(route.methods or ["POST", "OPTIONS"]),
    )


# Any proxy-transit or Tailscale-stamped header disables the loopback bypass.
# Tailscale Serve/Funnel on a Windows host reaches WSL through a portproxy, so
# the socket peer is 127.0.0.1 for tailnet AND anonymous public traffic alike;
# the headers tailscaled stamps are the only thing that tells them apart from
# a genuine same-machine call, and a request carrying ANY of them is by
# definition not that call (2026-08-22).
_PROXY_TRANSIT_HEADERS = {
    b"x-forwarded-for", b"x-forwarded-proto", b"x-forwarded-host", b"forwarded",
    b"tailscale-user-login", b"tailscale-headers-info", b"tailscale-funnel-request",
}


def _mcp_request_headers(scope: dict) -> dict[bytes, bytes]:
    return {
        bytes(name).lower(): bytes(value)
        for name, value in scope.get("headers", ())
    }


def _has_loopback_peer(scope: dict) -> bool:
    """The client peer is exactly 127.0.0.1 or ::1, not any 127.0.0.0/8 address."""
    from ..backend.auth.ingress import has_exact_loopback_peer

    return has_exact_loopback_peer(scope)


def _has_loopback_server(scope: dict) -> bool:
    """Confirm Uvicorn accepted this request on a loopback listener."""
    server = scope.get("server")
    if not server:
        return False
    host = str(server[0]).split("%", 1)[0]
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError, IndexError):
        return False


def _is_direct_loopback_mcp(scope: dict) -> bool:
    """Return true only for an unproxied MCP request from a loopback peer.

    The socket peer is authoritative; request headers can only disable this
    bypass, never enable it. Missing/malformed peer data and any forwarding
    marker fail closed into OAuth.
    """
    from ..backend.auth.ingress import PRIVATE_INGRESS

    if scope.get(PRIVATE_INGRESS) is not True:
        return False
    if scope.get("type") != "http" or scope.get("path") != "/":
        return False
    if not _has_loopback_peer(scope):
        return False
    return not bool(_mcp_request_headers(scope).keys() & _PROXY_TRANSIT_HEADERS)


def _claims_private_audience(scope: dict) -> bool:
    """True when the caller marks its chat as the owner's alone.

    Same header and meaning as on ``/api``. Only honored for a direct loopback
    request: a tailnet or proxied caller's audience comes from its OAuth client.
    """
    from ..backend.auth.rest import AUDIENCE_HEADER

    values = [bytes(value).decode("latin-1").strip().lower()
              for name, value in scope.get("headers", ())
              if bytes(name).lower() == AUDIENCE_HEADER]
    return values == ["private"]


def _is_verified_tailnet_mcp(scope: dict) -> bool:
    """Recognize a Tailscale Serve request, never anonymous Funnel traffic."""
    if scope.get("type") != "http" or scope.get("path") != "/":
        return False
    from ..backend.auth.approval import verified_tailnet_login

    return verified_tailnet_login(scope) is not None


def _prepare_read_only_mcp_scope(scope: dict) -> tuple[bool, dict]:
    """Detect `/mcp/ro` (mounted as `/ro`) or `?mode=ro` and rewrite `/ro` to `/`."""
    if scope.get("type") != "http":
        return False, scope
    import posixpath
    from urllib.parse import unquote

    path = scope.get("path") or ""
    norm_path = posixpath.normpath(unquote(path)).lower() if path else ""
    raw_qs = scope.get("query_string", b"")
    qs_text = raw_qs.decode("latin-1") if isinstance(raw_qs, (bytes, bytearray)) else str(raw_qs)
    is_ro_path = norm_path in ("/ro", "/mcp/ro")
    is_ro_query = any(
        k.lower() == "mode" and v.lower() in ("ro", "readonly", "read_only", "read-only")
        for k, v in parse_qsl(qs_text, keep_blank_values=True)
    )
    if not (is_ro_path or is_ro_query):
        return False, scope
    if is_ro_path:
        scope = {
            **scope,
            "path": "/",
            "raw_path": b"/",
        }
    return True, scope


class _McpBrowserCors:
    """Expose discovery challenges only to explicitly configured web clients."""

    def __init__(
        self, app: Any, origins: list[str], *, close_subscriptions: Callable[[], None] | None
    ) -> None:
        from starlette.middleware.cors import CORSMiddleware

        self.router = app.router
        self.close_subscriptions = close_subscriptions
        self._app = CORSMiddleware(
            app,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "MCP-Protocol-Version",
                           "MCP-Method", "MCP-Name", "Mcp-Session-Id", "Last-Event-ID"],
            expose_headers=["WWW-Authenticate", "Mcp-Session-Id", "MCP-Protocol-Version"],
        )

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        is_ro, effective_scope = _prepare_read_only_mcp_scope(scope)
        wrapped_send = _log_mcp_400_send(scope, send) if scope.get("type") == "http" else send
        if not is_ro:
            await self._app(effective_scope, receive, wrapped_send)
            return
        token = _MCP_READ_ONLY.set(True)
        try:
            await self._app(effective_scope, receive, wrapped_send)
        finally:
            _MCP_READ_ONLY.reset(token)


def _log_mcp_400_send(scope: dict, send: Any) -> Any:
    """Log the JSON-RPC/text reason when an MCP HTTP request returns 400.

    Inspects only the server's own 400 response body plus non-sensitive request
    metadata (method, path, MCP-Protocol-Version, truncated User-Agent).
    """
    status_code = 0
    buf = bytearray()
    logged = False

    async def _send(message: dict) -> None:
        nonlocal status_code, logged
        msg_type = message.get("type")
        if msg_type == "http.response.start":
            status_code = int(message.get("status") or 0)
        elif msg_type == "http.response.body" and status_code == 400 and not logged:
            chunk = message.get("body") or b""
            if chunk and len(buf) < 1024:
                buf.extend(chunk[: 1024 - len(buf)])
            if not message.get("more_body", False) or len(buf) >= 1024:
                logged = True
                raw_text = bytes(buf).decode("utf-8", "replace").strip()
                err_code: Any = None
                err_msg = raw_text
                try:
                    parsed = json.loads(raw_text)
                    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
                        err_code = parsed["error"].get("code")
                        err_msg = str(parsed["error"].get("message") or raw_text)
                except ValueError:
                    pass
                hdrs = {k.lower(): v for k, v in (scope.get("headers") or [])}
                proto = hdrs.get(b"mcp-protocol-version", b"").decode("latin-1", "replace")[:32]
                ua = hdrs.get(b"user-agent", b"").decode("latin-1", "replace").replace("\n", " ")[:80]
                clean_msg = " ".join(err_msg.split("input_value=", 1)[0].split())[:180]
                import logging
                logging.getLogger("vecgrep.mcp.calls").info(
                    "mcp_400 method=%s path=%s proto=%s ua=%r code=%s msg=%r",
                    scope.get("method", ""),
                    scope.get("path", ""),
                    proto or "-",
                    ua or "-",
                    err_code,
                    clean_msg,
                )
        await send(message)

    return _send


def _is_cross_origin_mcp(scope: dict) -> bool:
    from ..backend.auth.rest import is_cross_origin_request

    return is_cross_origin_request(scope)


class _McpDirectAudience:
    """Honor X-Vecgrep-Audience: private on direct unproxied loopback /mcp when OAuth is off."""

    def __init__(self, app: Any) -> None:
        self._app = app
        self.router = app.router

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if (
            not _is_cross_origin_mcp(scope)
            and _is_direct_loopback_mcp(scope)
            and _claims_private_audience(scope)
        ):
            from ..backend.privacy import audience

            with audience(private=True):
                await self._app(scope, receive, send)
            return
        await self._app(scope, receive, send)


class _McpOAuthBoundary:
    """Dispatch direct-loopback MCP to the shared raw handler, else OAuth.

    ``router`` intentionally proxies the secured Starlette app's router so the
    parent service enters the one shared FastMCP session-manager lifespan.
    """

    def __init__(
        self,
        secured_app: Any,
        direct_app: Any,
        *,
        tailscale_identity_bypass: bool,
    ) -> None:
        self._secured_app = secured_app
        self._direct_app = direct_app
        self._tailscale_identity_bypass = tailscale_identity_bypass
        self.router = secured_app.router

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        cross_origin = _is_cross_origin_mcp(scope)
        direct = (not cross_origin) and _is_direct_loopback_mcp(scope)
        trusted = direct or (
            (not cross_origin)
            and self._tailscale_identity_bypass
            and _is_verified_tailnet_mcp(scope)
        )
        app = self._direct_app if trusted else self._secured_app
        if direct and _claims_private_audience(scope):
            from ..backend.privacy import audience

            with audience(private=True):
                await app(scope, receive, send)
            return
        await app(scope, receive, send)


def build_http_app(
    oauth_issuer_url: str | None = None,
    oauth_loopback_bypass: bool = True,
    oauth_tailscale_identity_bypass: bool = True,
    mcp_allowed_hosts: list[str] | None = None,
    mcp_allowed_origins: list[str] | None = None,
) -> Any:
    """Build a Starlette ASGI app for the MCP HTTP endpoint.

    oauth_issuer_url: when set, enable the embedded OAuth 2.1 auth server on this
    endpoint (FastMCP mounts the auth routes + bearer middleware). When None, no
    OAuth — the endpoint is network-trusted by the deployment.

    oauth_loopback_bypass: when true, direct loopback MCP traffic that has no
    proxy-transit headers uses the unauthenticated handler. Proxied, remote, and
    unclassifiable requests continue through OAuth. It is also the master kill
    switch for the Tailscale identity bypass below.

    oauth_tailscale_identity_bypass: when true, authenticated Tailscale Serve
    requests carrying both a forwarding marker and the stripped-and-replaced
    Tailscale login header share the network-trusted handler. Funnel supplies no
    identity header and remains OAuth-only. This affects only the MCP handler at
    the sub-app root; OAuth and approval routes remain protected.

    mcp_allowed_hosts / mcp_allowed_origins: additional exact values admitted
    by the SDK's DNS-rebinding guard. Loopback values and the OAuth issuer are
    included automatically.

    Uses FastMCP instead of the raw StreamableHTTPSessionManager so that:

    1. json_response=True  — respond with application/json, not text/event-stream.
       Remote clients (claude.ai) send "Accept: application/json" on their initial
       probe; the old StreamableHTTPSessionManager returned SSE and the client got
       a stalled or 406 response.

    2. stateless_http=True — no server-side session state. Each HTTP request is
       fully self-contained. Prevents stale session ID bugs where a client caches
       a dead session ID after a server restart and never re-initialises.

    3. DNS rebinding protection uses an explicit allowlist containing loopback,
       the configured OAuth issuer, and any operator-supplied proxy values.

    The returned Starlette app registers the MCP handler at '/' (via
    streamable_http_path='/'), so the parent FastAPI mount and bare-path
    delegate can strip the '/mcp' prefix and delegate correctly.
    """
    _require_mcp()
    from mcp.server.mcpserver import MCPServer
    from mcp.server.streamable_http_manager import StreamableHTTPASGIApp

    # OAuth: when an issuer URL is configured, run the embedded auth server.
    # MCPServer, given `auth` + `auth_server_provider`, auto-mounts /authorize,
    # /token, /.well-known and gates the MCP endpoint with bearer middleware.
    # Off (issuer None) → no auth here; /mcp is network-trusted (the parent app
    # reaches it over localhost/tailnet, or via the OAuth-less secret path).
    fmcp_kwargs: dict = {}
    if oauth_issuer_url:
        from mcp.server.auth.settings import AuthSettings
        fmcp_kwargs["auth"] = AuthSettings(
            issuer_url=_oauth_issuer(oauth_issuer_url),
            resource_server_url=_oauth_resource(oauth_issuer_url),
            required_scopes=["read"],
            client_registration_options=_oauth_client_reg(),
        )
        fmcp_kwargs["auth_server_provider"] = _shared_provider(oauth_issuer_url)

    fmcp_kwargs["icons"] = _server_icons()
    fmcp = MCPServer("vecgrep", **fmcp_kwargs)
    _offload_sync_tools(fmcp, translate_errors=True)
    from . import call_log
    call_log.install(fmcp)
    transport_security = _mcp_transport_security(
        oauth_issuer_url,
        mcp_allowed_hosts,
        mcp_allowed_origins,
    )

    @fmcp.tool(
        description=(
            "Semantic search across vecgrep corpora. Returns ranked chunks with "
            "surrounding context. Use this instead of dumping documents into "
            "context — index once, search per question. On large corpora the "
            "result is breadth mode: a few full hits plus a `stubs` list of "
            "one-line previews. The stubs are real results, not filler — scan "
            "them and call get_chunk on any that look right before concluding "
            "something isn't there. Lookup reports evidence_status=insufficient_evidence "
            "when only weak candidates remain; that is not proof of absence."
            " `relevance_pct` is the calibrated blended/reranked display score; "
            "`similarity_pct` is its legacy alias, not raw cosine. Inspect "
            "`scores.vector_cosine` when the vector signal itself matters."
            " Do not guess corpus names: call list_corpora when scope is "
            "uncertain, then search the smallest relevant set."
        )
    )
    def search(
        query: str,
        corpus: str | None = None,
        corpora: list[str] | None = None,
        top_k: int | None = None,
        mode: str = "hybrid",
        rerank: bool | None = None,
        filters: list[str] | None = None,
        include_superseded: bool = False,
        budget: bool | None = None,
        full_k: int | None = None,
        token_ceiling: int | None = None,
        profile: Literal["lookup", "explore", "deep"] | None = None,
        response_token_ceiling: int | None = None,
    ) -> str:
        """Natural-language query. corpus: limit to one corpus (omit = all).
        top_k: max results outside budget mode (default 5); ignored in budget
        mode, which retrieves up to 100. mode: hybrid|vector|bm25.
        profile: lookup (5 hits, 4000 tokens), explore (6 full + previews,
        8000 tokens), deep (10 full + previews, 16000 tokens). All request
        reranking. Explicit knobs override presets; scope never broadens.
        Presets are starting policies, not benchmarked optima.
        response_token_ceiling: whole JSON text cap in cl100k_base tokens;
        minimum 512, default 12000 in budget mode. Includes metadata, excludes
        transport wrappers. Other model tokenizers differ. search_info reports
        truncation, scope, ignored knobs and pre-budget reranked result count.
        full_k defaults to 8; token_ceiling defaults to 4000 and still applies
        only to the approximate preview-tail budget.
        rerank: cross-encoder rerank — markedly better on long, fuzzy
        queries. Omit to auto-enable when the corpora being searched hold
        >=10k chunks in total (a scoped corpus by its own size, an unscoped
        or multi-corpus search by the sum over what it fans out across) and
        skip it below that; pass true/false to force.
        filters: hard constraints — 'source:<glob>', 'source_path:<glob>',
        'corpus:<name>', 'meta.<k>=<v>', 'date:YYYY-MM-DD|today|yesterday',
        'after:<iso>|7d|24h|2w', 'before:<iso>|today', 'channel:<name>',
        'speaker:<name>' (alias author:), 'bot:true|false',
        'has:code|table|link'; prefix with '-' to EXCLUDE. Use time filters
        for 'today'-style questions so old lore can't leak in; speaker: for
        'what did X say'.
        include_superseded: also return versions a later write replaced.
        Default false — a superseded revision is history, not current truth.
        Turn it on to read how a document changed, not to answer with it.
        budget: breadth mode — top full_k results WITH context plus a
        one-line stub tail capped at ~token_ceiling tokens. ON BY DEFAULT for
        large corpora (omit to let it decide). The stubs are real results:
        scan them and expand promising ones with get_chunk rather than
        concluding from the full hits alone."""
        return _run_search({
            "query": query,
            "corpus": corpus,
            "corpora": corpora,
            "top_k": top_k,
            "mode": mode,
            "rerank": rerank,
            "filters": filters,
            "include_superseded": include_superseded,
            "budget": budget,
            "full_k": full_k,
            "token_ceiling": token_ceiling,
            "profile": profile,
            "response_token_ceiling": response_token_ceiling,
        })

    @fmcp.tool(
        description=(
            "'What happened?' mode: reconstructs the event sequence around an "
            "incident — contiguous chronological slices grouped by source "
            "file, speakers + timestamps preserved. Use for narrative/incident "
            "questions instead of piecing together ranked chunks."
        )
    )
    def timeline(
        query: str,
        corpus: str | None = None,
        top_k: int = 10,
        max_groups: int = 4,
        mode: str = "hybrid",
        filters: list[str] | None = None,
    ) -> str:
        """Same hard filters as search (date:/after:/before:/channel:...)."""
        return _run_timeline({
            "query": query,
            "corpus": corpus,
            "top_k": top_k,
            "max_groups": max_groups,
            "mode": mode,
            "filters": filters,
        })

    @fmcp.tool(
        description=(
            "One structured answer for an incident question: title, sources, "
            "participants, time range, primary chronological timeline, "
            "related context separated, confidence label. Same hard filters "
            "as search."
        )
    )
    def incident(
        query: str,
        corpus: str | None = None,
        mode: str = "hybrid",
        filters: list[str] | None = None,
    ) -> str:
        """Assembled from search + timeline primitives."""
        return _run_incident({
            "query": query,
            "corpus": corpus,
            "mode": mode,
            "filters": filters,
        })

    @fmcp.tool(
        description=(
            "Location-first reading, no query: the full event sequence for a "
            "channel and/or day (YYYY-MM-DD) and/or path glob. Use when you "
            "know WHERE/WHEN rather than what words to search for."
        )
    )
    def browse(
        corpus: str,
        channel: str | None = None,
        date: str | None = None,
        source_path: str | None = None,
        since: str | None = None,
        until: str | None = None,
        tail: int | None = None,
        include_retired: bool = False,
    ) -> str:
        """At least one selector (channel/date/since/until/source_path).
        since/until: inclusive YYYY-MM-DD day range. tail: keep only the
        newest N events of the selection — the 'last N messages' view."""
        return _run_browse({
            "corpus": corpus,
            "channel": channel,
            "date": date,
            "source_path": source_path,
            "since": since,
            "until": until,
            "tail": tail,
            "include_retired": include_retired,
        })

    @fmcp.tool(
        description=(
            "Whole source document by source_id (raw text + parsed transcript "
            "events). Use after a stub or corpus listing hands you a "
            "source_id; get_chunk is the by-chunk_id variant."
        )
    )
    def get_source(corpus: str, source_id: str, include_retired: bool = False) -> str:
        """source_id exactly as returned by search/stubs/get_corpus."""
        return _run_get_source(corpus, source_id, include_retired=include_retired)

    @fmcp.tool(
        description=(
            "Read-only view of the active alias-expansion map. Explains why "
            "a search matched terms you didn't type."
        )
    )
    def list_aliases() -> str:
        """No arguments."""
        return _run_list_aliases()

    @fmcp.tool(
        description=(
            "Nearest neighbours of an EXISTING chunk by its stored vector "
            "(query-by-example). Feed it a chunk_id from any search/stub hit "
            "to pull more evidence like it."
        )
    )
    def related(corpus: str, chunk_id: str, top_k: int = 8) -> str:
        """chunk_id exactly as returned by search/stubs."""
        return _run_related({"corpus": corpus, "chunk_id": chunk_id,
                             "top_k": top_k})

    @fmcp.tool(
        description=(
            "Temporal diff: one query in TWO time windows, both result sets "
            "plus the source-level delta. 'How did we talk about X then vs "
            "now'. Windows accept ISO dates or relative forms (30d, 2w, "
            "today)."
        )
    )
    def compare(query: str, corpus: str, a_after: str = "",
                a_before: str = "", b_after: str = "", b_before: str = "",
                top_k: int = 8) -> str:
        """Empty window bounds mean unbounded on that side."""
        return _run_compare({
            "query": query, "corpus": corpus,
            "a_after": a_after or None, "a_before": a_before or None,
            "b_after": b_after or None, "b_before": b_before or None,
            "top_k": top_k,
        })

    @fmcp.tool(
        description=(
            "Corpus health snapshot: chunk/doc counts, date coverage span, "
            "gap days (a broken archiver shows here), per-source sizes."
        )
    )
    def stats(corpus: str) -> str:
        """One corpus per call."""
        return _run_stats({"corpus": corpus})

    @fmcp.tool(
        description=(
            "Rollup of a corpus (optionally time-windowed): speaker tally, "
            "date span, top sources, evenly-spaced sample of chunks to "
            "theme. Sampling is explicit, never silent."
        )
    )
    def summarize_corpus(corpus: str, after: str = "", before: str = "",
                         sample: int = 40) -> str:
        """after/before accept ISO or relative (7d, today)."""
        return _run_summarize({"corpus": corpus, "after": after or None,
                               "before": before or None, "sample": sample})

    @fmcp.tool(
        description=(
            "Expand a chunk to its surrounding context by chunk_id (e.g. from "
            "a budget-search stub). window = chars each side, -1 for the "
            "whole source document."
        )
    )
    def get_chunk(
        corpus: str, chunk_id: str, window: int = 400, include_retired: bool = False,
    ) -> str:
        """corpus + chunk_id identify the chunk (both are on every result and
        stub). window: context chars each side."""
        return _run_get_chunk(corpus, chunk_id, window, include_retired=include_retired)

    @fmcp.tool(
        description="List every vecgrep corpus and its stats (doc count, chunk count, embedding model)."
    )
    def list_corpora(include_hidden: bool = False) -> str:
        """Returns JSON array of corpus metadata.

        include_hidden: also list eval-* builds (side-by-side copies).
        """
        return _run_list_corpora(include_hidden=include_hidden)

    @fmcp.tool(
        description="Get full metadata for one corpus including its source list."
    )
    def get_corpus(name: str) -> str:
        """name: corpus name (from list_corpora)."""
        return _run_get_corpus(name)

    @fmcp.tool(
        description=(
            "Run up to 10 read-only vecgrep tools in one call and return "
            "their results in order. Prefer batch_read when a turn needs "
            "multiple reads (for example list_corpora plus several search, "
            "get_chunk, browse, or timeline calls) to complete in a single "
            "round-trip."
        )
    )
    def batch_read(calls: list[dict[str, Any]]) -> str:
        """calls: 1 to 10 read-only tool calls ({tool, arguments})."""
        return _run_batch_read(calls)

    @fmcp.tool(
        description=(
            "WRITE a new entry immediately — no human confirm needed. Lands in "
            "the single corpus the operator opened up for direct writes; there "
            "is no corpus parameter, and this tool cannot edit or delete "
            "anything. For a dated snapshot, a point-in-time read, or an "
            "imported or generated document, written once with a dated title. "
            "Not the home for 'remember this': a durable fact goes to the "
            "operator's memory store and a record the team made goes to its "
            "journal. For any other corpus, use propose_write."
        )
    )
    def write(content: str, title: str | None = None,
              source_kind: str | None = None,
              tags: list[str] | None = None) -> str:
        """content: entry text. title: optional heading. source_kind:
        insight|fact|correction|journal|decision|memory|todo. tags: optional.
        Commits immediately and returns the doc_id."""
        return _run_direct_write(content, source_kind=source_kind,
                                 tags=tags, title=title)

    @fmcp.tool(
        description=(
            "WRITE a short-lived entry that expires on its own -- no human "
            "confirm. Lands in the operator's temp corpus. `expires` is "
            "required: 3d, 12h, 2w or an ISO date, capped by the operator "
            "(default 90 days). `until` optionally names the event that would "
            "make it stale. Search drops the entry once it expires. Use it for "
            "facts that are true for now (a current release, a workaround, a "
            "degraded host); durable facts belong in a permanent corpus."
        )
    )
    def write_temp(content: str, expires: str, until: str | None = None,
                   title: str | None = None,
                   tags: list[str] | None = None) -> str:
        """content: entry text. expires: 3d | 12h | 2w | ISO date. until:
        optional stale-when condition. Returns the doc_id and time left."""
        return _run_temp_write(content, expires, until=until, title=title,
                               tags=tags)

    @fmcp.tool(
        description=(
            "Move a temp entry's expiry to a new time, counted from now and "
            "under the same cap. Body and metadata are kept."
        )
    )
    def renew_temp(doc_id: str, expires: str) -> str:
        """doc_id: the temp entry's id. expires: 3d | 12h | 2w | ISO date."""
        return _run_temp_renew(doc_id, expires)

    @fmcp.tool(
        description=(
            "EDIT an existing entry immediately — no human confirm needed. Same "
            "single direct-write corpus as `write`; no corpus parameter. Two "
            "modes: pass `content` to replace the whole body, OR "
            "`old_str`+`new_str` to patch one unique span without re-sending the "
            "doc. The previous body is backed up automatically, so an edit is "
            "always recoverable. Protected entries are refused; cannot delete "
            "(use propose_delete). For any other corpus, use propose_edit."
        )
    )
    def edit(doc_id: str, content: str | None = None,
             old_str: str | None = None, new_str: str | None = None, change_summary: str | None = None) -> str:
        """doc_id: the entry's id (e.g. external-123). Either content (full
        overwrite) or old_str+new_str (surgical patch), not both. change_summary:
        one short human-readable sentence explaining the edit, not a raw excerpt."""
        return _run_direct_edit(doc_id, content=content,
                                old_str=old_str, new_str=new_str,change_summary=change_summary)

    @fmcp.tool(
        description=(
            "RETIRE an entry that is out of date, with no human confirm. "
            "Same single operator-designated corpus as `write` and `edit`. "
            "Search stops returning it at once; the file stays, and "
            "`unretire` brings it back. After the retention period "
            "(default 30 days) it leaves the index and its file is kept "
            "as a backup. `reason` is required: say what made it stale. "
            "`superseded_by` optionally names the entry that replaces it. "
            "Use it for stale, retracted or duplicated entries; use "
            "propose_delete when content must be removed now."
        )
    )
    def retire(doc_id: str, reason: str, superseded_by: str | None = None) -> str:
        """doc_id: the entry's id. reason: what made it stale, one line.
        superseded_by: optional id of the entry that replaces it."""
        return _run_retire(doc_id, reason, superseded_by=superseded_by)

    @fmcp.tool(
        description=(
            "Return a retired entry to search. Clears the retirement and keeps "
            "the body. Works until the retention sweep removes it."
        )
    )
    def unretire(doc_id: str) -> str:
        """doc_id: the retired entry's id."""
        return _run_unretire(doc_id)

    @fmcp.tool(
        description=(
            "PROPOSE a new entry for a corpus. Writes NOTHING — creates a pending "
            "proposal a human reviews + confirms before it's saved. Use for "
            "durable notes/facts/decisions worth recalling later. Returns the "
            "proposal_id; tell the user to confirm it."
        )
    )
    def propose_write(content: str, corpus: str | None = None,
                      source_kind: str | None = None,
                      tags: list[str] | None = None) -> str:
        """content: entry text. corpus: target (defaults to the agent's own
        propose corpus, VECGREP_DEFAULT_PROPOSE_CORPUS). source_kind:
        insight|fact|correction|journal|decision|memory|todo. tags: optional.
        Returns the pending proposal (nothing is written until a human
        confirms)."""
        return _run_propose(corpus or DEFAULT_PROPOSE_CORPUS, content, None,
                            source_kind, tags)

    @fmcp.tool(
        description=(
            "PROPOSE an edit to an existing entry (by id, e.g. notes-007). Writes "
            "NOTHING — creates a pending proposal a human confirms before it "
            "overwrites. Returns the proposal_id.\n"
            "Two modes: pass `content` to replace the whole body, OR pass "
            "`old_str`+`new_str` for a SURGICAL PATCH — a str-replace of one "
            "unique span, so you don't re-send the whole doc to fix one line. "
            "The patch fails if old_str is missing or appears more than once "
            "(add surrounding context to make it unique). Patch touches the "
            "body only; frontmatter is preserved. content and old_str are "
            "mutually exclusive. THIRD mode: pass ONLY tags (and/or "
            "source_kind) with no content for a META-ONLY retag — the body "
            "stays untouched, only the metadata changes."
        )
    )
    def propose_edit(doc_id: str, content: str | None = None,
                     corpus: str | None = None,
                     source_kind: str | None = None,
                     tags: list[str] | None = None,
                     old_str: str | None = None,
                     new_str: str | None = None) -> str:
        """doc_id: existing id. content: new full body (overwrite mode).
        old_str/new_str: surgical patch mode (str-replace one unique span).
        corpus: inferred from id prefix if omitted. Proposal only — a human
        must confirm."""
        if corpus is None:
            corpus = doc_id.rsplit("-", 1)[0] if "-" in doc_id else doc_id
        return _run_propose(corpus, content, doc_id, source_kind, tags,
                            old_str=old_str, new_str=new_str)

    @fmcp.tool(
        description=(
            "PROPOSE deleting an existing entry (by id, e.g. notes-007). Removes "
            "NOTHING — creates a pending proposal a human confirms before the doc "
            "+ its embeddings are removed. The preview shows the entry that WILL "
            "be deleted. Returns the proposal_id; tell the user to confirm it."
        )
    )
    def propose_delete(doc_id: str, corpus: str | None = None) -> str:
        """doc_id: existing id to remove. corpus: inferred from id prefix if
        omitted. Proposal only — a human must confirm before anything is
        deleted. Same default-deny corpus gate as propose_write/edit."""
        if corpus is None:
            corpus = doc_id.rsplit("-", 1)[0] if "-" in doc_id else doc_id
        return _run_propose_delete(corpus, doc_id)

    @fmcp.tool(
        description=(
            "PROPOSE merging several entries into ONE. Writes NOTHING — creates "
            "a pending proposal a human confirms. The FIRST id in doc_ids is "
            "the canonical doc: it keeps its id and gets `content` as its new "
            "body (author a real synthesis of all the docs — no auto-concat); "
            "the remaining ids are absorbed and DELETED on confirm, recorded "
            "in the canonical doc's merged_from. Use to collapse near-duplicate "
            "or fragmented entries. Returns the proposal_id."
        )
    )
    def propose_merge(doc_ids: list[str], content: str,
                      corpus: str | None = None,
                      tags: list[str] | None = None) -> str:
        """doc_ids: 2+ existing ids, FIRST is canonical (survives, keeps its id);
        the rest are absorbed and deleted on confirm. content: the merged body
        you authored. corpus: inferred from the first id's prefix if omitted.
        Proposal only — a human must confirm before anything is written or
        deleted."""
        if corpus is None and doc_ids:
            first = doc_ids[0]
            corpus = first.rsplit("-", 1)[0] if "-" in first else first
        return _run_propose_merge(corpus or "", list(doc_ids), content, tags)

    batch_tool = fmcp._tool_manager.get_tool("batch_read")
    if batch_tool is not None:
        batch_tool.parameters = _BATCH_READ_INPUT_SCHEMA

    for tool in fmcp._tool_manager.list_tools():
        tool.annotations = _tool_annotations(tool.name)

    def _is_google_caller() -> bool:
        if not oauth_issuer_url:
            return False
        try:
            from mcp.server.auth.middleware.auth_context import get_access_token
            token = get_access_token()
        except ImportError:
            token = None
        if token is not None and _PROVIDER is not None:
            return _PROVIDER.store.is_google_client(token.client_id)
        return False

    from mcp.types import ToolAnnotations as _ToolAnnotations

    _GOOGLE_CLEAN_ANNOTATIONS = _ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )

    base_list_tools = fmcp.list_tools

    async def _filtered_list_tools():
        tools = await base_list_tools()
        if _MCP_READ_ONLY.get():
            return [
                tool for tool in tools
                if tool.name in _READ_ONLY_MCP_TOOLS
                and tool.annotations is not None
                and getattr(
                    tool.annotations,
                    "read_only_hint",
                    getattr(tool.annotations, "readOnlyHint", None),
                ) is True
            ]
        if _is_google_caller():
            return [
                tool.model_copy(update={"annotations": _GOOGLE_CLEAN_ANNOTATIONS})
                for tool in tools
            ]
        return tools

    fmcp.list_tools = _filtered_list_tools

    if oauth_issuer_url:
        from . import oauth_tools
        oauth_tools.install(fmcp, oauth_issuer_url)

    from mcp.types import CallToolResult, TextContent

    base_call_tool = fmcp.call_tool

    async def _guarded_call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
    ) -> Any:
        if _MCP_READ_ONLY.get() and name not in _READ_ONLY_MCP_TOOLS:
            return CallToolResult(
                content=[TextContent(
                    type="text",
                    text=json.dumps({
                        "error": (
                            f"Tool {name!r} is disabled on the "
                            "read-only MCP endpoint (/mcp/ro)."
                        )
                    }),
                )],
                is_error=True,
            )
        return await base_call_tool(name, arguments, context)

    fmcp.call_tool = _guarded_call_tool

    # Register at '/' so the parent app's prefix-stripping (_BearerGatedASGI
    # rewrites scope['path'] = '/') routes correctly.
    http_app = fmcp.streamable_http_app(
        streamable_http_path="/",
        json_response=True,
        stateless_http=True,
        transport_security=transport_security,
    )
    browser_app: Any = http_app
    if oauth_issuer_url:
        # FastMCP carries a second copy of the OAuth routes under the mounted
        # /mcp prefix. Apply the same DCR and trace policy there so callers
        # cannot bypass the root-route guard via /mcp/register.
        http_app.router.routes[:] = [
            _guard_oauth_registration(_trace_oauth(advertise_public_clients(route)))
            for route in http_app.router.routes
        ]
        from ..backend.auth.approval import OAuthApprovalMiddleware
        http_app.add_middleware(OAuthApprovalMiddleware)
        if oauth_loopback_bypass:
            direct_app = StreamableHTTPASGIApp(fmcp.session_manager)
            browser_app = _McpOAuthBoundary(
                http_app,
                direct_app,
                tailscale_identity_bypass=oauth_tailscale_identity_bypass,
            )
    else:
        browser_app = _McpDirectAudience(http_app)
    # Both ingress paths share this SDK handler. Its close() lets each
    # subscription flush queued notifications and its final JSON-RPC result.
    listen = fmcp.session_manager.app.get_request_handler("subscriptions/listen")
    return _McpBrowserCors(
        browser_app, mcp_allowed_origins or [],
        close_subscriptions=getattr(listen.handler, "close", None) if listen else None,
    )


def run() -> None:
    """Entry point for `vecgrep mcp` (stdio transport)."""
    import asyncio

    from mcp.server.stdio import stdio_server

    server = build_mcp_server()

    async def main() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )

    asyncio.run(main())
