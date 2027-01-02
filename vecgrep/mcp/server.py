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

import atexit as _atexit
import base64
import json
import os as _os
from typing import Any, Literal

from ..backend.auth.scopes import MCP_READ_ONLY as _MCP_READ_ONLY
from ..backend.config import get_settings as _get_settings
from ..backend.mutation import LockTimeout
from ..backend.privacy import register_audience_resolver as _register_audience_resolver
from ..backend.service import VecgrepService
from .oauth_middleware import _PROXY_TRANSIT_HEADERS as _PROXY_TRANSIT_HEADERS  # noqa: PLC0414
from .oauth_middleware import _READ_ONLY_MCP_TOOLS as _READ_ONLY_MCP_TOOLS  # noqa: PLC0414
from .oauth_middleware import _REGISTRATION_LIMITER as _REGISTRATION_LIMITER  # noqa: PLC0414
from .oauth_middleware import (
    _REGISTRATION_MAX_BODY_BYTES as _REGISTRATION_MAX_BODY_BYTES,  # noqa: PLC0414
)
from .oauth_middleware import _REGISTRATION_RATE_LIMIT as _REGISTRATION_RATE_LIMIT  # noqa: PLC0414
from .oauth_middleware import _REGISTRATION_RATE_WINDOW_S as _REGISTRATION_RATE_WINDOW_S  # noqa: PLC0414
from .oauth_middleware import _TRACE_HDRS as _TRACE_HDRS  # noqa: PLC0414
from .oauth_middleware import _TRACE_SAFE_REQUEST_FIELDS as _TRACE_SAFE_REQUEST_FIELDS  # noqa: PLC0414
from .oauth_middleware import _TRACE_SAFE_RESPONSE_FIELDS as _TRACE_SAFE_RESPONSE_FIELDS  # noqa: PLC0414
from .oauth_middleware import MCP_GATE_SLOTS as MCP_GATE_SLOTS  # noqa: PLC0414
from .oauth_middleware import MCP_GATE_WAIT_S as MCP_GATE_WAIT_S  # noqa: PLC0414
from .oauth_middleware import MCP_READ_GATE_SLOTS as MCP_READ_GATE_SLOTS  # noqa: PLC0414
from .oauth_middleware import ToolBusyError as ToolBusyError  # noqa: PLC0414
from .oauth_middleware import _claims_private_audience as _claims_private_audience  # noqa: PLC0414
from .oauth_middleware import _guard_oauth_registration as _guard_oauth_registration  # noqa: PLC0414
from .oauth_middleware import _has_loopback_peer as _has_loopback_peer  # noqa: PLC0414
from .oauth_middleware import _has_loopback_server as _has_loopback_server  # noqa: PLC0414
from .oauth_middleware import _is_cross_origin_mcp as _is_cross_origin_mcp  # noqa: PLC0414
from .oauth_middleware import _is_direct_loopback_mcp as _is_direct_loopback_mcp  # noqa: PLC0414
from .oauth_middleware import _is_verified_tailnet_mcp as _is_verified_tailnet_mcp  # noqa: PLC0414
from .oauth_middleware import _JsonMetadataRewrite as _JsonMetadataRewrite  # noqa: PLC0414
from .oauth_middleware import _log_mcp_400_send as _log_mcp_400_send  # noqa: PLC0414
from .oauth_middleware import _mcp_request_headers as _mcp_request_headers  # noqa: PLC0414
from .oauth_middleware import _mcp_transport_security as _mcp_transport_security  # noqa: PLC0414
from .oauth_middleware import _McpBrowserCors as _McpBrowserCors  # noqa: PLC0414
from .oauth_middleware import _McpDirectAudience as _McpDirectAudience  # noqa: PLC0414
from .oauth_middleware import _McpOAuthBoundary as _McpOAuthBoundary  # noqa: PLC0414
from .oauth_middleware import _oauth_client_reg as _oauth_client_reg  # noqa: PLC0414
from .oauth_middleware import _oauth_issuer as _oauth_issuer  # noqa: PLC0414
from .oauth_middleware import _oauth_resource as _oauth_resource  # noqa: PLC0414
from .oauth_middleware import _OAuthTrace as _OAuthTrace  # noqa: PLC0414
from .oauth_middleware import _OAuthTraceASGI as _OAuthTraceASGI  # noqa: PLC0414
from .oauth_middleware import _offload_sync_tools as _offload_sync_tools  # noqa: PLC0414
from .oauth_middleware import (
    _prepare_read_only_mcp_scope as _prepare_read_only_mcp_scope,  # noqa: PLC0414
)
from .oauth_middleware import _redact_mapping as _redact_mapping  # noqa: PLC0414
from .oauth_middleware import _registration_error as _registration_error  # noqa: PLC0414
from .oauth_middleware import _RegistrationIngress as _RegistrationIngress  # noqa: PLC0414
from .oauth_middleware import _RegistrationRateLimiter as _RegistrationRateLimiter  # noqa: PLC0414
from .oauth_middleware import _rewrite_loopback_resource as _rewrite_loopback_resource  # noqa: PLC0414
from .oauth_middleware import _rewrite_public_clients as _rewrite_public_clients  # noqa: PLC0414
from .oauth_middleware import _safe_trace_value as _safe_trace_value  # noqa: PLC0414
from .oauth_middleware import _sanitize_trace_body as _sanitize_trace_body  # noqa: PLC0414
from .oauth_middleware import _sanitize_trace_location as _sanitize_trace_location  # noqa: PLC0414
from .oauth_middleware import _sanitize_trace_output as _sanitize_trace_output  # noqa: PLC0414
from .oauth_middleware import _sanitize_trace_pairs as _sanitize_trace_pairs  # noqa: PLC0414
from .oauth_middleware import _trace_log as _trace_log  # noqa: PLC0414
from .oauth_middleware import _trace_oauth as _trace_oauth  # noqa: PLC0414
from .oauth_middleware import advertise_loopback_resource as advertise_loopback_resource  # noqa: PLC0414
from .oauth_middleware import advertise_public_clients as advertise_public_clients  # noqa: PLC0414
from .oauth_middleware import build_oauth_root_routes as build_oauth_root_routes  # noqa: PLC0414
from .read_tools import _BATCH_READ_INPUT_SCHEMA as _BATCH_READ_INPUT_SCHEMA  # noqa: PLC0414
from .read_tools import BATCH_READ_TOOLS as BATCH_READ_TOOLS  # noqa: PLC0414
from .read_tools import RERANK_AUTO_MIN_POINTS as RERANK_AUTO_MIN_POINTS  # noqa: PLC0414
from .read_tools import _build_search_info as _build_search_info  # noqa: PLC0414
from .read_tools import _corpus_chunk_counts as _corpus_chunk_counts  # noqa: PLC0414
from .read_tools import _dispatch_read_tool as _dispatch_read_tool  # noqa: PLC0414
from .read_tools import _fanout_chunk_count as _fanout_chunk_count  # noqa: PLC0414
from .read_tools import _in_default_search as _in_default_search  # noqa: PLC0414
from .read_tools import _result_payload as _result_payload  # noqa: PLC0414
from .read_tools import _run_batch_read as _run_batch_read  # noqa: PLC0414
from .read_tools import _run_browse as _run_browse  # noqa: PLC0414
from .read_tools import _run_compare as _run_compare  # noqa: PLC0414
from .read_tools import _run_get_chunk as _run_get_chunk  # noqa: PLC0414
from .read_tools import _run_get_corpus as _run_get_corpus  # noqa: PLC0414
from .read_tools import _run_get_source as _run_get_source  # noqa: PLC0414
from .read_tools import _run_incident as _run_incident  # noqa: PLC0414
from .read_tools import _run_list_aliases as _run_list_aliases  # noqa: PLC0414
from .read_tools import _run_list_corpora as _run_list_corpora  # noqa: PLC0414
from .read_tools import _run_related as _run_related  # noqa: PLC0414
from .read_tools import _run_search as _run_search  # noqa: PLC0414
from .read_tools import _run_stats as _run_stats  # noqa: PLC0414
from .read_tools import _run_summarize as _run_summarize  # noqa: PLC0414
from .read_tools import _run_timeline as _run_timeline  # noqa: PLC0414
from .read_tools import _should_budget as _should_budget  # noqa: PLC0414
from .read_tools import _should_rerank as _should_rerank  # noqa: PLC0414
from .read_tools import _vector_status as _vector_status  # noqa: PLC0414
from .write_tools import DEFAULT_PROPOSE_CORPUS as DEFAULT_PROPOSE_CORPUS  # noqa: PLC0414
from .write_tools import MAX_PROPOSAL_CONTENT_BYTES as MAX_PROPOSAL_CONTENT_BYTES  # noqa: PLC0414
from .write_tools import PROPOSE_PREVIEW_CHARS as PROPOSE_PREVIEW_CHARS  # noqa: PLC0414
from .write_tools import _allowed_propose_corpora as _allowed_propose_corpora  # noqa: PLC0414
from .write_tools import _apply_patch as _apply_patch  # noqa: PLC0414
from .write_tools import _atomic_write_private as _atomic_write_private  # noqa: PLC0414
from .write_tools import _commit_direct_edit as _commit_direct_edit  # noqa: PLC0414
from .write_tools import _commit_direct_write as _commit_direct_write  # noqa: PLC0414
from .write_tools import _corpus_doc_dir as _corpus_doc_dir  # noqa: PLC0414
from .write_tools import _direct_edit_target as _direct_edit_target  # noqa: PLC0414
from .write_tools import _direct_write_corpus as _direct_write_corpus  # noqa: PLC0414
from .write_tools import _direct_write_max_bytes as _direct_write_max_bytes  # noqa: PLC0414
from .write_tools import _direct_write_max_per_hour as _direct_write_max_per_hour  # noqa: PLC0414
from .write_tools import _direct_write_rate_ok as _direct_write_rate_ok  # noqa: PLC0414
from .write_tools import _doc_body as _doc_body  # noqa: PLC0414
from .write_tools import _finalize_proposal as _finalize_proposal  # noqa: PLC0414
from .write_tools import _fire_propose_hook as _fire_propose_hook  # noqa: PLC0414
from .write_tools import _load_direct_doc as _load_direct_doc  # noqa: PLC0414
from .write_tools import _pending_store as _pending_store  # noqa: PLC0414
from .write_tools import _read_nofollow as _read_nofollow  # noqa: PLC0414
from .write_tools import _retire_preflight as _retire_preflight  # noqa: PLC0414
from .write_tools import _run_direct_edit as _run_direct_edit  # noqa: PLC0414
from .write_tools import _run_direct_write as _run_direct_write  # noqa: PLC0414
from .write_tools import _run_propose as _run_propose  # noqa: PLC0414
from .write_tools import _run_propose_delete as _run_propose_delete  # noqa: PLC0414
from .write_tools import _run_propose_merge as _run_propose_merge  # noqa: PLC0414
from .write_tools import _run_retire as _run_retire  # noqa: PLC0414
from .write_tools import _run_temp_renew as _run_temp_renew  # noqa: PLC0414
from .write_tools import _run_temp_write as _run_temp_write  # noqa: PLC0414
from .write_tools import _run_unretire as _run_unretire  # noqa: PLC0414
from .write_tools import _save_direct_doc as _save_direct_doc  # noqa: PLC0414
from .write_tools import _temp_corpus_conflict as _temp_corpus_conflict  # noqa: PLC0414
from .write_tools import _temp_preflight as _temp_preflight  # noqa: PLC0414
from .write_tools import _write_dir as _write_dir  # noqa: PLC0414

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


_register_audience_resolver(_private_oauth_caller)
_atexit.register(lambda: _reset_service_cache())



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


def _shared_provider(oauth_issuer_url: str | None = None):
    global _PROVIDER
    if _PROVIDER is None:
        from ..backend.auth.provider import VecgrepOAuthProvider
        _PROVIDER = VecgrepOAuthProvider(
            resource=str(_oauth_resource(oauth_issuer_url)) if oauth_issuer_url else None,
        )
    return _PROVIDER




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
