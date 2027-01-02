"""MCP HTTP/OAuth middleware, DCR guards, tracing, and sync-tool offloading."""
from __future__ import annotations

import ipaddress
import json
import os as _os
import sys
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl

from ..backend.auth.scopes import MCP_READ_ONLY as _MCP_READ_ONLY
from ..backend.mutation import LockTimeout


def _server_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    return getattr(mod, name, default) if mod is not None else default


def _call_require_mcp() -> None:
    mod = sys.modules.get("vecgrep.mcp.server")
    if mod is None:
        from . import server as mod
    mod._require_mcp()


def _call_shared_provider(oauth_issuer_url: str | None = None) -> Any:
    mod = sys.modules.get("vecgrep.mcp.server")
    if mod is None:
        from . import server as mod
    return mod._shared_provider(oauth_issuer_url)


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
    gate_slots = _server_attr("MCP_GATE_SLOTS", MCP_GATE_SLOTS)
    read_gate_slots = _server_attr("MCP_READ_GATE_SLOTS", MCP_READ_GATE_SLOTS)
    write_gate = anyio.Semaphore(
        max(1, int(_os.environ.get("VECGREP_MCP_GATE_SLOTS", str(gate_slots))))
    )
    read_gate = anyio.Semaphore(
        max(
            1,
            int(
                _os.environ.get(
                    "VECGREP_MCP_READ_GATE_SLOTS",
                    _os.environ.get("VECGREP_MCP_GATE_SLOTS", str(read_gate_slots)),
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
            read_only_tools = _server_attr("_READ_ONLY_MCP_TOOLS", _READ_ONLY_MCP_TOOLS)
            gate = read_gate if tool_name in read_only_tools else write_gate

            @functools.wraps(fn)          # keeps __wrapped__, so the schema
            async def offloaded(**call):  # FastMCP derives from the signature
                                          # is the original function's
                # Bounded: one tool body stuck on a saturated disk used to
                # hold this slot indefinitely, and every later call -- even
                # ones whose body does nothing -- waited behind it forever.
                wait_s = _server_attr("MCP_GATE_WAIT_S", MCP_GATE_WAIT_S)
                with anyio.move_on_after(wait_s) as scope:
                    await gate.acquire()
                if scope.cancelled_caught:
                    busy_msg = (
                        f"vecgrep is busy: no tool slot within "
                        f"{wait_s:.0f}s. Retry, or scope the call to "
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


_REGISTRATION_MAX_BODY_BYTES = 64 * 1024
# A connector registers once. Six an hour per caller covers retries while
# setting one up, and keeps a single address from churning registrations.
_REGISTRATION_RATE_LIMIT = 6
_REGISTRATION_RATE_WINDOW_S = 3600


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
    _call_require_mcp()
    from mcp.server.auth.routes import (
        create_auth_routes,
        create_protected_resource_routes,
    )
    from pydantic import AnyHttpUrl

    from ..backend.auth.scopes import VALID_SCOPES
    issuer = _server_attr("_oauth_issuer", _oauth_issuer)(oauth_issuer_url)
    resource = _server_attr("_oauth_resource", _oauth_resource)(oauth_issuer_url)
    ro_resource = AnyHttpUrl(str(resource).rstrip("/") + "/ro")
    routes = create_auth_routes(
        provider=_call_shared_provider(oauth_issuer_url),
        issuer_url=issuer,
        client_registration_options=_server_attr("_oauth_client_reg", _oauth_client_reg)(),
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
    guard_reg = _server_attr("_guard_oauth_registration", _guard_oauth_registration)
    trace_oauth = _server_attr("_trace_oauth", _trace_oauth)
    adv_loopback = _server_attr("advertise_loopback_resource", advertise_loopback_resource)
    adv_public = _server_attr("advertise_public_clients", advertise_public_clients)
    return [
        guard_reg(trace_oauth(adv_loopback(adv_public(r))))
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
    return Route(route.path, endpoint=_JsonMetadataRewrite(route.endpoint, _rewrite_loopback_resource),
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
    return Route(route.path, endpoint=_JsonMetadataRewrite(route.endpoint, _rewrite_public_clients),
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
    from urllib.parse import urlencode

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
    safe_request_fields = _server_attr(
        "_TRACE_SAFE_REQUEST_FIELDS", _TRACE_SAFE_REQUEST_FIELDS
    )
    if media_type == "application/x-www-form-urlencoded":
        return _sanitize_trace_pairs(body, safe_request_fields)
    if media_type == "application/json" or media_type.endswith("+json"):
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"
        return json.dumps(_redact_mapping(parsed, safe_request_fields))
    return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"


def _sanitize_trace_output(body: str) -> str:
    if not body:
        return ""
    try:
        parsed = json.loads(body)
    except (TypeError, ValueError):
        return f"<{len(body.encode('utf-8', 'replace'))} bytes redacted>"
    safe_response_fields = _server_attr(
        "_TRACE_SAFE_RESPONSE_FIELDS", _TRACE_SAFE_RESPONSE_FIELDS
    )
    return json.dumps(_redact_mapping(parsed, safe_response_fields))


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
    safe_request_fields = _server_attr(
        "_TRACE_SAFE_REQUEST_FIELDS", _TRACE_SAFE_REQUEST_FIELDS
    )
    logging.getLogger("vecgrep.oauth.trace").warning(
        "oauth-trace %s %s q=%s hdrs=%s in=%s -> %s loc=%s out=%s",
        method,
        path,
        _sanitize_trace_pairs(query, safe_request_fields)[:400],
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


class _JsonMetadataRewrite:
    """ASGI wrapper that rewrites a JSON metadata response body in place."""

    def __init__(self, inner, rewrite: Callable[[dict, dict], bool]):
        self._inner = inner
        self._rewrite = rewrite

    async def __call__(self, scope, receive, send):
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
            meta = json.loads(body)
            if isinstance(meta, dict) and self._rewrite(scope, meta):
                body = json.dumps(meta).encode()
        except Exception:  # noqa: BLE001, S110 -- Tool and optional metadata failures are converted to their established protocol results.
            pass
        headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
        headers.append((b"content-length", str(len(body)).encode()))
        await send({"type": "http.response.start", "status": start["status"], "headers": headers})
        await send({"type": "http.response.body", "body": body})


def _rewrite_loopback_resource(scope: dict, meta: dict) -> bool:
    """Rewrite RFC 9728 `resource` to loopback origin for unproxied loopback requests."""
    proxy_headers = _server_attr("_PROXY_TRANSIT_HEADERS", _PROXY_TRANSIT_HEADERS)
    if not (
        _server_attr("_has_loopback_peer", _has_loopback_peer)(scope)
        and _server_attr("_has_loopback_server", _has_loopback_server)(scope)
        and not (_server_attr("_mcp_request_headers", _mcp_request_headers)(scope).keys() & proxy_headers)
    ):
        return False
    server_host, server_port = scope.get("server", (None, None))
    if not server_host:
        return False
    resource_path = str(meta.get("resource", "")).split("://", 1)[-1]
    resource_path = "/" + resource_path.split("/", 1)[1] if "/" in resource_path else "/mcp"
    meta["resource"] = f"http://{server_host}:{server_port}{resource_path}"
    return True


def _rewrite_public_clients(_scope: dict, meta: dict) -> bool:
    methods = list(meta.get("token_endpoint_auth_methods_supported") or [])
    if "none" not in methods:
        meta["token_endpoint_auth_methods_supported"] = ["none", *methods]
    return True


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

        allowed, retry_after = _server_attr("_REGISTRATION_LIMITER", _REGISTRATION_LIMITER).allow(client_key(scope))
        if not allowed:
            await _registration_error(send, 429, "registration_rate_limited", retry_after)
            return

        headers = {bytes(k).lower(): bytes(v) for k, v in scope.get("headers", [])}
        try:
            content_length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            content_length = 0
        max_body = _server_attr("_REGISTRATION_MAX_BODY_BYTES", _REGISTRATION_MAX_BODY_BYTES)
        if content_length > max_body:
            await _registration_error(send, 413, "registration_request_too_large")
            return

        body = bytearray()
        while True:
            message = await receive()
            if message.get("type") != "http.request":
                await _registration_error(send, 400, "invalid_registration_request")
                return
            body.extend(message.get("body", b""))
            if len(body) > max_body:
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
    if not _server_attr("_has_loopback_peer", _has_loopback_peer)(scope):
        return False
    proxy_headers = _server_attr("_PROXY_TRANSIT_HEADERS", _PROXY_TRANSIT_HEADERS)
    return not bool(_server_attr("_mcp_request_headers", _mcp_request_headers)(scope).keys() & proxy_headers)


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
        is_ro, effective_scope = _server_attr("_prepare_read_only_mcp_scope", _prepare_read_only_mcp_scope)(scope)
        wrapped_send = _server_attr("_log_mcp_400_send", _log_mcp_400_send)(scope, send) if scope.get("type") == "http" else send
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
            not _server_attr("_is_cross_origin_mcp", _is_cross_origin_mcp)(scope)
            and _server_attr("_is_direct_loopback_mcp", _is_direct_loopback_mcp)(scope)
            and _server_attr("_claims_private_audience", _claims_private_audience)(scope)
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
        cross_origin = _server_attr("_is_cross_origin_mcp", _is_cross_origin_mcp)(scope)
        direct = (not cross_origin) and _server_attr("_is_direct_loopback_mcp", _is_direct_loopback_mcp)(scope)
        trusted = direct or (
            (not cross_origin)
            and self._tailscale_identity_bypass
            and _server_attr("_is_verified_tailnet_mcp", _is_verified_tailnet_mcp)(scope)
        )
        app = self._direct_app if trusted else self._secured_app
        if direct and _server_attr("_claims_private_audience", _claims_private_audience)(scope):
            from ..backend.privacy import audience

            with audience(private=True):
                await app(scope, receive, send)
            return
        await app(scope, receive, send)
