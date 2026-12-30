"""Host and write-boundary checks for the tokenless REST API."""
from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from starlette.responses import PlainTextResponse

from ..config import get_settings
from .ingress import PRIVATE_INGRESS, has_exact_loopback_peer


# These POST routes only query the index. All other unsafe REST methods change
# state and must stay local when the API has no bearer token.
_READ_ONLY_POST_PATHS = frozenset({
    "/api/search", "/api/timeline", "/api/incident", "/api/browse", "/api/compare",
})
_PROXY_TRANSIT_HEADERS = frozenset({
    b"forwarded",
    b"x-forwarded-for",
    b"x-forwarded-proto",
    b"x-forwarded-host",
    b"tailscale-user-login",
    b"tailscale-headers-info",
    b"tailscale-funnel-request",
})
_EXACT_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _tokenless_write(scope: dict) -> bool:
    method = str(scope.get("method", "GET")).upper()
    if method in {"GET", "HEAD", "OPTIONS"}:
        return False
    return not (method == "POST" and scope.get("path") in _READ_ONLY_POST_PATHS)


def _direct_local_request(scope: dict, host: str, *, api_port: int) -> bool:
    if not _is_exact_loopback_host(
        host, api_port=api_port, scheme=scope.get("scheme", "http")
    ):
        return False
    if not has_exact_loopback_peer(scope):
        return False
    return not any(
        bytes(name).lower() in _PROXY_TRANSIT_HEADERS
        for name, _ in scope.get("headers", [])
    )


def _is_exact_loopback_host(
    value: str, *, api_port: int, scheme: str
) -> bool:
    if not value or value != value.strip() or any(char.isspace() for char in value):
        return False

    parsed = urlsplit(f"//{value}")
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    request_port = port if port is not None else (443 if scheme == "https" else 80)
    if request_port != api_port:
        return False

    return parsed.hostname.lower() in _EXACT_LOOPBACK_HOSTS


def _is_allowed_loopback_host(
    value: str, *, api_port: int, scheme: str
) -> bool:
    return _is_exact_loopback_host(value, api_port=api_port, scheme=scheme)


def _default_port(scheme: str) -> int | None:
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def _origin_tuple(value: str) -> tuple[str, str, int] | None:
    if not value or value == "null":
        return None
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return None
    default = _default_port(scheme)
    if default is None or not hostname:
        return None
    return (scheme, hostname, default if port is None else port)


def _host_origin_tuple(host: str, scheme: str) -> tuple[str, str, int] | None:
    if not host or host != host.strip() or any(char.isspace() for char in host):
        return None
    norm_scheme = scheme.lower()
    default = _default_port(norm_scheme)
    if default is None:
        return None
    try:
        parsed = urlsplit(f"//{host}")
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return None
    if (
        not hostname
        or parsed.username
        or parsed.password
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return None
    return (norm_scheme, hostname, default if port is None else port)


def _header_values(scope: dict, header_name: bytes) -> list[str]:
    return [
        bytes(value).decode("latin-1")
        for name, value in (scope.get("headers") or ())
        if bytes(name).lower() == header_name
    ]


def is_cross_origin_request(scope: dict) -> bool:
    """True when browser provenance headers are duplicated, malformed, or foreign.

    Compares full ``(scheme, hostname, port)`` against the single ``Host``
    header and request scheme while preserving headerless local CLI requests.
    """
    hosts = _header_values(scope, b"host")
    if len(hosts) > 1:
        return True
    fetch_sites = _header_values(scope, b"sec-fetch-site")
    if len(fetch_sites) > 1:
        return True
    if fetch_sites and fetch_sites[0].strip().lower() not in {"same-origin", "none"}:
        return True
    origins = _header_values(scope, b"origin")
    referers = _header_values(scope, b"referer")
    if len(origins) > 1 or len(referers) > 1:
        return True
    if not origins and not referers:
        return False
    if len(hosts) != 1:
        return True
    expected = _host_origin_tuple(hosts[0], str(scope.get("scheme") or "http"))
    if expected is None:
        return True
    return any(_origin_tuple(value) != expected for value in (*origins, *referers))


class TokenlessRestHostMiddleware:
    """Reject rebound hosts and proxied writes before tokenless ``/api`` dispatch."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        is_rest = path == "/api" or path.startswith("/api/")
        if scope.get("type") == "http" and is_rest:
            settings = get_settings()
            if not (settings.api_token or "").strip():
                hosts = [
                    value.decode("latin-1")
                    for name, value in scope.get("headers", [])
                    if name.lower() == b"host"
                ]
                allowed = len(hosts) == 1 and (
                    _is_allowed_loopback_host(
                        hosts[0],
                        api_port=settings.api_port,
                        scheme=scope.get("scheme", "http"),
                    )
                    or hosts[0].lower()
                    in {host.lower() for host in settings.rest_allowed_hosts}
                )
                if not allowed:
                    response = PlainTextResponse(
                        "Invalid host header", status_code=421
                    )
                    await response(scope, receive, send)
                    return

                if _tokenless_write(scope):
                    if is_cross_origin_request(scope):
                        response = PlainTextResponse(
                            "Cross-origin write request refused", status_code=403
                        )
                        await response(scope, receive, send)
                        return
                    if not _direct_local_request(
                        scope, hosts[0], api_port=settings.api_port
                    ):
                        response = PlainTextResponse(
                            "Tokenless writes require direct loopback", status_code=403
                        )
                        await response(scope, receive, send)
                        return

        await self.app(scope, receive, send)


AUDIENCE_HEADER = b"x-vecgrep-audience"


def _is_direct_loopback_rest_audience(scope: dict) -> bool:
    """True only for an unproxied same-machine request on private ingress."""
    if scope.get("type") != "http" or scope.get(PRIVATE_INGRESS) is not True:
        return False
    if not has_exact_loopback_peer(scope):
        return False
    raw_headers = scope.get("headers") or ()
    if any(bytes(name).lower() in _PROXY_TRANSIT_HEADERS for name, _ in raw_headers):
        return False
    return not is_cross_origin_request(scope)


class RestAudienceMiddleware:
    """Mark a REST read private when a direct local caller marks its chat private.

    The squad's context hooks run on this machine and know whether the chat
    they serve is the owner's alone or shared with family. This covers ``/api``
    on direct unproxied loopback requests only; remote, proxied, and public
    callers stay on the shared audience boundary.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if (
            scope.get("type") == "http"
            and (path == "/api" or path.startswith("/api/"))
            and _is_direct_loopback_rest_audience(scope)
        ):
            values = [
                bytes(value).decode("latin-1").strip().lower()
                for name, value in scope.get("headers", [])
                if bytes(name).lower() == AUDIENCE_HEADER
            ]
            if values == ["private"]:
                from ..privacy import audience
                with audience(private=True):
                    await self.app(scope, receive, send)
                return
        await self.app(scope, receive, send)
