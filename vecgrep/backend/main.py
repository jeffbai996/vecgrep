"""FastAPI app. Mounts /api routes; serves the React frontend from
vecgrep/frontend/dist/ when present; mounts /mcp for MCP-over-HTTP when
the optional `mcp` extra is installed.
"""
from __future__ import annotations

from .oauth_ui import theme_css, render_navigation

import contextlib
import hmac
import html
import logging
import secrets
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Mount, Route

from .. import __version__
from .api.admin import router as admin_router
from .api.routes import public_router, router
from .auth.approval import (
    APPROVAL_COOKIE,
    CONSENT_COOKIE,
    REQUEST_COOKIE,
    TAILNET_INTENT_COOKIE,
    OAuthApprovalMiddleware,
    approval_cookie_value,
    oauth_callback_origin,
    safe_authorize_target,
    tailnet_approval_intent,
    verified_tailnet_login,
)
from .auth.redirects import (
    check_consent,
    consent_proof,
    invalid_request,
    remember_consent,
    resolve_authorization,
    unique_form,
)
from .auth.rest import RestAudienceMiddleware, TokenlessRestHostMiddleware
from .auth.throttle import UNLOCK_FAILURES, client_key
from .auth.ingress import PUBLIC_INGRESS


def _public_ingress(request: Request) -> bool:
    """True on the public OAuth listener. The ingress middleware passes
    /.well-known/* through for the OAuth documents; anything else under it
    reaches the UI catch-all, which must not answer there."""
    return request.scope.get(PUBLIC_INGRESS) is True

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"

logger = logging.getLogger(__name__)
# httpx logs every request at INFO, and the server makes one to qdrant for
# each corpus of each search: ~18k journal lines per 6 h on one server, a share
# of a 1 GB journal that then held only ~36 h of history. Failures still log.
logging.getLogger("httpx").setLevel(logging.WARNING)


def _try_build_mcp_http_app() -> Any | None:
    """Best-effort build of the MCP HTTP sub-app. Returns None when the
    `mcp` extra isn't installed — callers should log and skip mounting.
    """
    try:
        from ..mcp.server import build_http_app
    except Exception as e:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app. pragma: no cover - defensive
        logger.warning("MCP HTTP endpoint disabled: %s", e)
        return None
    from .config import get_settings
    s = get_settings()
    issuer = s.oauth_issuer_url if s.oauth_enabled else None
    if s.oauth_enabled and not issuer:
        logger.warning("VECGREP_OAUTH_ENABLED set but no issuer URL; OAuth off.")
    try:
        return build_http_app(
            oauth_issuer_url=issuer,
            oauth_loopback_bypass=s.oauth_loopback_bypass,
            oauth_tailscale_identity_bypass=s.oauth_tailscale_identity_bypass,
            mcp_allowed_hosts=s.mcp_allowed_hosts,
            mcp_allowed_origins=s.mcp_allowed_origins,
        )
    except RuntimeError as e:
        # build_http_app raises RuntimeError when the mcp extra is missing
        # (the helpful "pip install vecgrep[mcp]" message).
        logger.warning("MCP HTTP endpoint disabled: %s", e)
        return None


class _McpBareDelegate:
    """Raw-ASGI endpoint for the slashless `/mcp`: rewrite the path to `/` and
    hand the request to the MCP sub-app's root handler. Used ONLY for bare
    `/mcp` (Mount handles `/mcp/...`). Avoids a funnel-breaking redirect.

    Class-not-function: Starlette treats a function endpoint as `func(request)`,
    only a class instance as a raw ASGI `(scope, receive, send)` callable.
    """

    def __init__(self, asgi_app: Callable[..., Any]) -> None:
        self._app = asgi_app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            scope = dict(scope)
            scope["path"] = "/"
            scope["raw_path"] = b"/"
        await self._app(scope, receive, send)


def _backup_loop(stop: threading.Event, config_file: Path) -> None:
    from .backup import BackupManager, BackupScheduler
    from .config import load_settings

    settings = None
    config_version = None
    while not stop.wait(30):
        try:
            try:
                stat = config_file.stat()
                version = (stat.st_mtime_ns, stat.st_ino)
            except FileNotFoundError:
                version = None
            if settings is None or version != config_version:
                settings = load_settings()
                config_version = version
            scheduler = BackupScheduler(
                BackupManager(settings),
                enabled=settings.backup_enabled,
                frequency=settings.backup_frequency,
                local_time=settings.backup_time,
                weekday=settings.backup_weekday,
                retention=settings.backup_retention,
            )
            scheduler.run_if_due()
        except Exception as exc:  # noqa: BLE001 -- A failed poll can retry on the next tick.
            logger.error("scheduled backup failed: %s", exc)


def create_app() -> FastAPI:
    mcp_http_app = _try_build_mcp_http_app()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[dict[str, Any]]:
        # The MCP streamable HTTP session manager runs as an async task
        # group — its lifespan must be entered for the /mcp endpoint to
        # serve. When mcp_http_app is None (extra not installed), we
        # still need a no-op lifespan so the app boots cleanly.
        # AnyIO's default thread-pool limiter (backs FastAPI's run_in_threadpool
        # bridge for any sync route/dependency) defaults to a size meant for a
        # dedicated host. A live instance was observed idling at 63 threads
        # under a few requests/minute — cap it to what this service actually
        # needs. Must be set here, inside the running loop: the limiter is a
        # contextvar-scoped object that doesn't exist until a loop is active,
        # so setting it from serve() before uvicorn starts has no effect.
        from anyio.to_thread import current_default_thread_limiter

        from .config import get_settings as _get_settings

        settings = _get_settings()
        current_default_thread_limiter().total_tokens = settings.thread_pool_size

        # Start loading the cross-encoder now, in the background, so the
        # first search that wants it does not pay the load inside a
        # threadpool slot. Best-effort: a box without the rerank extra logs
        # and carries on serving unreranked.
        # Skipped when the worker retires on idle: it would only be spawned
        # to be torn down again before anyone searched.
        try:
            from .rerank import ensure_warm as _warm_reranker
            from .rerank import warm_at_boot

            if warm_at_boot():
                _warm_reranker()
            else:
                logger.info("reranker is lazy: loads on first rerank, retires when idle")
        except Exception as exc:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app.
            logger.warning("reranker warm-up could not start: %s", exc)

        stop = threading.Event()
        backup_thread = threading.Thread(
            target=_backup_loop,
            args=(stop, settings.config_file),
            name="vecgrep-backups",
            daemon=True,
        )
        backup_thread.start()
        try:
            if mcp_http_app is not None:
                async with mcp_http_app.router.lifespan_context(mcp_http_app):
                    yield {"close_subscriptions": mcp_http_app.close_subscriptions}
            else:
                yield {}
        finally:
            stop.set()
            backup_thread.join(timeout=2)
            # Cache hits buffer their LRU stamps in memory to keep reads off
            # the disk; land them now so a restart does not reset the whole
            # cache to "equally cold".
            try:
                from .api.routes import flush_embed_cache_if_started

                flush_embed_cache_if_started()
            except Exception as exc:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app.
                logger.warning("embed cache flush on shutdown failed: %s", exc)
            try:
                from ..mcp.server import shutdown_service_if_started

                shutdown_service_if_started()
            except Exception as exc:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app.
                logger.warning("MCP service shutdown failed: %s", exc)
            try:
                from .rerank import shutdown_workers

                shutdown_workers()
            except Exception as exc:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app.
                logger.warning("reranker worker shutdown failed: %s", exc)

    app = FastAPI(title="vecgrep", version=__version__, lifespan=lifespan)
    # Covers both the root SDK authorize route and the duplicate mounted route
    # under /mcp. The MCP sub-app also carries this middleware when constructed
    # directly, so neither integration path can accidentally omit owner approval.
    app.add_middleware(OAuthApprovalMiddleware)
    # A loopback bind does not make a browser request local: attacker DNS can
    # rebind its origin to 127.0.0.1 while preserving an attacker-controlled
    # Host header. Tokenless REST therefore admits only explicit loopback Host
    # values; authenticated proxy deployments retain their bearer boundary.
    app.add_middleware(TokenlessRestHostMiddleware)
    # A REST caller may mark its read as from the owner's private chat.
    app.add_middleware(RestAudienceMiddleware)

    app.include_router(public_router)
    app.include_router(router)
    app.include_router(admin_router)

    if mcp_http_app is not None:
        # Mount the MCP sub-app under /mcp so ALL its sub-paths resolve — not
        # just the streamable handler at '/', but the OAuth routes the SDK adds
        # when auth is on (/authorize, /token, /.well-known/...). A path-rewriter
        # that forced everything to '/' (the old single-handler hack) would make
        # those auth routes unreachable. Mount preserves sub-paths: /mcp/ -> the
        # sub-app's '/' (MCP handler), /mcp/authorize -> its '/authorize', etc.
        app.router.routes.append(Mount("/mcp", app=mcp_http_app))
        # Mount matches /mcp/<something> but NOT bare /mcp. A redirect to /mcp/
        # breaks behind the Tailscale Funnel (absolute-from-root, drops the
        # funnel's path prefix → claude.ai loops on 307s). Instead delegate the
        # bare-/mcp request straight into the sub-app's root ('/') by ASGI,
        # rewriting the path in-process — no redirect, funnel-safe. Class
        # instance because Starlette only treats those as raw ASGI endpoints.
        app.router.routes.append(
            Route("/mcp", endpoint=_McpBareDelegate(mcp_http_app),
                  methods=["GET", "POST", "DELETE", "OPTIONS"])
        )
    else:
        logger.warning("vecgrep[mcp] extra not installed; /mcp endpoint not mounted")

    # OAuth discovery + auth routes at the ROOT, BEFORE the SPA catch-all below.
    # The SDK advertises .well-known/oauth-* at the origin root; without these
    # here the SPA fallback would answer them with HTML and break discovery.
    from .config import get_settings as _gs
    _s = _gs()
    if mcp_http_app is not None and _s.oauth_enabled and _s.oauth_issuer_url:
        try:
            from ..mcp.server import build_oauth_root_routes
            for _r in build_oauth_root_routes(_s.oauth_issuer_url):
                app.router.routes.append(_r)
        except Exception as e:  # noqa: BLE001 -- Optional transport, warm-up and background cleanup failures are reported without stopping the app. pragma: no cover - defensive
            logger.warning("OAuth root routes not mounted: %s", e)

        async def _unlock_context(next_target: str) -> dict:
            """Who is asking, and for what — read off the authorize target so
            the owner approves a named client with named permissions, not a
            blank form."""
            from urllib.parse import urlsplit

            from ..mcp.server import _shared_provider
            resolved = await resolve_authorization(next_target, _shared_provider())
            q = {key: [value] for key, value in resolved["query"].items()}
            from .auth.scopes import (
                VALID_SCOPES,
                UnsupportedScope,
                effective_scopes,
                is_ro_resource,
            )

            name = resolved["client"]
            resource_raw = (q.get("resource") or [""])[0]
            read_only_resource = is_ro_resource(resource_raw)
            requested = (
                [x for x in q["scope"][0].split() if x]
                if "scope" in q else None
            )
            try:
                scopes = effective_scopes(
                    requested,
                    valid_scopes=("read",) if read_only_resource else VALID_SCOPES,
                )
            except UnsupportedScope:
                # The SDK will reject the authorize request. Do not present an
                # unsupported permission as something the owner can grant.
                scopes = []
            resource_path = urlsplit(resource_raw).path.rstrip("/")
            if resource_path.endswith("/ro"):
                resource_path = resource_path[:-3].rstrip("/")
            service = "vecgrep"
            if resource_path and not resource_path.endswith("/vecgrep-mcp"):
                import os

                raw_labels = os.environ.get("VECGREP_OAUTH_RESOURCE_LABELS", "")
                for item in raw_labels.split(","):
                    suffix, sep, label = item.strip().partition("=")
                    if sep and suffix and label and resource_path.endswith(suffix.strip().rstrip("/")):
                        service = label.strip()
                        break
            return {
                **resolved,
                "client": name,
                "scopes": scopes,
                "service": service,
                "read_only_resource": read_only_resource,
            }

        _SCOPE_COPY = {
            "read": ("Search and read", "your indexed corpora"),
            "propose": ("Save and edit notes", "write to enabled corpora; deletion proposals still require confirmation"),
        }

        def _unlock_form(
            next_target: str,
            *,
            error: bool = False,
            ctx: dict | None = None,
            tailnet_login: str | None = None,
            throttled: int = 0,
            nonce: str = "",
        ) -> HTMLResponse:
            safe_next = html.escape(safe_authorize_target(next_target), quote=True)
            ctx = ctx or {"client": "", "scopes": ["read"]}
            client = html.escape(ctx.get("client") or "")
            raw_service = ctx.get("service") or "vecgrep"
            service = html.escape(raw_service)
            heading = f"Connect {client} to {raw_service}" if client else f"Connect to {raw_service}"
            from urllib.parse import urlencode
            from urllib.parse import urlsplit as _us
            host = html.escape(_us(_gs().oauth_issuer_url or "").hostname or "")
            scope_copy = (
                _SCOPE_COPY
                if raw_service == "vecgrep"
                else {
                    "read": ("Read access", f"query {raw_service} tools and resources"),
                    "propose": ("Write and propose", f"run state-changing tools on {raw_service}"),
                }
            )
            display_scopes = ctx.get("scopes", ["read"])
            expand_access = (
                raw_service == "vecgrep"
                and not ctx.get("read_only_resource")
                and display_scopes == ["read"]
            )
            if expand_access:
                display_scopes = ["read", "propose"]
            rows = "".join(
                f'<li><span class="dot"></span><span><b>{html.escape(scope_copy.get(sc, (sc, ""))[0])}</b>'
                f'<small>{html.escape(scope_copy.get(sc, (sc, ""))[1])}</small></span></li>'
                for sc in display_scopes
            )
            private_url = _gs().oauth_tailnet_approval_url
            issuer = _us(_gs().oauth_issuer_url or "")
            public_origin = f"{issuer.scheme}://{issuer.netloc}"
            post_url = "/oauth/unlock"
            tailnet_link = ""
            if private_url and not tailnet_login:
                href = html.escape(private_url + "?" + urlencode({"next": safe_authorize_target(next_target)}), quote=True)
                tailnet_link = f'<a class="tailnet-link" href="{href}">Approve with Tailscale</a>'
            if private_url and tailnet_login:
                post_url = public_origin + "/oauth/unlock"
            if throttled:
                error_copy = "Too many attempts. Wait a minute and try again."
            elif tailnet_login:
                error_copy = "That approval expired. Review the request and try again."
            else:
                error_copy = "That code wasn't accepted."
            error_html = (
                """<div class="err" role="alert">
<svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
<circle cx="7" cy="7" r="6" stroke="currentColor" stroke-width="1.3"/>
<path d="M7 4v3.4" stroke="currentColor" stroke-width="1.3" stroke-linecap="round"/>
<circle cx="7" cy="9.6" r="0.8" fill="currentColor"/></svg>
<span>""" + html.escape(error_copy) + """</span></div>"""
                if error or throttled else ""
            )
            intent: str | None = None
            access_choice = ' name="access" value="read-write"' if expand_access else ""
            approve_button = f'<button type="submit"{access_choice}>Approve &amp; continue</button>'
            if tailnet_login:
                intent = tailnet_approval_intent(
                    _gs().oauth_approval_token or "",
                    tailnet_login,
                    safe_authorize_target(next_target),
                )
                approval_copy = "Approve this request from your verified Tailscale session."
                controls = f"""<input type="hidden" name="tailnet_intent" value="{intent}">
{approve_button}"""
                if private_url:
                    controls += f'<input type="hidden" name="tailnet_login" value="{html.escape(tailnet_login, quote=True)}">'
            elif ctx.get("browser_approved"):
                approval_copy = "Approve this connection to continue."
                controls = approve_button
            else:
                approval_copy = "Enter the owner approval code to allow it."
                controls = f"""<label for="token">Owner approval code</label>
<input id="token" name="token" type="password" autocomplete="current-password" placeholder="••••••••" required autofocus>
{approve_button}"""
            redirect_uri = ctx.get("redirect_uri", "")
            callback_origin = oauth_callback_origin("/authorize?" + urlencode({"redirect_uri": redirect_uri}))
            form_action = "'self'" + (f" {callback_origin}" if callback_origin else "")
            if private_url and tailnet_login:
                form_action += f" {public_origin}"
            # Name where the approval sends the code. A registered client chooses
            # its own client_name; show the exact SDK-resolved callback so the
            # destination cannot be hidden behind that label.
            destination = html.escape(redirect_uri)
            destination_copy = (
                f"After approval the connection returns to <b>{destination}</b>. " if destination else ""
            )
            nonce = nonce or secrets.token_urlsafe(24)
            proof = consent_proof(_gs().oauth_approval_token or "", safe_authorize_target(next_target), redirect_uri, nonce)
            form_html = f'<form method="post" action="{html.escape(post_url, quote=True)}"><input type="hidden" name="next" value="{safe_next}"><input type="hidden" name="consent" value="{proof}">{controls}</form>'
            if tailnet_link:
                opened = " open" if error or throttled else ""
                form_html = tailnet_link + f'<details{opened}><summary>Use approval code</summary>{form_html}</details>'
                if not error and not throttled:
                    approval_copy = "Approve from your connected Tailscale device."
            # No <script> anywhere on purpose: the CSP below is default-src 'none'
            # with only style-src 'unsafe-inline' allowed, so this stays a plain
            # POST form with zero script surface on the one page that gates real
            # write-capable MCP access. All interaction (hover/focus/press) is
            # CSS-only. `form-action` also admits the registered callback origin:
            # Safari applies it across the POST -> authorize -> callback redirect
            # chain and otherwise leaves the owner staring at this page. No web
            # fonts either — default-src 'none' would block the
            # fetch anyway, and the system stack renders instantly with no FOUC.
            # Palette follows vecgrep's violet vector mark and dark search UI.
            body = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>{html.escape(heading)}</title>
<style>
:root {{
  --bg: #0b0d10; --bg-2: #121019; --bg-3: #1b1726;
  --fg: #e6e8eb; --fg-2: #9aa2ad; --muted: #9690a5; --line: #30283e;
  --accent: #a78bfa; --accent-hi: #c4b5fd; --accent-ring: rgba(167,139,250,0.28); --accent-wash: rgba(167,139,250,0.10);
  --bad: #f85149; --bad-soft: rgba(248,81,73,0.10); --bad-border: rgba(248,81,73,0.35);
  --font: -apple-system, BlinkMacSystemFont, "Segoe UI Variable", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}}
* {{ box-sizing: border-box; }}
html, body {{ height: 100%; }}
body {{
  margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px;
  background: var(--bg); color: var(--fg); font-family: var(--font); -webkit-font-smoothing: antialiased;
}}
body::before {{
  content: ""; position: fixed; inset: 0; pointer-events: none;
  background: radial-gradient(60% 40% at 50% 0%, var(--accent-wash), transparent 70%);
}}
main {{ position: relative; width: 100%; max-width: 400px; }}
.brand {{ display: flex; align-items: center; gap: 10px; margin: 0 4px 14px; color: var(--fg-2); font-size: 0.78rem; letter-spacing: 0.04em; text-transform: uppercase; }}
.brand .mark {{ width: 22px; height: 22px; display: grid; place-items: center; border-radius: 6px; background: var(--bg-3); border: 1px solid var(--line); color: var(--accent); }}
.brand b {{ color: var(--fg); font-weight: 600; letter-spacing: 0; text-transform: none; font-size: 0.85rem; }}
.card {{ background: var(--bg-2); border: 1px solid var(--line); border-radius: 14px; padding: 28px 26px 24px; box-shadow: 0 30px 80px -40px rgba(0,0,0,0.8); }}
h1 {{ font-size: 1.15rem; font-weight: 650; margin: 0 0 6px; letter-spacing: -0.01em; }}
p.sub {{ margin: 0 0 18px; color: var(--fg-2); font-size: 0.86rem; line-height: 1.5; }}
ul.scopes {{ list-style: none; margin: 0 0 22px; padding: 12px 14px; border: 1px solid var(--line); border-radius: 10px; background: var(--bg-3); display: grid; gap: 10px; }}
ul.scopes li {{ display: flex; gap: 10px; align-items: flex-start; font-size: 0.84rem; line-height: 1.35; }}
ul.scopes .dot {{ flex: none; width: 7px; height: 7px; margin-top: 6px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 3px var(--accent-wash); }}
ul.scopes b {{ display: block; font-weight: 600; color: var(--fg); }}
ul.scopes small {{ display: block; color: var(--muted); font-size: 0.76rem; }}
label {{ display: block; font-size: 0.7rem; font-weight: 600; color: var(--fg-2); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px; }}
input[type="password"] {{
  width: 100%; background: var(--bg-3); border: 1px solid var(--line); border-radius: 10px;
  padding: 13px 14px; color: var(--fg); font: inherit; font-family: var(--mono); font-size: 0.95rem; letter-spacing: 0.08em;
  transition: border-color 120ms ease, box-shadow 120ms ease;
}}
input[type="password"]::placeholder {{ color: var(--muted); letter-spacing: 0.2em; }}
input[type="password"]:focus-visible {{ outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-ring); }}
button, .tailnet-link {{
  width: 100%; margin-top: 14px; padding: 13px 16px; border-radius: 10px; border: none;
  background: var(--accent); color: #1c1033; font: inherit; font-weight: 650; font-size: 0.92rem; letter-spacing: 0.01em;
  cursor: pointer; transition: background-color 120ms ease, transform 60ms ease;
}}
button:hover, .tailnet-link:hover {{ background: var(--accent-hi); }}
button:active {{ transform: scale(0.985); }}
button:focus-visible, .tailnet-link:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 3px; }}
.tailnet-link {{ display: block; box-sizing: border-box; text-align: center; text-decoration: none; }}
summary {{ margin-top: 18px; cursor: pointer; color: var(--fg-2); font-size: 0.8rem; }}
.err {{ display: flex; gap: 8px; align-items: center; margin: 0 0 16px; background: var(--bad-soft); border: 1px solid var(--bad-border); color: var(--bad); border-radius: 10px; padding: 10px 12px; font-size: 0.8rem; }}
.err svg {{ flex: none; }}
footer {{ margin: 16px 4px 0; display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--muted); letter-spacing: 0.04em; }}
.brand {{ flex-wrap: wrap; }} .brand b {{ font-family: var(--mono); }}
.brand span:last-child {{ overflow-wrap: anywhere; text-transform: none; letter-spacing: 0; }}
h1, p.sub {{ overflow-wrap: anywhere; }} input[type="password"] {{ font-size: 16px; }}
@media(max-width:440px) {{ body {{ padding:20px 16px; }} .card {{ padding:24px 20px; }} footer {{ gap:12px; flex-wrap:wrap; }} }}
</style><style>{theme_css()}</style>
<body>
<main>
<div class="brand">
<span class="mark"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 19L19 5M10 5h9v9"/></svg></span>
<b>{service}</b><span>{host}</span>
</div>
<div class="card">
<h1>{html.escape(heading)}</h1>
<p class="sub">{("<b>" + client + "</b> is asking for access. ") if client else ""}{destination_copy}{html.escape(approval_copy)}</p>
<ul class="scopes">{rows}</ul>
{error_html}{form_html}
</div>
<footer><span>OAuth 2.1 · PKCE</span><span>approval lasts a year</span></footer>
</main>
</body></html>"""
            response = HTMLResponse(
                body,
                status_code=429 if throttled else 401 if error else 200,
                headers={
                    "Cache-Control": "no-store",
                    "Content-Security-Policy": (
                        "default-src 'none'; style-src 'unsafe-inline'; font-src data:; "
                        f"form-action {form_action}; base-uri 'none'; "
                        "frame-ancestors 'none'"
                    ),
                    # Preserve the private Origin on the cross-port POST. Browsers
                    # replace it with null under no-referrer; strict-origin still
                    # withholds the authorization query and its state/PKCE values.
                    "Referrer-Policy": (
                        "strict-origin" if private_url and tailnet_login else "no-referrer"
                    ),
                    "X-Content-Type-Options": "nosniff",
                },
            )
            if throttled:
                response.headers["Retry-After"] = str(throttled)
            if tailnet_login and intent is not None:
                response.set_cookie(
                    TAILNET_INTENT_COOKIE,
                    intent,
                    max_age=10 * 60,
                    secure=True,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
            if not throttled:
                response.set_cookie(CONSENT_COOKIE, nonce, max_age=600, secure=True,
                                    httponly=True, samesite="strict", path="/")
            return response

        @app.get("/oauth/unlock", response_class=HTMLResponse)
        async def oauth_unlock(request: Request, next: str = "/authorize", method: str = ""):
            if len(request.query_params.getlist("next")) > 1:
                raise invalid_request()
            target = safe_authorize_target(next)
            ctx = await _unlock_context(target)
            ctx["browser_approved"] = hmac.compare_digest(
                request.cookies.get(APPROVAL_COOKIE, ""),
                approval_cookie_value(_gs().oauth_approval_token or ""))
            login = verified_tailnet_login(request.scope)
            private_url = _gs().oauth_tailnet_approval_url
            if private_url and not login and method != "code":
                from urllib.parse import urlencode, urlsplit

                # Moving to the identity-bearing listener is routing, not
                # consent. Ask once there, after the identity is verified.
                private = urlsplit(private_url)
                if request.url.netloc != private.netloc:
                    return RedirectResponse(
                        private_url + "?" + urlencode({"next": target}),
                        status_code=303,
                        headers={"Cache-Control": "no-store"},
                    )
            return _unlock_form(
                target,
                ctx=ctx,
                nonce=request.cookies.get(CONSENT_COOKIE, ""),
                tailnet_login=login,
            )

        @app.post("/oauth/unlock")
        async def oauth_unlock_submit(request: Request):
            content_type = request.headers.get("content-type", "").split(";", 1)[0]
            body = await request.body()
            if content_type != "application/x-www-form-urlencoded" or len(body) > 8192:
                raise invalid_request()
            fields = {key: [value] for key, value in unique_form(body).items()}
            access = (fields.get("access") or ["requested"])[0]
            if access not in {"requested", "read-write"}:
                raise invalid_request()
            # .strip(): the owner pastes this from a terminal (grep output,
            # a copied env line), and that copy near-universally carries a
            # trailing newline or trailing space. `expected` was already
            # stripped; `provided` wasn't, so a clean correct paste failed
            # hmac.compare_digest on whitespace alone.
            provided = (fields.get("token") or [""])[0].strip()
            next_target = safe_authorize_target((fields.get("next") or [""])[0])
            expected = _gs().oauth_approval_token or ""
            ctx = await _unlock_context(next_target)
            if not (check_consent(expected, next_target, ctx["redirect_uri"],
                                  request.cookies.get(CONSENT_COOKIE, ""),
                                  (fields.get("consent") or [""])[0])
                    or check_consent(expected, next_target, ctx["redirect_uri"],
                                     request.cookies.get(REQUEST_COOKIE, ""))):
                raise invalid_request()

            tailnet_login = verified_tailnet_login(request.scope)
            attempts_key = client_key(request.scope)
            retry_after = UNLOCK_FAILURES.retry_after(attempts_key)
            if retry_after:
                return _unlock_form(
                    next_target,
                    throttled=retry_after,
                    ctx=await _unlock_context(next_target),
                    nonce=request.cookies.get(CONSENT_COOKIE, ""),
                    tailnet_login=tailnet_login,
                )
            # A private Serve page can post its signed approval to the public
            # origin. Cookies span ports; identity headers never cross this boundary.
            handoff_login = (fields.get("tailnet_login") or [""])[0]
            private_url = _gs().oauth_tailnet_approval_url
            approval_login = tailnet_login
            if not tailnet_login and private_url and handoff_login:
                from urllib.parse import urlsplit
                private = urlsplit(private_url)
                if request.headers.get("origin") == f"{private.scheme}://{private.netloc}":
                    approval_login = handoff_login
            provided_intent = (fields.get("tailnet_intent") or [""])[0]
            cookie_intent = request.cookies.get(TAILNET_INTENT_COOKIE, "")
            expected_intent = (
                tailnet_approval_intent(expected, approval_login, next_target)
                if approval_login
                else ""
            )
            # Browsers can resubmit the consent form after returning from a
            # callback. The first submission consumes its intent cookie, but
            # the approved browser still has authority. Keep checking the
            # signed target, identity and origin on a repeated submission.
            browser_approved = bool(
                expected
                and hmac.compare_digest(
                    request.cookies.get(APPROVAL_COOKIE, ""),
                    approval_cookie_value(expected),
                )
            )
            tailnet_approved = bool(
                provided_intent
                and expected_intent
                and hmac.compare_digest(provided_intent, expected_intent)
                and (
                    hmac.compare_digest(cookie_intent, expected_intent)
                    or browser_approved
                )
            )
            code_approved = bool(
                provided and hmac.compare_digest(provided, expected.strip())
            )
            remembered_approved = browser_approved and not provided and not provided_intent and not handoff_login
            if not tailnet_approved and not code_approved and not remembered_approved:
                if provided:
                    # Only a guessed code counts; a stale one-click intent is not a guess.
                    UNLOCK_FAILURES.record_failure(attempts_key)
                return _unlock_form(
                    next_target,
                    error=True,
                    ctx=await _unlock_context(next_target),
                    nonce=request.cookies.get(CONSENT_COOKIE, ""),
                    tailnet_login=tailnet_login,
                )
            if access == "read-write":
                if (
                    ctx.get("service") != "vecgrep"
                    or ctx.get("read_only_resource")
                    or ctx.get("scopes") != ["read"]
                ):
                    raise invalid_request()
                from .auth.scopes import approve_write_request
                from ..mcp.server import _shared_provider
                next_target = await approve_write_request(next_target, _shared_provider())
            # Finish the form navigation on our origin. Otherwise browsers
            # apply its form-action policy to the client's callback redirects.
            from urllib.parse import urlencode

            response = RedirectResponse(
                "/oauth/continue?" + urlencode({"next": next_target}),
                status_code=303,
            )
            response.set_cookie(
                APPROVAL_COOKIE,
                approval_cookie_value(expected),
                max_age=365 * 86400,  # a year
                secure=True,
                httponly=True,
                samesite="strict",
                path="/",
            )
            response.delete_cookie(
                TAILNET_INTENT_COOKIE,
                path="/",
                secure=True,
                httponly=True,
                samesite="strict",
            )
            response.set_cookie(REQUEST_COOKIE, remember_consent(request.cookies.get(REQUEST_COOKIE, ""),
                                    consent_proof(expected, next_target, ctx["redirect_uri"])),
                                max_age=600, secure=True, httponly=True, samesite="strict", path="/")
            response.headers["Cache-Control"] = "no-store"
            return response

        @app.get("/oauth/continue", response_class=HTMLResponse)
        async def oauth_continue(request: Request, next: str = "/authorize") -> HTMLResponse:
            secret = _gs().oauth_approval_token or ""
            approved = bool(
                secret
                and hmac.compare_digest(
                    request.cookies.get(APPROVAL_COOKIE, ""),
                    approval_cookie_value(secret),
                )
            )
            headers = {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": (
                    "default-src 'none'; style-src 'unsafe-inline'; font-src data:; form-action 'none'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            }
            if not approved:
                return HTMLResponse(
                    "Approval required. Please restart the connection.",
                    status_code=403,
                    headers=headers,
                )
            if len(request.query_params.getlist("next")) > 1:
                raise invalid_request()
            resolved_target = safe_authorize_target(next)
            ctx = await _unlock_context(resolved_target)
            if not check_consent(secret, resolved_target, ctx["redirect_uri"],
                                 request.cookies.get(REQUEST_COOKIE, "")):
                raise invalid_request()
            return HTMLResponse(
                render_navigation(resolved_target),
                headers=headers,
            )

    def _is_api_path(full_path: str) -> bool:
        normalized = full_path.lstrip("/")
        return normalized == "api" or normalized.startswith("api/")

    if FRONTEND_DIR.is_dir():
        assets_dir = FRONTEND_DIR / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=assets_dir),
                name="assets",
            )

        @app.get("/")
        def root() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

        # Only /assets is mounted, so anything else at the root falls through
        # to the SPA catch-all and comes back as index.html. The browser then
        # asks for /favicon.svg and is handed a page (2026-09-09).
        # One route per icon, named explicitly rather than a /{path} catch-all,
        # which would swallow every unmatched GET in the app. Only /assets is
        # mounted, so a file at the root otherwise falls through to the SPA
        # catch-all and the browser is handed a page where it wanted an image.
        #
        # Three of them because one is not enough: Safari ignores an SVG
        # apple-touch-icon, and a browser that falls back to /favicon.ico was
        # being served index.html (2026-09-09).
        def _icon_route(name: str, media: str) -> None:
            @app.get(f"/{name}", include_in_schema=False, name=f"icon_{name}")
            def _serve():
                icon_path = FRONTEND_DIR / name
                if not icon_path.is_file():
                    return PlainTextResponse("Not found", status_code=404)
                return FileResponse(icon_path, media_type=media)

        for _name, _media in (("favicon.svg", "image/svg+xml"),
                              ("favicon.ico", "image/x-icon"),
                              ("apple-touch-icon.png", "image/png")):
            _icon_route(_name, _media)

        @app.get("/{full_path:path}")
        def spa(full_path: str, request: Request):
            # SPA fallback — any unknown path serves index.html so React
            # router can take over. Unknown /api paths return 404 instead of HTML.
            if _public_ingress(request) or _is_api_path(full_path):
                return PlainTextResponse("Not found", status_code=404)
            return FileResponse(FRONTEND_DIR / "index.html")
    else:
        @app.get("/")
        def no_frontend() -> dict:
            return {
                "message": "vecgrep API is running. Frontend not built. "
                "See README for build instructions or just use the CLI.",
                "version": __version__,
            }

        @app.get("/{full_path:path}")
        def no_frontend_fallback(full_path: str, request: Request):
            # Mirror the SPA catch-all's shape while returning 404 for unknown
            # /api paths and public ingress.
            if _public_ingress(request) or _is_api_path(full_path):
                return PlainTextResponse("Not found", status_code=404)
            return no_frontend()

    from .auth.ingress import OAuthIngressMiddleware
    from .config import get_settings

    settings = get_settings()
    app.add_middleware(
        OAuthIngressMiddleware,
        private_port=settings.api_port,
        public_port=settings.oauth_public_port,
        oauth_ready=bool(settings.oauth_enabled and settings.oauth_issuer_url and mcp_http_app),
    )
    return app


app = create_app()
