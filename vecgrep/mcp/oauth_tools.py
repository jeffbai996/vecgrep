"""Publish per-tool OAuth scopes and request consent for missing grants."""
from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit


def install(server: Any, issuer_url: str) -> None:
    """Keep existing handlers, but expose recoverable authorization failures.

    Trusted local calls have no OAuth token and keep their existing behavior.
    This never extends a token: only a new owner-approved OAuth flow can do so.
    """
    from mcp.server.auth.middleware.auth_context import get_access_token
    from mcp.types import CallToolResult, TextContent, Tool

    def _is_write_tool(ann: Any) -> bool:
        if ann is None:
            return False
        read_only = getattr(ann, "read_only_hint", getattr(ann, "readOnlyHint", None))
        return read_only is False

    scopes_by_tool = {
        tool.name: ["read", "propose"]
        if _is_write_tool(tool.annotations)
        else ["read"]
        for tool in server._tool_manager.list_tools()
    }
    parsed = urlsplit(issuer_url)
    metadata_url = urlunsplit((
        parsed.scheme, parsed.netloc,
        "/.well-known/oauth-protected-resource" + parsed.path.rstrip("/"),
        "", "",
    ))
    original_list = server.list_tools
    original_call = server.call_tool

    async def list_tools() -> list[Tool]:
        tools = await original_list()
        result: list[Tool] = []
        for tool in tools:
            schemes = [{"type": "oauth2", "scopes": scopes_by_tool[tool.name]}]
            # Top-level declaration plus the Apps SDK compatibility mirror.
            result.append(
                tool.model_copy(
                    update={"meta": {**(tool.meta or {}), "securitySchemes": schemes}}
                )
            )
        return result

    async def _attach_security_schemes(ctx: Any, call_next: Any) -> Any:
        result = await call_next(ctx)
        if getattr(ctx, "method", None) == "tools/list" and isinstance(result, dict):
            tools = result.get("tools")
            if isinstance(tools, list):
                enriched = []
                for item in tools:
                    if isinstance(item, dict):
                        meta = item.get("_meta")
                        schemes = (
                            meta.get("securitySchemes")
                            if isinstance(meta, dict)
                            else None
                        )
                        if schemes is not None and "securitySchemes" not in item:
                            item = {**item, "securitySchemes": schemes}
                    enriched.append(item)
                result = {**result, "tools": enriched}
        return result

    async def call_tool(
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
    ) -> Any:
        token = get_access_token()
        required = scopes_by_tool.get(name, [])
        if token is not None and not set(required).issubset(token.scopes):
            description = "Reconnect and approve the scopes required by this tool."
            challenge = (
                f'Bearer resource_metadata="{metadata_url}", '
                'error="insufficient_scope", '
                f'error_description="{description}", '
                f'scope="{" ".join(required)}"'
            )
            return CallToolResult(
                content=[TextContent(
                    type="text",
                    text="OAuth permission required: " + " ".join(required),
                )],
                is_error=True,
                _meta={"mcp/www_authenticate": [challenge]},
            )
        return await original_call(name, arguments, context)

    server.list_tools = list_tools
    server.call_tool = call_tool
    server._lowlevel_server.middleware.append(_attach_security_schemes)
