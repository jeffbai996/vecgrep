"""One INFO line per MCP tool call: the tool name, whether it raised, and how long it took.

The HTTP transport logs each CallToolRequest without the tool name, so usage
per tool was invisible. MCPServer sends every call through its ToolManager, so
wrapping that one method covers every tool on the HTTP endpoint.
"""
from __future__ import annotations

import logging
import re
import time
import weakref
from collections.abc import Callable
from typing import Any

LOGGER_NAME = "vecgrep.mcp.calls"
logger = logging.getLogger(LOGGER_NAME)
_wrapped: weakref.WeakSet[Callable[..., Any]] = weakref.WeakSet()
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _safe_tool_name(name: Any) -> str:
    return _CONTROL_CHARS_RE.sub(" ", str(name)).strip()[:128]


def install(server: Any) -> None:
    """Log every tool call made through this MCPServer. Safe to call twice."""
    manager = server._tool_manager
    inner = manager.call_tool
    if inner in _wrapped:
        return

    async def call_tool(name: str, arguments: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        started = time.monotonic()
        outcome = "raised"
        try:
            result = await inner(name, arguments, *args, **kwargs)
            outcome = "ok"
            return result
        finally:
            logger.info("tool=%s outcome=%s ms=%d", _safe_tool_name(name), outcome,
                        (time.monotonic() - started) * 1000)

    _wrapped.add(call_tool)
    manager.call_tool = call_tool
