"""Opt-in-only and retired documents stay behind the shared-audience boundary.

A doc tagged `opt-in-only` or `quarantine` is private enough that a shared
audience must never retrieve it through any read surface — neither via
unscoped search nor by naming its title, id, source glob, `source_id` or
`chunk_id`.

A request from a private audience (the owner's own chat, not one shared with
family or other people) sees active opt-in-only docs in ordinary reads. A
request is private when its handler marks it so (`audience(private=True)`) or
when a registered resolver says so, such as the MCP server recognising one of
the owner's own OAuth clients. A caller on this machine marks itself with
`X-Vecgrep-Audience: private`. Everything else is shared.

Retired docs (`status: retired`) are withheld from shared audiences
unconditionally (even when `include_retired=True` or `meta.status=retired` is
passed). Private audiences skip retired docs by default and can read them only
by opting in explicitly.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

OPT_IN_TAGS = frozenset({"opt-in-only", "quarantine"})
RETIRED_STATUS = "retired"

_PRIVATE: ContextVar[bool | None] = ContextVar("vecgrep_private_audience", default=None)
_RESOLVERS: list[Callable[[], bool]] = []


def register_audience_resolver(resolver: Callable[[], bool]) -> None:
    """Add a check that can mark the current request private."""
    if resolver not in _RESOLVERS:
        _RESOLVERS.append(resolver)


@contextmanager
def audience(*, private: bool) -> Iterator[None]:
    """Mark the reads inside this block as from a private or shared audience."""
    token = _PRIVATE.set(private)
    try:
        yield
    finally:
        _PRIVATE.reset(token)


def private_audience() -> bool:
    marked = _PRIVATE.get()
    if marked is not None:
        return marked
    for resolver in _RESOLVERS:
        try:
            if resolver():
                return True
        except Exception:  # noqa: BLE001 - a broken resolver means shared
            continue
    return False


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1].strip()
    return text


def _tags(meta: dict | None) -> list[str]:
    raw = (meta or {}).get("tags")
    if isinstance(raw, str):
        # A tag list written as a scalar ("a, b") or a flow list ("[a, b]").
        return [_strip_quotes(t) for t in raw.strip().strip("[]").split(",")]
    if isinstance(raw, (list, tuple, set, frozenset)):
        return [_strip_quotes(str(t)) for t in raw]
    return []


def is_opt_in_only(meta: dict | None) -> bool:
    return any(t.lower() in OPT_IN_TAGS for t in _tags(meta))


def is_retired(meta: dict | None) -> bool:
    return _strip_quotes(str((meta or {}).get("status") or "")).lower() == RETIRED_STATUS


def opt_in_withheld(meta: dict | None) -> bool:
    """True when this doc is opt-in-only and the audience is shared."""
    return is_opt_in_only(meta) and not private_audience()


def is_withheld(meta: dict | None, *, include_retired: bool = False) -> bool:
    """True when this doc must be withheld from the current audience."""
    if opt_in_withheld(meta):
        return True
    return bool(is_retired(meta) and not (include_retired and private_audience()))


def opt_in_hidden(meta: dict | None, source_id: str = "",
                  filters: Iterable[str] = ()) -> bool:
    """Compatibility alias for `opt_in_withheld`.

    Shared callers cannot bypass the opt-in-only gate by supplying filters that
    name a document's title, id or source stem.
    """
    return opt_in_withheld(meta)
