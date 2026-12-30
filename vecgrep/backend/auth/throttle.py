"""Bound failed owner-approval code attempts on the unlock form, per client."""
from __future__ import annotations

import hashlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable

from starlette.types import Scope

_TRUSTED_PROXY_HOSTS = frozenset({"127.0.0.1", "::1"})


def client_key(scope: Scope) -> str:
    """Key attempts by the address tailscaled reports, not the socket peer.

    Funnel and Serve requests all arrive from loopback. tailscaled discards any
    X-Forwarded-For the client sent and sets its own, so the first address is
    the real client when the socket peer is a trusted local proxy. A direct
    non-loopback connection ignores X-Forwarded-For so a remote caller cannot
    spoof the header to bypass rate limits.
    """
    client = scope.get("client") or ("", 0)
    peer = str(client[0] or "")
    forwarded = ""
    if peer in _TRUSTED_PROXY_HOSTS:
        for name, value in scope.get("headers") or ():
            if bytes(name).lower() == b"x-forwarded-for":
                forwarded = value.decode("latin-1").split(",", 1)[0].strip()
                break
    address = forwarded or peer or "unknown"
    return hashlib.sha256(address.encode()).hexdigest()[:32]


class FailureWindow:
    """Sliding window of failures per key.

    Once a key has `limit` failures inside `window_s`, it stays locked until
    the oldest of them ages out. Locked attempts are not recorded, so a lock
    cannot be extended by hammering it.
    """

    def __init__(self, *, limit: int = 10, window_s: float = 60.0,
                 clock: Callable[[], float] = time.monotonic,
                 max_keys: int = 10_000) -> None:
        self._limit = max(1, int(limit))
        self._window_s = float(window_s)
        self._clock = clock
        self._max_keys = max_keys
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()

    def retry_after(self, key: str) -> int:
        """Whole seconds until `key` may try again; 0 when it is not locked."""
        with self._lock:
            now = self._clock()
            recent = self._prune(key, now)
            if len(recent) < self._limit:
                return 0
            return max(1, math.ceil(self._window_s - (now - recent[0])))

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            recent = self._prune(key, now)
            recent.append(now)
            self._failures[key] = recent
            if len(self._failures) > self._max_keys:
                self._evict_one_unlocked(key, now)

    def _evict_one_unlocked(self, keep_key: str, now: float) -> None:
        # Drop expired entries first, then prefer unlocked keys so cycling
        # source addresses cannot prematurely clear an active lock.
        for candidate in list(self._failures):
            if candidate != keep_key:
                self._prune(candidate, now)
        if len(self._failures) <= self._max_keys:
            return
        victim = next(
            (k for k, dq in self._failures.items() if k != keep_key and len(dq) < self._limit),
            None,
        )
        if victim is None:
            victim = next((k for k in self._failures if k != keep_key), None)
        if victim is not None:
            self._failures.pop(victim, None)

    def _prune(self, key: str, now: float) -> deque[float]:
        recent = self._failures.get(key)
        if recent is None:
            return deque()
        while recent and now - recent[0] >= self._window_s:
            recent.popleft()
        if not recent:
            del self._failures[key]
        return recent


UNLOCK_FAILURES = FailureWindow()
