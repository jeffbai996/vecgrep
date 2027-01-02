from __future__ import annotations

import http.cookiejar
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .base import EmbedBackend, EmbedBackendError
from .local_usage import record

logger = logging.getLogger(__name__)

# Known dimensions so we don't have to do a probe call to set up the collection.
# If the user picks an unknown model, we fall back to a one-shot probe.
_KNOWN_DIMS = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "bge-m3": 1024,
    "all-minilm": 384,
}


# Chunks per /api/embed request. Big enough that round-trip latency stops
# dominating, small enough that one poison chunk only costs a re-embed of its
# own window on the fallback path rather than the whole document.
_MAX_BATCH = 64
# How many times one chunk may be halved when Ollama says it is too long for
# the batch, and the floor below which we stop trying and treat it as a real
# 4xx. 8 halvings take a 1 MB chunk under 4 KB.
_MAX_CLIPS = 8
_MIN_CLIP_CHARS = 64
# How long an overflow endpoint that failed is left alone before it is tried
# again. A host whose GPU has been handed to something else refuses every
# request; without a cooldown each batch would pay that round trip first.
_OVERFLOW_COOLDOWN_S = 120.0

# A query on the overflow pool gets this long before the primary takes it. The
# pool host's GPU embeds a long query in well under 100 ms where a CPU primary
# needs hundreds, but a query has a caller waiting, so a slow or asleep pool
# host must cost little: the fallback is the same embed the primary would
# have done anyway.
_QUERY_OVERFLOW_TIMEOUT_S = 1.0


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _env_seconds(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, "") or default)
    except ValueError:
        return default
    return value if value > 0 else default


def parse_overflow_urls(value: str | None) -> list[str]:
    """The overflow endpoints named by a comma-separated setting, in order."""
    return [u.strip().rstrip("/") for u in (value or "").split(",") if u.strip()]


@dataclass(eq=False)
class _Overflow:
    """One overflow endpoint and its own health.

    `benched_until`, `query_benched_until`, `in_flight`, and `bulk_in_flight`
    are read and written under the backend's pool lock, so concurrent callers
    see one consistent view of the pool.
    """

    url: str
    client: httpx.Client
    benched_until: float = 0.0
    query_benched_until: float = 0.0
    in_flight: int = field(default=0)
    bulk_in_flight: int = field(default=0)


def _is_too_long(body: str) -> bool:
    b = (body or "").lower()
    return "exceeds the context length" in b or "input length" in b


def _is_finite_vector(vec: object, expected_dim: int | None = None) -> bool:
    """True only for a non-empty list of finite numbers (no NaN/inf).

    The vector comes straight from a JSON response, so a malformed row (a
    number, a string, nulls, booleans) is refused here instead of raising
    TypeError outside the paths that fall back on a bad answer."""
    if not (isinstance(vec, list) and bool(vec)):
        return False
    if expected_dim is not None and len(vec) != expected_dim:
        return False
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
               for x in vec)


def _transport_reason(e: BaseException) -> str:
    """The route-receipt reason code for a request that never got an answer.

    `error` covers a connection that broke mid-answer (read errors, protocol
    errors): neither slow nor unreachable.
    """
    if isinstance(e, httpx.InvalidURL):
        return "invalid_url"
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.ConnectError):
        return "unreachable"
    return "error"


class _NoCookiePolicy(http.cookiejar.DefaultCookiePolicy):
    """Reject all cookies so pooled clients never store or leak session state."""

    def set_ok(self, cookie, request) -> bool:
        return False

    def return_ok(self, cookie, request) -> bool:
        return False


def make_http_client(
    *,
    timeout: httpx.Timeout | None = None,
    limits: httpx.Limits | None = None,
) -> httpx.Client:
    """Create a cookie-rejecting keep-alive httpx.Client using stock transports."""
    eff_limits = limits or httpx.Limits(
        max_connections=64,
        max_keepalive_connections=32,
        keepalive_expiry=120.0,
    )
    cookies = http.cookiejar.CookieJar(policy=_NoCookiePolicy())
    kwargs: dict[str, Any] = {
        "limits": eff_limits,
        "cookies": cookies,
        "trust_env": True,
    }
    if timeout is not None:
        kwargs["timeout"] = timeout
    return httpx.Client(**kwargs)


class OllamaBackend(EmbedBackend):
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 60.0,
        num_batch: int | None = None,
        overflow_url: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_batch = num_batch
        # Bulk-embedding endpoints serving the same model, comma-separated in
        # the setting. Optional, and never load-bearing: every failure there
        # falls back to the primary. Listed order is preference order.
        urls = parse_overflow_urls(overflow_url)
        self.overflow_url = ",".join(urls) or None
        self.overflow_cooldown_s = _OVERFLOW_COOLDOWN_S
        self._clock = clock
        self._pool_lock = threading.Lock()
        self._overflows = [_Overflow(u, self._make_client(read=timeout)) for u in urls]
        # Opt-in: queries try the pool before the primary. Off by default
        # because the primary is usually the faster host for one short text.
        self.query_overflow = _env_flag("VECGREP_EMBED_QUERY_OVERFLOW")
        query_s = _env_seconds("VECGREP_EMBED_QUERY_OVERFLOW_TIMEOUT_S",
                               _QUERY_OVERFLOW_TIMEOUT_S)
        self._query_timeout = httpx.Timeout(query_s, connect=min(query_s, 0.5))
        # Phase-split timeout: a SHORT connect timeout so an unreachable host
        # (asleep / no service) fails over fast instead of hanging the full
        # read budget, but a LONG read timeout so a slow-but-alive embed (big
        # batch, cold model load) still completes. Without this, a dead primary
        # behind a primary->fallback chain stalls every embed up to `timeout`
        # before failover triggers.
        self._client = self._make_client(read=timeout)
        known_dim = _KNOWN_DIMS.get(model) or _KNOWN_DIMS.get(model.partition(":")[0])
        self.dim = known_dim or self._probe_dim()

    @property
    def _overflow_client(self) -> httpx.Client | None:
        """The first overflow endpoint's client; kept for single-endpoint callers."""
        return self._overflows[0].client if self._overflows else None

    @_overflow_client.setter
    def _overflow_client(self, client: httpx.Client) -> None:
        self._overflows[0].client = client

    def _request_payload(self, input_: str | list[str]) -> dict:
        payload = {"model": self.model, "input": input_, "truncate": True}
        if self.num_batch is not None:
            payload["options"] = {"num_batch": self.num_batch}
        # Ollama's default keep_alive is 5 minutes, so the first embed after
        # any quiet gap paid a cold model load — measured 2.13s against a 2.0s
        # caller budget, which read as an outage (2026-09-09). Pin the model;
        # an explicit unload (the memory-relief watcher's job) still wins.
        # Empty string opts out and leaves ollama's own default in force.
        keep_alive = os.environ.get("VECGREP_OLLAMA_KEEP_ALIVE", "24h")
        if keep_alive:
            payload["keep_alive"] = keep_alive
        return payload

    @staticmethod
    def _make_client(connect: float = 2.0, read: float = 60.0) -> httpx.Client:
        """httpx client with a fast connect + generous read timeout."""
        return make_http_client(timeout=httpx.Timeout(read, connect=connect))

    def close(self) -> None:
        """Close primary and overflow HTTP clients."""
        clients = [self._client, *(o.client for o in self._overflows)]
        seen: set[int] = set()
        for client in clients:
            if client is None or id(client) in seen:
                continue
            seen.add(id(client))
            try:
                client.close()
            except Exception:  # noqa: BLE001, S110 -- best-effort resource cleanup
                pass

    def embed_one(self, text: str) -> list[float]:
        if self.query_overflow and self._overflows:
            endpoint = self._claim_overflow(for_query=True)
            if endpoint is not None:
                try:
                    rows = self._embed_overflow(endpoint, [text], timeout=self._query_timeout)
                finally:
                    self._release_overflow(endpoint)
                if rows:
                    return rows[0]
        return self._embed_one_resilient(text, allow_zero=False)

    def _probe_dim(self) -> int:
        vec = self.embed_one("probe")
        return len(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch, falling back to one-at-a-time only when it fails.

        This used to be a plain per-chunk loop. /api/embed accepts an array, so
        that spent one HTTP round trip per chunk: measured against a live
        bge-m3, the endpoint served 32 inputs in 0.5s (~67/s) while a corpus
        rebuild driven by the loop moved ~5.7/s. The ~12x gap was round-trip
        overhead, not the GPU -- a full rebuild spent a night on work the
        backend could do in an hour.

        The per-chunk path is still the fallback, because it is the only thing
        that isolates a poison chunk (bge-m3 500s on some inputs). Fast path
        when the batch is clean, slow path when it is not.
        """
        if not texts:
            return []
        # A single text is a query (or a one-chunk document): latency matters
        # more than offloading it, so only multi-text calls use the overflow.
        bulk = len(texts) > 1
        windows = [texts[i : i + _MAX_BATCH] for i in range(0, len(texts), _MAX_BATCH)]
        done = self._embed_windows_on_overflow(windows) if bulk else [None] * len(windows)
        out: list[list[float]] = []
        for window, rows in zip(windows, done):
            if rows is None:
                rows = self._embed_batch(window, route="primary" if bulk else None)
            if rows is None:
                rows = [self._embed_one_resilient(t) for t in window]
            out.extend(rows)
        return out

    def _claim_overflow(
        self,
        exclude: set[int] = frozenset(),
        *,
        for_query: bool = False,
        for_bulk: bool = False,
    ) -> _Overflow | None:
        """The least-busy endpoint that is not benched, first-listed on a tie."""
        now = self._clock()
        with self._pool_lock:
            ready = [
                o
                for i, o in enumerate(self._overflows)
                if i not in exclude
                and now >= o.benched_until
                and (not for_query or (now >= o.query_benched_until and o.bulk_in_flight == 0))
            ]
            if not ready:
                return None
            chosen = min(ready, key=lambda o: o.in_flight)
            chosen.in_flight += 1
            if for_bulk:
                chosen.bulk_in_flight += 1
            return chosen

    def _release_overflow(self, endpoint: _Overflow, *, for_bulk: bool = False) -> None:
        with self._pool_lock:
            endpoint.in_flight -= 1
            if for_bulk:
                endpoint.bulk_in_flight -= 1

    def _embed_windows_on_overflow(
        self, windows: list[list[str]]
    ) -> list[list[list[float]] | None]:
        """Embed windows across the overflow pool; None marks a window for the primary.

        One worker per available endpoint pulls the next unclaimed window, so
        a faster host simply takes more of them. A worker whose endpoint gets
        benched stops pulling; the others carry on, and whatever is left when
        every worker has stopped goes to the primary in the caller.
        """
        results: list[list[list[float]] | None] = [None] * len(windows)
        if not self._overflows:
            return results
        next_index = iter(range(len(windows)))
        index_lock = threading.Lock()

        def take() -> int | None:
            with index_lock:
                return next(next_index, None)

        def work(endpoint: _Overflow) -> None:
            try:
                while (i := take()) is not None:
                    results[i] = self._embed_overflow(endpoint, windows[i])
                    if results[i] is None and self._clock() < endpoint.benched_until:
                        return
            finally:
                self._release_overflow(endpoint, for_bulk=True)

        workers: list[_Overflow] = []
        claimed: set[int] = set()
        while len(workers) < len(windows):
            endpoint = self._claim_overflow(exclude=claimed, for_bulk=True)
            if endpoint is None:
                break
            claimed.add(self._overflows.index(endpoint))
            workers.append(endpoint)
        if len(workers) <= 1:
            if workers:
                work(workers[0])
            return results
        unstarted: list[_Overflow] = list(workers)
        started: list[threading.Thread] = []
        try:
            threads = [
                (e, threading.Thread(target=work, args=(e,), daemon=True))
                for e in workers[1:]
            ]
            for e, t in threads:
                t.start()
                unstarted.remove(e)
                started.append(t)
            unstarted.remove(workers[0])
            work(workers[0])
        finally:
            for e in unstarted:
                self._release_overflow(e, for_bulk=True)
            for t in started:
                t.join()
        return results

    def _embed_overflow(
        self,
        endpoint: _Overflow,
        texts: list[str],
        timeout: httpx.Timeout | None = None,
    ) -> list[list[float]] | None:
        """The window from one overflow endpoint, or None to use the primary.

        Only a clean, correctly-sized, all-finite answer counts. Everything
        else benches that endpoint for the cooldown and returns None. In
        particular a refusal is never routed into the per-chunk path, whose
        last resort is a zero vector: a refused overflow says nothing about
        the chunks, and the primary can embed them properly.
        """
        data, rows, reason = None, None, ""
        query_read_timeout = False
        try:
            r = endpoint.client.post(
                f"{endpoint.url}/api/embed",
                json=self._request_payload(texts),
                timeout=timeout if timeout is not None else httpx.USE_CLIENT_DEFAULT,
            )
            if r.status_code == 200:
                data = r.json()
                rows = data.get("embeddings") if isinstance(data, dict) else None
                if not isinstance(data, dict):
                    reason = "bad_response"
            elif r.status_code == 400 and _is_too_long(r.text):
                reason = "input_too_long"
            else:
                # The overflow host's gate answers 503 while its GPU is in use
                # for something else; that is a refusal, not an outage.
                reason = "refused" if r.status_code == 503 else f"http_{r.status_code}"
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            reason = _transport_reason(e)
            query_read_timeout = timeout is not None and isinstance(e, httpx.ReadTimeout)
        except (ValueError, AttributeError):
            reason = "bad_response"
        expected_dim = getattr(self, "dim", None)
        if (
            isinstance(data, dict)
            and isinstance(rows, list)
            and len(rows) == len(texts)
            and all(_is_finite_vector(v, expected_dim) for v in rows)
        ):
            record(data, model=self.model, route="overflow")
            return rows
        record(data if isinstance(data, dict) else {}, model=self.model, route="overflow",
               outcome="fallback", reason=reason or "bad_vectors")
        if reason != "input_too_long":
            if query_read_timeout:
                # A tight query read timeout means the host accepted TCP but
                # exceeded the interactive budget (e.g. cold load or brief GPU
                # contention). Cool down queries briefly without benching bulk
                # batches onto a slower CPU primary.
                query_cd = min(self.overflow_cooldown_s, 15.0)
                with self._pool_lock:
                    endpoint.query_benched_until = self._clock() + query_cd
                logger.info(
                    "Overflow embed endpoint %s exceeded query budget; skipping "
                    "query offload for %.0fs (bulk offload kept active)",
                    endpoint.url,
                    query_cd,
                )
            else:
                with self._pool_lock:
                    endpoint.benched_until = self._clock() + self.overflow_cooldown_s
                logger.info(
                    "Overflow embed endpoint %s did not answer cleanly; skipping it "
                    "for %.0fs", endpoint.url, self.overflow_cooldown_s,
                )
        return None

    def _embed_batch(self, texts: list[str], route: str | None = None) -> list[list[float]] | None:
        """One request for the whole window. None means "use the slow path".

        Anything short of a clean, correctly-sized, all-finite answer returns
        None rather than guessing. In particular a row count that does not
        match the input count is NEVER zipped onto the inputs: pairing 3
        returned vectors with 4 chunks would attach the wrong embedding to the
        wrong text, which raises no error and only shows up much later as
        nonsense search results. Re-embedding per chunk is cheap next to
        silently corrupting a corpus.
        """
        def failed(reason: str, data: object = None) -> None:
            # A bulk batch that degrades to per-chunk requests says so in its
            # route row; a query (route None) records tokens only.
            if route is not None or isinstance(data, dict):
                record(data if isinstance(data, dict) else {}, model=self.model,
                       route=route, outcome="fallback", reason=reason)

        try:
            r = self._client.post(
                f"{self.base_url}/api/embed",
                json=self._request_payload(texts),
            )
        except httpx.ConnectError as e:
            failed("unreachable")
            # An unreachable backend is a whole-backend problem, not a batch
            # quirk — surface it now instead of retrying it len(texts) times.
            raise EmbedBackendError(
                f"Could not reach Ollama at {self.base_url}. "
                "Start it with `ollama serve` (or set VECGREP_OLLAMA_URL)."
            ) from e
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            failed(_transport_reason(e))
            raise EmbedBackendError("Embedding request failed; retry the query.") from e
        if r.status_code != 200:
            # Let the per-chunk path decide: it already distinguishes a fatal
            # 404/4xx from a transient 5xx, so error messages stay identical.
            failed(f"http_{r.status_code}")
            return None
        try:
            data = r.json()
        except ValueError:
            failed("bad_response")
            return None
        if not isinstance(data, dict):
            failed("bad_response")
            return None
        rows = data.get("embeddings")
        expected_dim = getattr(self, "dim", None)
        if (not isinstance(rows, list) or len(rows) != len(texts)
                or not all(_is_finite_vector(v, expected_dim) for v in rows)):
            # The tokens were still spent; the receipt keeps them.
            failed("bad_vectors", data)
            return None
        record(data, model=self.model, route=route)
        return rows

    def _embed_one_resilient(self, text: str, *, allow_zero: bool = True) -> list[float]:
        """Embed one chunk, tolerating per-chunk NaN failures.

        Some models (notably bge-m3) make Ollama 500 with "unsupported value:
        NaN" on specific inputs, or return a vector containing NaN/inf. A naive
        loop aborts the whole document on the first bad chunk. Instead we retry
        once, then fall back to a zero vector so the chunk is still STORED (BM25
        keeps it keyword-findable) but can never win on cosine similarity —
        degraded to keyword-only rather than silently dropped or falsely ranked.

        Connection/model-not-found errors still hard-fail: those are
        whole-backend problems the user must fix, not per-chunk noise.
        """
        last_reason = ""
        # llama.cpp cannot embed a non-causal input longer than n_batch, and
        # Ollama reports that as "the input length exceeds the context length"
        # (a 400) even when the input fits num_ctx. One 2.5k-token symbol at
        # ollama_num_batch=2048 therefore 503'd a whole /api/index, and the
        # repo indexer retried it every six hours at ~2.7 GB of writes per
        # failed attempt (2026-09-13). Clip and retry: the head of a chunk is
        # a real vector; a zero vector or an aborted corpus is not.
        clips = 0
        attempt = 0
        while attempt < 2:
            attempt += 1
            try:
                # /api/embed, NOT the legacy /api/embeddings: the legacy
                # endpoint IGNORES `truncate` and returns HTTP 500 ("the input
                # length exceeds the context length") for any chunk longer than
                # the model context. Those 500s then fell through to the
                # zero-vector path below, so oversized chunks were stored but
                # unreachable by semantic search (observed at scale against a
                # local bge-m3 deployment). /api/embed honours truncate and
                # clips the input to the window instead.
                r = self._client.post(
                    f"{self.base_url}/api/embed",
                    json=self._request_payload(text),
                )
            except httpx.ConnectError as e:
                raise EmbedBackendError(
                    f"Could not reach Ollama at {self.base_url}. "
                    "Start it with `ollama serve` (or set VECGREP_OLLAMA_URL)."
                ) from e
            except (httpx.HTTPError, httpx.InvalidURL) as e:
                raise EmbedBackendError("Embedding request failed; retry the query.") from e

            if r.status_code == 404:
                raise EmbedBackendError(
                    f"Ollama model '{self.model}' is not available. "
                    f"Pull it with `ollama pull {self.model}`."
                )

            # A NaN failure surfaces as a 500 whose body mentions NaN. Treat that
            # (and any other 5xx) as a transient per-chunk fault: retry, then
            # fall back. Non-NaN 4xx (bad request) is a real error — raise it.
            if 400 <= r.status_code < 500:
                if _is_too_long(r.text) and clips < _MAX_CLIPS and len(text) > _MIN_CLIP_CHARS:
                    clips += 1
                    attempt -= 1            # a clip is not a retry
                    text = text[: len(text) // 2]
                    logger.info("Ollama rejected a chunk as too long for its batch; retrying with %d chars", len(text))
                    continue
                if _is_too_long(r.text):
                    raise EmbedBackendError("Input exceeds the embedding context length after bounded clipping.")
                raise EmbedBackendError(f"Embedding backend rejected the request (HTTP {r.status_code}).")
            if r.status_code >= 500:
                if "nan" not in r.text.lower():
                    raise EmbedBackendError("Embedding backend is unavailable; retry the query.")
                last_reason = "non-finite embedding"
                continue

            try:
                data = r.json()
            except ValueError as exc:
                raise EmbedBackendError("Embedding backend returned an invalid response.") from exc
            if not isinstance(data, dict):
                raise EmbedBackendError("Embedding backend returned an invalid response.")
            record(data, model=self.model)
            # /api/embed nests under "embeddings" (a list, one row per input);
            # the legacy endpoint used a flat "embedding". Read both so a
            # mixed-version Ollama cannot silently zero-vector every chunk.
            vec = data.get("embedding")
            if vec is None:
                rows = data.get("embeddings")
                if isinstance(rows, list) and rows:
                    vec = rows[0]
            if vec is None:
                last_reason = f"response missing 'embeddings' field: {str(data)[:120]}"
                continue
            if not _is_finite_vector(vec, getattr(self, "dim", None)):
                last_reason = "embedding contained NaN/inf or wrong dimension"
                continue
            return vec

        if not allow_zero or not getattr(self, "dim", None):
            raise EmbedBackendError("Embedding backend could not produce a valid query vector.")
        logger.warning(
            "Ollama embed failed for a chunk after retry (%s); using zero vector "
            "so the chunk stays keyword-searchable but never wins on cosine. "
            "Chunk head: %r",
            last_reason,
            text[:80],
        )
        return [0.0] * self.dim
