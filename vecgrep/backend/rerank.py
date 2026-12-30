"""Cross-encoder reranking.

Off by default. When enabled, takes the candidate pool from any retrieval
mode (hybrid/vector/bm25) and rescores each (query, chunk) pair with a
cross-encoder. Cross-encoders are slow but much more accurate than the
bi-encoder used for the initial vector retrieval — running them only on
top-50 keeps latency reasonable.

Lazy import: sentence-transformers pulls in torch (~hundreds of MB) and
is gated behind the optional `vecgrep[rerank]` extra. We import it only
when the user actually asks for reranking.
"""
from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from typing import Any, TypeVar

import httpx

from .embed.ollama import make_http_client

logger = logging.getLogger(__name__)

# Round 3 (2026-08-18, 119 gold cases / 26 negatives, docs/STORAGE_RETRIEVAL):
#   base   hit@3 76.3  mrr .681  neg FP 11.5%  +250 ms
#   v2-m3  hit@3 82.8  mrr .702  neg FP  3.8%  +1.4 s
#   large  hit@3 79.6  mrr .697  neg FP  3.8%  +3.5 s
# v2-m3 is the first reranker that does not demote answers the pool already
# had (base lost hit@3 vs unreranked; v2-m3 gains it) and it calibrates the
# negatives, so it is the default as of 2026-08-18. It was held back until now
# for a serve-path reason, not a quality one: loading it took 5+ minutes inside
# a request, which held one of eight sync-threadpool slots and starved the
# health route until a watchdog (strikes=1) restarted the server
# mid-request. ensure_warm() + wait_ready() below removed that — the model
# loads in a background thread at startup and a search that arrives before it
# is ready returns fusion order instead of waiting. Fall back per install with
# VECGREP_RERANKER=BAAI/bge-reranker-base.
DEFAULT_RERANKER = os.environ.get("VECGREP_RERANKER", "BAAI/bge-reranker-v2-m3")


# How long a search waits for a cold reranker before giving up and returning
# fusion order. Loading a cross-encoder imports torch and, the first time,
# downloads weights -- minutes, not milliseconds. Search runs in FastAPI's sync
# threadpool, capped at 8 (VECGREP_THREAD_POOL_SIZE), so a blocking load does
# not merely slow one request: it holds one of eight threads for the whole load
# and starves every other sync route, health check included. That is how the
# v2-m3 first load took the server down on 2026-08-18 -- a watchdog saw the
# timeout and at strikes=1 restarted vecgrep-serve mid-request. Waiting a few
# seconds is fine; waiting minutes is an outage.
RERANK_WAIT_S = float(os.environ.get("VECGREP_RERANK_WAIT_S", "5"))

# A load that fails (no extra installed, no network for the weights) must not
# be retried on every single search -- but it must not disable reranking until
# someone restarts the process either. Retry no more often than this.
_RETRY_AFTER_S = 300.0

# How many (query, chunk) pairs go through the cross-encoder at once.
# sentence-transformers defaults to 32, and a batch is padded to its longest
# member -- so 32 transcript chunks (up to 4000 chars each) become one enormous
# padded tensor. On 2026-08-20 a single reranked search on the transcript
# corpus took the 24 GB card from 5.0 GB to 17.5 GB; three of those filled it
# and the next allocation came back as `CUDA error: unknown error`, which is
# what made the card look wedged that morning. Batch size bounds the peak and
# changes nothing about the scores: each pair is scored independently, so the
# only thing that moves is how many are in flight. Raise it on a card with
# room to spare.
RERANK_BATCH = int(os.environ.get("VECGREP_RERANK_BATCH", "8"))


def _env_enabled(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Process isolation is opt-in so library/CLI callers keep the direct behavior
# they have always had. Long-running servers should enable it: exiting the
# child is the only reliable way to return every retained Torch/Python page to
# the OS after a high-water workload.
RERANK_WORKER_ENABLED = _env_enabled("VECGREP_RERANK_WORKER")
RERANK_WORKER_MAX_BYTES = max(
    0, int(os.environ.get("VECGREP_RERANK_WORKER_MAX_MB", "2300")) * 1024 * 1024
)
RERANK_WORKER_MAX_JOBS = max(
    0, int(os.environ.get("VECGREP_RERANK_WORKER_MAX_JOBS", "64"))
)

# How much of a chunk the cross-encoder reads. bge-reranker-v2-m3 accepts 8192
# tokens; the chunks it is actually fed measure ~620 tokens median and ~1730
# at the tail (measured 2026-09-12 over the repos corpus), so the ceiling never
# binds and costs nothing. A LOWER cap does not remove waste, it removes
# content: 512 made a scoped reranked search 2.83s -> 0.91s and changed the
# top-8 on every query tried, because it truncates the median chunk to 40%.
# That is a retrieval-quality decision, not a tuning knob, so it ships OFF.
# 0 keeps the model's own default.
RERANK_MAX_LENGTH = max(
    0, int(os.environ.get("VECGREP_RERANK_MAX_LENGTH", "0"))
)

# A cross-encoder score is a pure function of (model, query, chunk text), so a
# repeat is arithmetic already done. Scoring is ~2.3s of a 2.8s reranked search
# and it was paid again on every identical query.
#
# In memory, not sqlite like the embed cache: a score is eight bytes and there
# are fifty per search, so persistence across restarts would buy little and
# cost SSD writes on every miss. Bounded by entry count, because the point is
# to stop thinking about this, and an unbounded cache is just a slower leak.
# 50k entries is roughly a thousand searches at ~130 bytes each -- single-digit
# MB. 0 turns it off.
RERANK_SCORE_CACHE_SIZE = max(
    0, int(os.environ.get("VECGREP_RERANK_SCORE_CACHE_SIZE", "50000"))
)
RERANK_WORKER_START_TIMEOUT_S = float(
    os.environ.get("VECGREP_RERANK_WORKER_START_TIMEOUT_S", "600")
)
RERANK_WORKER_CALL_TIMEOUT_S = float(
    os.environ.get("VECGREP_RERANK_WORKER_CALL_TIMEOUT_S", "60")
)
RERANK_QUEUE_WAIT_S = float(os.environ.get("VECGREP_RERANK_QUEUE_WAIT_S", "4.0"))
# A timed-out or crashed prediction usually means the accelerator is wedged or
# unavailable, not that immediately loading another 1.2 GB worker will help.
# Keep automatic callers on the already-computed fusion order for a bounded
# cooldown, then let the next request probe again. Scores and candidate sets
# are untouched; this only stops a failed enhancement from becoming a respawn
# loop.
RERANK_WORKER_FAILURE_COOLDOWN_S = max(
    0.0,
    float(os.environ.get("VECGREP_RERANK_WORKER_FAILURE_COOLDOWN_S", "300")),
)
# Retire the worker after this many seconds without a predict. The
# cross-encoder is ~1.2 GB resident for a feature most searches never touch;
# on a shared box that is the difference between the host having headroom
# and not. The next rerank respawns it (searches that arrive while it loads
# already fall back to fusion order). 0 keeps the worker for the life of the
# server, which was the behaviour before this knob existed.
RERANK_WORKER_IDLE_S = max(
    0.0, float(os.environ.get("VECGREP_RERANK_WORKER_IDLE_S", "600"))
)

# Optional host-pressure signal. The production watcher writes a tiny JSON
# document containing either ``level`` (warn/protect/hard/critical) or a
# boolean ``pressure``. This remains opt-in so vecgrep has no dependency on a
# particular host governor. A stale or malformed signal fails open: retrieval
# still works, and the ordinary idle/max-bytes bounds remain in force.
RERANK_WORKER_PRESSURE_FILE = os.environ.get("VECGREP_RERANK_WORKER_PRESSURE_FILE")
RERANK_WORKER_PRESSURE_POLL_S = max(
    1.0, float(os.environ.get("VECGREP_RERANK_WORKER_PRESSURE_POLL_S", "15"))
)
RERANK_WORKER_PRESSURE_MAX_AGE_S = max(
    1.0,
    float(os.environ.get("VECGREP_RERANK_WORKER_PRESSURE_MAX_AGE_S", "120")),
)
RERANK_WORKER_PRESSURE_LEVELS = frozenset(
    level.strip().lower()
    for level in os.environ.get(
        "VECGREP_RERANK_WORKER_PRESSURE_LEVELS", "protect,hard,critical"
    ).split(",")
    if level.strip()
)


# Rerankers on other machines (`vecgrep rerank-serve` there), for a host whose
# own memory cannot keep a cross-encoder resident. VECGREP_RERANK_URL is a
# comma-separated list tried in order, except that a remote already scoring
# for this process is tried after the ones that are not: a single-slot server
# answers one request at a time, so a request sent behind another waits out
# the whole of it while the next host sits idle. When every remote fails, this
# process's own reranker answers if it is already loaded, and otherwise the
# search keeps fusion order. A failed remote is skipped for a cooldown, so a
# sleeping host costs one short timeout, not one per search.
RERANK_REMOTE_URLS = [
    url.strip().rstrip("/")
    for url in os.environ.get("VECGREP_RERANK_URL", "").split(",")
    if url.strip()
]


def _parse_slots(raw: str) -> list[int]:
    out = []
    for part in raw.split(","):
        try:
            out.append(max(1, int(part.strip())))
        except ValueError:
            out.append(1)
    return out if raw.strip() else []


# How many requests each VECGREP_RERANK_URL entry scores at once, in the same
# order (comma-separated; a missing or invalid entry means 1). Routing compares
# remotes by how full they are, so a server that batches several requests
# takes the overlap from a single-slot one instead of alternating with it.
RERANK_REMOTE_SLOTS = _parse_slots(os.environ.get("VECGREP_RERANK_SLOTS", ""))
RERANK_REMOTE_TOKEN = os.environ.get("VECGREP_RERANK_TOKEN", "")
RERANK_REMOTE_CONNECT_S = float(os.environ.get("VECGREP_RERANK_CONNECT_S", "0.5"))
RERANK_REMOTE_TIMEOUT_S = float(os.environ.get("VECGREP_RERANK_REMOTE_TIMEOUT_S", "4"))
RERANK_REMOTE_COOLDOWN_S = float(os.environ.get("VECGREP_RERANK_REMOTE_COOLDOWN_S", "120"))
_remote_down_until: dict[str, float] = {}
_remote_in_flight: dict[str, int] = {}
_remote_lock = threading.Lock()
_REMOTE_CLIENT_POOL_MAX = 4
_REMOTE_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


class _PooledRemoteClient:
    """Refcounted keep-alive httpx.Client so evicted clients close safely after in-flight calls."""

    __slots__ = ("client", "in_flight", "retired")

    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.in_flight = 0
        self.retired = False


_remote_clients: OrderedDict[str, _PooledRemoteClient] = OrderedDict()
_remote_clients_lock = threading.Lock()


_EMPTY_REMOTE_POOL_KEY = hashlib.sha256().hexdigest()


def _remote_pool_key() -> str:
    """SHA-256 key of proxy/TLS env configuration without retaining raw proxy credentials."""
    env = os.environ
    digest = None
    for name in _REMOTE_ENV_KEYS:
        val = env.get(name)
        if val is not None:
            if digest is None:
                digest = hashlib.sha256()
            digest.update(name.encode("utf-8"))
            digest.update(b"=")
            digest.update(val.encode("utf-8", "replace"))
            digest.update(b"\x00")
    return _EMPTY_REMOTE_POOL_KEY if digest is None else digest.hexdigest()


def _acquire_remote_client() -> _PooledRemoteClient:
    key = _remote_pool_key()
    to_close: list[httpx.Client] = []
    with _remote_clients_lock:
        entry = _remote_clients.get(key)
        if entry is not None:
            _remote_clients.move_to_end(key)
            entry.in_flight += 1
            return entry
    client = make_http_client()
    created = _PooledRemoteClient(client)
    discarded: httpx.Client | None = None
    with _remote_clients_lock:
        existing = _remote_clients.get(key)
        if existing is not None:
            _remote_clients.move_to_end(key)
            existing.in_flight += 1
            discarded = client
            entry = existing
        else:
            created.in_flight = 1
            _remote_clients[key] = created
            entry = created
            while len(_remote_clients) > _REMOTE_CLIENT_POOL_MAX:
                _, evicted = _remote_clients.popitem(last=False)
                evicted.retired = True
                if evicted.in_flight == 0:
                    to_close.append(evicted.client)
    if discarded is not None:
        with contextlib.suppress(Exception):
            discarded.close()
    for old in to_close:
        with contextlib.suppress(Exception):
            old.close()
    return entry


def _release_remote_client(entry: _PooledRemoteClient) -> None:
    close_now = False
    with _remote_clients_lock:
        entry.in_flight -= 1
        if entry.retired and entry.in_flight == 0:
            close_now = True
    if close_now:
        with contextlib.suppress(Exception):
            entry.client.close()


def _close_remote_clients() -> None:
    to_close: list[httpx.Client] = []
    with _remote_clients_lock:
        for entry in _remote_clients.values():
            entry.retired = True
            if entry.in_flight == 0:
                to_close.append(entry.client)
        _remote_clients.clear()
    for client in to_close:
        with contextlib.suppress(Exception):
            client.close()


atexit.register(_close_remote_clients)


def _post_remote_rerank(
    url: str, payload: dict[str, Any], headers: dict[str, str], timeout: httpx.Timeout
) -> httpx.Response:
    pooled = _acquire_remote_client()
    try:
        try:
            return pooled.client.post(url, json=payload, headers=headers, timeout=timeout)
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
            # A server closing an idle keep-alive socket right on reuse should
            # retry once on a fresh connection before tripping the 120s cooldown.
            return pooled.client.post(url, json=payload, headers=headers, timeout=timeout)
    finally:
        _release_remote_client(pooled)


def _live_remotes() -> list[str]:
    now = time.monotonic()
    with _remote_lock:
        return [url for url in RERANK_REMOTE_URLS if now >= _remote_down_until.get(url, 0.0)]


def _remote_slots(url: str) -> int:
    """Requests `url` scores at once (VECGREP_RERANK_SLOTS), 1 when unset."""
    try:
        index = RERANK_REMOTE_URLS.index(url)
    except ValueError:
        return 1
    return RERANK_REMOTE_SLOTS[index] if index < len(RERANK_REMOTE_SLOTS) else 1


def _remotes_least_busy_first() -> list[str]:
    """Live remotes in the order to try them.

    Remotes with a free slot come first, in configured order, so the first
    listed remote keeps every request it has room for. Ranking by how full
    each remote is instead sent the second of two overlapping requests to an
    idle slower remote (0/1 beats 1/4), which took four times as long there.
    Once every remote is full, the least full goes first: requests in flight
    over slots, configured order on a tie.
    """
    live = _live_remotes()
    with _remote_lock:
        def key(url: str) -> tuple[bool, float]:
            in_flight, slots = _remote_in_flight.get(url, 0), _remote_slots(url)
            return (in_flight >= slots, 0.0 if in_flight < slots else in_flight / slots)
        return sorted(live, key=key)


def remote_available() -> bool:
    """At least one configured remote is outside its post-failure cooldown."""
    return bool(_live_remotes())


def _remote_predict(query: str, texts: list[str], model_name: str) -> list[float] | None:
    """Raw scores from the first remote that answers, or None to go local."""
    headers = {"Authorization": f"Bearer {RERANK_REMOTE_TOKEN}"} if RERANK_REMOTE_TOKEN else {}
    for url in _remotes_least_busy_first():
        with _remote_lock:
            _remote_in_flight[url] = _remote_in_flight.get(url, 0) + 1
        try:
            try:
                response = _post_remote_rerank(
                    f"{url}/rerank",
                    {"model": model_name, "query": query, "texts": texts},
                    headers,
                    httpx.Timeout(RERANK_REMOTE_TIMEOUT_S, connect=RERANK_REMOTE_CONNECT_S),
                )
            finally:
                with _remote_lock:
                    _remote_in_flight[url] -= 1
            if response.status_code == 409:
                # This remote serves a different model. The host is fine, so
                # it stays live for requests that name its model.
                continue
            response.raise_for_status()
            scores = response.json()["scores"]
            if len(scores) != len(texts):
                raise RerankerError("remote reranker returned an incomplete score list")
            parsed = [float(score) for score in scores]
            if not all(math.isfinite(score) for score in parsed):
                raise RerankerError("remote reranker returned non-finite scores")
            return parsed
        except Exception as exc:  # noqa: BLE001 -- any remote failure moves on to the next one
            with _remote_lock:
                _remote_down_until[url] = time.monotonic() + RERANK_REMOTE_COOLDOWN_S
            logger.warning("remote reranker %s unavailable for %.0fs: %s",
                           url, RERANK_REMOTE_COOLDOWN_S, exc)
    return None


def _worker_pressure_active(
    path: str | os.PathLike[str] | None = None,
    *,
    now: float | None = None,
) -> bool:
    """Return whether a fresh, valid host signal asks heavy workers to yield."""
    raw_path = path if path is not None else RERANK_WORKER_PRESSURE_FILE
    if not raw_path:
        return False
    signal = Path(raw_path)
    try:
        stat = signal.stat()
        current = time.time() if now is None else now
        if current - stat.st_mtime > RERANK_WORKER_PRESSURE_MAX_AGE_S:
            return False
        payload = json.loads(signal.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("pressure") is True:
        return True
    return str(payload.get("level") or "").strip().lower() in RERANK_WORKER_PRESSURE_LEVELS


def warm_at_boot() -> bool:
    """Should the server pre-load the reranker at startup?

    Only when it would stay loaded anyway. A worker that retires when idle
    would be spawned at boot just to be retired ten minutes later — 1.2 GB of
    churn for nothing, on the one occasion (startup) the box is busiest.
    """
    return not (RERANK_WORKER_ENABLED and RERANK_WORKER_IDLE_S > 0)


RERANK_EMPTY_CACHE_MB = max(
    0, int(os.environ.get("VECGREP_RERANK_EMPTY_CACHE_MB", "4096"))
)


def _release_cuda_cache() -> None:
    """Hand torch's reserve back to the driver when above the reserve budget.

    The caching allocator keeps every block it has ever used, so the high-water
    mark of one unlucky batch stays charged to the card for the life of the
    process. Calling ``torch.cuda.empty_cache()`` on every small search forces
    a full device sync (~5-15 ms) even when reserved VRAM is well below the
    host's budget, so skip the sync on normal completions when reserved CUDA
    memory is below ``RERANK_EMPTY_CACHE_MB`` (0 = always empty), while always
    releasing while unwinding an exception.

    Best-effort by design: reranking is an optional extra, so torch may be
    absent entirely, and on a CPU-only box there is nothing to release.
    """
    try:
        import sys
        import torch

        if torch.cuda.is_available():
            in_error = sys.exc_info()[0] is not None
            if not in_error and RERANK_EMPTY_CACHE_MB > 0:
                mem_reserved = getattr(torch.cuda, "memory_reserved", None)
                if callable(mem_reserved) and mem_reserved() < RERANK_EMPTY_CACHE_MB * 1024 * 1024:
                    return
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 -- External model and process failures cross this worker boundary as explicit error results.
        pass


PayloadT = TypeVar("PayloadT")


class RerankerError(RuntimeError):
    pass


_cache: dict[str, object] = {}
_lock = threading.Lock()
_load_locks: dict[str, threading.Lock] = {}
_warming: dict[str, threading.Event] = {}
_failed_at: dict[str, float] = {}


def _process_committed_bytes(
    path: Path = Path("/proc/self/smaps_rollup"),
) -> int:
    """Resident plus swapped pages owned by this process.

    RSS alone falls when Linux swaps a retained allocator arena out, which can
    make a bloated process look healthy immediately before it faults the same
    pages back in. Counting both is the meaningful recycle threshold. On a
    non-Linux host the metric is unavailable and the fixed job limit remains
    the fallback bound.
    """
    values = {"Rss": 0, "Swap": 0}
    try:
        for line in path.read_text(encoding="ascii").splitlines():
            key = line.split(":", 1)[0]
            if key in values:
                values[key] = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return 0
    return values["Rss"] + values["Swap"]


def _construct_model(model_name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise RerankerError(
            "Reranking requires the 'rerank' extra. "
            "Install with `pip install vecgrep[rerank]`."
        ) from e
    try:
        import torch

        kwargs = {}
        if RERANK_MAX_LENGTH:
            kwargs["max_length"] = RERANK_MAX_LENGTH
        if torch.cuda.is_available():
            # The v2-m3 checkpoint is stored as 2.2 GB of FP32 weights. Loading
            # directly in FP16 halves the steady-state model allocation and is
            # the native fast path on CUDA. Request SDPA attention when
            # supported (cuts RTX 3090 forward time ~25-30% with identical
            # logits), falling back cleanly if a custom architecture rejects it.
            kwargs["model_kwargs"] = {
                "torch_dtype": torch.float16,
                "attn_implementation": "sdpa",
            }
            try:
                return CrossEncoder(model_name, **kwargs)
            except (TypeError, ValueError):
                kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        return CrossEncoder(model_name, **kwargs)
    except Exception as e:
        raise RerankerError(
            f"Failed to load cross-encoder '{model_name}': {e}"
        ) from e


def _predict_direct_hf(
    model: Any, query: str, texts: list[str], *, batch_size: int,
) -> list[float] | None:
    """Fast token-sorted inference_mode path for real HuggingFace CrossEncoders.

    Returns None for non-HF or test-double models so callers fall back to
    ``model.predict()``. Preserves exact ``model.activation_fn`` semantics and
    avoids sentence-transformers' per-bucket DataLoader overhead.
    """
    tok = getattr(model, "tokenizer", None)
    hf_model = getattr(model, "model", None)
    device = getattr(model, "device", None)
    if tok is None or hf_model is None or device is None:
        return None
    try:
        import torch
    except ImportError:
        return None
    nn_mod = getattr(getattr(torch, "nn", None), "Module", None)
    if nn_mod is None or not isinstance(hf_model, nn_mod):
        return None

    max_len = (
        getattr(model, "max_seq_length", None)
        or getattr(model, "max_length", None)
        or getattr(getattr(hf_model, "config", None), "max_position_embeddings", None)
        or 8192
    )
    encoded = tok(
        [query] * len(texts),
        texts,
        padding=False,
        truncation=True,
        max_length=int(max_len),
    )
    input_ids = encoded["input_ids"]
    token_type_ids = encoded.get("token_type_ids")
    ordered = sorted(range(len(texts)), key=lambda i: len(input_ids[i]), reverse=True)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 1

    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in ordered:
        if cur and (
            len(cur) >= batch_size
            or len(input_ids[cur[0]]) > 1.5 * max(1, len(input_ids[idx]))
        ):
            batches.append(cur)
            cur = []
        cur.append(idx)
    if cur:
        batches.append(cur)

    activation_fn = getattr(model, "activation_fn", None)
    hf_model.eval()
    scores = [0.0] * len(texts)
    with torch.inference_mode():
        for batch in batches:
            max_t = max(len(input_ids[i]) for i in batch)
            # Align padded width to multiples of 8 for Tensor Core matmuls.
            max_t = min(int(max_len), ((max_t + 7) // 8) * 8)
            ids = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), max_t), dtype=torch.long)
            type_ids = (
                torch.zeros((len(batch), max_t), dtype=torch.long)
                if token_type_ids is not None
                else None
            )
            for row, idx in enumerate(batch):
                seq = input_ids[idx]
                seq_len = len(seq)
                ids[row, :seq_len] = torch.tensor(seq, dtype=torch.long)
                mask[row, :seq_len] = 1
                if type_ids is not None:
                    type_ids[row, :seq_len] = torch.tensor(token_type_ids[idx], dtype=torch.long)
            forward_kwargs = {
                "input_ids": ids.to(device, non_blocking=True),
                "attention_mask": mask.to(device, non_blocking=True),
            }
            if type_ids is not None:
                forward_kwargs["token_type_ids"] = type_ids.to(device, non_blocking=True)
            logits = hf_model(**forward_kwargs).logits
            if logits.ndim > 1 and logits.shape[-1] == 1:
                logits = logits.squeeze(-1)
            logits = logits.float()
            if callable(activation_fn):
                logits = activation_fn(logits)
            batch_scores = logits.cpu().tolist()
            if isinstance(batch_scores, (int, float)):
                batch_scores = [batch_scores]
            if len(batch_scores) != len(batch):
                raise RerankerError("Cross-encoder returned an incomplete score batch")
            for idx, score in zip(batch, batch_scores):
                scores[idx] = float(score)
    return scores


def _predict_length_grouped(
    model: Any, query: str, texts: list[str], *, batch_size: int,
) -> list[float]:
    """Keep outliers from padding a whole batch without shortening any input.

    The library length-sorts, but its fixed batch size still puts one very
    long document beside many short ones. Character lengths are a cheap
    padding estimate; the model retains its tokenizer and input ceiling.
    Include the query because it is repeated in every query/document pair.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not texts:
        return []
    direct = _predict_direct_hf(model, query, texts, batch_size=batch_size)
    if direct is not None:
        return direct
    lengths = [max(1, len(query) + len(text)) for text in texts]
    if max(lengths) <= 2 * min(lengths):
        # Uniform inputs already batch efficiently inside predict().
        predicted = model.predict(
            [(query, text) for text in texts], batch_size=batch_size)
        if len(predicted) != len(texts):
            raise RerankerError("Cross-encoder returned an incomplete score batch")
        return [float(score) for score in predicted]

    ordered = sorted(range(len(texts)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    for index in ordered:
        if (not batches or len(batches[-1]) >= batch_size
                or lengths[batches[-1][0]] > 2 * lengths[index]):
            batches.append([])
        batches[-1].append(index)

    scores = [0.0] * len(texts)
    for batch in batches:
        predicted = model.predict(
            [(query, texts[i]) for i in batch], batch_size=batch_size)
        if len(predicted) != len(batch):
            raise RerankerError("Cross-encoder returned an incomplete score batch")
        for index, score in zip(batch, predicted):
            scores[index] = float(score)
    return scores


def _worker_main(
    connection,
    model_name: str,
    *,
    batch_size: int,
    max_jobs: int,
    max_bytes: int,
) -> None:
    """Own the model and CUDA context until the configured recycle point."""
    try:
        try:
            model = _construct_model(model_name)
        except Exception as exc:  # noqa: BLE001 -- External model and process failures cross this worker boundary as explicit error results.
            connection.send(("load-error", type(exc).__name__, str(exc)))
            return
        connection.send(("ready",))
        jobs = 0
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            if not request or request[0] == "stop":
                return
            if request[0] != "predict":
                connection.send(("error", "ProtocolError", "unknown command"))
                return
            _, query, texts = request
            try:
                raw = _predict_length_grouped(model, query, texts, batch_size=batch_size)
                scores = [float(score) for score in raw]
            except Exception as exc:  # noqa: BLE001 -- External model and process failures cross this worker boundary as explicit error results.
                connection.send(("error", type(exc).__name__, str(exc)))
                return
            finally:
                _release_cuda_cache()
            jobs += 1
            committed = _process_committed_bytes()
            recycle = (
                (max_jobs > 0 and jobs >= max_jobs)
                or (max_bytes > 0 and committed >= max_bytes)
            )
            connection.send(("result", scores, committed, recycle))
            if recycle:
                return
    finally:
        try:
            connection.close()
        except OSError:
            pass


class _WorkerClient:
    """Thread-safe parent-side owner of one spawned reranker process."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.ready = threading.Event()
        self.attempt_done = threading.Event()
        self._state_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._process = None
        self._connection = None
        self._starting = False
        self._retiring = False
        self._generation = 0
        self._failed_at: float | None = None
        self._last_used = time.monotonic()
        self._idle_timer: threading.Timer | None = None
        self._pressure_logged = False

    def _mark_ready(self, generation: int | None = None) -> bool:
        with self._state_lock:
            if generation is not None and self._generation != generation:
                return False
            self._starting = False
            self._failed_at = None
            self._last_used = time.monotonic()
            self.ready.set()
            self.attempt_done.set()
        self._arm_idle_timer()
        return True

    def _arm_idle_timer(self, delay: float | None = None) -> None:
        idle = RERANK_WORKER_IDLE_S
        delays = []
        if delay is not None:
            delays.append(max(0.01, delay))
        elif idle > 0:
            delays.append(idle)
        if RERANK_WORKER_PRESSURE_FILE:
            delays.append(RERANK_WORKER_PRESSURE_POLL_S)
        if not delays:
            return
        with self._state_lock:
            if self._retiring or not self.ready.is_set():
                return
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            timer = threading.Timer(min(delays), self._retire_if_idle)
            timer.daemon = True
            timer.name = "vecgrep-rerank-worker-idle"
            self._idle_timer = timer
        timer.start()

    def _retire_if_idle(self) -> None:
        if not self.is_ready():
            return
        # A predict may have landed just before the timer fired; if so, the
        # clock was reset and this firing is stale — re-arm for the remainder.
        idle = RERANK_WORKER_IDLE_S
        pressure = _worker_pressure_active()
        if not self._call_lock.acquire(blocking=False):
            with self._state_lock:
                still_active = self.ready.is_set() and not self._retiring
            if still_active:
                self._arm_idle_timer()
            return
        try:
            if not self.is_ready():
                return
            with self._state_lock:
                if self._retiring:
                    return
                elapsed = time.monotonic() - self._last_used
            if pressure:
                logger.info(
                    "retiring reranker worker %s under host memory pressure",
                    self.model_name,
                )
                self._retire(terminate=False)
                return
            if idle > 0 and elapsed < idle:
                self._arm_idle_timer(delay=max(min(1.0, idle), idle - elapsed))
                return
            if idle <= 0:
                self._arm_idle_timer()
                return
            logger.info(
                "retiring idle reranker worker %s after %.0fs", self.model_name, elapsed
            )
            self._retire(terminate=False)
        finally:
            self._call_lock.release()

    def is_ready(self) -> bool:
        with self._state_lock:
            process = self._process
            ready = self.ready.is_set() and process is not None and process.is_alive()
            if not ready:
                self.ready.clear()
            return ready

    def ensure_started(self) -> threading.Event:
        stale_connection = None
        with self._state_lock:
            process = self._process
            if self.ready.is_set() and process is not None and process.is_alive():
                self.attempt_done.set()
                return self.attempt_done
            if self._starting or self._retiring:
                return self.attempt_done
            if process is not None and process.is_alive():
                # A failed retirement still owns this model process.
                self.attempt_done.set()
                return self.attempt_done
            if (
                self._failed_at is not None
                and time.monotonic() - self._failed_at
                < RERANK_WORKER_FAILURE_COOLDOWN_S
            ):
                self.attempt_done.set()
                return self.attempt_done
        pressure = _worker_pressure_active()
        with self._state_lock:
            # The pressure-file read happens outside the lock. Recheck the
            # state so two cold callers cannot both decide to spawn.
            process = self._process
            if self.ready.is_set() and process is not None and process.is_alive():
                self.attempt_done.set()
                return self.attempt_done
            if self._starting or self._retiring:
                return self.attempt_done
            if process is not None and process.is_alive():
                # A failed retirement still owns this model process.
                self.attempt_done.set()
                return self.attempt_done
            if (
                self._failed_at is not None
                and time.monotonic() - self._failed_at
                < RERANK_WORKER_FAILURE_COOLDOWN_S
            ):
                self.attempt_done.set()
                return self.attempt_done
            if pressure:
                if not self._pressure_logged:
                    logger.info(
                        "reranker worker %s suppressed under host memory pressure",
                        self.model_name,
                    )
                    self._pressure_logged = True
                self.attempt_done.set()
                return self.attempt_done
            self._pressure_logged = False
            stale_connection = self._connection
            self._process = None
            self._connection = None
            self._generation += 1
            generation = self._generation
            self._starting = True
            self.ready.clear()
            self.attempt_done.clear()
        if stale_connection is not None:
            try:
                stale_connection.close()
            except OSError:
                pass
        threading.Thread(
            target=self._start,
            args=(generation,),
            name="vecgrep-rerank-worker-warm",
            daemon=True,
        ).start()
        return self.attempt_done

    @staticmethod
    def _terminate_process(process) -> None:
        if process is None:
            return
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=2)

    def _start(self, generation: int | None = None) -> None:
        import multiprocessing

        if generation is None:
            with self._state_lock:
                generation = self._generation
        process = None
        parent_connection = None
        child_connection = None
        try:
            context = multiprocessing.get_context("spawn")
            parent_connection, child_connection = context.Pipe()
            process = context.Process(
                target=_worker_main,
                args=(child_connection, self.model_name),
                kwargs={
                    "batch_size": RERANK_BATCH,
                    "max_jobs": RERANK_WORKER_MAX_JOBS,
                    "max_bytes": RERANK_WORKER_MAX_BYTES,
                },
                name="vecgrep-reranker",
                daemon=True,
            )
            process.start()
            # Own the live child before any fallible post-start operation so
            # startup cleanup can always find and retire it.
            stale = False
            with self._state_lock:
                if self._generation != generation or self._retiring:
                    stale = True
                else:
                    self._process = process
                    self._connection = parent_connection
            if stale:
                self._terminate_process(process)
                return
            child_connection.close()
            child_connection = None
            if not parent_connection.poll(RERANK_WORKER_START_TIMEOUT_S):
                raise TimeoutError("reranker worker load timed out")
            response = parent_connection.recv()
            if not response or response[0] != "ready":
                detail = ": ".join(str(part) for part in response[1:])
                raise RerankerError(detail or "reranker worker failed to load")
            if not self._mark_ready(generation):
                self._terminate_process(process)
                return
            logger.info("reranker worker %s ready pid=%s", self.model_name, process.pid)
        except Exception as exc:  # noqa: BLE001 -- External model and process failures cross this worker boundary as explicit error results.
            with self._state_lock:
                is_current = self._generation == generation
            if is_current:
                logger.warning("reranker worker %s failed to start: %s", self.model_name, exc)
            if parent_connection is not None:
                try:
                    parent_connection.close()
                except OSError:
                    pass
            if process is not None:
                if is_current:
                    retired_gen = self._retire(terminate=True)
                    with self._state_lock:
                        if self._generation == retired_gen:
                            self._starting = False
                            self._failed_at = time.monotonic()
                            self.ready.clear()
                            self.attempt_done.set()
                else:
                    self._terminate_process(process)
            elif is_current:
                with self._state_lock:
                    if self._generation == generation:
                        self._starting = False
                        self._failed_at = time.monotonic()
                        self.ready.clear()
                        self.attempt_done.set()
        finally:
            if child_connection is not None:
                try:
                    child_connection.close()
                except OSError:
                    pass

    def predict(self, query: str, texts: list[str]) -> list[float]:
        if not self._call_lock.acquire(timeout=RERANK_QUEUE_WAIT_S):
            raise RerankerError(f"rerank worker queue busy after {RERANK_QUEUE_WAIT_S:.1f}s")
        try:
            if not self.is_ready():
                raise RerankerError(f"reranker worker '{self.model_name}' is not ready")
            with self._state_lock:
                connection = self._connection
            if connection is None:
                raise RerankerError(f"reranker worker '{self.model_name}' is unavailable")
            try:
                connection.send(("predict", query, texts))
                if not connection.poll(RERANK_WORKER_CALL_TIMEOUT_S):
                    raise TimeoutError("reranker worker prediction timed out")
                response = connection.recv()
            except Exception as exc:
                self._retire(terminate=True)
                self._open_circuit(exc)
                raise RerankerError(str(exc)) from exc
            if not response or response[0] != "result":
                detail = ": ".join(str(part) for part in response[1:])
                self._retire(terminate=True)
                error = RerankerError(detail or "reranker worker prediction failed")
                self._open_circuit(error)
                raise error
            _, scores, committed, recycle = response
            parsed = [float(score) for score in scores]
            if len(parsed) != len(texts) or not all(math.isfinite(score) for score in parsed):
                self._retire(terminate=True)
                error = RerankerError("reranker worker returned invalid or non-finite scores")
                self._open_circuit(error)
                raise error
            with self._state_lock:
                self._last_used = time.monotonic()
            if recycle:
                logger.info(
                    "recycling reranker worker %s after committed_mb=%.1f",
                    self.model_name,
                    committed / 1024 / 1024,
                )
                self._retire(terminate=False)
                self.ensure_started()
            return parsed
        finally:
            self._call_lock.release()

    def _open_circuit(self, exc: Exception) -> None:
        with self._state_lock:
            self._failed_at = time.monotonic()
            self.attempt_done.set()
        logger.warning(
            "reranker worker %s circuit open for %.0fs after %s",
            self.model_name,
            RERANK_WORKER_FAILURE_COOLDOWN_S,
            type(exc).__name__,
        )

    def _retire(self, *, terminate: bool) -> int:
        with self._state_lock:
            process = self._process
            connection = self._connection
            self._generation += 1
            retired_gen = self._generation
            self._retiring = True
            self._connection = None
            self.ready.clear()
            self.attempt_done.set()
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
        if connection is not None:
            if not terminate:
                try:
                    connection.send(("stop",))
                except (BrokenPipeError, EOFError, OSError):
                    pass
            try:
                connection.close()
            except OSError:
                pass
        try:
            if process is not None:
                if not terminate:
                    process.join(timeout=2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2)
                if process.is_alive():
                    logger.error("reranker worker %s survived shutdown", self.model_name)
        finally:
            with self._state_lock:
                # Even failed OS termination must not abandon ownership and
                # permit another model allocation alongside the survivor.
                if self._process is process and (process is None or not process.is_alive()):
                    self._process = None
                self._retiring = False
        return retired_gen

    def stop(self) -> None:
        with self._call_lock:
            self._retire(terminate=False)


_workers: dict[str, _WorkerClient] = {}
_workers_lock = threading.Lock()


def _worker_for(model_name: str) -> _WorkerClient:
    with _workers_lock:
        worker = _workers.get(model_name)
        if worker is None:
            worker = _WorkerClient(model_name)
            _workers[model_name] = worker
        return worker


def _worker_predict(query: str, texts: list[str], model_name: str) -> list[float]:
    return _worker_for(model_name).predict(query, texts)


def shutdown_workers() -> None:
    with _workers_lock:
        workers = list(_workers.values())
        _workers.clear()
    for worker in workers:
        worker.stop()


atexit.register(shutdown_workers)


def ensure_warm(model_name: str = DEFAULT_RERANKER) -> threading.Event:
    """Load `model_name` in the background if it is neither loaded nor already
    loading. Returns an Event set once the attempt finishes, successfully or
    not. Idempotent, so calling it per request is free after the first.
    A reachable remote reranker needs no local model."""
    if remote_available():
        done = threading.Event()
        done.set()
        return done
    return _ensure_local_warm(model_name)


def _ensure_local_warm(model_name: str) -> threading.Event:
    if RERANK_WORKER_ENABLED:
        return _worker_for(model_name).ensure_started()
    with _lock:
        if model_name in _cache:
            done = threading.Event()
            done.set()
            return done
        ev = _warming.get(model_name)
        if ev is not None:
            failed = _failed_at.get(model_name)
            if failed is None or (time.monotonic() - failed) < _RETRY_AFTER_S:
                return ev
            # Past the cooldown after a failure: drop the old attempt and retry.
            _failed_at.pop(model_name, None)
        ev = threading.Event()
        _warming[model_name] = ev

    def _run() -> None:
        try:
            _load(model_name)
            logger.info("reranker %s ready", model_name)
        except Exception as exc:  # noqa: BLE001 -- External model and process failures cross this worker boundary as explicit error results.
            with _lock:
                _failed_at[model_name] = time.monotonic()
            logger.warning("reranker %s failed to load: %s", model_name, exc)
        finally:
            ev.set()

    threading.Thread(
        target=_run, name="vecgrep-rerank-warm", daemon=True
    ).start()
    return ev


def is_ready(model_name: str = DEFAULT_RERANKER) -> bool:
    """True when the model is loaded and predict() will not block on I/O,
    or a remote reranker is configured and not cooling down."""
    return remote_available() or _local_ready(model_name)


def _local_ready(model_name: str) -> bool:
    if RERANK_WORKER_ENABLED:
        return _worker_for(model_name).is_ready()
    with _lock:
        return model_name in _cache


def wait_ready(
    model_name: str = DEFAULT_RERANKER, timeout: float | None = None
) -> bool:
    """Warm if needed, wait a BOUNDED time, and report whether it is usable.

    False is not an error — it means "not yet", and the caller should fall
    back to unreranked order rather than hold a threadpool slot open."""
    if is_ready(model_name):
        return True
    ev = ensure_warm(model_name)
    ev.wait(RERANK_WAIT_S if timeout is None else timeout)
    return is_ready(model_name)


_score_cache: OrderedDict[str, float] = OrderedDict()
_in_flight_scores: dict[str, Future[float]] = {}
_score_lock = threading.Lock()


def _score_key_prefix(model_name: str, query: str) -> Any:
    digest = hashlib.sha256()
    digest.update(model_name.encode("utf-8", "replace"))
    digest.update(b"\x00")
    digest.update(query.encode("utf-8", "replace"))
    digest.update(b"\x00")
    return digest


def _score_key(model_name: str, query: str, text: str) -> str:
    """One key per (model, query, chunk text).

    Hashed on the TEXT, not a chunk id: identical text scores identically
    whatever it is called, so the cache survives a re-index that renumbers
    chunks. The query rides in the hash because the score depends on it —
    there is no lossless way to reuse a score across two different questions.
    """
    digest = _score_key_prefix(model_name, query)
    digest.update(text.encode("utf-8", "replace"))
    digest.update(b"\x00")
    return digest.hexdigest()


def _score_cache_get(key: str) -> float | None:
    if RERANK_SCORE_CACHE_SIZE <= 0:
        return None
    with _score_lock:
        value = _score_cache.get(key)
        if value is not None:
            _score_cache.move_to_end(key)
        return value


def _score_cache_put(key: str, value: float) -> None:
    if RERANK_SCORE_CACHE_SIZE <= 0:
        return
    with _score_lock:
        _score_cache[key] = value
        _score_cache.move_to_end(key)
        while len(_score_cache) > RERANK_SCORE_CACHE_SIZE:
            _score_cache.popitem(last=False)


def _score_cache_get_many(keys: list[str]) -> list[float | None]:
    if RERANK_SCORE_CACHE_SIZE <= 0:
        return [None] * len(keys)
    with _score_lock:
        out: list[float | None] = []
        cache = _score_cache
        for key in keys:
            value = cache.get(key)
            if value is not None:
                cache.move_to_end(key)
            out.append(value)
        return out


def _score_cache_put_many(items: list[tuple[str, float]]) -> None:
    max_size = RERANK_SCORE_CACHE_SIZE
    if max_size <= 0 or not items:
        return
    with _score_lock:
        cache = _score_cache
        for key, value in items:
            cache[key] = value
            cache.move_to_end(key)
        while len(cache) > max_size:
            cache.popitem(last=False)


def clear_score_cache() -> None:
    with _score_lock:
        _score_cache.clear()


def score_cache_size() -> int:
    with _score_lock:
        return len(_score_cache)


def _load(model_name: str):
    with _lock:
        cached = _cache.get(model_name)
        if cached is not None:
            return cached
        model_lock = _load_locks.setdefault(model_name, threading.Lock())
    with model_lock:
        with _lock:
            cached = _cache.get(model_name)
            if cached is not None:
                return cached
        model = _construct_model(model_name)
        with _lock:
            _cache[model_name] = model
        return model


def _predict_scores(query: str, pending: list[str], model_name: str) -> list[float]:
    fresh = _remote_predict(query, pending, model_name)
    if fresh is None and RERANK_REMOTE_URLS and not _local_ready(model_name):
        # Loading the local model here would hold the search for minutes.
        # Bypass remote_available() because an HTTP 409 model mismatch leaves
        # the remote live while still needing this model locally.
        _ensure_local_warm(model_name)
        raise RerankerError("remote reranker unavailable and no local model loaded")
    if fresh is not None:
        return fresh
    if RERANK_WORKER_ENABLED:
        return _worker_predict(query, pending, model_name)
    model = _load(model_name)
    try:
        return _predict_length_grouped(
            model, query, pending, batch_size=RERANK_BATCH
        )
    finally:
        # Release on the failure path too: a rerank that dies mid-batch
        # is exactly when the card is most full and the next caller
        # needs room.
        _release_cuda_cache()


def _sigmoid(score: float) -> float:
    x = float(score)
    if not math.isfinite(x):
        raise RerankerError("Cross-encoder returned non-finite score")
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def rerank(
    query: str,
    candidates: list[tuple[str, PayloadT]],
    model_name: str = DEFAULT_RERANKER,
) -> list[tuple[float, PayloadT]]:
    """Score (query, chunk_text) for each candidate. Returns (score, payload)
    pairs sorted descending. Scores are sigmoid-mapped 0..1 for downstream
    display.
    """
    if not candidates:
        return []
    texts = [text for text, _ in candidates]
    if RERANK_SCORE_CACHE_SIZE <= 0:
        fresh = _predict_scores(query, texts, model_name)
        if len(fresh) != len(texts):
            raise RerankerError("Cross-encoder returned an incomplete score batch")
        parsed = [float(score) for score in fresh]
        if not all(math.isfinite(score) for score in parsed):
            raise RerankerError("Cross-encoder returned non-finite scores")
        raw: list[float | None] = list(parsed)
    else:
        prefix = _score_key_prefix(model_name, query)
        keys: list[str] = []
        for text in texts:
            digest = prefix.copy()
            digest.update(text.encode("utf-8", "replace"))
            digest.update(b"\x00")
            keys.append(digest.hexdigest())

        raw = [None] * len(keys)
        owned: list[tuple[str, str, Future[float]]] = []
        owned_slots: dict[str, list[int]] = {}
        waited: list[tuple[int, Future[float]]] = []
        with _score_lock:
            cache = _score_cache
            in_flight = _in_flight_scores
            for slot, (key, text) in enumerate(zip(keys, texts)):
                cached = cache.get(key)
                if cached is not None:
                    cache.move_to_end(key)
                    raw[slot] = cached
                    continue
                if key in owned_slots:
                    owned_slots[key].append(slot)
                    continue
                existing = in_flight.get(key)
                if existing is not None:
                    waited.append((slot, existing))
                    continue
                fut: Future[float] = Future()
                in_flight[key] = fut
                owned.append((key, text, fut))
                owned_slots[key] = [slot]

        if owned:
            # Resolve every owned key BEFORE awaiting any peer's future so
            # overlapping concurrent requests can never form a wait cycle.
            try:
                fresh = _predict_scores(query, [text for _, text, _ in owned], model_name)
                if len(fresh) != len(owned):
                    raise RerankerError("Cross-encoder returned an incomplete score batch")
                values = [float(score) for score in fresh]
                if not all(math.isfinite(score) for score in values):
                    raise RerankerError("Cross-encoder returned non-finite scores")
            except BaseException as exc:
                with _score_lock:
                    for key, _, fut in owned:
                        if _in_flight_scores.get(key) is fut:
                            _in_flight_scores.pop(key, None)
                        if not fut.done():
                            fut.set_exception(exc)
                raise
            else:
                max_size = RERANK_SCORE_CACHE_SIZE
                with _score_lock:
                    cache = _score_cache
                    for (key, _, fut), value in zip(owned, values):
                        if max_size > 0:
                            cache[key] = value
                            cache.move_to_end(key)
                        if _in_flight_scores.get(key) is fut:
                            _in_flight_scores.pop(key, None)
                        if not fut.done():
                            fut.set_result(value)
                    if max_size > 0:
                        while len(cache) > max_size:
                            cache.popitem(last=False)
                for (key, _, _), value in zip(owned, values):
                    for slot in owned_slots[key]:
                        raw[slot] = value

        for slot, fut in waited:
            raw[slot] = fut.result()

    # bge-reranker emits raw logits; squashing through sigmoid puts them in
    # 0..1 which is more useful for percentage display than raw values.
    scored = [
        (_sigmoid(s), payload)
        for s, (_, payload) in zip(raw, candidates)
        if s is not None
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored
