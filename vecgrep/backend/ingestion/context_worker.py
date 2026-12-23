"""Write chunk contexts with local model endpoints, then reindex finished sources.

    python -m vecgrep.backend.ingestion.context_worker

VECGREP_CONTEXT_ENDPOINTS is a JSON list of OpenAI-compatible chat endpoints:
    [{"name": "box", "url": "http://host:11434/v1", "model": "m", "concurrency": 4,
      "headers": {"X-Gate-Client": "vecgrep-context"}}]
Optional per endpoint: "fallback": true makes it take work only while every
non-fallback endpoint is cooling, and "slots_url" (a llama.cpp-style /slots
listing) makes it stand aside whenever any of its slots is already processing,
so a shared coding server is borrowed only when nobody is using it.

"batch": N writes contexts for up to N neighbouring chunks of one document in
a single request, so the surrounding text is read once instead of once per
chunk; a reply that does not parse falls back to one request per chunk.

Each endpoint takes up to `concurrency` requests at once. A busy or unreachable
endpoint (409, 429, 503, connection failure) gets its chunks back in the queue
and a cooldown, so the work flows to whichever endpoints are free and nothing
waits on a box that is gaming or serving someone else.

Once every queued chunk of a source has a context, the worker asks the vecgrep
API to reindex that source, which picks the contexts up through
contextualize.apply().
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import httpx

from .contextualize import MAX_CONTEXT_CHARS, ContextStore
from .redact import redact_context

logger = logging.getLogger(__name__)

# Keep task instructions in an invariant system message so llama.cpp / vLLM /
# Gufo prefix-cache them across every single and batch request (moving `{count}`
# to the tail of the user message so batch sizes 2..8 share the exact same prefix).
SYSTEM_PROMPT = (
    "Write one or two sentences that situate the text inside <chunk> within the provided "
    "<document>, for a search index: who or what it concerns, the topic, and any names, "
    "dates or systems it refers to that the chunk itself leaves implicit. "
    "Reply with only those sentences."
)

BATCH_SYSTEM_PROMPT = (
    "For each numbered <chunk> inside the provided <document>, write one or two sentences "
    "that situate it within the document, for a search index: who or what it concerns, "
    "the topic, and any names, dates or systems it refers to that the chunk itself leaves "
    "implicit. Reply with only a JSON object {\"contexts\": [...]} holding one string per "
    "chunk, in chunk order."
)

PROMPT = """<document title="{title}">
{before}<chunk>{chunk}</chunk>{after}
</document>"""

BATCH_PROMPT = """<document title="{title}">
{body}
</document>

Return exactly {count} contexts in chunk order."""

BUSY_STATUS = {408, 409, 425, 429, 502, 503, 504}
COOLDOWN_S = float(os.environ.get("VECGREP_CONTEXT_COOLDOWN_S", "60"))
IDLE_SLEEP_S = float(os.environ.get("VECGREP_CONTEXT_IDLE_S", "30"))
REINDEX_INTERVAL_S = float(os.environ.get("VECGREP_CONTEXT_REINDEX_INTERVAL_S", "0"))
REINDEX_BATCH_SIZE = max(1, int(os.environ.get("VECGREP_CONTEXT_REINDEX_BATCH_SIZE", "50")))
# A slot refused while its endpoint's other slots are mid-request waits this
# long on its own, instead of cooling the whole endpoint: a server that runs a
# few requests beside someone else's (a batching server behind a sharing gate)
# keeps those going.
SHARE_BACKOFF_S = float(os.environ.get("VECGREP_CONTEXT_SHARE_BACKOFF_S", "15"))
REQUEST_TIMEOUT_S = float(os.environ.get("VECGREP_CONTEXT_TIMEOUT_S", "180"))


class EndpointBusy(RuntimeError):
    """The endpoint cannot take work right now; the job goes back unharmed."""


@dataclass
class Endpoint:
    name: str
    url: str
    model: str
    concurrency: int = 1
    headers: dict = field(default_factory=dict)
    fallback: bool = False
    slots_url: str = ""
    batch: int = 1
    down_until: float = 0.0
    active: int = 0
    _active_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def live(self, now: float) -> bool:
        return now >= self.down_until

    def enter(self) -> None:
        with self._active_lock:
            self.active += 1

    def leave(self) -> None:
        with self._active_lock:
            self.active -= 1

    def refused(self, reason: str) -> None:
        """A busy reply: cool the endpoint, unless its other slots are still being served."""
        if self.active > 1:
            logger.debug("context endpoint %s refused one of %d requests: %s",
                         self.name, self.active, reason)
            return
        self.cool(reason)

    def cool(self, reason: str) -> None:
        self.down_until = time.monotonic() + COOLDOWN_S
        logger.info("context endpoint %s cooling %.0fs: %s", self.name, COOLDOWN_S, reason)


def load_endpoints(raw: str | None = None) -> list[Endpoint]:
    raw = os.environ.get("VECGREP_CONTEXT_ENDPOINTS", "[]") if raw is None else raw
    return [Endpoint(name=e["name"], url=e["url"].rstrip("/"), model=e["model"],
                     concurrency=max(1, int(e.get("concurrency", 1))),
                     headers=dict(e.get("headers") or {}),
                     fallback=bool(e.get("fallback", False)),
                     slots_url=str(e.get("slots_url") or ""),
                     batch=max(1, int(e.get("batch", 1))))
            for e in json.loads(raw)]


def slots_busy(ep: Endpoint, client: httpx.Client) -> bool:
    """Is someone else already generating on this server? Unknown counts as busy."""
    if not ep.slots_url:
        return False
    try:
        slots = client.get(ep.slots_url, timeout=5).json()
        return any(slot.get("is_processing") for slot in slots)
    except Exception:  # noqa: BLE001 -- an unreadable server is not borrowed
        return True


_THINK = re.compile(r"<think>.*?</think>", re.S)


def clean(text: str) -> str:
    """The model's reply as one plain context line, or '' if it gave none."""
    text = _THINK.sub("", text or "")
    text = text.split("</think>")[-1]
    text = " ".join(text.split()).strip().strip('"').strip()
    return redact_context(text)[:MAX_CONTEXT_CHARS]


def _complete(ep: Endpoint, prompt: str, max_tokens: int, client: httpx.Client,
              *, system: str = "") -> str:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    try:
        response = client.post(
            f"{ep.url}/chat/completions",
            headers=ep.headers,
            json={"model": ep.model, "messages": messages,
                  "max_tokens": max_tokens, "temperature": 0.2,
                  # Qwen-family servers think before answering unless told not to.
                  "chat_template_kwargs": {"enable_thinking": False}},
            timeout=REQUEST_TIMEOUT_S)
    except httpx.TransportError as exc:
        raise EndpointBusy(f"{type(exc).__name__}: {exc}") from exc
    if response.status_code in BUSY_STATUS:
        raise EndpointBusy(f"HTTP {response.status_code}")
    response.raise_for_status()
    return response.json()["choices"][0]["message"].get("content") or ""


def generate(ep: Endpoint, payload: dict, client: httpx.Client) -> str:
    prompt = redact_context(PROMPT.format(**payload))
    context = clean(_complete(ep, prompt, 200, client,
                              system=SYSTEM_PROMPT))
    if not context:
        raise ValueError("empty context")
    return context


def generate_batch(ep: Endpoint, payloads: list[dict], client: httpx.Client) -> list[str]:
    """Contexts for neighbouring chunks of one document, in order, from one request."""
    chunks = "\n".join(f'<chunk id="{i}">{p["chunk"]}</chunk>' for i, p in enumerate(payloads, 1))
    body = f"{payloads[0]['before']}{chunks}{payloads[-1]['after']}"
    prompt = BATCH_PROMPT.format(title=payloads[0]["title"], body=body, count=len(payloads))
    reply = _complete(ep, redact_context(prompt),
                      120 * len(payloads) + 50, client,
                      system=BATCH_SYSTEM_PROMPT)
    reply = _THINK.sub("", reply).split("</think>")[-1]
    start, end = reply.find("{"), reply.rfind("}")
    contexts = json.loads(reply[start:end + 1])["contexts"] if start >= 0 < end else None
    if not isinstance(contexts, list) or len(contexts) != len(payloads):
        raise ValueError("batch reply did not hold one context per chunk")
    cleaned = [clean(str(c)) for c in contexts]
    if not all(cleaned):
        raise ValueError("batch reply held an empty context")
    return cleaned


def reindex_via_api(api: str, token: str):
    """True when reindexed, False to retry later, None when the source is gone."""
    def reindex(corpus: str, source: str, chunker: str) -> bool | None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            r = httpx.post(f"{api}/api/index", headers=headers, timeout=1800,
                           json={"source": source, "corpus": corpus, "chunker": chunker,
                                 "refresh": True})
        except httpx.HTTPError as exc:
            logger.warning("reindex of %s in %s failed: %s", source, corpus, exc)
            return False
        if 400 <= r.status_code < 500 and r.status_code not in BUSY_STATUS:
            # A deleted or renamed source answers 4xx forever; retrying it
            # every pass only fills the log.
            logger.info("reindex of %s in %s refused (%s); dropping its queued chunks",
                        source, corpus, r.status_code)
            return None
        if r.status_code >= 400:
            logger.warning("reindex of %s in %s failed: HTTP %s", source, corpus, r.status_code)
            return False
        return True

    def reindex_batch(corpus: str, sources: list[str], chunker: str) -> dict[str, bool | None]:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            r = httpx.post(
                f"{api}/api/index",
                headers=headers,
                timeout=1800,
                json={"sources": sources, "corpus": corpus, "chunker": chunker, "refresh": True},
            )
        except httpx.HTTPError as exc:
            logger.warning("batch reindex (%d sources) in %s failed: %s", len(sources), corpus, exc)
            return {s: False for s in sources}
        if r.status_code == 422:
            return {s: reindex(corpus, s, chunker) for s in sources}
        if 400 <= r.status_code < 500 and r.status_code not in BUSY_STATUS:
            logger.info("batch reindex (%d sources) in %s refused (%s); falling back per-source",
                        len(sources), corpus, r.status_code)
            return {s: reindex(corpus, s, chunker) for s in sources}
        if r.status_code >= 400:
            logger.warning("batch reindex (%d sources) in %s failed: HTTP %s",
                           len(sources), corpus, r.status_code)
            return {s: False for s in sources}
        payload = r.json() if r.content else {}
        failed_entries = payload.get("failed") or []
        failed_sources: set[str] = set()
        for entry in failed_entries:
            if isinstance(entry, str):
                failed_sources.add(entry.split(": ", 1)[0])
        return {s: (None if s in failed_sources else True) for s in sources}

    reindex.batch = reindex_batch  # type: ignore[attr-defined]
    return reindex


def process(store: ContextStore, job, ep: Endpoint, client: httpx.Client) -> str:
    """Write one chunk's context. Returns 'done', 'busy' or 'failed'."""
    if not ep.live(time.monotonic()):
        store.release(job["key"])
        return "busy"
    try:
        context = generate(ep, json.loads(job["payload"]), client)
    except EndpointBusy as exc:
        ep.refused(str(exc))
        store.release(job["key"])
        return "busy"
    except Exception as exc:  # noqa: BLE001 -- one bad reply fails one chunk, not the run
        store.fail(job["key"], f"{ep.name}: {type(exc).__name__}: {exc}")
        return "failed"
    store.finish(job["key"], context, f"{ep.name}:{ep.model}")
    return "done"


def process_group(store: ContextStore, jobs: list, ep: Endpoint, client: httpx.Client) -> list[str]:
    """Write contexts for neighbouring chunks in one request; outcomes per job."""
    if len(jobs) == 1:
        return [process(store, jobs[0], ep, client)]
    try:
        contexts = generate_batch(ep, [json.loads(j["payload"]) for j in jobs], client)
    except EndpointBusy as exc:
        ep.refused(str(exc))
        store.release_many([job["key"] for job in jobs])
        return ["busy"] * len(jobs)
    except Exception as exc:  # noqa: BLE001 -- an unusable batch reply retries chunk by chunk
        logger.info("context batch on %s fell back to single chunks: %s", ep.name, exc)
        return [process(store, job, ep, client) for job in jobs]
    store.finish_many([(job["key"], context, f"{ep.name}:{ep.model}") for job, context in zip(jobs, contexts)])
    return ["done"] * len(jobs)


def reindex_ready(store: ContextStore, reindex) -> int:
    rows = store.ready_sources()
    if not rows:
        return 0
    batch_fn = getattr(reindex, "batch", None)
    groups: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        groups.setdefault((row["corpus"], row["chunker"]), []).append(row["source"])
    count = 0
    for (corpus, chunker), sources in groups.items():
        if callable(batch_fn) and len(sources) > 1:
            for i in range(0, len(sources), REINDEX_BATCH_SIZE):
                chunk = sources[i:i + REINDEX_BATCH_SIZE]
                outcomes = batch_fn(corpus, chunk, chunker)
                to_drop = [s for s in chunk if outcomes.get(s) is None]
                to_forget = [s for s in chunk if outcomes.get(s) is True]
                if to_drop:
                    store.drop_sources(corpus, to_drop)
                if to_forget:
                    store.forget_sources(corpus, to_forget)
                    count += len(to_forget)
        else:
            for source in sources:
                outcome = reindex(corpus, source, chunker)
                if outcome is None:
                    store.drop_source(corpus, source)
                elif outcome:
                    store.forget_source(corpus, source)
                    count += 1
    return count


def run_once(store: ContextStore, endpoints: list[Endpoint], reindex,
             client: httpx.Client | None = None) -> dict:
    """One pass: fill every free slot once, then reindex finished sources."""
    now = time.monotonic()
    slots = [ep for ep in endpoints if ep.live(now) for _ in range(ep.concurrency)]
    jobs = store.claim(len(slots)) if slots else []
    stats = {"claimed": len(jobs), "done": 0, "busy": 0, "failed": 0, "reindexed": 0}
    client = client or httpx.Client()
    if jobs:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            for outcome in pool.map(lambda pair: process(store, pair[0], pair[1], client),
                                    zip(jobs, slots)):
                stats[outcome] += 1
    stats["reindexed"] = reindex_ready(store, reindex)
    return stats


def _slot(store: ContextStore, ep: Endpoint, client: httpx.Client, stop: threading.Event,
          tally: dict, lock: threading.Lock, primaries: list[Endpoint]) -> None:
    """One concurrent request's worth of an endpoint, pulling jobs as it frees up,
    so a slow box never holds back a fast one."""
    while not stop.is_set():
        now = time.monotonic()
        wait = ep.down_until - now
        if wait > 0:
            stop.wait(wait)
            continue
        if ep.fallback and any(p.live(now) for p in primaries):
            stop.wait(IDLE_SLEEP_S)
            continue
        if slots_busy(ep, client):
            ep.cool("its slots are in use")
            continue
        try:
            jobs = store.claim_group(ep.batch) if ep.batch > 1 else store.claim(1)
            if not jobs:
                stop.wait(IDLE_SLEEP_S)
                continue
            ep.enter()
            try:
                outcomes = process_group(store, jobs, ep, client)
            finally:
                ep.leave()
        except Exception as exc:  # noqa: BLE001 -- a locked queue or a bad row must not end the slot
            logger.warning("context slot on %s: %s: %s", ep.name, type(exc).__name__, exc)
            stop.wait(IDLE_SLEEP_S)
            continue
        with lock:
            for outcome in outcomes:
                tally[outcome] += 1
        if outcomes and all(o == "busy" for o in outcomes) and ep.live(time.monotonic()):
            stop.wait(SHARE_BACKOFF_S)


def serve(store: ContextStore, endpoints: list[Endpoint], reindex,
          stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    tally = {"done": 0, "busy": 0, "failed": 0}
    lock = threading.Lock()
    with httpx.Client() as client:
        primaries = [ep for ep in endpoints if not ep.fallback]
        threads = [threading.Thread(target=_slot,
                                    args=(store, ep, client, stop, tally, lock, primaries),
                                    name=f"context-{ep.name}-{i}", daemon=True)
                   for ep in endpoints for i in range(ep.concurrency)]
        for t in threads:
            t.start()
        last_reindex = 0.0
        while not stop.wait(IDLE_SLEEP_S):
            now = time.monotonic()
            if REINDEX_INTERVAL_S <= 0 or (now - last_reindex) >= REINDEX_INTERVAL_S:
                reindexed = reindex_ready(store, reindex)
                last_reindex = now
            else:
                reindexed = 0
            with lock:
                snapshot = dict(tally, reindexed=reindexed)
                tally.update(done=0, busy=0, failed=0)
            if any(snapshot.values()):
                logger.info("context worker %s; queue %s", snapshot, store.counts())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    endpoints = load_endpoints()
    if not endpoints:
        raise SystemExit("VECGREP_CONTEXT_ENDPOINTS lists no endpoints")
    store = ContextStore.default()
    reindex = reindex_via_api(os.environ.get("VECGREP_CONTEXT_API", "http://127.0.0.1:8765"),
                              os.environ.get("VECGREP_API_TOKEN", ""))
    serve(store, endpoints, reindex)


if __name__ == "__main__":
    main()
