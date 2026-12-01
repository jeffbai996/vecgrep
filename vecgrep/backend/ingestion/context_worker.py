"""Write chunk contexts with local model endpoints, then reindex finished sources.

    python -m vecgrep.backend.ingestion.context_worker

VECGREP_CONTEXT_ENDPOINTS is a JSON list of OpenAI-compatible chat endpoints:
    [{"name": "box", "url": "http://host:11434/v1", "model": "m", "concurrency": 4,
      "headers": {"X-Gate-Client": "vecgrep-context"}}]
Optional per endpoint: "fallback": true makes it take work only while every
non-fallback endpoint is cooling, and "slots_url" (a llama.cpp-style /slots
listing) makes it stand aside whenever any of its slots is already processing,
so a shared coding server is borrowed only when nobody is using it.

Each endpoint takes up to `concurrency` chunks at once. A busy or unreachable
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

logger = logging.getLogger(__name__)

PROMPT = """<document title="{title}">
{before}<chunk>{chunk}</chunk>{after}
</document>

Write one or two sentences that situate the text inside <chunk> within this document, \
for a search index: who or what it concerns, the topic, and any names, dates or systems \
it refers to that the chunk itself leaves implicit. Reply with only those sentences."""

BUSY_STATUS = {408, 409, 425, 429, 502, 503, 504}
COOLDOWN_S = float(os.environ.get("VECGREP_CONTEXT_COOLDOWN_S", "60"))
IDLE_SLEEP_S = float(os.environ.get("VECGREP_CONTEXT_IDLE_S", "30"))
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
    down_until: float = 0.0

    def live(self, now: float) -> bool:
        return now >= self.down_until

    def cool(self, reason: str) -> None:
        self.down_until = time.monotonic() + COOLDOWN_S
        logger.info("context endpoint %s cooling %.0fs: %s", self.name, COOLDOWN_S, reason)


def load_endpoints(raw: str | None = None) -> list[Endpoint]:
    raw = os.environ.get("VECGREP_CONTEXT_ENDPOINTS", "[]") if raw is None else raw
    return [Endpoint(name=e["name"], url=e["url"].rstrip("/"), model=e["model"],
                     concurrency=max(1, int(e.get("concurrency", 1))),
                     headers=dict(e.get("headers") or {}),
                     fallback=bool(e.get("fallback", False)),
                     slots_url=str(e.get("slots_url") or ""))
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
    return text[:MAX_CONTEXT_CHARS]


def generate(ep: Endpoint, payload: dict, client: httpx.Client) -> str:
    prompt = PROMPT.format(**payload)
    try:
        response = client.post(
            f"{ep.url}/chat/completions",
            headers=ep.headers,
            json={"model": ep.model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 200, "temperature": 0.2,
                  # Qwen-family servers think before answering unless told not to.
                  "chat_template_kwargs": {"enable_thinking": False}},
            timeout=REQUEST_TIMEOUT_S)
    except httpx.TransportError as exc:
        raise EndpointBusy(f"{type(exc).__name__}: {exc}") from exc
    if response.status_code in BUSY_STATUS:
        raise EndpointBusy(f"HTTP {response.status_code}")
    response.raise_for_status()
    context = clean(response.json()["choices"][0]["message"].get("content") or "")
    if not context:
        raise ValueError("empty context")
    return context


def reindex_via_api(api: str, token: str):
    """True when reindexed, False to retry later, None when the source is gone."""
    def reindex(corpus: str, source: str, chunker: str) -> bool | None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            r = httpx.post(f"{api}/api/index", headers=headers, timeout=1800,
                           json={"source": source, "corpus": corpus, "chunker": chunker,
                                 "force": True})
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
    return reindex


def process(store: ContextStore, job, ep: Endpoint, client: httpx.Client) -> str:
    """Write one chunk's context. Returns 'done', 'busy' or 'failed'."""
    if not ep.live(time.monotonic()):
        store.release(job["key"])
        return "busy"
    try:
        context = generate(ep, json.loads(job["payload"]), client)
    except EndpointBusy as exc:
        ep.cool(str(exc))
        store.release(job["key"])
        return "busy"
    except Exception as exc:  # noqa: BLE001 -- one bad reply fails one chunk, not the run
        store.fail(job["key"], f"{ep.name}: {type(exc).__name__}: {exc}")
        return "failed"
    store.finish(job["key"], context, f"{ep.name}:{ep.model}")
    return "done"


def reindex_ready(store: ContextStore, reindex) -> int:
    count = 0
    for row in store.ready_sources():
        outcome = reindex(row["corpus"], row["source"], row["chunker"])
        if outcome is None:
            store.drop_source(row["corpus"], row["source"])
        elif outcome:
            store.forget_source(row["corpus"], row["source"])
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
        jobs = store.claim(1)
        if not jobs:
            stop.wait(IDLE_SLEEP_S)
            continue
        outcome = process(store, jobs[0], ep, client)
        with lock:
            tally[outcome] += 1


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
        while not stop.wait(IDLE_SLEEP_S):
            reindexed = reindex_ready(store, reindex)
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
