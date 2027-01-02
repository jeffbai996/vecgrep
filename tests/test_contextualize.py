"""Contextual retrieval: cached chunk contexts ride in search_text.

A corpus listed in VECGREP_CONTEXT_CORPORA embeds and BM25-indexes
`context + chunk` for every chunk that has a stored context, and queues the
rest for context_worker. The stored `text` is always the chunk itself. The
worker spreads queued chunks over its endpoints, hands a busy endpoint's work
back, and reindexes a source once all of its chunks have contexts.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time

import httpx
import pytest

from vecgrep.backend.ingestion import context_worker as W
from vecgrep.backend.ingestion import contextualize as C
from vecgrep.backend.ingestion.adapters.base import Document
from vecgrep.backend.ingestion.chunkers.base import Chunk
from vecgrep.backend.service import _collection_for


@pytest.fixture
def store(tmp_path):
    return C.ContextStore(tmp_path / "contexts.db")


def _doc(text="intro. The encoder stalled on the box. outro."):
    return Document(source_id="/t/day.md", text=text, metadata={"title": "day"})


def _chunk(doc, phrase):
    start = doc.text.index(phrase)
    return Chunk(text=phrase, start=start, end=start + len(phrase))


def test_a_stored_context_goes_in_front_of_the_chunk_in_search_text(store):
    doc = _doc()
    chunk = _chunk(doc, "The encoder stalled on the box.")
    store.finish(C.context_key("chats", doc.source_id, chunk.text), "Streaming on the media PC.", "m")
    assert C.apply(store, "chats", "sentence_window", doc, [chunk]) == 1
    assert chunk.search_text == "Streaming on the media PC.\n\nThe encoder stalled on the box."
    assert chunk.text == "The encoder stalled on the box."


def test_a_chunk_without_a_context_is_queued_with_its_surrounding_text(store):
    doc = _doc()
    chunk = _chunk(doc, "The encoder stalled on the box.")
    assert C.apply(store, "chats", "sentence_window", doc, [chunk]) == 0
    assert chunk.search_text is None
    [job] = store.claim(10)
    assert job["source"] == "/t/day.md" and job["chunker"] == "sentence_window"
    assert '"before": "intro. "' in job["payload"]


def test_the_prewarm_lookup_queues_nothing(store):
    doc = _doc()
    C.apply(store, "chats", "sentence_window", doc, [_chunk(doc, "intro.")], enqueue=False)
    assert store.claim(10) == []


def test_the_same_text_in_another_document_needs_its_own_context():
    assert C.context_key("chats", "/a.md", "ok") != C.context_key("chats", "/b.md", "ok")


def test_a_source_is_ready_for_reindex_only_when_all_its_chunks_are_done(store):
    doc = _doc()
    chunks = [_chunk(doc, "intro."), _chunk(doc, "outro.")]
    C.apply(store, "chats", "sentence_window", doc, chunks)
    first, second = store.claim(10)
    store.finish(first["key"], "ctx", "m")
    assert store.ready_sources() == []
    store.finish(second["key"], "ctx", "m")
    [ready] = store.ready_sources()
    assert (ready["corpus"], ready["source"]) == ("chats", "/t/day.md")
    store.forget_source("chats", "/t/day.md")
    assert store.ready_sources() == []


def test_two_claims_never_take_the_same_job(store):
    _queue(store, 4)
    first, second = store.claim(2), store.claim(2)
    assert not {r["key"] for r in first} & {r["key"] for r in second}
    assert store.claim(2) == []


def test_the_reply_is_one_plain_line_without_thinking():
    assert W.clean('<think>hmm</think>\n "From the Nov 8 thread,\n about Sunshine." ') == \
        "From the Nov 8 thread, about Sunshine."


# ── the worker ──

def _endpoint(name, concurrency=1):
    return W.Endpoint(name=name, url=f"http://{name}.test/v1", model="m", concurrency=concurrency)


def _queue(store, n):
    doc = _doc(" ".join(f"s{i}." for i in range(n)))
    C.apply(store, "chats", "sentence_window", doc, [_chunk(doc, f"s{i}.") for i in range(n)])


def test_work_spreads_over_endpoints_and_a_busy_one_hands_its_chunks_back(store, monkeypatch):
    _queue(store, 3)
    used = []

    def generate(ep, payload, client):
        used.append(ep.name)
        if ep.name == "busy":
            raise W.EndpointBusy("HTTP 409")
        return f"context for {payload['chunk']}"

    monkeypatch.setattr(W, "generate", generate)
    reindexed = []
    stats = W.run_once(store, [_endpoint("free", 2), _endpoint("busy")],
                       lambda corpus, source, chunker: reindexed.append(source) or True)
    assert stats["done"] == 2 and stats["busy"] == 1
    assert sorted(used) == ["busy", "free", "free"]
    assert store.counts()["pending"] == 1
    assert reindexed == []


def test_a_cooling_endpoint_gets_no_work_and_the_source_reindexes_when_done(store, monkeypatch):
    _queue(store, 2)
    busy = _endpoint("busy")
    busy.cool("HTTP 503")
    monkeypatch.setattr(W, "generate", lambda ep, payload, client: "ctx")
    reindexed = []
    W.run_once(store, [busy, _endpoint("free", 2)],
               lambda corpus, source, chunker: reindexed.append((corpus, source, chunker)) or True)
    assert reindexed == [("chats", "/t/day.md", "sentence_window")]


def test_an_unreachable_endpoint_counts_as_busy(monkeypatch):
    def refuse(*a, **kw):
        raise httpx.ConnectError("asleep")

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    with pytest.raises(W.EndpointBusy):
        W.generate(_endpoint("x"), {"title": "t", "before": "", "chunk": "c", "after": ""}, client)


def test_endpoints_come_from_json():
    [ep] = W.load_endpoints('[{"name": "box", "url": "http://b/v1/", "model": "q", '
                            '"concurrency": 4, "headers": {"X-Gate-Client": "vecgrep-context"}}]')
    assert (ep.url, ep.concurrency, ep.headers) == ("http://b/v1", 4, {"X-Gate-Client": "vecgrep-context"})


# ── end to end through the index ──

def test_a_contextual_corpus_embeds_the_context_but_stores_the_chunk(svc, make_doc, monkeypatch):
    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "c")
    path = make_doc("d.md", "The encoder stalled on the box.")
    svc.index(str(path), "c")
    contexts = C.ContextStore.default()
    for job in contexts.claim(100):
        contexts.finish(job["key"], "Streaming on the media PC.", "m")
    svc.index(str(path), "c", force=True)
    payloads = [p for _, p in svc.store.iter_payloads(_collection_for("c"))]
    assert payloads and all(p["search_text"].startswith("Streaming on the media PC.\n\n")
                            for p in payloads)
    assert all(not p["text"].startswith("Sunshine") for p in payloads)


def test_serving_streams_each_endpoint_independently(store, monkeypatch):
    import threading
    import time
    _queue(store, 3)
    stop = threading.Event()
    monkeypatch.setattr(W, "IDLE_SLEEP_S", 0.05)
    used = []
    monkeypatch.setattr(W, "generate", lambda ep, payload, client: used.append(ep.name) or "ctx")
    t = threading.Thread(target=W.serve, daemon=True,
                         args=(store, [_endpoint("a", 2), _endpoint("b")],
                               lambda c, s, ch: True, stop))
    t.start()
    try:
        deadline = time.monotonic() + 10
        while store.counts().get("pending", 0) and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
        t.join(5)
    assert store.counts().get("pending", 0) == 0
    assert len(used) == 3
    assert not t.is_alive()


def _serve_until_done(store, endpoints, monkeypatch, used):
    import threading
    import time
    stop = threading.Event()
    monkeypatch.setattr(W, "IDLE_SLEEP_S", 0.05)
    monkeypatch.setattr(W, "generate", lambda ep, payload, client: used.append(ep.name) or "ctx")
    t = threading.Thread(target=W.serve, daemon=True,
                         args=(store, endpoints, lambda c, s, ch: True, stop))
    t.start()
    try:
        deadline = time.monotonic() + 5
        while store.counts().get("pending", 0) and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
        t.join(5)


def test_a_fallback_lane_waits_while_a_primary_endpoint_is_live(store, monkeypatch):
    _queue(store, 3)
    lane = _endpoint("lane")
    lane.fallback = True
    used: list[str] = []
    _serve_until_done(store, [_endpoint("box"), lane], monkeypatch, used)
    assert set(used) == {"box"}


def test_a_fallback_lane_takes_over_when_every_primary_is_cooling(store, monkeypatch):
    _queue(store, 2)
    box = _endpoint("box")
    box.cool("gaming")
    lane = _endpoint("lane")
    lane.fallback = True
    used: list[str] = []
    _serve_until_done(store, [box, lane], monkeypatch, used)
    assert used == ["lane", "lane"]


def test_a_lane_whose_slots_are_processing_counts_as_busy():
    def slots(request):
        return httpx.Response(200, json=[{"id": 0, "is_processing": True}])

    lane = _endpoint("lane")
    lane.slots_url = "http://lane.test/slots"
    assert W.slots_busy(lane, httpx.Client(transport=httpx.MockTransport(slots)))


def test_a_source_that_is_gone_is_dropped_not_retried(store, monkeypatch):
    _queue(store, 2)
    monkeypatch.setattr(W, "generate", lambda ep, payload, client: "ctx")
    calls = []
    W.run_once(store, [_endpoint("box", 2)], lambda c, s, ch: calls.append(s) or None)
    W.run_once(store, [_endpoint("box", 2)], lambda c, s, ch: calls.append(s) or None)
    assert calls == ["/t/day.md"]
    assert store.counts().get("done", 0) == 0


def test_the_api_reindexer_reports_a_missing_source_as_gone(monkeypatch):
    monkeypatch.setattr(W.httpx, "post", lambda *a, **kw: httpx.Response(
        400, json={"detail": "No adapter matches source"}, request=httpx.Request("POST", "http://api")))
    assert W.reindex_via_api("http://api", "")("chats", "/gone.md", "sentence_window") is None


# ── batches: neighbouring chunks in one request ──

def _two_docs(store):
    for name in ("a", "b"):
        doc = Document(source_id=f"/t/{name}.md", text="one. two. three.", metadata={})
        C.apply(store, "chats", "sentence_window", doc,
                [_chunk(doc, w) for w in ("one.", "two.", "three.")])


def test_a_group_claim_takes_one_sources_chunks_in_order(store):
    _two_docs(store)
    group = store.claim_group(10)
    assert {r["source"] for r in group} == {"/t/a.md"}
    assert [json.loads(r["payload"])["chunk"] for r in group] == ["one.", "two.", "three."]
    assert {r["source"] for r in store.claim_group(10)} == {"/t/b.md"}


def _reply(content):
    def answer(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.Client(transport=httpx.MockTransport(answer))


def test_one_request_writes_contexts_for_a_whole_group(store):
    _two_docs(store)
    group = store.claim_group(3)
    client = _reply('{"contexts": ["c1", "c2", "c3"]}')
    assert W.process_group(store, group, _endpoint("box"), client) == ["done"] * 3
    assert sorted(store.get_many([r["key"] for r in group]).values()) == ["c1", "c2", "c3"]


def test_context_worker_uses_invariant_system_prefix_for_kv_caching():
    seen = []

    def capture(request):
        body = json.loads(request.content)
        seen.append(body["messages"])
        user_msg = body["messages"][-1]["content"]
        if "Return exactly 2" in user_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"contexts": ["a", "b"]}'}}]})
        if "Return exactly 3" in user_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"contexts": ["a", "b", "c"]}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "single ctx"}}]})

    client = httpx.Client(transport=httpx.MockTransport(capture))
    ep = _endpoint("box")
    p1 = {"title": "doc-a", "before": "lead ", "chunk": "first", "after": " tail"}
    p2 = {"title": "doc-b", "before": "other ", "chunk": "second", "after": " end"}
    p3 = {"title": "doc-b", "before": "other ", "chunk": "third", "after": " end"}

    assert W.generate(ep, p1, client) == "single ctx"
    assert W.generate(ep, p2, client) == "single ctx"
    assert W.generate_batch(ep, [p1, p2], client) == ["a", "b"]
    assert W.generate_batch(ep, [p1, p2, p3], client) == ["a", "b", "c"]

    # Single requests share an identical static system prefix before varying user doc
    assert seen[0][0] == seen[1][0] == {"role": "system", "content": W.SYSTEM_PROMPT}
    assert seen[0][1]["role"] == "user"
    assert seen[0][1]["content"].startswith('<document title="doc-a">')
    # Batch requests share an identical static system prefix across different batch sizes
    assert seen[2][0] == seen[3][0] == {"role": "system", "content": W.BATCH_SYSTEM_PROMPT}
    assert seen[2][1]["content"].rstrip().endswith("Return exactly 2 contexts in chunk order.")
    assert seen[3][1]["content"].rstrip().endswith("Return exactly 3 contexts in chunk order.")


def test_a_batch_reply_that_does_not_fit_falls_back_to_single_chunks(store):
    _two_docs(store)
    group = store.claim_group(3)
    client = _reply('{"contexts": ["only one"]}')
    assert W.process_group(store, group, _endpoint("box"), client) == ["done"] * 3
    assert set(store.get_many([r["key"] for r in group]).values()) == {'{"contexts": ["only one"]}'}


def test_a_busy_endpoint_hands_the_whole_group_back(store):
    _two_docs(store)
    group = store.claim_group(3)

    def busy(request):
        return httpx.Response(409)
    ep = _endpoint("box")
    assert W.process_group(store, group, ep, httpx.Client(transport=httpx.MockTransport(busy))) == ["busy"] * 3
    assert not ep.live(__import__("time").monotonic())
    assert store.counts()["pending"] == 6


# ── resilience: a slot survives a locked queue, and shares an endpoint politely ──

def test_a_slot_keeps_running_after_the_queue_is_locked(store, monkeypatch):
    monkeypatch.setattr(W, "IDLE_SLEEP_S", 0.01)
    stop = threading.Event()
    calls = []

    def flaky_claim(limit, lease_s=900.0):
        calls.append(limit)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        stop.set()
        return []

    monkeypatch.setattr(store, "claim_group", flaky_claim)
    ep = _endpoint("box")
    ep.batch = 8
    W._slot(store, ep, httpx.Client(), stop, {"done": 0, "busy": 0, "failed": 0},
            threading.Lock(), [ep])
    assert len(calls) == 2


def test_a_busy_reply_beside_the_endpoints_other_requests_keeps_it_live(store):
    _two_docs(store)
    group = store.claim_group(3)
    ep = _endpoint("box", concurrency=6)
    ep.active = 2  # this request and one more of the same endpoint are running

    def busy(request):
        return httpx.Response(409)
    client = httpx.Client(transport=httpx.MockTransport(busy))
    assert W.process_group(store, group, ep, client) == ["busy"] * 3
    assert ep.live(time.monotonic())
    assert store.counts()["pending"] == 6


def test_the_queue_lets_readers_in_while_a_worker_writes(store):
    with store.connect() as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_context_store_uses_normal_sync_and_batched_finish_release(store):
    with store.connect() as db:
        assert db.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    _two_docs(store)
    group = store.claim_group(3)
    assert len(group) == 3
    store.release_many([r["key"] for r in group])
    assert store.counts()["pending"] == 6
    group = store.claim_group(3)
    store.finish_many([(r["key"], f"ctx-{i}", "box:m") for i, r in enumerate(group)])
    got = store.get_many([r["key"] for r in group])
    assert len(got) == 3
    assert store.counts()["done"] == 3


def test_reindex_ready_batches_sources_by_corpus_and_chunker(store):
    _two_docs(store)
    for job in store.claim(6):
        store.finish(job["key"], "ctx", "box:m")
    batches = []

    def single(corpus, source, chunker):
        raise AssertionError("batch handler should be preferred for multi-source groups")

    def batch(corpus, sources, chunker):
        batches.append((corpus, list(sources), chunker))
        return {s: True for s in sources}

    single.batch = batch
    assert W.reindex_ready(store, single) == 2
    assert len(batches) == 1
    assert batches[0][0] == "chats"
    assert sorted(batches[0][1]) == ["/t/a.md", "/t/b.md"]
    assert store.counts() == {"contexts": 6}


def test_index_many_writes_corpora_json_once_per_batch(persistent_svc, make_doc, monkeypatch):
    from vecgrep.backend.store.corpora import CorpusRegistry

    files = [
        str(make_doc(f"d{i}.md", f"# Doc {i}\n\nSome content for document {i}.\n"))
        for i in range(3)
    ]

    saves = 0
    orig_save = CorpusRegistry._save

    def counting_save(self):
        nonlocal saves
        saves += 1
        return orig_save(self)

    monkeypatch.setattr(CorpusRegistry, "_save", counting_save)
    docs, chunks, skipped = persistent_svc.index_many(files, "notes", force=True)
    assert docs == 3
    assert chunks >= 3
    assert skipped == 0
    assert saves == 1, f"expected 1 corpora.json write for 3-source batch, got {saves}"



# ── the reranker reads each chunk with its context ──

def _hit(cid, corpus, text):
    from vecgrep.backend.service import SearchResult
    return SearchResult(score=0.5, similarity_pct=50.0, chunk=text, chunk_start=0,
                        chunk_end=len(text), context_before="", context_after="",
                        source_id=f"/{cid}.md", corpus=corpus, metadata={}, chunk_id=cid,
                        matched_by=["vector"])


def test_the_reranker_scores_a_chunk_with_its_context(svc, monkeypatch):
    import vecgrep.backend.rerank as rerank_mod
    seen: list[str] = []

    def fake_rerank(query, pairs, model_name):
        seen.extend(text for text, _ in pairs)
        return [(0.5, payload) for _, payload in pairs]

    monkeypatch.setattr(rerank_mod, "rerank", fake_rerank)
    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "chats")
    stored = {"c1": {"search_text": "The tray app on the media PC.\n\nyeah restart it"}}
    fetches = []

    def get_many(collection, ids, fields=None):
        fetches.append((collection, list(ids), fields))
        return {i: stored[i] for i in ids if i in stored}

    monkeypatch.setattr(svc.store, "get_many_by_id", get_many)
    hits = [_hit("c1", "chats", "yeah restart it"), _hit("c2", "chats", "no context yet"),
            _hit("c3", "notes", "a corpus without contexts")]
    ranked = svc._apply_rerank("tray app restart", hits, top_k=3, model_name=None)
    # contextual where stored, bare where not, and no fetch for a corpus without contexts
    assert seen == ["The tray app on the media PC.\n\nyeah restart it", "no context yet",
                    "a corpus without contexts"]
    assert fetches == [(_collection_for("chats"), ["c1", "c2"], ("search_text",))]
    # the hits handed back still carry their own chunk text, not the context
    assert sorted((r.chunk_id, r.chunk) for r in ranked) == [
        ("c1", "yeah restart it"), ("c2", "no context yet"), ("c3", "a corpus without contexts")]


def test_the_rerank_fetch_leaves_a_carrier_chunks_document_behind(svc):
    import uuid
    collection = _collection_for("chats")
    svc.store.ensure_collection(collection, 4)
    pid = str(uuid.uuid4())
    svc.store.upsert(collection, [pid], [[0.1, 0.2, 0.3, 0.4]],
                     [{"corpus": "chats", "source_id": "/t/big.md", "text": "chunk",
                       "search_text": "ctx\n\nchunk", "source_text": "x" * 2_000_000}])
    assert svc.store.get_many_by_id(collection, [pid], fields=("search_text",)) == {
        pid: {"search_text": "ctx\n\nchunk"}}
    # every other caller still gets the whole payload
    assert len(svc.store.get_many_by_id(collection, [pid])[pid]["source_text"]) == 2_000_000


# ── a context refresh keeps the corpus searchable ──

def _embeds_with_lock_state(svc, stub_backend):
    """Record (texts, corpus write lock held) for each call to the model."""
    from vecgrep.backend import mutation

    calls = []
    original = stub_backend.embed

    def recording(texts):
        writing = any(mode == "write" for mode, _, _ in mutation._held().values())
        calls.append((list(texts), writing))
        return original(texts)

    stub_backend.embed = recording
    return calls


def _finish_contexts(text="Streaming on the media PC."):
    contexts = C.ContextStore.default()
    for job in contexts.claim(100):
        contexts.finish(job["key"], text, "m")


def test_a_context_refresh_embeds_before_it_takes_the_write_lock(
        persistent_svc, stub_backend, make_doc, monkeypatch):
    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "c")
    path = make_doc("d.md", "The encoder stalled on the box.")
    persistent_svc.index(str(path), "c")
    _finish_contexts()
    calls = _embeds_with_lock_state(persistent_svc, stub_backend)
    assert persistent_svc.index(str(path), "c", refresh=True)[2] == 0
    assert calls and not any(writing for _, writing in calls)
    payloads = [p for _, p in persistent_svc.store.iter_payloads(_collection_for("c"))]
    assert payloads and all(p["search_text"].startswith("Streaming on the media PC.\n\n")
                            for p in payloads)


def test_a_batch_refresh_embeds_before_it_takes_the_write_lock(
        persistent_svc, stub_backend, make_doc, monkeypatch):
    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "c")
    paths = [str(make_doc(f"d{i}.md", f"The encoder stalled on box {i}.")) for i in range(3)]
    persistent_svc.index_many(paths, "c")
    _finish_contexts()
    calls = _embeds_with_lock_state(persistent_svc, stub_backend)
    docs, _chunks, skipped = persistent_svc.index_many(paths, "c", refresh=True)
    assert (docs, skipped) == (3, 0)
    assert calls and not any(writing for _, writing in calls)
    payloads = [p for _, p in persistent_svc.store.iter_payloads(_collection_for("c"))]
    assert len(payloads) >= 3 and all(
        p["search_text"].startswith("Streaming on the media PC.\n\n") for p in payloads)


def test_a_refresh_with_nothing_new_embeds_nothing(svc, stub_backend, make_doc, monkeypatch):
    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "c")
    path = make_doc("d.md", "The encoder stalled on the box.")
    svc.index(str(path), "c")
    _finish_contexts()
    svc.index(str(path), "c", refresh=True)
    calls = _embeds_with_lock_state(svc, stub_backend)
    svc.index(str(path), "c", refresh=True)
    assert calls == []


def test_the_api_reindexer_asks_for_a_refresh_not_a_forced_reembed(monkeypatch):
    sent = []

    def post(url, **kw):
        sent.append(kw["json"])
        return httpx.Response(200, json={"docs": 1, "chunks": 1, "skipped": 0, "failed": []},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(W.httpx, "post", post)
    reindex = W.reindex_via_api("http://api", "")
    assert reindex("chats", "/a.md", "sentence_window") is True
    assert reindex.batch("chats", ["/a.md", "/b.md"], "sentence_window") == {
        "/a.md": True, "/b.md": True}
    assert [body.get("refresh") for body in sent] == [True, True]
    assert not any(body.get("force") for body in sent)


def test_the_index_route_passes_a_refresh_through(monkeypatch):
    from vecgrep.backend.api import routes
    from vecgrep.backend.api.schemas import IndexRequest

    seen = {}

    class Svc:
        def index(self, source, corpus, chunker, **kw):
            seen["one"] = kw
            return 1, 1, 0

        def index_many(self, sources, corpus, chunker, **kw):
            seen["many"] = kw
            return 2, 2, 0

    class Peer:
        client = type("C", (), {"host": "127.0.0.1"})()
        headers: dict = {}

    monkeypatch.setattr(routes, "_service", lambda: Svc())
    routes.index(IndexRequest(source="/a.md", corpus="c", refresh=True), Peer())
    routes.index(IndexRequest(sources=["/a.md", "/b.md"], corpus="c", refresh=True), Peer())
    assert seen["one"]["refresh"] is True and seen["many"]["refresh"] is True


def test_an_index_that_keeps_searches_waiting_says_so(svc, make_doc, monkeypatch, caplog):
    from vecgrep.backend import service

    monkeypatch.setattr(service, "SLOW_WRITE_HOLD_S", 0.0)
    path = make_doc("d.md", "The encoder stalled on the box.")
    with caplog.at_level("WARNING", logger=service.logger.name):
        svc.index(str(path), "c")
    assert any("held the c write lock" in r.getMessage() for r in caplog.records)


def test_a_batch_gives_way_to_a_waiting_search_between_sources(svc, make_doc, monkeypatch):
    """A batch held the write lock across every source: 16 day files kept a
    corpus unsearchable for 3.6 s with nothing to embed."""
    paths = [str(make_doc(f"d{i}.md", f"The encoder stalled on box {i}.")) for i in range(3)]
    svc.index_many(paths, "c")
    events: list[str] = []
    searching: list[threading.Thread] = []
    original = svc._index_locked

    def search():
        with svc.locks.read("c", timeout=5):
            events.append("search")

    def indexing(source, *args, **kwargs):
        events.append("index")
        if not searching:
            searching.append(threading.Thread(target=search, daemon=True))
            searching[0].start()
            deadline = time.monotonic() + 2
            while not svc.locks.readers_waiting("c") and time.monotonic() < deadline:
                time.sleep(0.005)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(svc, "_index_locked", indexing)
    docs, _chunks, _skipped = svc.index_many(paths, "c", refresh=True)
    searching[0].join(5)
    assert docs == 3
    assert events == ["index", "search", "index", "index"]


def test_context_masks_queued_input_generated_output_and_cached_text(store, monkeypatch):
    token = "sk-" + "synthetic" * 4
    payload = {"title": token, "before": "", "chunk": "orchid", "after": ""}
    prompts = []

    def complete(ep, prompt, *args, **kwargs):
        prompts.append(prompt)
        return token if len(prompts) == 1 else json.dumps({"contexts": [token]})

    monkeypatch.setattr(W, "_complete", complete)
    assert token not in W.generate(_endpoint("x"), payload, None)
    assert token not in W.generate_batch(_endpoint("x"), [payload], None)[0]
    assert all(token not in prompt for prompt in prompts)
    store.finish("one", token, "m")
    store.finish_many([("two", token, "m")])
    with store.connect() as db:
        texts = [r[0] for r in db.execute("SELECT context FROM contexts")]
        assert len(texts) == 2 and all(token not in text for text in texts)
        db.execute("UPDATE contexts SET context = ?", (token,))
    assert token not in repr(store.get_many(["one", "two"]))


# ── R2 hardening regressions ──


def test_reindex_via_api_preserves_queue_on_auth_errors_and_existing_files_and_normalizes_fragments(
    tmp_path, monkeypatch
):
    existing = tmp_path / "export.json"
    existing.write_text("[]", encoding="utf-8")
    colon_file = tmp_path / "notes: 2026.md"
    colon_file.write_text("hi", encoding="utf-8")
    seen_bodies = []

    # 1. 401/403/405 must NEVER drop queued chunks (return False, not None).
    for status in (401, 403, 405):
        monkeypatch.setattr(
            W.httpx,
            "post",
            lambda url, _status=status, **kw: httpx.Response(_status, request=httpx.Request("POST", url)),
        )
        reindex = W.reindex_via_api("http://api", "tok")
        assert reindex("chats", "/gone.md", "sentence_window") is False
        assert reindex.batch("chats", ["/gone.md", str(existing)], "sentence_window") == {
            "/gone.md": False,
            str(existing): False,
        }

    # 2. 400/404 drops ONLY when non-URL local backing path is truly absent.
    for status in (400, 404):
        monkeypatch.setattr(
            W.httpx,
            "post",
            lambda url, _status=status, **kw: httpx.Response(_status, request=httpx.Request("POST", url)),
        )
        reindex = W.reindex_via_api("http://api", "")
        assert reindex("chats", str(existing), "sentence_window") is False
        assert reindex("chats", f"{existing}#conv-1", "sentence_window") is False
        assert reindex("chats", "https://example.com/page", "sentence_window") is False
        assert reindex("chats", "/definitely/missing/export.json#conv-1", "sentence_window") is None

    # 3. Fragment source_ids are normalized before POSTing; failed entries with colons match via prefix
    # and return False unless backing path is confirmed gone.
    def post_ok(url, **kw):
        seen_bodies.append(kw["json"])
        return httpx.Response(
            200,
            json={
                "docs": 1,
                "chunks": 1,
                "skipped": 0,
                "failed": [
                    f"{colon_file}: ValueError: boom",
                    "/missing: file.md: FileNotFoundError: gone",
                ],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(W.httpx, "post", post_ok)
    reindex = W.reindex_via_api("http://api", "")
    assert reindex("chats", f"{existing}#conv-1", "sentence_window") is True
    assert seen_bodies[-1]["source"] == str(existing)

    batch_out = reindex.batch(
        "chats",
        [f"{existing}#conv-1", f"{existing}#conv-2", str(colon_file), "/missing: file.md"],
        "sentence_window",
    )
    assert seen_bodies[-1]["sources"] == [str(existing), str(colon_file), "/missing: file.md"]
    assert batch_out[f"{existing}#conv-1"] is True
    assert batch_out[f"{existing}#conv-2"] is True
    assert batch_out[str(colon_file)] is False
    assert batch_out["/missing: file.md"] is None


def test_slots_busy_ignores_endpoints_own_active_requests():
    def one_busy(request):
        return httpx.Response(200, json=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}])

    def two_busy(request):
        return httpx.Response(200, json=[{"id": 0, "is_processing": True}, {"id": 1, "is_processing": True}])

    lane = _endpoint("lane", concurrency=2)
    lane.slots_url = "http://lane.test/slots"
    lane.enter()
    try:
        assert not W.slots_busy(lane, httpx.Client(transport=httpx.MockTransport(one_busy)))
        assert W.slots_busy(lane, httpx.Client(transport=httpx.MockTransport(two_busy)))
    finally:
        lane.leave()


def test_clean_strips_unclosed_truncated_think_and_batch_rejects_non_string_contexts(store):
    assert W.clean("<think>truncated reasoning without closing tag") == ""
    assert W.clean("Real answer<think>stray open") == "Real answer"

    _two_docs(store)
    group = store.claim_group(3)
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"contexts": [null, {"bad": 1}, "ok"]}'}}]},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "single ok"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert W.process_group(store, group, _endpoint("box"), client) == ["done"] * 3
    # 1 rejected batch + 3 single-chunk fallbacks; never stored literal "None" or dict repr.
    assert len(calls) == 4
    vals = list(store.get_many([r["key"] for r in group]).values())
    assert vals == ["single ok"] * 3


def test_non_contiguous_chunks_are_not_merged_into_one_batch(store):
    doc = Document(
        source_id="/t/sparse.md",
        text="alpha block. " + ("middle filler sentence. " * 250) + "omega block.",
        metadata={"title": "sparse"},
    )
    c1 = _chunk(doc, "alpha block.")
    c2 = _chunk(doc, "omega block.")
    payload1 = C.job_payload(doc, c1)
    payload2 = C.job_payload(doc, c2)
    assert payload1["start"] == c1.start and payload1["end"] == c1.end
    assert payload2["start"] == c2.start and payload2["end"] == c2.end

    with pytest.raises(ValueError, match="contiguous"):
        W.generate_batch(_endpoint("box"), [payload1, payload2], _reply('{"contexts": ["a", "b"]}'))

    C.apply(store, "chats", "sentence_window", doc, [c1, c2])
    group = store.claim_group(2)
    prompts = []

    def capture(request):
        body = json.loads(request.content)
        prompts.append(body["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ctx"}}]})

    client = httpx.Client(transport=httpx.MockTransport(capture))
    assert W.process_group(store, group, _endpoint("box"), client) == ["done", "done"]
    assert len(prompts) == 2
    assert "<chunk>alpha block.</chunk>" in prompts[0] and "omega block." not in prompts[0]
    assert "<chunk>omega block.</chunk>" in prompts[1] and "alpha block." not in prompts[1]


def test_context_store_fails_exhausted_leases_snapshots_done_keys_and_run_once_closes_client(
    store, monkeypatch
):
    # 1. Poison-pill expired leases fail instead of infinite re-claim.
    _queue(store, 1)
    for _ in range(3):
        claimed = store.claim(1, lease_s=-1.0, max_attempts=3)
        assert len(claimed) == 1
    assert store.claim(1, lease_s=60.0, max_attempts=3) == []
    assert store.counts().get("failed", 0) == 1

    # Also verified via claim_group.
    store2 = C.ContextStore(store.path.with_name("contexts2.db"))
    _queue(store2, 1)
    for _ in range(3):
        claimed = store2.claim_group(1, lease_s=-1.0, max_attempts=3)
        assert len(claimed) == 1
    assert store2.claim_group(1, lease_s=60.0, max_attempts=3) == []
    assert store2.counts().get("failed", 0) == 1

    # 2. Snapshot done keys before reindex() so a chunk finishing mid-reindex is NOT wiped.
    store3 = C.ContextStore(store.path.with_name("contexts3.db"))
    doc = _doc("first. second.")
    c1, c2 = _chunk(doc, "first."), _chunk(doc, "second.")
    C.apply(store3, "chats", "sentence_window", doc, [c1])
    [j1] = store3.claim(1)
    store3.finish(j1["key"], "ctx1", "m")

    def reindex_with_concurrent_finish(corpus, source, chunker):
        # While reindex is in flight, a second chunk is queued and completed.
        C.apply(store3, "chats", "sentence_window", doc, [c2])
        [j2] = store3.claim(1)
        store3.finish(j2["key"], "ctx2", "m")
        return True

    assert W.reindex_ready(store3, reindex_with_concurrent_finish) == 1
    # c2 must still be 'done' and ready for the next reindex pass!
    assert store3.counts().get("done", 0) == 1
    assert len(store3.ready_sources()) == 1

    # 3. run_once closes a self-created httpx.Client.
    closed = []

    class _TrackingClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            closed.append(True)

    monkeypatch.setattr(W.httpx, "Client", _TrackingClient)
    W.run_once(store3, [], lambda c, s, ch: True)
    assert closed == [True]


def test_rerank_texts_reuses_in_memory_search_text_and_fetches_only_missing(
    svc, monkeypatch
):
    from vecgrep.backend.api.routes import _hit_out
    from vecgrep.backend.query_filters import _payload_to_result
    import vecgrep.backend.rerank as rerank_mod

    monkeypatch.setenv("VECGREP_CONTEXT_CORPORA", "chats")
    bm25_hit = _payload_to_result(
        {
            "corpus": "chats",
            "source_id": "/chat-1.md",
            "chunk_index": 0,
            "chunk_start": 0,
            "chunk_end": 15,
            "text": "yeah restart it",
            "context_before": "",
            "context_after": "",
            "search_text": "Media PC discussion.\n\nyeah restart it",
            "metadata": {},
        },
        score=0.9,
        pct=90.0,
        matched_by=["bm25"],
        chunk_id="c1",
    )
    vec_only_hit = _hit("c2", "chats", "check the logs")

    # Public REST hit schema must not expose internal _search_text.
    assert "_search_text" not in _hit_out(bm25_hit).model_dump()

    fetches: list[tuple[str, list[str], object]] = []
    stored = {"c2": {"search_text": "Service outage thread.\n\ncheck the logs"}}

    def get_many(collection, ids, fields=None):
        fetches.append((collection, list(ids), fields))
        return {i: stored[i] for i in ids if i in stored}

    monkeypatch.setattr(svc.store, "get_many_by_id", get_many)

    # All candidates already carry _search_text -> zero Qdrant RPCs.
    assert svc._rerank_texts([bm25_hit]) == {
        "c1": "Media PC discussion.\n\nyeah restart it"
    }
    assert fetches == []

    # Mixed candidates -> Qdrant RPC fetches ONLY the vector-only candidate missing _search_text.
    seen_texts: list[str] = []

    def fake_rerank(query, pairs, model_name):
        seen_texts.extend(text for text, _ in pairs)
        return [(0.7, r) for _, r in pairs]

    monkeypatch.setattr(rerank_mod, "rerank", fake_rerank)
    svc._apply_rerank("restart", [bm25_hit, vec_only_hit], top_k=2, model_name=None)
    assert fetches == [(_collection_for("chats"), ["c2"], ("search_text",))]
    assert seen_texts == [
        "Media PC discussion.\n\nyeah restart it",
        "Service outage thread.\n\ncheck the logs",
    ]
