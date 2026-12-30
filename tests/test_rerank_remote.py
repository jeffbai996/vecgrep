"""Rerankers on other machines, with this process as the last fallback.

VECGREP_RERANK_URL lists `vecgrep rerank-serve` hosts in order. Scores come
from the first that answers. When all fail, this process's own reranker
answers if it is already loaded; otherwise the search keeps fusion order. A
failed remote is skipped for a cooldown so a sleeping host costs one short
timeout, not one per search.
"""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from vecgrep.backend import rerank as R
from vecgrep.backend import rerank_server

MODEL = "BAAI/bge-reranker-v2-m3"


class _FakeModel:
    """Scores by how many query words a text contains."""

    def predict(self, pairs, batch_size=8):
        return [float(sum(w in text for w in query.split())) for query, text in pairs]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(R, "RERANK_REMOTE_URLS", ["http://reranker.test:9000"])
    monkeypatch.setattr(R, "RERANK_REMOTE_TOKEN", "")
    monkeypatch.setattr(R, "RERANK_WORKER_ENABLED", False)
    monkeypatch.setattr(R, "_remote_down_until", {})
    monkeypatch.setattr(R, "_remote_in_flight", {}, raising=False)
    monkeypatch.setattr(R, "RERANK_REMOTE_SLOTS", [], raising=False)
    monkeypatch.setattr(R, "_cache", {})
    R.clear_score_cache()
    yield
    R.clear_score_cache()


def _answer(scores, status=200):
    def post(url, payload=None, headers=None, timeout=None):
        assert url == "http://reranker.test:9000/rerank"
        return httpx.Response(status, json={"scores": scores} if status == 200 else {},
                              request=httpx.Request("POST", url))
    return post


def _unreachable(calls):
    def post(*a, **kw):
        calls.append(1)
        raise httpx.ConnectError("no route to host")
    return post


def test_scores_come_from_the_remote_reranker(monkeypatch):
    monkeypatch.setattr(R, "_post_remote_rerank", _answer([0.0, 3.0]))
    ranked = R.rerank("q", [("low", "a"), ("high", "b")], MODEL)
    assert [payload for _, payload in ranked] == ["b", "a"]


def test_a_down_remote_falls_back_to_a_loaded_local_reranker(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(R, "_post_remote_rerank", _unreachable(calls))
    R._cache[MODEL] = _FakeModel()
    ranked = R.rerank("alpha", [("beta", "a"), ("alpha", "b")], MODEL)
    assert [payload for _, payload in ranked] == ["b", "a"]
    assert calls == [1]


def test_a_down_remote_is_skipped_for_the_cooldown(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(R, "_post_remote_rerank", _unreachable(calls))
    R._cache[MODEL] = _FakeModel()
    R.rerank("alpha", [("x", "a")], MODEL)
    R.rerank("beta", [("y", "b")], MODEL)
    assert calls == [1]
    assert not R.remote_available()


def test_a_down_remote_without_a_local_model_raises_so_search_keeps_fusion_order(monkeypatch):
    monkeypatch.setattr(R, "_post_remote_rerank", _unreachable([]))
    monkeypatch.setattr(R, "ensure_warm", lambda *a, **kw: None)
    monkeypatch.setattr(R, "_ensure_local_warm", lambda *a, **kw: None)
    with pytest.raises(R.RerankerError):
        R.rerank("q", [("t", "a")], MODEL)


def test_a_model_the_remote_does_not_serve_falls_back_without_a_cooldown(monkeypatch):
    monkeypatch.setattr(R, "_post_remote_rerank", _answer([], status=409))
    R._cache[MODEL] = _FakeModel()
    R.rerank("alpha", [("alpha", "a")], MODEL)
    assert R.remote_available()


def test_remotes_are_tried_in_order_and_a_down_one_is_skipped_next_time(monkeypatch):
    first, second = "http://first.test:9000", "http://second.test:9000"
    monkeypatch.setattr(R, "RERANK_REMOTE_URLS", [first, second])
    seen: list[str] = []

    def post(url, payload=None, headers=None, timeout=None):
        seen.append(url)
        if url.startswith(first):
            raise httpx.ConnectError("asleep")
        return httpx.Response(200, json={"scores": [1.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    R.rerank("alpha", [("t", "a")], MODEL)
    R.rerank("beta", [("u", "b")], MODEL)
    assert seen == [f"{first}/rerank", f"{second}/rerank", f"{second}/rerank"]


def _two_remotes(monkeypatch):
    first, second = "http://first.test:9000", "http://second.test:9000"
    monkeypatch.setattr(R, "RERANK_REMOTE_URLS", [first, second])
    return first, second


def test_a_second_request_goes_to_the_next_remote_while_the_first_is_busy(monkeypatch):
    """A remote with one scoring slot answers requests one after another, so a
    request sent behind another waits out the whole of it. The next remote in
    the list is idle and can answer now."""
    import threading

    first, second = _two_remotes(monkeypatch)
    first_busy, release = threading.Event(), threading.Event()
    called: list[str] = []

    def post(url, payload=None, headers=None, timeout=None):
        called.append(url)
        if url.startswith(first):
            first_busy.set()
            assert release.wait(5)
        return httpx.Response(200, json={"scores": [1.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    held = threading.Thread(target=lambda: R._remote_predict("held", ["t"], MODEL))
    held.start()
    try:
        assert first_busy.wait(5)
        assert R._remote_predict("waiting", ["t"], MODEL) == [1.0]
    finally:
        release.set()
        held.join(5)
    assert called == [f"{first}/rerank", f"{second}/rerank"]


def test_an_idle_first_remote_keeps_answering(monkeypatch):
    first, _second = _two_remotes(monkeypatch)
    called: list[str] = []

    def post(url, payload=None, headers=None, timeout=None):
        called.append(url)
        return httpx.Response(200, json={"scores": [1.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    for _ in range(3):
        R._remote_predict("q", ["t"], MODEL)
    assert called == [f"{first}/rerank"] * 3


def test_a_busy_first_remote_still_answers_when_the_next_one_is_down(monkeypatch):
    import threading

    first, second = _two_remotes(monkeypatch)
    first_busy, release = threading.Event(), threading.Event()
    called: list[str] = []

    def post(url, payload=None, headers=None, timeout=None):
        called.append(url)
        if url.startswith(second):
            raise httpx.ConnectError("no route to host")
        if not first_busy.is_set():
            first_busy.set()
            assert release.wait(5)
        return httpx.Response(200, json={"scores": [2.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    held = threading.Thread(target=lambda: R._remote_predict("held", ["t"], MODEL))
    held.start()
    try:
        assert first_busy.wait(5)
        assert R._remote_predict("waiting", ["t"], MODEL) == [2.0]
    finally:
        release.set()
        held.join(5)
    assert called == [f"{first}/rerank", f"{second}/rerank", f"{first}/rerank"]


def test_a_finished_request_no_longer_counts_as_busy(monkeypatch):
    _two_remotes(monkeypatch)

    def post(url, payload=None, headers=None, timeout=None):
        if payload["query"] == "fails":
            raise httpx.ConnectError("no route to host")
        return httpx.Response(200, json={"scores": [1.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    R._remote_predict("ok", ["t"], MODEL)
    R._remote_predict("fails", ["t"], MODEL)
    assert not any(R._remote_in_flight.values())


def _hold_then_route(monkeypatch, first, held_on_first, arrivals):
    """Hold `held_on_first` requests open on the first remote, then send
    `arrivals` more one at a time, each held open too. Returns where the
    arrivals went."""
    import threading

    release = threading.Event()
    started = threading.Semaphore(0)
    routed: list[str] = []

    def post(url, payload=None, headers=None, timeout=None):
        routed.append(url.rsplit("/", 1)[0])
        started.release()
        assert release.wait(5)
        return httpx.Response(200, json={"scores": [1.0]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(R, "_post_remote_rerank", post)
    threads = []
    try:
        for i in range(held_on_first + arrivals):
            t = threading.Thread(target=lambda i=i: R._remote_predict(f"q{i}", ["t"], MODEL))
            t.start()
            threads.append(t)
            assert started.acquire(timeout=5)
    finally:
        release.set()
        for t in threads:
            t.join(5)
    assert routed[:held_on_first] == [first] * held_on_first
    return routed[held_on_first:]


def test_a_remote_with_free_slots_takes_the_overlap(monkeypatch):
    """Remotes differ in how much they score at once. One told to hold four
    takes every request that overlaps a busy single-slot remote, not every
    other one."""
    first, second = _two_remotes(monkeypatch)
    monkeypatch.setattr(R, "RERANK_REMOTE_SLOTS", [1, 4])
    assert _hold_then_route(monkeypatch, first, 1, 3) == [second, second, second]


def test_first_listed_remote_keeps_requests_while_it_has_a_free_slot(monkeypatch):
    """List order is preference order. A fast first remote that holds four
    takes the overlap until it is full; an idle single-slot remote listed
    after it only gets the request that would not fit."""
    first, second = _two_remotes(monkeypatch)
    monkeypatch.setattr(R, "RERANK_REMOTE_SLOTS", [4, 1])
    assert _hold_then_route(monkeypatch, first, 1, 4) == [first, first, first, second]


def test_remotes_at_capacity_share_further_requests_by_how_full_they_are(monkeypatch):
    first, second = _two_remotes(monkeypatch)
    monkeypatch.setattr(R, "RERANK_REMOTE_SLOTS", [1, 2])
    # first 1/1, then second 1/2 and 2/2; both full, first is 1.0 and second 1.0: listed order
    assert _hold_then_route(monkeypatch, first, 1, 4) == [second, second, first, second]


def test_slots_default_to_one_per_remote():
    assert R._remote_slots("http://unlisted.test:9000") == 1


def test_pooled_remote_retries_once_on_stale_keepalive_without_cooldown(monkeypatch):
    attempts = {"n": 0}

    class _FlakyClient:
        def post(self, url, json=None, headers=None, timeout=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
            return httpx.Response(200, json={"scores": [0.1, 2.5]}, request=httpx.Request("POST", url))

        def close(self):
            pass

    pooled = R._PooledRemoteClient(_FlakyClient())  # type: ignore[arg-type]
    monkeypatch.setattr(R, "_acquire_remote_client", lambda: pooled)
    monkeypatch.setattr(R, "_release_remote_client", lambda _p: None)
    ranked = R.rerank("q", [("low", "a"), ("high", "b")], MODEL)
    assert [payload for _, payload in ranked] == ["b", "a"]
    assert attempts["n"] == 2
    assert R.remote_available()


def test_a_reachable_remote_is_ready_without_loading_a_local_model():
    assert R.is_ready(MODEL)
    assert MODEL not in R._cache


# ── the server ──

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(R, "_construct_model", lambda name: _FakeModel())
    monkeypatch.delenv("VECGREP_RERANK_TOKEN", raising=False)
    with TestClient(rerank_server.create_app(MODEL)) as c:
        yield c


def test_the_server_scores_texts_in_request_order(client):
    r = client.post("/rerank", json={"model": MODEL, "query": "alpha beta",
                                     "texts": ["alpha", "gamma", "alpha beta"]})
    assert r.status_code == 200
    assert r.json()["scores"] == [1.0, 0.0, 2.0]


def test_the_server_refuses_a_model_it_does_not_serve(client):
    r = client.post("/rerank", json={"model": "other", "query": "q", "texts": ["t"]})
    assert r.status_code == 409


def test_the_server_reports_its_model_when_healthy(client):
    assert client.get("/health").json() == {"model": MODEL, "ready": True}


def test_the_server_requires_its_token_when_one_is_set(monkeypatch):
    monkeypatch.setattr(R, "_construct_model", lambda name: _FakeModel())
    monkeypatch.setenv("VECGREP_RERANK_TOKEN", "secret")
    with TestClient(rerank_server.create_app(MODEL)) as c:
        body = {"model": MODEL, "query": "q", "texts": ["t"]}
        assert c.post("/rerank", json=body).status_code == 401
        ok = c.post("/rerank", json=body, headers={"Authorization": "Bearer secret"})
        assert ok.status_code == 200


def test_remote_predict_rejects_non_finite_scores(monkeypatch):
    class _Resp:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"scores": [float("nan")]}

    monkeypatch.setattr(R, "RERANK_REMOTE_URLS", ("http://remote.test",))
    monkeypatch.setattr(R, "_remote_down_until", {})
    monkeypatch.setattr(R, "_post_remote_rerank", lambda *_a, **_k: _Resp())
    assert R._remote_predict("q", ["t"], MODEL) is None
    assert "http://remote.test" in R._remote_down_until


def test_remote_409_triggers_local_warm_directly(monkeypatch):
    warmed = []
    monkeypatch.setattr(R, "RERANK_REMOTE_URLS", ("http://remote.test",))
    monkeypatch.setattr(R, "_remote_down_until", {})
    monkeypatch.setattr(R, "_remote_predict", lambda *_a, **_k: None)
    monkeypatch.setattr(R, "_local_ready", lambda _m: False)
    monkeypatch.setattr(R, "remote_available", lambda: True)
    monkeypatch.setattr(R, "_ensure_local_warm", lambda m: warmed.append(m))
    with pytest.raises(R.RerankerError):
        R._predict_scores("q", ["t"], "other-model")
    assert warmed == ["other-model"]


def test_server_hardening_guards_token_nan_unloaded_and_length(monkeypatch):
    import inspect

    monkeypatch.setenv("VECGREP_RERANK_TOKEN", "  secret-tok\n")
    monkeypatch.setattr(R, "_construct_model", lambda _name: _FakeModel())
    app = rerank_server.create_app(MODEL)

    # /health must be async def.
    health_route = next(r for r in app.routes if getattr(r, "path", None) == "/health")
    assert inspect.iscoroutinefunction(health_route.endpoint)

    # Before lifespan loads model, /rerank returns 503.
    unloaded = TestClient(app)
    assert unloaded.get("/health").json() == {"model": MODEL, "ready": False}
    r_unloaded = unloaded.post(
        "/rerank",
        json={"model": MODEL, "query": "q", "texts": ["t"]},
        headers={"Authorization": "Bearer secret-tok"},
    )
    assert r_unloaded.status_code == 503

    with TestClient(app) as c:
        headers = {"Authorization": "Bearer secret-tok"}
        # Oversized query and text item rejected with 422.
        assert c.post(
            "/rerank",
            json={"model": MODEL, "query": "x" * (rerank_server.MAX_QUERY_CHARS + 1), "texts": ["t"]},
            headers=headers,
        ).status_code == 422
        assert c.post(
            "/rerank",
            json={"model": MODEL, "query": "q", "texts": ["x" * (rerank_server.MAX_TEXT_CHARS + 1)]},
            headers=headers,
        ).status_code == 422

        # Wrong token returns 401.
        assert c.post(
            "/rerank",
            json={"model": MODEL, "query": "q", "texts": ["t"]},
            headers={"Authorization": "Bearer wrong"},
        ).status_code == 401

        # Non-finite scores rejected with 502 instead of 200 [null].
        monkeypatch.setattr(R, "_predict_length_grouped", lambda *_a, **_k: [float("nan")])
        r_nan = c.post(
            "/rerank",
            json={"model": MODEL, "query": "q", "texts": ["t"]},
            headers=headers,
        )
        assert r_nan.status_code == 502


def test_server_returns_503_when_gpu_lock_busy(monkeypatch):
    import threading
    import time

    entered = threading.Event()
    release = threading.Event()

    class _SlowModel:
        def predict(self, pairs, batch_size=8):
            entered.set()
            assert release.wait(5)
            return [1.0] * len(pairs)

    monkeypatch.setenv("VECGREP_RERANK_QUEUE_WAIT_S", "0.05")
    monkeypatch.delenv("VECGREP_RERANK_TOKEN", raising=False)
    monkeypatch.setattr(R, "_construct_model", lambda _name: _SlowModel())
    with TestClient(rerank_server.create_app(MODEL)) as c:
        t = threading.Thread(
            target=lambda: c.post("/rerank", json={"model": MODEL, "query": "q", "texts": ["a"]})
        )
        t.start()
        try:
            assert entered.wait(5)
            busy = c.post("/rerank", json={"model": MODEL, "query": "q", "texts": ["a"]})
            assert busy.status_code == 503
        finally:
            release.set()
            t.join(5)
        time.sleep(0.01)
