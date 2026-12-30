"""Public proxy ingress cannot inherit the private listener's network trust."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("mcp")

from tests.oauth_flow import FormFields
from vecgrep.backend import config
from vecgrep.backend.main import create_app
from vecgrep.mcp import server

HEADERS = {"Accept": "application/json, text/event-stream"}
SPOOF = {
    "X-Forwarded-For": "192.0.2.10",
    "Tailscale-User-Login": "owner@example.test",
    "Tailscale-Headers-Info": "https://tailscale.com/s/serve-headers",
}
INITIALIZE = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-03-26", "capabilities": {},
               "clientInfo": {"name": "ingress-test", "version": "1"}},
}


class Listener:
    """Supply the accepted socket address, independently of HTTP Host."""
    def __init__(self, app, port):
        self.app, self.port = app, port

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            scope = dict(scope, server=("127.0.0.1", self.port))
        await self.app(scope, receive, send)


@pytest.fixture
def ingress_app(vg_home, monkeypatch):
    from vecgrep.backend import rerank
    # Authentication fixtures must not start model loading during app lifespan.
    monkeypatch.setattr(rerank, "ensure_warm", lambda *args, **kwargs: None)
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "1")
    monkeypatch.setenv("VECGREP_OAUTH_ISSUER_URL", "https://example.com/mcp")
    monkeypatch.setenv("VECGREP_OAUTH_APPROVAL_TOKEN", "a" * 40)
    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(server, "_PROVIDER", None)
    return create_app()


@pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
@pytest.mark.parametrize("headers", [{}, SPOOF, SPOOF | {"Tailscale-Funnel-Request": "?1"}])
def test_public_listener_requires_oauth_even_with_loopback_host(ingress_app, path, headers):
    with TestClient(Listener(ingress_app, 8766), base_url="http://127.0.0.1:8765",
                    client=("127.0.0.1", 40000)) as client:
        response = client.post(path, json=INITIALIZE, headers=HEADERS | headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"].startswith("Bearer ")


def test_public_identity_cannot_unlock_owner_approval(ingress_app):
    with TestClient(Listener(ingress_app, 8766), base_url="https://example.com",
                    client=("127.0.0.1", 40000)) as client:
        registration = client.post("/register", json={
            "redirect_uris": ["https://client.example/callback"],
            "token_endpoint_auth_method": "none",
        })
        target = "/authorize?client_id=" + registration.json()["client_id"]
        page = client.get("/oauth/unlock", headers=SPOOF, params={"next": target})
        assert page.status_code == 200
        assert 'name="tailnet_intent"' not in page.text
        denied = client.post("/oauth/unlock", headers=SPOOF,
                             data={**FormFields(page.text).values, "tailnet_intent": "a" * 64})
        assert denied.status_code == 401


@pytest.mark.parametrize("path", ["/token", "/register"])
def test_public_listener_answers_get_on_post_only_oauth_routes_with_405(ingress_app, path):
    with TestClient(Listener(ingress_app, 8766), base_url="https://example.com",
                    client=("127.0.0.1", 40000)) as client:
        response = client.get(path)
        assert response.status_code == 405
        assert response.headers["allow"] == "POST"
        assert "<!doctype html>" not in response.text.lower()
        posted = client.post(path, data={})
        assert posted.status_code in (400, 401)


def test_public_and_private_share_tokens_and_private_access(ingress_app):
    with TestClient(Listener(ingress_app, 8766), base_url="https://example.com") as public:
        token = server._shared_provider().store.issue_access_token(
            "test-client", ["read"], ttl_s=60, resource="https://example.com/mcp"
        )
        accepted = public.post("/mcp", json=INITIALIZE,
                               headers=HEADERS | {"Authorization": f"Bearer {token.token}"})
        assert accepted.status_code == 200
        denied_write = public.post("/mcp", headers=HEADERS | {
            "Authorization": f"Bearer {token.token}",
        }, json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "propose_write", "arguments": {"content": "test", "corpus": "notes"},
        }})
        denied_result = denied_write.json()["result"]
        assert denied_result["isError"] is True
        challenge = denied_result["_meta"]["mcp/www_authenticate"][0]
        assert 'error="insufficient_scope"' in challenge
        assert 'scope="read propose"' in challenge
        # A second client uses the same lifespan, as do both real sockets.
        private = TestClient(Listener(ingress_app, 8765), base_url="http://127.0.0.1:8765",
                             client=("127.0.0.1", 40000))
        assert private.post("/mcp", json=INITIALIZE, headers=HEADERS).status_code == 200
        assert private.post("/mcp", json=INITIALIZE, headers=HEADERS | SPOOF).status_code == 200


def test_public_listener_does_not_expose_rest(ingress_app):
    with TestClient(Listener(ingress_app, 8766)) as client:
        assert client.get("/api/health").status_code == 404


def test_public_listener_answers_404_for_unknown_well_known_paths(ingress_app):
    listener = Listener(ingress_app, 8766)
    with TestClient(listener, base_url="https://example.com") as client:
        assert client.get("/.well-known/oauth-authorization-server").status_code == 200
        for path in ("/.well-known/oauth-authorization-server/zzz", "/.well-known/xff-probe"):
            response = client.get(path)
            assert response.status_code == 404
            assert "<html" not in response.text.lower()
        listener.port = 8765
        assert client.get("/some/ui/route").status_code == 200


def test_public_listener_fails_closed_without_oauth(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "0")
    with TestClient(Listener(create_app(), 8766)) as client:
        assert client.post("/mcp", json=INITIALIZE, headers=HEADERS).status_code == 503


def test_missing_ingress_cannot_claim_private_trust():
    from vecgrep.backend.auth.approval import verified_tailnet_login
    scope = {"type": "http", "path": "/", "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 8765), "headers": []}
    assert server._is_direct_loopback_mcp(scope) is False
    scope["headers"] = [(k.lower().encode(), v.encode()) for k, v in SPOOF.items()]
    assert verified_tailnet_login(scope) is None


def test_public_duplicate_identity_headers_cannot_acquire_trust(ingress_app):
    with TestClient(Listener(ingress_app, 8766), base_url="http://127.0.0.1:8765",
                    client=("127.0.0.1", 40000)) as client:
        headers = list((HEADERS | SPOOF).items()) + [
            ("Tailscale-User-Login", "another@example.test"),
            ("Host", "127.0.0.1:8765"),
        ]
        assert client.post("/mcp", json=INITIALIZE, headers=headers).status_code == 401


def _check_graceful_stop(client, private, process, directory):
    import json
    import time
    from concurrent.futures import ThreadPoolExecutor

    meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {}}
    headers = {**HEADERS, "MCP-Protocol-Version": "2026-07-28", "MCP-Method": "subscriptions/listen"}
    listen = {"jsonrpc": "2.0", "id": 42, "method": "subscriptions/listen",
              "params": {"_meta": meta, "notifications": {"toolsListChanged": True}}}
    with client.stream("POST", private + "/mcp", headers=headers, json=listen, timeout=6) as stream:
        assert stream.status_code == 200
        frames = (json.loads(line[5:]) for line in stream.iter_lines() if line.startswith("data:"))
        assert next(frames)["method"] == "notifications/subscriptions/acknowledged"
        with ThreadPoolExecutor(max_workers=1) as pool:
            search = pool.submit(client.post, private + "/api/search", timeout=10, json={
                "query": "lighthouse", "corpus": "notes", "mode": "bm25", "rerank": False,
            })
            try:
                deadline = time.monotonic() + 5
                while not (directory / "search-started").exists():
                    assert not search.done() and time.monotonic() < deadline
                    time.sleep(0.01)
                process.terminate()
                end = next(frames)
                assert end["id"] == 42 and "result" in end
                assert not list(frames)
                assert not search.done()
            finally:
                (directory / "search-resume").touch()
            response = search.result()
            assert response.status_code == 200, response.text
            assert response.json()["hits"][0]["chunk"] == "lighthouse"
            assert not response.json()["warnings"]
        process.wait(timeout=5)


@pytest.mark.parametrize(("oauth", "reload"), [(True, False), (True, True), (False, False)])
def test_live_listener_uses_socket_not_host(vg_home, oauth, reload):
    import os
    import socket
    import subprocess
    import sys
    import time
    from pathlib import Path

    import httpx

    env = os.environ | {
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "WEB_CONCURRENCY": "1",
        "VECGREP_OAUTH_ENABLED": "1" if oauth else "0",
        "VECGREP_OAUTH_ISSUER_URL": "https://example.com/mcp",
        "VECGREP_OAUTH_APPROVAL_TOKEN": "a" * 40,
        "VECGREP_BM25_BACKEND": "sqlite",
        # Ingress tests do not need the reranker, including in the reload child.
        "VECGREP_RERANK_WORKER": "1",
        "VECGREP_RERANK_WORKER_IDLE_S": "60",
    }
    # Keep the OS reservations open until Uvicorn takes ownership. An xdist
    # worker can reuse a port in the gap between close() and a subprocess bind.
    launcher = """
import socket
import sys

import uvicorn

from vecgrep.cli.main import cli

listeners = [socket.socket(fileno=int(fd)) for fd in sys.argv[1:3]]
by_address = {listener.getsockname(): listener for listener in listeners}
uvicorn.Config.bind_socket = lambda config: by_address.pop((config.host, config.port))
del sys.argv[1:3]
if "--reload" not in sys.argv:
    import time
    from pathlib import Path
    from vecgrep.backend.api import routes
    from vecgrep.backend.service import VecgrepService
    from vecgrep.backend.store.corpora import Corpus

    svc = routes._SERVICE = VecgrepService(ephemeral=True)
    svc.registry.upsert(Corpus("notes", "ollama", "test", 4, chunk_count=1, doc_count=1))
    svc.bm25.upsert("notes", ["one"], ["lighthouse"], [
        {"text": "lighthouse", "source_id": "sample", "context_before": "", "context_after": ""},
    ])
    lookup = svc.search_with_diagnostics
    def gated(*args, **kwargs):
        Path("search-started").touch()
        deadline = time.monotonic() + 8
        while not Path("search-resume").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return lookup(*args, **kwargs)
    svc.search_with_diagnostics = gated
cli()
"""
    log_path = vg_home.parent / "ingress-server.log"
    with log_path.open("w+") as log:
        with socket.socket() as first, socket.socket() as second:
            first.bind(("127.0.0.1", 0))
            second.bind(("127.0.0.1", 0))
            private_port = first.getsockname()[1]
            public_port = second.getsockname()[1]
            env["VECGREP_OAUTH_PUBLIC_PORT"] = str(public_port)
            fds = (first.fileno(), second.fileno())
            args = [sys.executable, "-c", launcher, *map(str, fds),
                    "serve", "--port", str(private_port)]
            if reload:
                args.append("--reload")
            process = subprocess.Popen(
                args, cwd=vg_home.parent, env=env, pass_fds=fds,
                stdout=log, stderr=subprocess.STDOUT,
            )
        try:
            with httpx.Client(timeout=2, trust_env=False) as client:
                private = f"http://127.0.0.1:{private_port}"
                public = f"http://127.0.0.1:{public_port}"
                deadline = time.monotonic() + 20
                while True:
                    try:
                        ready = client.get(private + "/api/health")
                        if ready.status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if process.poll() is not None or time.monotonic() > deadline:
                        log.seek(0)
                        pytest.fail("server startup failed: " + log.read())
                    time.sleep(0.05)
                assert client.post(private + "/mcp", json=INITIALIZE, headers=HEADERS).status_code == 200
                if oauth:
                    spoof = HEADERS | SPOOF | {"Host": f"127.0.0.1:{private_port}"}
                    assert client.post(public + "/mcp", json=INITIALIZE, headers=spoof).status_code == 401
                    assert client.post(public + "/mcp", json=INITIALIZE, headers=HEADERS).status_code == 401
                    assert client.get(public + "/api/health").status_code == 404
                    assert client.get(public + "/.well-known/oauth-authorization-server").status_code == 200
                else:
                    with pytest.raises(httpx.ConnectError):
                        client.get(public + "/api/health")
                if not reload:
                    _check_graceful_stop(client, private, process, vg_home.parent)
                    assert "Application shutdown complete" in log_path.read_text()
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


@pytest.mark.parametrize("port", [0, 65536, 8765])
def test_invalid_public_listener_configuration_is_rejected(vg_home, monkeypatch, port):
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "1")
    monkeypatch.setenv("VECGREP_OAUTH_ISSUER_URL", "https://example.com/mcp")
    monkeypatch.setenv("VECGREP_OAUTH_APPROVAL_TOKEN", "a" * 40)
    monkeypatch.setenv("VECGREP_OAUTH_PUBLIC_PORT", str(port))
    with pytest.raises(config.ConfigError):
        config.load_settings()


def test_oauth_off_custom_api_port_is_unchanged(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "0")
    monkeypatch.setenv("VECGREP_API_PORT", "8766")
    with TestClient(Listener(create_app(), 8766), base_url="http://127.0.0.1:8766") as client:
        assert client.get("/api/health").status_code == 200


def test_oauth_off_cli_port_override_remains_private(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "0")
    monkeypatch.setenv("VECGREP_API_PORT", "8765")
    from click.testing import CliRunner

    from vecgrep.backend import http_server
    from vecgrep.cli.main import cli

    def run(**kwargs):
        assert kwargs["public_port"] is None
        with TestClient(Listener(create_app(), kwargs["port"]),
                        base_url="http://127.0.0.1:8766") as client:
            assert client.get("/api/health").status_code == 200

    monkeypatch.setattr(http_server, "serve_http", run)
    result = CliRunner().invoke(cli, ["serve", "--port", "8766"])
    assert result.exit_code == 0, repr(result.exception)


def test_private_multiworker_still_uses_uvicorn_supervisor(vg_home, monkeypatch):
    import pickle
    import socket

    import uvicorn
    from click.testing import CliRunner

    from vecgrep.backend import http_server
    from vecgrep.cli.main import cli

    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "0")
    calls = []

    class FakeSupervisor:
        def __init__(self, config, sockets):
            calls.append((config, len(sockets)))

        def run(self):
            return None

    def bind_ephemeral(_self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        return sock

    monkeypatch.setattr(uvicorn.Config, "bind_socket", bind_ephemeral)
    monkeypatch.setattr(http_server, "_Multiprocess", FakeSupervisor)
    result = CliRunner().invoke(cli, ["serve", "--port", "8766"])
    assert result.exit_code == 0, repr(result.exception)
    assert len(calls) == 1
    cfg, sock_count = calls[0]
    assert sock_count == 1
    assert cfg.app == "vecgrep.backend.main:app"
    assert (cfg.host, cfg.port, cfg.workers, cfg.timeout_keep_alive, cfg.access_log) == (
        "127.0.0.1", 8766, 2, 900, False
    )
    # Multi-worker children must instantiate _Server (preserving subscription shutdown)
    # and remain picklable for multiprocessing spawn.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        worker = http_server._WorkerProcess(cfg, [sock])
        assert isinstance(worker.server, http_server._Server)
        worker.parent_conn.close()
        worker.child_conn.close()
        worker._server = None
        assert pickle.dumps(http_server._WorkerProcess)


def test_server_shutdown_before_startup_does_not_require_lifespan(monkeypatch):
    import asyncio

    import uvicorn

    from vecgrep.backend import http_server

    called = []

    async def fake_super_shutdown(self, sockets=None):
        called.append(sockets)

    monkeypatch.setattr(uvicorn.Server, "shutdown", fake_super_shutdown)
    srv = http_server._Server(uvicorn.Config("vecgrep.backend.main:app"))
    assert not hasattr(srv, "lifespan")
    asyncio.run(srv.shutdown())
    assert called == [None]


def test_private_trust_survives_the_proxy_rewrite_of_the_client():
    # uvicorn's proxy-headers middleware rewrites a 127.0.0.1 peer to the
    # forwarded address with port 0; that is how Serve traffic arrives.
    from vecgrep.backend.auth.approval import verified_tailnet_login
    from vecgrep.backend.auth.ingress import PRIVATE_INGRESS
    headers = [(k.lower().encode(), v.encode()) for k, v in SPOOF.items()
               if k.lower() != "x-forwarded-for"] + [(b"x-forwarded-for", b"192.0.2.10")]
    scope = {"type": "http", "path": "/", PRIVATE_INGRESS: True, "client": ("192.0.2.10", 0),
             "server": ("127.0.0.1", 8765), "headers": headers}
    assert verified_tailnet_login(scope) is not None
    assert server._is_direct_loopback_mcp({**scope, "headers": []}) is False
    assert verified_tailnet_login({**scope, "client": ("192.0.2.10", 40000)}) is None
    mismatch = [h for h in headers if h[0] != b"x-forwarded-for"] + [(b"x-forwarded-for", b"192.0.2.11")]
    assert verified_tailnet_login({**scope, "headers": mismatch}) is None


@pytest.mark.parametrize("peer,trusted", [("127.0.0.1", True), ("::1", True), ("127.0.0.2", False)])
def test_private_trust_requires_an_exact_loopback_peer(peer, trusted):
    from vecgrep.backend.auth.approval import verified_tailnet_login
    from vecgrep.backend.auth.ingress import PRIVATE_INGRESS
    scope = {"type": "http", "path": "/", PRIVATE_INGRESS: True, "client": (peer, 1),
             "server": ("127.0.0.1", 8765), "headers": []}
    assert server._is_direct_loopback_mcp(scope) is trusted
    scope["headers"] = [(k.lower().encode(), v.encode()) for k, v in SPOOF.items()]
    assert (verified_tailnet_login(scope) is not None) is trusted
