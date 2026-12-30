from __future__ import annotations

import json
import os
import stat
from contextlib import nullcontext
from pathlib import Path

import pytest
from click import ClickException
from fastapi.testclient import TestClient

from vecgrep.backend import config as cfg_mod
from vecgrep.backend.config import ConfigError, get_settings
from vecgrep.backend.main import create_app
from vecgrep.cli.main import _require_safe_serve_bind


def test_oauth_fails_closed_without_owner_or_rest_credentials(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_OAUTH_ENABLED", "1")
    monkeypatch.setenv("VECGREP_OAUTH_ISSUER_URL", "https://example.test/mcp")
    monkeypatch.delenv("VECGREP_OAUTH_APPROVAL_TOKEN", raising=False)
    monkeypatch.delenv("VECGREP_API_TOKEN", raising=False)
    monkeypatch.setattr(cfg_mod, "_settings", None)
    with pytest.raises(ConfigError, match="OAUTH_APPROVAL_TOKEN"):
        get_settings()


def test_non_loopback_config_fails_closed_when_rest_api_would_be_anonymous(
    vg_home, monkeypatch
):
    monkeypatch.setenv("VECGREP_API_HOST", "0.0.0.0")
    monkeypatch.delenv("VECGREP_API_TOKEN", raising=False)
    monkeypatch.setattr(cfg_mod, "_settings", None)
    with pytest.raises(ConfigError, match="non-loopback api_host"):
        get_settings()


def test_non_loopback_bind_requires_api_token():
    with pytest.raises(ClickException, match="non-loopback bind"):
        _require_safe_serve_bind("0.0.0.0", None)
    _require_safe_serve_bind("0.0.0.0", "configured-token-with-at-least-32-chars")
    _require_safe_serve_bind("127.0.0.1", None)
    _require_safe_serve_bind("::1", None)


def test_mcp_transport_allowlists_load_from_environment(vg_home, monkeypatch):
    monkeypatch.setenv(
        "VECGREP_MCP_ALLOWED_HOSTS",
        "mcp.example.test, 192.0.2.10:8765",
    )
    monkeypatch.setenv(
        "VECGREP_MCP_ALLOWED_ORIGINS",
        "https://app.example.test, http://localhost:*",
    )
    monkeypatch.setattr(cfg_mod, "_settings", None)

    settings = get_settings()
    assert settings.mcp_allowed_hosts == ["mcp.example.test", "192.0.2.10:8765"]
    assert settings.mcp_allowed_origins == [
        "https://app.example.test", "http://localhost:*",
    ]


def test_rest_proxy_allowlist_loads_from_environment(vg_home, monkeypatch):
    monkeypatch.setenv(
        "VECGREP_REST_ALLOWED_HOSTS",
        "private-proxy.example:8443, 192.0.2.10:8765",
    )
    monkeypatch.setattr(cfg_mod, "_settings", None)

    settings = get_settings()
    assert settings.rest_allowed_hosts == [
        "private-proxy.example:8443",
        "192.0.2.10:8765",
    ]


@pytest.mark.parametrize(
    ("env_name", "value"),
    [
        ("VECGREP_MCP_ALLOWED_HOSTS", "https://mcp.example.test/path"),
        ("VECGREP_MCP_ALLOWED_HOSTS", "*.example.test"),
        ("VECGREP_MCP_ALLOWED_ORIGINS", "javascript://attacker.example"),
        ("VECGREP_MCP_ALLOWED_ORIGINS", "https://app.example.test/path"),
    ],
)
def test_mcp_transport_allowlists_reject_unsafe_patterns(
    vg_home, monkeypatch, env_name, value
):
    monkeypatch.setenv(env_name, value)
    monkeypatch.setattr(cfg_mod, "_settings", None)
    with pytest.raises(ConfigError, match="MCP allowed"):
        get_settings()


@pytest.mark.parametrize(
    "value",
    [
        "https://private-proxy.example:8443",
        "*.example.test:8443",
        "private-proxy.example",
        "attacker.example@127.0.0.1:8765",
    ],
)
def test_rest_proxy_allowlist_rejects_unsafe_or_ambiguous_hosts(
    vg_home, monkeypatch, value
):
    monkeypatch.setenv("VECGREP_REST_ALLOWED_HOSTS", value)
    monkeypatch.setattr(cfg_mod, "_settings", None)

    with pytest.raises(ConfigError, match="REST allowed"):
        get_settings()


@pytest.mark.parametrize(
    ("method", "path", "json_body"),
    [
        ("POST", "/api/index", {}),
        ("POST", "/api/search", {}),
        ("GET", "/api/chunk/example/1", None),
        ("DELETE", "/api/corpora/example", None),
    ],
)
def test_tokenless_rest_routes_reject_dns_rebinding_host_before_dispatch(
    vg_home, method, path, json_body
):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        raise_server_exceptions=False,
    ) as client:
        response = client.request(
            method,
            path,
            headers={"Host": "attacker.example:8765"},
            json=json_body,
        )

    assert response.status_code == 421


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1.attacker.example:8765",
        "attacker.example@127.0.0.1:8765",
        "localhost:9999",
        "localhost",
    ],
)
def test_tokenless_rest_routes_reject_host_aliases_and_wrong_port(vg_home, host):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
    ) as client:
        response = client.get("/api/health", headers={"Host": host})

    assert response.status_code == 421


def test_tokenless_rest_routes_reject_multiple_host_headers(vg_home):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
    ) as client:
        response = client.get(
            "/api/health",
            headers=[
                ("Host", "localhost:8765"),
                ("Host", "attacker.example:8765"),
            ],
        )

    assert response.status_code == 421


@pytest.mark.parametrize(
    "host",
    ["localhost:8765", "127.0.0.1:8765", "[::1]:8765"],
)
def test_tokenless_rest_routes_allow_explicit_loopback_hosts(vg_home, host):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
    ) as client:
        response = client.get("/api/health", headers={"Host": host})

    assert response.status_code == 200


def test_tokenless_rest_routes_allow_only_exact_configured_proxy_host(
    vg_home, monkeypatch
):
    monkeypatch.setenv(
        "VECGREP_REST_ALLOWED_HOSTS", "private-proxy.example:8443"
    )
    monkeypatch.setattr(cfg_mod, "_settings", None)

    with TestClient(
        create_app(),
        base_url="https://private-proxy.example:8443",
    ) as client:
        allowed = client.get("/api/config")
        near_miss = client.get(
            "/api/config",
            headers={"Host": "private-proxy.example.attacker:8443"},
        )

    assert allowed.status_code == 200
    assert near_miss.status_code == 421


def test_tokenless_served_rest_keeps_reads_but_rejects_writes(vg_home, monkeypatch):
    monkeypatch.setenv("VECGREP_REST_ALLOWED_HOSTS", "private-proxy.example:8443")
    monkeypatch.setattr(cfg_mod, "_settings", None)

    with TestClient(
        create_app(),
        base_url="https://private-proxy.example:8443",
        client=("198.51.100.2", 50000),
    ) as client:
        assert client.get("/api/config").status_code == 200
        assert client.post("/api/search", json={}).status_code != 403
        assert client.delete("/api/corpora/__not_real__").status_code == 403
        assert client.post("/api/corpora/__not_real__/weight", json={}).status_code == 403


def test_tokenless_local_write_rejects_proxy_header_spoof(vg_home):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("127.0.0.1", 50000),
    ) as client:
        assert client.delete("/api/corpora/__not_real__").status_code == 404
        assert client.delete(
            "/api/corpora/__not_real__",
            headers={"X-Forwarded-For": "198.51.100.2"},
        ).status_code == 403

    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("198.51.100.2", 50000),
    ) as client:
        assert client.delete("/api/corpora/__not_real__").status_code == 403


def test_authenticated_rest_proxy_preserves_non_loopback_host(
    vg_home, monkeypatch
):
    token = "a" * 40
    monkeypatch.setenv("VECGREP_API_TOKEN", token)
    monkeypatch.setattr(cfg_mod, "_settings", None)

    with TestClient(
        create_app(),
        base_url="https://private-proxy.example",
    ) as client:
        unauthenticated = client.get("/api/config")
        response = client.get(
            "/api/config",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert unauthenticated.status_code == 401
    assert response.status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Referer": "https://evil.example/form"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site", "Origin": "http://evil.localhost"},
    ],
)
def test_loopback_admin_mutations_reject_foreign_browser_provenance(
    vg_home, headers
):
    with TestClient(create_app(), base_url="http://127.0.0.1:8765") as client:
        response = client.post("/api/admin/config/reload", headers=headers)
    assert response.status_code == 403


def test_loopback_admin_allows_headerless_cli_and_same_origin_browser(vg_home):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("127.0.0.1", 50000),
    ) as client:
        assert client.post("/api/admin/config/reload").status_code == 200
        response = client.post(
            "/api/admin/config/reload",
            headers={
                "Origin": "http://127.0.0.1:8765",
                "Sec-Fetch-Site": "same-origin",
            },
        )
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("peer", "headers"),
    [
        ("127.0.0.2", {}),
        ("127.0.0.1", {"Host": "127.0.0.1:9999"}),
        ("127.0.0.1", {"X-Forwarded-For": "192.0.2.10"}),
        ("127.0.0.1", {"Forwarded": "for=192.0.2.10"}),
        ("127.0.0.1", {"X-Forwarded-Host": "proxy.example"}),
        ("127.0.0.1", {"Tailscale-User-Login": "owner@example.test"}),
        ("127.0.0.1", {"Tailscale-Funnel-Request": "?1"}),
        ("127.0.0.1", {"Tailscale-Headers-Info": "https://tailscale.com/s/serve-headers"}),
    ],
)
def test_proxied_or_non_exact_loopback_cannot_bypass_admin_auth(
    vg_home, monkeypatch, peer: str, headers: dict[str, str]
):
    admin_token = "b" * 40
    monkeypatch.setenv("VECGREP_API_TOKEN", "a" * 40)
    monkeypatch.setenv("VECGREP_ADMIN_TOKEN", admin_token)
    monkeypatch.setattr(cfg_mod, "_settings", None)
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=(peer, 50000),
    ) as client:
        denied_get = client.get("/api/admin/config", headers=headers)
        denied_patch = client.patch(
            "/api/admin/config",
            headers=headers,
            json={"values": {"default_top_k": 9}},
        )
        allowed = client.get(
            "/api/admin/config",
            headers={**headers, "Authorization": f"Bearer {admin_token}"},
        )
    assert denied_get.status_code == 401
    assert denied_patch.status_code == 401
    assert allowed.status_code == 200


def test_runtime_home_is_private_under_permissive_umask(tmp_path, monkeypatch):
    home = tmp_path / "private-vecgrep"
    monkeypatch.setenv("VECGREP_HOME", str(home))
    monkeypatch.setattr(cfg_mod, "_settings", None)
    previous = os.umask(0o000)
    try:
        settings = get_settings()
    finally:
        os.umask(previous)
    assert stat.S_IMODE(settings.home.stat().st_mode) == 0o700
    assert stat.S_IMODE(settings.qdrant_path.stat().st_mode) == 0o700


def test_direct_write_is_mode_0600_under_permissive_umask(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    home = tmp_path / "vg"
    monkeypatch.setenv("VECGREP_HOME", str(home))
    monkeypatch.setenv("VECGREP_DIRECT_WRITE_CORPUS", "external")
    monkeypatch.setattr(cfg_mod, "_settings", None)
    from vecgrep.mcp import server as mcp_server

    class Locks:
        def write(self, _name):
            return nullcontext()

    class Service:
        locks = Locks()

        def _recover_corpus_locked(self, _name):
            return None

        def index(self, *_args, **_kwargs):
            return None

    previous = os.umask(0o000)
    try:
        monkeypatch.setattr(mcp_server, "_svc", lambda: Service())
        result = json.loads(mcp_server._run_direct_write("private text"))
    finally:
        os.umask(previous)
    assert "error" not in result
    path = Path(result["path"])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_url_adapter_blocks_loopback_private_and_dns_rebind():
    import pytest as _pytest
    from vecgrep.backend.ingestion.adapters.base import AdapterError
    from vecgrep.backend.ingestion.adapters.url import _assert_public_url

    with _pytest.raises(AdapterError):
        _assert_public_url("http://127.0.0.1:22019/config/")
    with _pytest.raises(AdapterError):
        _assert_public_url("http://localhost:8001/api/query")
    with _pytest.raises(AdapterError):
        _assert_public_url("http://10.0.0.5/admin")
    with _pytest.raises(AdapterError):
        _assert_public_url("https://box.example.ts.net:8443/")
    with _pytest.raises(AdapterError):
        _assert_public_url("file:///etc/passwd")

    priv_resolver = lambda host, port, type=0: [(2, 1, 6, "", ("127.0.0.1", 0))]
    with _pytest.raises(AdapterError):
        _assert_public_url("https://rebind.example/doc", resolver=priv_resolver)

    pub_resolver = lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", 0))]
    _assert_public_url("https://public.example/doc", resolver=pub_resolver)


def test_mcp_oauth_boundary_refuses_tailscale_bypass_for_cross_origin_browser():
    import asyncio
    from vecgrep.mcp.server import _McpOAuthBoundary

    called = []

    class _FakeApp:
        def __init__(self, label: str):
            self.label = label
            self.router = None

        async def __call__(self, scope, receive, send):
            called.append(self.label)

    boundary = _McpOAuthBoundary(
        _FakeApp("secured"),
        _FakeApp("direct"),
        tailscale_identity_bypass=True,
    )
    scope = {
        "type": "http",
        "path": "/mcp",
        "client": ("127.0.0.1", 54321),
        "headers": [
            (b"host", b"box.example.ts.net:8444"),
            (b"origin", b"https://gemini.google.com"),
            (b"x-forwarded-for", b"192.0.2.1"),
            (b"tailscale-user-login", b"owner@example.com"),
        ],
    }
    asyncio.run(boundary(scope, None, None))
    assert called == ["secured"]


def test_url_fetch_uses_one_dns_resolution_and_preserves_tls_host(monkeypatch):
    import socket
    import httpx
    from vecgrep.backend.ingestion.adapters import url

    resolved = []
    def resolver(host, port, **kwargs):
        resolved.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "",
                 ("93.184.216.34", port or 443))]

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False
            assert kwargs["follow_redirects"] is False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, endpoint, *, headers, extensions):
            assert endpoint.host == "93.184.216.34"
            assert endpoint.raw_path == b"/a%2Fb?x=1"
            assert headers["Host"] == "publisher.example:8443"
            assert extensions["sni_hostname"] == "publisher.example"
            return httpx.Response(200, text="A public article")

    monkeypatch.setattr(url.socket, "getaddrinfo", resolver)
    monkeypatch.setattr(url.httpx, "Client", Client)
    response = url._get_public("https://publisher.example:8443/a%2Fb?x=1", {})
    assert response.text == "A public article"
    assert resolved == ["publisher.example"]


@pytest.mark.parametrize(
    "headers",
    [
        [("Origin", "https://evil.example")],
        [("Referer", "https://evil.example/form")],
        [("Sec-Fetch-Site", "cross-site")],
        [("Origin", "https://127.0.0.1:8765")],
        [("Origin", "http://127.0.0.1:9999")],
        [("Origin", "http://127.0.0.1:8765"), ("Origin", "https://evil.example")],
        [("Referer", "http://127.0.0.1:8765/ok"), ("Referer", "https://evil.example/bad")],
        [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")],
    ],
)
def test_tokenless_rest_writes_reject_cross_origin_and_duplicate_headers(
    vg_home, headers
):
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.delete("/api/corpora/__not_real__", headers=headers)
        assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        [("Origin", "https://127.0.0.1:8765")],
        [("Origin", "http://127.0.0.1:9999")],
        [("Origin", "http://127.0.0.1:8765"), ("Origin", "https://evil.example")],
        [("Referer", "http://127.0.0.1:8765/ok"), ("Referer", "https://evil.example/bad")],
        [("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "cross-site")],
        [("Host", "127.0.0.1:8765"), ("Host", "evil.example:8765")],
    ],
)
def test_loopback_admin_rejects_scheme_port_and_duplicate_origin_headers(
    vg_home, monkeypatch, headers
):
    # Tokenless duplicate Host is rejected earlier with 421; verify require_admin
    # itself rejects duplicate Host with 403 when api_token bypasses that layer.
    is_dup_host = sum(1 for k, _ in headers if k.lower() == "host") > 1
    with TestClient(
        create_app(),
        base_url="http://127.0.0.1:8765",
        client=("127.0.0.1", 50000),
    ) as client:
        response = client.post("/api/admin/config/reload", headers=headers)
        assert response.status_code == (421 if is_dup_host else 403)
    if is_dup_host:
        monkeypatch.setenv("VECGREP_API_TOKEN", "a" * 40)
        monkeypatch.setattr(cfg_mod, "_settings", None)
        with TestClient(
            create_app(),
            base_url="http://127.0.0.1:8765",
            client=("127.0.0.1", 50000),
        ) as client:
            response = client.post(
                "/api/admin/config/reload",
                headers=[("Authorization", "Bearer " + "a" * 40), *headers],
            )
            assert response.status_code == 403
