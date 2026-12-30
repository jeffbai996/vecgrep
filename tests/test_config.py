from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from vecgrep.backend import config
from vecgrep.backend.config import Settings

# ── test_admin_config ──

def test_config_provenance_and_env_precedence(vg_home: Path, monkeypatch) -> None:
    vg_home.mkdir(parents=True)
    (vg_home / "config.json").write_text(
        json.dumps({"ollama_url": "http://from-file:11434", "default_top_k": 12})
    )
    monkeypatch.setenv("VECGREP_OLLAMA_URL", "http://from-env:11434")
    settings = config.load_settings()

    assert settings.ollama_url == "http://from-env:11434"
    assert settings.default_top_k == 12
    assert config.config_provenance(settings)["ollama_url"] == "env"
    assert config.config_provenance(settings)["default_top_k"] == "file"
    assert config.config_provenance(settings)["embed_model"] == "default"


def test_ollama_num_batch_loads_as_an_integer(vg_home: Path, monkeypatch) -> None:
    monkeypatch.setenv("VECGREP_OLLAMA_NUM_BATCH", "2048")

    settings = config.load_settings()

    assert settings.ollama_num_batch == 2048
    assert config.config_provenance(settings)["ollama_num_batch"] == "env"


def test_bm25_backend_persists_and_environment_still_wins(vg_home: Path, monkeypatch) -> None:
    config.update_config({"bm25_backend": "sqlite"})
    settings = config.load_settings()
    assert settings.bm25_backend == "sqlite"
    assert config.config_provenance(settings)["bm25_backend"] == "file"

    monkeypatch.setenv("VECGREP_BM25_BACKEND", "pickle")
    settings = config.load_settings()
    assert settings.bm25_backend == "pickle"
    assert config.config_provenance(settings)["bm25_backend"] == "env"


def test_update_config_is_atomic_and_preserves_unknown_keys(
    vg_home: Path, monkeypatch
) -> None:
    vg_home.mkdir(parents=True)
    path = vg_home / "config.json"
    path.write_text(json.dumps({"future_option": {"enabled": True}, "default_top_k": 5}))

    updated = config.update_config({"default_top_k": 20, "embed_model": "bge-m3"})

    assert updated["future_option"] == {"enabled": True}
    assert updated["default_top_k"] == 20
    assert updated["embed_model"] == "bge-m3"
    assert path.stat().st_mode & 0o777 == 0o600
    assert not list(vg_home.glob(".config.json.*"))


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"ollama_url": "ftp://host/model"}, "http or https"),
        ({"api_port": 70000}, "between 1 and 65535"),
        ({"default_top_k": 0}, "positive"),
        ({"ollama_num_batch": 0}, "positive"),
        ({"bm25_backend": "memory"}, "pickle or sqlite"),
        ({"embed_model": "  "}, "non-empty"),
        ({"oauth_enabled": True, "oauth_issuer_url": None}, "issuer"),
    ],
)
def test_update_config_validates(vg_home: Path, patch: dict, message: str) -> None:
    with pytest.raises(config.ConfigError, match=message):
        config.update_config(patch)


def test_qdrant_change_requires_typed_confirmation(vg_home: Path) -> None:
    target = "http://localhost:6333"
    with pytest.raises(config.ConfigError, match="confirmation"):
        config.update_config({"qdrant_url": target})
    config.update_config({"qdrant_url": target}, confirm_qdrant=target)
    assert config.load_settings().qdrant_url == target


def _admin_request(
    peer: str,
    host: str,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
    *,
    private_ingress: bool | None = True,
) -> Request:
    from vecgrep.backend.auth.ingress import PRIVATE_INGRESS

    headers = [(b"host", host.encode())]
    if extra_headers:
        headers.extend(extra_headers)
    scope: dict = {
        "type": "http",
        "scheme": "http",
        "method": "GET",
        "path": "/api/admin/config",
        "headers": headers,
        "client": (peer, 1234),
    }
    if private_ingress is not None:
        scope[PRIVATE_INGRESS] = private_ingress
    return Request(scope)


def _patch_admin_settings(monkeypatch, *, token: str | None = None):
    from vecgrep.backend.api import admin

    settings = config.Settings(admin_token=token)
    monkeypatch.setattr(admin, "get_settings", lambda: settings)
    return admin


def test_admin_auth_allows_only_socket_and_host_loopback(monkeypatch) -> None:
    admin = _patch_admin_settings(monkeypatch)
    admin.require_admin(_admin_request("127.0.0.1", "127.0.0.1:8765"), None)
    admin.require_admin(_admin_request("::1", "[::1]:8765"), None)
    admin.require_admin(_admin_request("127.0.0.1", "localhost:8765"), None)
    with pytest.raises(HTTPException) as public_host:
        admin.require_admin(_admin_request("127.0.0.1", "public.example"), None)
    assert public_host.value.status_code == 401
    with pytest.raises(HTTPException) as public_peer:
        admin.require_admin(_admin_request("192.0.2.10", "127.0.0.1:8765"), None)
    assert public_peer.value.status_code == 401


@pytest.mark.parametrize(
    ("peer", "host", "extra"),
    [
        ("127.0.0.2", "127.0.0.1:8765", []),
        ("127.0.0.1", "127.0.0.2:8765", []),
        ("127.0.0.1", "127.0.0.1:9999", []),
        ("127.0.0.1", "127.0.0.1", []),
        ("127.0.0.1", "127.0.0.1:8765", [(b"x-forwarded-for", b"192.0.2.10")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"forwarded", b"for=192.0.2.10")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"x-forwarded-host", b"proxy.example")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"x-forwarded-proto", b"https")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"tailscale-user-login", b"owner@example.test")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"tailscale-funnel-request", b"?1")]),
        ("127.0.0.1", "127.0.0.1:8765", [(b"tailscale-headers-info", b"https://tailscale.com/s/serve-headers")]),
    ],
)
def test_admin_auth_rejects_proxied_non_exact_loopback_and_wrong_port(
    monkeypatch, peer: str, host: str, extra: list[tuple[bytes, bytes]]
) -> None:
    admin = _patch_admin_settings(monkeypatch, token="admin-secret")
    with pytest.raises(HTTPException) as exc:
        admin.require_admin(_admin_request(peer, host, extra), None)
    assert exc.value.status_code == 401
    # Explicit admin bearer token still authenticates proxied callers.
    admin.require_admin(_admin_request(peer, host, extra), "Bearer admin-secret")


def test_admin_auth_accepts_separate_bearer_token(monkeypatch) -> None:
    admin = _patch_admin_settings(monkeypatch, token="admin-secret")
    admin.require_admin(
        _admin_request("192.0.2.10", "public.example"),
        "Bearer admin-secret",
    )


def test_admin_patch_reports_restart_and_model_warning(vg_home: Path, monkeypatch) -> None:
    from vecgrep.backend.api import admin

    monkeypatch.setattr(admin, "_reload_runtime", config.reset_settings)
    body = admin.patch_admin_config(
        admin.ConfigPatch(values={"api_port": 9000, "embed_model": "nomic-embed-text"})
    )
    assert body["restart_required"] is True
    assert any("existing corpora" in warning for warning in body["warnings"])


def test_the_overflow_url_is_editable_and_clears_like_the_fallback(vg_home: Path) -> None:
    assert "ollama_overflow_url" in config.EDITABLE_FIELDS
    config.update_config({"ollama_overflow_url": "http://overflow:11434"})
    assert config.load_settings().ollama_overflow_url == "http://overflow:11434"
    updated = config.update_config({"ollama_overflow_url": ""})
    assert updated["ollama_overflow_url"] is None
    assert config.load_settings().ollama_overflow_url is None

# ── test_test_state_isolation ──

def test_default_settings_are_isolated_without_requesting_fixture(tmp_path):
    assert Settings().home.resolve().is_relative_to(tmp_path.resolve())


def test_explicit_production_home_is_rejected():
    with pytest.raises(AssertionError, match="outside the test directory"):
        Settings(home=Path.home() / ".vecgrep")


def test_symlink_escape_is_rejected(tmp_path):
    escaped = tmp_path / "escape"
    escaped.symlink_to(Path.home(), target_is_directory=True)
    with pytest.raises(AssertionError, match="outside the test directory"):
        Settings(home=escaped / ".vecgrep")


def test_admin_auth_requires_private_ingress_true(monkeypatch) -> None:
    admin = _patch_admin_settings(monkeypatch)
    for flag in (None, False):
        with pytest.raises(HTTPException) as exc:
            admin.require_admin(
                _admin_request("127.0.0.1", "127.0.0.1:8765", private_ingress=flag),
                None,
            )
        assert exc.value.status_code == 401


def test_update_config_normalizes_types_rejects_bool_ints_and_handles_nullable_batch(
    vg_home: Path,
) -> None:
    updated = config.update_config({
        "default_top_k": "12",
        "search_fanout_workers": "4",
        "ollama_num_batch": "",
        "rerank_prior": True,
        "cross_corpus_exclude": ["eval-*"],
        "unscoped_exclude": ["raw-*"],
    })
    assert updated["default_top_k"] == 12
    assert updated["search_fanout_workers"] == 4
    assert updated["ollama_num_batch"] is None
    assert updated["rerank_prior"] is True
    persisted = json.loads((vg_home / "config.json").read_text())
    assert persisted["default_top_k"] == 12
    assert persisted["search_fanout_workers"] == 4

    assert config.update_config({"ollama_num_batch": None})["ollama_num_batch"] is None

    for bad_patch in (
        {"api_port": True},
        {"ollama_num_batch": False},
        {"search_fanout_workers": True},
        {"search_fanout_workers": 0},
        {"rerank_prior": "yes"},
        {"api_host": 123},
        {"cross_corpus_exclude": "eval-*"},
        {"unscoped_exclude": [123]},
    ):
        with pytest.raises(config.ConfigError):
            config.update_config(bad_patch)


def test_load_settings_handles_empty_env_vars_without_crashing(
    vg_home: Path, monkeypatch
) -> None:
    vg_home.mkdir(parents=True, exist_ok=True)
    (vg_home / "config.json").write_text(json.dumps({
        "api_port": 9123,
        "embed_model": "custom-model",
        "ollama_fallback_url": "http://fallback:11434",
        "rest_allowed_hosts": ["proxy.example:8443"],
    }))
    monkeypatch.setenv("VECGREP_API_PORT", "")
    monkeypatch.setenv("VECGREP_EMBED_MODEL", "   ")
    monkeypatch.setenv("VECGREP_API_HOST", "")
    monkeypatch.setenv("VECGREP_OLLAMA_FALLBACK_URL", "")
    monkeypatch.setenv("VECGREP_REST_ALLOWED_HOSTS", "")
    settings = config.load_settings()
    assert settings.api_port == 9123
    assert settings.embed_model == "custom-model"
    assert settings.api_host == "127.0.0.1"
    assert settings.ollama_fallback_url is None
    assert settings.rest_allowed_hosts == []
