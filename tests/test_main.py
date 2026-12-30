from __future__ import annotations

import os
import threading

import anyio.to_thread
import pytest
from fastapi.testclient import TestClient

from vecgrep.backend import config as cfg_mod
from vecgrep.backend.main import _backup_loop, create_app


def test_backup_loop_reloads_settings_only_when_config_changes(vg_home, monkeypatch):
    from vecgrep.backend.backup import BackupScheduler

    config = cfg_mod.get_settings().config_file
    polls = []
    reads = []
    load_json = cfg_mod._load_json

    def track_read(path):
        reads.append(path)
        return load_json(path)

    def record_poll(scheduler):
        polls.append((scheduler.enabled, scheduler.local_time))

    def create_config():
        config.write_text('{"backup_enabled":true,"backup_time":"04:00"}')

    def replace_config():
        replacement = config.with_suffix(".tmp")
        replacement.write_text('{"backup_enabled":true,"backup_time":"05:00"}')
        stat = config.stat()
        os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        replacement.replace(config)

    steps = iter((None, None, create_config, None, replace_config, config.unlink))
    stop = threading.Event()

    def wait(timeout):
        assert timeout == 30
        try:
            step = next(steps)
        except StopIteration:
            return True
        if step is not None:
            step()
        return False

    monkeypatch.setattr(stop, "wait", wait)
    monkeypatch.setattr(cfg_mod, "_load_json", track_read)
    monkeypatch.setattr(BackupScheduler, "run_if_due", record_poll)
    _backup_loop(stop, config)

    assert reads == [config] * 4
    assert polls == [
        (False, "03:00"), (False, "03:00"), (True, "04:00"),
        (True, "04:00"), (True, "05:00"), (False, "03:00"),
    ]

# ── test_cors_boundary ──

def test_foreign_origin_receives_no_cors_read_permission() -> None:
    with TestClient(create_app(), base_url="http://127.0.0.1:8765") as client:
        response = client.get(
            "/api/health",
            headers={"Origin": "https://evil.example"},
        )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers

# ── test_serve_thread_pool ──

@pytest.mark.anyio
async def test_thread_limiter_capped_to_default_on_startup(vg_home) -> None:
    app = create_app()
    async with app.router.lifespan_context(app):
        limiter = anyio.to_thread.current_default_thread_limiter()
        assert limiter.total_tokens == 8  # Settings.thread_pool_size default


@pytest.mark.anyio
async def test_thread_limiter_honors_env_override(vg_home, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VECGREP_THREAD_POOL_SIZE", "3")
    monkeypatch.setattr(cfg_mod, "_settings", None)
    app = create_app()
    async with app.router.lifespan_context(app):
        limiter = anyio.to_thread.current_default_thread_limiter()
        assert limiter.total_tokens == 3


def test_thread_pool_size_setting_defaults_to_eight() -> None:
    from vecgrep.backend.config import Settings

    assert Settings().thread_pool_size == 8


def test_spa_and_no_frontend_return_404_for_unknown_api_and_missing_static(
    tmp_path, monkeypatch
) -> None:
    from vecgrep.backend import main as main_mod

    # Built frontend dir without assets/ or icon files.
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ok</html>")
    monkeypatch.setattr(main_mod, "FRONTEND_DIR", dist)
    with TestClient(create_app(), base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api").status_code == 404
        assert client.get("/api/does-not-exist").status_code == 404
        assert client.get("/favicon.ico").status_code == 404
        assert client.get("/some-ui-route").status_code == 200

    # No frontend dir.
    monkeypatch.setattr(main_mod, "FRONTEND_DIR", tmp_path / "missing-dist")
    with TestClient(create_app(), base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api").status_code == 404
        assert client.get("/api/does-not-exist").status_code == 404
        assert client.get("/some-ui-route").status_code == 200


@pytest.mark.anyio
async def test_lifespan_shutdown_flushes_mcp_and_stops_rerank_workers(
    vg_home, monkeypatch
) -> None:
    from vecgrep.backend import rerank
    from vecgrep.backend.api import routes
    from vecgrep.mcp import server as mcp_server

    calls: list[str] = []
    monkeypatch.setattr(routes, "flush_embed_cache_if_started", lambda: calls.append("routes_flush"))
    monkeypatch.setattr(mcp_server, "shutdown_service_if_started", lambda: calls.append("mcp_shutdown"))
    monkeypatch.setattr(rerank, "shutdown_workers", lambda: calls.append("rerank_shutdown"))

    app = create_app()
    async with app.router.lifespan_context(app):
        pass

    assert calls == ["routes_flush", "mcp_shutdown", "rerank_shutdown"]
