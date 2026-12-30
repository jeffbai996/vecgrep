"""Audit reproduction tests for Area 4: MCP and HTTP layers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vecgrep.backend.api import routes
from vecgrep.backend.embed.base import EmbedBackend, EmbedBackendError
from vecgrep.backend.main import create_app
from vecgrep.backend.service import VecgrepService
from vecgrep.mcp import server as mcp_server


class _FakeEmbedder(EmbedBackend):
    name = "ollama"
    model = "nomic-embed-text"
    dim = 16
    fail_now = False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail_now:
            raise EmbedBackendError("simulated embedding backend outage")
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [(b / 127.5) - 1.0 for b in h[: self.dim]]
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


def _setup_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[VecgrepService, _FakeEmbedder]:
    from vecgrep.backend import config as cfg_mod

    home = tmp_path / "vg_home"
    monkeypatch.setenv("VECGREP_HOME", str(home))
    monkeypatch.setenv("VECGREP_QDRANT_URL", "")
    cfg_mod.reset_settings()
    settings = cfg_mod.get_settings()
    embedder = _FakeEmbedder()
    svc = VecgrepService(settings=settings, ephemeral=False)
    svc.store.client.close()
    svc.store = VecgrepService(settings=settings, ephemeral=True).store
    svc._backend_cache["auto"] = embedder
    monkeypatch.setattr(routes, "_SERVICE", svc)
    monkeypatch.setattr(mcp_server, "_SVC", (id(settings), svc))
    return svc, embedder


def test_f_api_01_mcp_direct_edit_fails_when_corpus_has_existing_external_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-01: _commit_direct_edit validates target in _write_dir(corpus) and reads it via
    _read_nofollow(target), then calls _doc_body(corpus, doc_id) which resolves _corpus_doc_dir(corpus)
    to Path(corpus.sources[0]).parent (and also instantiates a brand-new VecgrepService()!).
    When corpus.sources[0] lives outside _write_dir(corpus), _doc_body returns None and direct edit fails!"""
    svc, _ = _setup_service(tmp_path, monkeypatch)
    monkeypatch.setenv("VECGREP_DIRECT_WRITE_CORPUS", "notes")

    # Index an initial file into "notes" from an external directory
    ext_dir = tmp_path / "external_docs"
    ext_dir.mkdir()
    ext_file = ext_dir / "seed.md"
    ext_file.write_text("# Seed\n\nInitial external note in the notes corpus.\n", encoding="utf-8")
    svc.index(str(ext_file), "notes")

    # Now use MCP direct `write` tool to create a new entry in _write_dir("notes")
    write_res = json.loads(mcp_server._run_direct_write("Original body text to be patched.", title="Test"))
    assert write_res.get("committed") is True
    doc_id = write_res["doc_id"]

    # Now use MCP direct `edit` tool to patch the entry we just created
    edit_res = json.loads(
        mcp_server._run_direct_edit(
            doc_id,
            old_str="Original body text",
            new_str="Updated body text",
        )
    )
    # BUG: _commit_direct_edit fails with {"error": "could not read the body of '...'."}
    assert edit_res.get("committed") is True, f"Direct edit failed: {edit_res}"


def test_f_api_02_http_compare_unhandled_500_on_embed_outage_and_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-02: POST /api/compare does not catch EmbedBackendError (returning 500 instead of 503)
    and accepts raw dict without validating query/top_k types (raising AttributeError/ValueError -> 500)."""
    svc, embedder = _setup_service(tmp_path, monkeypatch)
    doc = tmp_path / "doc.md"
    doc.write_text("# Doc\n\nSome indexed text for compare endpoint.\n", encoding="utf-8")
    svc.index(str(doc), "notes")

    client = TestClient(create_app(), base_url="http://127.0.0.1:8765", raise_server_exceptions=False)

    # 1. Malformed top_k -> unhandled ValueError -> 500 instead of 400/422
    r_bad = client.post("/api/compare", json={"query": "indexed", "corpus": "notes", "top_k": "not-an-int"})
    assert r_bad.status_code in (400, 422), f"Expected 400/422, got {r_bad.status_code}"

    # 2. EmbedBackendError during /api/compare -> unhandled EmbedBackendError -> 500 instead of 503
    embedder.fail_now = True
    r_outage = client.post("/api/compare", json={"query": "indexed", "corpus": "notes", "mode": "vector"})
    assert r_outage.status_code == 503, f"Expected 503, got {r_outage.status_code}"


def test_f_api_03_negative_full_k_and_negative_timeline_padding_invert_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-03: Negative numeric arguments (full_k=-1, padding=-5000, max_groups=-1) are not rejected
    and slice Python lists from the tail or invert slice_start > slice_end."""
    svc, _ = _setup_service(tmp_path, monkeypatch)
    d1 = tmp_path / "a.md"
    d2 = tmp_path / "b.md"
    d1.write_text("# Alpha\n\nFirst document matching query keyword.\n", encoding="utf-8")
    d2.write_text("# Beta\n\nSecond document matching query keyword.\n", encoding="utf-8")
    svc.index(str(d1), "notes")
    svc.index(str(d2), "notes")

    client = TestClient(create_app(), base_url="http://127.0.0.1:8765", raise_server_exceptions=False)

    # 1. Budget search with full_k=-1 slices results[:-1] into hits and results[-1:] into stubs!
    r_search = client.post(
        "/api/search",
        json={"query": "document matching query keyword", "corpus": "notes", "budget": True, "full_k": -1},
    )
    # Should either reject full_k < 0 with 400/422 or return 0 full hits, not len(results)-1 full hits!
    assert r_search.status_code in (400, 422) or len(r_search.json()["hits"]) == 0

    # 2. Timeline with negative padding (-5000) produces slice_start > slice_end and empty slice_text!
    r_tl = client.post(
        "/api/timeline",
        json={"query": "document matching query keyword", "corpus": "notes", "padding": -5000},
    )
    assert r_tl.status_code in (400, 422) or all(
        g["slice_start"] <= g["slice_end"] and g["slice_text"] for g in r_tl.json()
    )


def test_f_api_04_ollama_read_timeout_retries_on_fallback_path_multiplying_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    """F-API-04: When _embed_batch hits httpx.ReadTimeout, it returns None instead of raising
    EmbedBackendError, causing OllamaBackend.embed() to fall back to _embed_one_resilient()
    and make a second full-timeout request (or up to 64 requests on a batch)."""
    import httpx

    from vecgrep.backend.embed.ollama import OllamaBackend

    backend = OllamaBackend(base_url="http://127.0.0.1:9", model="nomic-embed-text")
    calls = 0

    def _timeout_post(url: str, json: dict):
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("simulated read timeout")

    monkeypatch.setattr(backend._client, "post", _timeout_post)

    with pytest.raises(EmbedBackendError):
        backend.embed(["chunk one", "chunk two"])

    # BUG: _embed_batch swallowed the ReadTimeout and returned None, so _embed_one_resilient
    # made a second call (calls == 2 instead of failing fast after 1 timeout).
    assert calls == 1


def test_f_api_05_admin_backup_crashes_with_500_when_live_service_holds_embedded_qdrant_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-05: POST /api/admin/backups instantiates a brand-new VecgrepService() via
    BackupManager.service_factory while routes._SERVICE already holds the embedded Qdrant
    storage lock, crashing with an unhandled RuntimeError (HTTP 500)."""
    from vecgrep.backend import config as cfg_mod

    home = tmp_path / "vg_home"
    monkeypatch.setenv("VECGREP_HOME", str(home))
    monkeypatch.setenv("VECGREP_QDRANT_URL", "")
    cfg_mod.reset_settings()
    settings = cfg_mod.get_settings()
    embedder = _FakeEmbedder()
    svc = VecgrepService(settings=settings, ephemeral=False)
    svc._backend_cache["auto"] = embedder
    monkeypatch.setattr(routes, "_SERVICE", svc)

    try:
        doc = tmp_path / "doc.md"
        doc.write_text("# Doc\n\nContent to back up while embedded Qdrant is open.\n", encoding="utf-8")
        svc.index(str(doc), "notes")

        client = TestClient(
            create_app(),
            base_url="http://127.0.0.1:8765",
            client=("127.0.0.1", 50000),
            raise_server_exceptions=False,
        )
        resp = client.post("/api/admin/backups")
        # BUG: BackupManager.create() calls VecgrepService() while routes._SERVICE holds the
        # embedded Qdrant lock, raising an unhandled RuntimeError -> 500 Internal Server Error!
        assert resp.status_code == 200, f"Expected 200 OK, got {resp.status_code}: {resp.text}"
    finally:
        svc.store.client.close()


def test_f_api_01_propose_edit_on_external_corpus_with_embedded_qdrant_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-01b: _corpus_doc_dir() must use _svc().list_corpora() rather than instantiating
    VecgrepService(), which fails on the embedded Qdrant lock and falls back to _write_dir."""
    from vecgrep.backend import config as cfg_mod

    home = tmp_path / "vg_home"
    monkeypatch.setenv("VECGREP_HOME", str(home))
    monkeypatch.setenv("VECGREP_QDRANT_URL", "")
    monkeypatch.setenv("VECGREP_PROPOSE_ALLOWED_CORPORA", "mirror_notes")
    cfg_mod.reset_settings()
    settings = cfg_mod.get_settings()
    svc = VecgrepService(settings=settings, ephemeral=False)
    svc._backend_cache["auto"] = _FakeEmbedder()
    monkeypatch.setattr(mcp_server, "_SVC", (id(settings), svc))

    try:
        ext_dir = tmp_path / "mirror_source"
        ext_dir.mkdir()
        doc = ext_dir / "entry-01.md"
        doc.write_text(
            "---\nid: entry-01\nstatus: active\n---\n\nOriginal mirror body text.\n",
            encoding="utf-8",
        )
        svc.index(str(doc), "mirror_notes")

        res = json.loads(
            mcp_server._run_propose(
                "mirror_notes",
                None,
                edit_id="entry-01",
                old_str="Original mirror body text.",
                new_str="Patched mirror body text.",
            )
        )
        assert "proposal_id" in res, f"Expected proposal_id, got {res}"
    finally:
        svc.store.client.close()


def test_f_api_03_direct_python_negative_bounds_clamped_and_full_k_zero_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-API-03b: split_full_and_stubs and build_timeline must clamp negative bounds when
    called from Python/MCP, and SearchRequest must allow full_k=0 for stub-only budget responses."""
    svc, _ = _setup_service(tmp_path, monkeypatch)
    d1 = tmp_path / "a.md"
    d2 = tmp_path / "b.md"
    d1.write_text("# Alpha\n\nFirst document matching query keyword.\n", encoding="utf-8")
    d2.write_text("# Beta\n\nSecond document matching query keyword.\n", encoding="utf-8")
    svc.index(str(d1), "notes")
    svc.index(str(d2), "notes")

    full, stubs = svc.search_budgeted("document matching query keyword", "notes", full_k=-1)
    assert full == []
    assert len(stubs) == 2

    groups = svc.timeline("document matching query keyword", "notes", padding=-5000, max_groups=4)
    assert all(g["slice_start"] <= g["slice_end"] and g["slice_text"] for g in groups)
    assert svc.timeline("document matching query keyword", "notes", max_groups=-1) == []

    client = TestClient(create_app(), base_url="http://127.0.0.1:8765", raise_server_exceptions=False)
    r_zero = client.post(
        "/api/search",
        json={"query": "document matching query keyword", "corpus": "notes", "budget": True, "full_k": 0},
    )
    assert r_zero.status_code == 200
    assert r_zero.json()["hits"] == []
    assert len(r_zero.json()["stubs"]) == 2


def test_f_api_04_openai_backend_configures_bounded_timeout(monkeypatch: pytest.MonkeyPatch):
    """F-API-04b: OpenAIBackend must pass a bounded timeout and max_retries to the OpenAI client."""
    import sys
    import types

    from vecgrep.backend.embed.openai import OpenAIBackend

    captured: dict = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_mod = types.ModuleType("openai")
    monkeypatch.setattr(fake_mod, "OpenAI", _FakeOpenAI, raising=False)
    monkeypatch.setitem(sys.modules, "openai", fake_mod)

    OpenAIBackend(api_key="sk-test", model="text-embedding-3-small")
    assert captured.get("timeout") is not None and captured["timeout"] > 0
    assert captured.get("max_retries") is not None and captured["max_retries"] >= 0


def test_mcp_400_logger_records_reason_without_secrets_or_input_value(caplog):
    import asyncio
    import logging

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [
            (b"authorization", b"Bearer top-secret-token"),
            (b"mcp-protocol-version", b"2026-01-01"),
            (b"user-agent", b"test-client/1.0"),
        ],
    }
    sent: list[dict] = []

    async def fake_send(msg: dict) -> None:
        sent.append(msg)

    wrapped = mcp_server._log_mcp_400_send(scope, fake_send)
    body = json.dumps({
        "jsonrpc": "2.0",
        "id": "server-error",
        "error": {
            "code": -32602,
            "message": "Validation error: bad field [type=missing, input_value={'secret': 'nope'}]",
        },
    }).encode("utf-8")

    async def run() -> None:
        await wrapped({"type": "http.response.start", "status": 400})
        await wrapped({"type": "http.response.body", "body": body, "more_body": False})

    with caplog.at_level(logging.INFO, logger="vecgrep.mcp.calls"):
        asyncio.run(run())

    assert len(sent) == 2
    assert any("mcp_400" in rec.message and "-32602" in rec.message and "2026-01-01" in rec.message for rec in caplog.records)
    assert all("top-secret-token" not in rec.message and "nope" not in rec.message for rec in caplog.records)


def test_mcp_http_accepts_2026_07_28_initialize_and_probe_without_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    _setup_service(tmp_path, monkeypatch)
    app = create_app()
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "probe-client/1.0",
    }
    modern_headers = {
        **base_headers,
        "MCP-Protocol-Version": "2026-07-28",
    }
    modern_meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }

    with caplog.at_level(logging.INFO, logger="vecgrep.mcp.calls"), TestClient(
        app, base_url="http://127.0.0.1"
    ) as client:
        # Handshake-era initialize still succeeds cleanly.
        init_resp = client.post(
            "/mcp",
            headers=base_headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "probe-client", "version": "1.0"},
                },
            },
        )
        assert init_resp.status_code == 200, init_resp.text
        assert "serverInfo" in init_resp.json()["result"]

        # Modern 2026-07-28 stateless discover and tools/list probes succeed.
        discover_resp = client.post(
            "/mcp",
            headers={**modern_headers, "MCP-Method": "server/discover"},
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "server/discover",
                "params": {"_meta": modern_meta},
            },
        )
        assert discover_resp.status_code == 200, discover_resp.text
        discover_result = discover_resp.json()["result"]
        assert discover_result["resultType"] == "complete"
        assert "capabilities" in discover_result
        assert discover_result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "vecgrep"

        probe_resp = client.post(
            "/mcp",
            headers={**modern_headers, "MCP-Method": "tools/list"},
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/list",
                "params": {"_meta": modern_meta},
            },
        )
        assert probe_resp.status_code == 200, probe_resp.text
        probe_body = probe_resp.json()
        assert any(t["name"] == "search" for t in probe_body["result"]["tools"])

    assert not any("mcp_400" in rec.message for rec in caplog.records)


def test_mcp_http_tools_preserve_actionable_tool_errors_without_unexpected_tracebacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    from vecgrep.backend.mutation import LockTimeout
    from vecgrep.backend.store.qdrant_store import SearchBackendError

    svc, embedder = _setup_service(tmp_path, monkeypatch)
    doc = tmp_path / "sample.md"
    doc.write_text("# Sample\n\nIndexed text for MCP HTTP error tests.\n", encoding="utf-8")
    svc.index(str(doc), "notes")

    app = create_app()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    with caplog.at_level(logging.ERROR), TestClient(
        app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)
    ) as client:
        # 1. CorpusError preserves the missing corpus detail (not opaque UnexpectedToolError).
        missing = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "test", "corpus": "no-such-corpus"}},
            },
        )
        assert missing.status_code == 200
        missing_res = missing.json()["result"]
        assert missing_res["isError"] is True
        assert "no-such-corpus" in missing_res["content"][0]["text"]

        # 2. ValueError preserves the actionable validation error.
        bad_mode = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "test", "corpus": "notes", "mode": "bogus"}},
            },
        )
        assert bad_mode.status_code == 200
        bad_mode_res = bad_mode.json()["result"]
        assert bad_mode_res["isError"] is True
        assert "bogus" in bad_mode_res["content"][0]["text"].lower() or "mode" in bad_mode_res["content"][0]["text"].lower()

        # 3. EmbedBackendError surfaces safe actionable message without leaking internal URLs.
        embedder.fail_now = True
        outage = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "indexed", "corpus": "notes", "mode": "vector"}},
            },
        )
        assert outage.status_code == 200
        outage_res = outage.json()["result"]
        assert outage_res["isError"] is True
        assert "Search dependency unavailable" in outage_res["content"][0]["text"]
        assert "simulated embedding backend outage" not in outage_res["content"][0]["text"]

        # 4. batch_read isolates EmbedBackendError per sub-call so sibling calls still succeed.
        batch_outage = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "batch_read",
                    "arguments": {
                        "calls": [
                            {"tool": "list_aliases", "arguments": {}},
                            {"tool": "search", "arguments": {"query": "indexed", "corpus": "notes", "mode": "vector"}},
                        ]
                    },
                },
            },
        )
        assert batch_outage.status_code == 200
        batch_payload = json.loads(batch_outage.json()["result"]["content"][0]["text"])
        assert batch_payload["results"][1]["result"]["code"] == "search_unavailable"
        embedder.fail_now = False

        # 5. SearchBackendError and LockTimeout both convert to clean ToolError.
        for exc_obj in (SearchBackendError("qdrant internal"), LockTimeout("lock busy")):
            monkeypatch.setattr(svc, "search_with_diagnostics", lambda *_a, _e=exc_obj, **_k: (_ for _ in ()).throw(_e))
            resp = client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 14,
                    "method": "tools/call",
                    "params": {"name": "search", "arguments": {"query": "indexed", "corpus": "notes"}},
                },
            )
            assert resp.status_code == 200
            res = resp.json()["result"]
            assert res["isError"] is True
            assert "Search dependency unavailable" in res["content"][0]["text"]

    assert not any("unexpected exception" in rec.message.lower() for rec in caplog.records)


def test_call_log_sanitizes_and_caps_tool_name(caplog: pytest.LogCaptureFixture) -> None:
    import asyncio
    import logging

    from vecgrep.mcp import call_log

    class _Manager:
        async def call_tool(self, name, arguments):
            return "ok"

    class _Server:
        _tool_manager = _Manager()

    srv = _Server()
    call_log.install(srv)
    evil_name = "search\n\r\tINJECTED=" + ("x" * 200)
    with caplog.at_level(logging.INFO, logger=call_log.LOGGER_NAME):
        asyncio.run(srv._tool_manager.call_tool(evil_name, {}))

    assert len(caplog.records) == 1
    msg = caplog.records[0].message
    assert "\n" not in msg and "\r" not in msg and "\t" not in msg
    logged_tool = msg.split("tool=", 1)[1].split(" outcome=", 1)[0]
    assert len(logged_tool) == 128


def test_reload_runtime_flushes_and_closes_routes_and_mcp_services(monkeypatch) -> None:
    from vecgrep.backend.api import admin

    events: list[str] = []

    class _Client:
        def __init__(self, label: str):
            self.label = label

        def close(self) -> None:
            events.append(f"{self.label}:qdrant")

    class _Store:
        def __init__(self, label: str):
            self.client = _Client(label)

    class _Bm25:
        def __init__(self, label: str):
            self.label = label

        def close_all(self) -> None:
            events.append(f"{self.label}:bm25")

    class _Explorer:
        def __init__(self, label: str):
            self.label = label

        def close(self) -> None:
            events.append(f"{self.label}:explorer")

    class _Service:
        def __init__(self, label: str):
            self.label = label
            self.store = _Store(label)
            self.bm25 = _Bm25(label)
            self.explorer_store = _Explorer(label)

        def flush_embed_cache(self) -> None:
            events.append(f"{self.label}:flush")

    shared = _Service("shared")
    monkeypatch.setattr(routes, "_SERVICE", shared)
    monkeypatch.setattr(mcp_server, "_SVC", (123, shared))
    monkeypatch.setattr(admin, "reset_settings", lambda: events.append("reset_settings"))

    admin._reload_runtime()
    assert routes._SERVICE is None
    assert mcp_server._SVC is None
    assert events == [
        "shared:flush",
        "shared:qdrant",
        "shared:bm25",
        "shared:explorer",
        "reset_settings",
    ]





