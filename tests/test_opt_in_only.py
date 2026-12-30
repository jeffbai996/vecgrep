"""Opt-in-only and retired docs stay behind the shared-audience boundary across
every read tool.

Invariants under test:
  - `opt-in-only` / `quarantine` docs are hidden from shared audiences across
    search, timeline, incident, compare, browse, related (seed and neighbour),
    get_source, get_chunk_window, explorer_source, explore, list_corpora,
    corpus_stats, summarize_corpus and filterable_fields — even when the shared
    caller supplies an exact title, id, source_id, source glob or chunk_id
  - private audiences read active opt-in-only docs in ordinary reads without
    naming them
  - `status: retired` docs are hidden from shared audiences unconditionally
    (even with include_superseded=True, meta.status=retired or
    include_retired=True), and hidden from private audiences unless explicitly
    requested (meta.status=retired in search, include_retired=True in
    get_source / get_chunk_window / browse)
  - explorer cache entries do not leak between private and shared audiences
  - MCP batch_read (2+ concurrent calls) preserves the caller's private
    audience and OAuth auth context instead of downgrading worker threads
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from vecgrep.backend.privacy import (
    is_opt_in_only,
    is_retired,
    is_withheld,
    opt_in_hidden,
)


def _doc(path: Path, body: str, tags: str = "", title: str = "", status: str = "active") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fm = f"status: {status}\n"
    if title:
        fm += f"title: {title}\nid: {path.stem}\n"
    if tags:
        fm += f"tags: [{tags}]\n"
    if status == "retired":
        fm += "retired_at: 2026-11-01T00:00:00+00:00\nretired_reason: synthetic archival note\n"
    path.write_text(f"---\n{fm}---\n\n{body}\n")
    return path


@pytest.fixture
def seeded(svc, tmp_path):
    d = tmp_path / "docs"
    svc.index(str(_doc(d / "private-doc.md", "walrus household boundaries plan",
                       tags="family, quarantine, opt-in-only",
                       title="private-walrus-plan")), "ext")
    svc.index(str(_doc(d / "public-doc.md", "walrus household grocery plan",
                       tags="family")), "ext")
    return svc


def _names(hits) -> set[str]:
    return {os.path.basename(h.source_id) for h in hits}


# ── the predicate ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tags", [["quarantine"], ["opt-in-only"],
                                  ["family", "Opt-In-Only"], "family, quarantine"])
def test_either_tag_marks_a_doc_opt_in_only(tags):
    assert is_opt_in_only({"tags": tags})


@pytest.mark.parametrize("meta", [{}, {"tags": []}, {"tags": ["family"]},
                                  {"tags": None}, {"tags": "family"}])
def test_docs_without_either_tag_are_not_opt_in_only(meta):
    assert not is_opt_in_only(meta)


def test_shared_audience_cannot_opt_in_by_filter():
    meta = {"tags": ["opt-in-only"], "title": "private-walrus-plan", "id": "external-abc123"}
    sid = "/w/external/external-abc123.md"
    for flt in ("source:*", "source:*/external/*", "source:*external-abc123*",
                "source_path:*external-abc123.md", "meta.title=private-walrus-plan",
                "meta.id=external-abc123"):
        assert opt_in_hidden(meta, sid, [flt])
        assert is_withheld(meta)


def test_retired_predicate_and_shared_block():
    retired = {"status": "retired"}
    assert is_retired(retired)
    assert is_withheld(retired)
    assert is_withheld(retired, include_retired=True)
    from vecgrep.backend.privacy import audience
    with audience(private=True):
        assert is_withheld(retired)
        assert not is_withheld(retired, include_retired=True)


def test_a_negated_filter_never_opts_in():
    meta = {"tags": ["opt-in-only"], "title": "t"}
    assert opt_in_hidden(meta, "/w/x.md", ["-meta.title=t"])
    assert opt_in_hidden(meta, "/w/x.md", ["-source:*x*"])


# ── search ───────────────────────────────────────────────────────────────────

def test_unscoped_search_drops_an_opt_in_only_doc(seeded):
    assert _names(seeded.search("walrus household plan", top_k=10)) == {"public-doc.md"}


def test_naming_the_corpus_is_not_naming_the_doc(seeded):
    hits = seeded.search("walrus household plan", corpus_name="ext", top_k=10)
    assert _names(hits) == {"public-doc.md"}


@pytest.mark.parametrize("flt", ["meta.title=private-walrus-plan",
                                 "meta.id=private-doc",
                                 "source:*private-doc*",
                                 "source_path:*private-doc.md"])
def test_shared_filter_naming_the_doc_does_not_bypass_gate(seeded, flt):
    hits = seeded.search("walrus household plan", filters=[flt], top_k=10)
    assert "private-doc.md" not in _names(hits)


@pytest.mark.parametrize("flt", ["source:*", "meta.status=active", "corpus:ext",
                                 "meta.title=something-else"])
def test_a_filter_that_does_not_name_the_doc_keeps_it_hidden(seeded, flt):
    hits = seeded.search("walrus household plan", filters=[flt], top_k=10)
    assert "private-doc.md" not in _names(hits)


def test_timeline_and_compare_inherit_the_gate(seeded):
    groups = seeded.timeline("walrus household plan", top_k=10)
    assert all("private-doc" not in g["source_id"] for g in groups)
    diff = seeded.compare("walrus household plan", "ext")
    flat = repr(diff)
    assert "private-doc" not in flat


# ── the other readers ────────────────────────────────────────────────────────

def test_related_never_offers_an_opt_in_only_neighbour(seeded):
    seed = next(h for h in seeded.search("walrus grocery", corpus_name="ext", top_k=5)
                if "public-doc" in h.source_id)
    near = seeded.related(seed.chunk_id, "ext", top_k=10)
    assert all("private-doc" not in r.source_id for r in near)


def test_browse_and_direct_id_reads_enforce_shared_boundary(seeded):
    from vecgrep.backend.privacy import audience
    from vecgrep.backend.store.corpora import CorpusError

    with audience(private=True):
        priv_hit = next(h for h in seeded.search("walrus boundaries", corpus_name="ext", top_k=10)
                        if "private-doc" in h.source_id)
        assert seeded.get_source("ext", priv_hit.source_id) is not None
        assert seeded.get_chunk_window("ext", priv_hit.chunk_id, 200) is not None

    by_date = seeded.browse("ext", since="2000-01-01")
    assert all("private-doc" not in g["source_id"] for g in by_date)
    assert seeded.browse("ext", source_path="*private-doc*") == []
    assert seeded.get_source("ext", priv_hit.source_id) is None
    assert seeded.get_chunk_window("ext", priv_hit.chunk_id, 200) is None
    assert seeded.incident("walrus boundaries", corpus_name="ext") is None or all(
        "private-doc" not in s for s in seeded.incident("walrus boundaries", corpus_name="ext")["sources"]
    )
    with pytest.raises(CorpusError, match="not found"):
        seeded.related(priv_hit.chunk_id, "ext", top_k=5)


def test_corpus_summary_leaves_it_out(seeded):
    summary = seeded.summarize_corpus("ext", sample=50)
    assert all("private-doc" not in s["source_id"] for s in summary["sample_chunks"])
    assert all("private-doc" not in sid for sid, _ in summary["top_sources"])


def test_discovery_metadata_and_named_read(seeded):
    catalog = seeded.list_corpora()[0]
    public = next(sid for sid in catalog.sources if sid.endswith("public-doc.md"))
    private = str(Path(public).with_name("private-doc.md"))
    for inventory in (catalog, seeded.filterable_fields("ext"), seeded.corpus_stats("ext"),
                      seeded.explore("ext", query="private-doc")):
        assert "private-doc" not in repr(inventory)
        assert "private-walrus-plan" not in repr(inventory)
    assert seeded.explorer_source("ext", private) is None
    assert seeded.explorer_source("ext", public)["source_id"] == public


# ── private audience ─────────────────────────────────────────────────────────
# The gate holds for shared audiences. The owner's own chat (a private
# audience) reads opt-in-only docs like any other.

def test_a_private_audience_finds_the_doc_without_naming_it(seeded):
    from vecgrep.backend.privacy import audience
    with audience(private=True):
        assert "private-doc.md" in _names(seeded.search("walrus household plan", top_k=10))
        summary = seeded.summarize_corpus("ext", sample=50)
        by_date = seeded.browse("ext", since="2000-01-01")
    assert any("private-doc" in sid for sid, _ in summary["top_sources"])
    assert any("private-doc" in g["source_id"] for g in by_date)
    assert _names(seeded.search("walrus household plan", top_k=10)) == {"public-doc.md"}


def test_a_resolver_can_mark_the_request_private(seeded, monkeypatch):
    from vecgrep.backend import privacy
    monkeypatch.setattr(privacy, "_RESOLVERS", [lambda: True])
    assert "private-doc.md" in _names(seeded.search("walrus household plan", top_k=10))
    with privacy.audience(private=False):
        assert "private-doc.md" not in _names(seeded.search("walrus household plan", top_k=10))


def test_a_failing_resolver_leaves_the_audience_shared(monkeypatch):
    from vecgrep.backend import privacy

    def broken():
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(privacy, "_RESOLVERS", [broken])
    assert privacy.private_audience() is False


def test_the_rest_header_marks_only_api_reads_private():
    import asyncio

    from vecgrep.backend.auth.ingress import PRIVATE_INGRESS
    from vecgrep.backend.auth.rest import RestAudienceMiddleware
    from vecgrep.backend.privacy import private_audience
    seen = []

    async def app(scope, receive, send):
        seen.append(private_audience())

    async def call(path, value, *, peer="127.0.0.1", private_ingress=True, extra_headers=()):
        headers = [(b"x-vecgrep-audience", value)] if value is not None else []
        headers.extend(extra_headers)
        scope = {
            "type": "http",
            "path": path,
            "headers": headers,
            "client": (peer, 50000),
        }
        if private_ingress is not None:
            scope[PRIVATE_INGRESS] = private_ingress
        await RestAudienceMiddleware(app)(scope, None, None)

    for path, value in [("/api/search", b"private"), ("/api/search", b"shared"),
                        ("/api/search", None), ("/mcp/", b"private")]:
        asyncio.run(call(path, value))
    assert seen == [True, False, False, False]

    # IPv6 exact loopback also works on private ingress.
    seen.clear()
    asyncio.run(call("/api/search", b"private", peer="::1"))
    assert seen == [True]

    # Spoofed/non-direct/proxied/public/cross-origin REST callers stay shared.
    spoof_cases = [
        {"peer": "192.0.2.10"},
        {"peer": "127.0.0.2"},
        {"private_ingress": False},
        {"private_ingress": None},
        {"extra_headers": [(b"x-forwarded-for", b"192.0.2.10")]},
        {"extra_headers": [(b"forwarded", b"for=192.0.2.10")]},
        {"extra_headers": [(b"x-forwarded-host", b"proxy.example")]},
        {"extra_headers": [(b"x-forwarded-proto", b"https")]},
        {"extra_headers": [(b"tailscale-user-login", b"owner@example.test")]},
        {"extra_headers": [(b"tailscale-headers-info", b"https://tailscale.com/s/serve-headers")]},
        {"extra_headers": [(b"tailscale-funnel-request", b"?1")]},
        {"extra_headers": [(b"host", b"127.0.0.1:8765"), (b"origin", b"https://evil.example")]},
    ]
    for kwargs in spoof_cases:
        seen.clear()
        asyncio.run(call("/api/search", b"private", **kwargs))
        assert seen == [False], f"Expected shared audience for {kwargs}"


def test_rest_api_search_blocks_spoofed_private_audience_end_to_end(seeded, monkeypatch):
    from fastapi.testclient import TestClient

    from vecgrep.backend import config as cfg_mod
    from vecgrep.backend.api import routes
    from vecgrep.backend.main import create_app

    monkeypatch.setenv("VECGREP_API_TOKEN", "t" * 40)
    monkeypatch.setattr(cfg_mod, "_settings", None)
    monkeypatch.setattr(routes, "_SERVICE", seeded)
    auth = {"Authorization": "Bearer " + "t" * 40, "X-Vecgrep-Audience": "private"}
    body = {"query": "walrus household plan", "corpus": "ext", "mode": "bm25", "rerank": False}
    with TestClient(create_app(), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000)) as local:
        direct_hits = local.post("/api/search", json=body, headers=auth).json()["hits"]
        assert any("private-doc.md" in h["source_id"] for h in direct_hits)

        proxied_hits = local.post(
            "/api/search", json=body, headers={**auth, "X-Forwarded-For": "192.0.2.10"}
        ).json()["hits"]
        assert all("private-doc.md" not in h["source_id"] for h in proxied_hits)

    with TestClient(create_app(), base_url="http://127.0.0.1:8765", client=("127.0.0.2", 50000)) as other_lo:
        other_hits = other_lo.post("/api/search", json=body, headers=auth).json()["hits"]
        assert all("private-doc.md" not in h["source_id"] for h in other_hits)

    with TestClient(create_app(), base_url="http://127.0.0.1:8765", client=("192.0.2.20", 50000)) as remote:
        remote_hits = remote.post("/api/search", json=body, headers=auth).json()["hits"]
        assert all("private-doc.md" not in h["source_id"] for h in remote_hits)


def test_the_owners_oauth_clients_are_a_private_audience(monkeypatch):
    from types import SimpleNamespace

    from mcp.server.auth.middleware import auth_context

    from vecgrep.mcp import server
    clients = {"c-claude": ["https://claude.ai/api/mcp/auth_callback"],
               "c-google": ["https://oauth-redirect.example.com/r/x"]}
    store = SimpleNamespace(get_client=lambda cid: SimpleNamespace(redirect_uris=clients.get(cid)))
    monkeypatch.setattr(server, "_PROVIDER", SimpleNamespace(store=store))
    token = {"value": None}
    monkeypatch.setattr(auth_context, "get_access_token", lambda: token["value"])

    def caller(client_id):
        token["value"] = None if client_id is None else SimpleNamespace(client_id=client_id)
        return server._private_oauth_caller()

    monkeypatch.delenv("VECGREP_PRIVATE_OAUTH_CLIENTS", raising=False)
    assert caller("c-claude") is False
    monkeypatch.setenv("VECGREP_PRIVATE_OAUTH_CLIENTS", "redirect:claude.ai, c-exact")
    assert caller("c-claude") is True
    assert caller("c-exact") is True
    assert caller("c-google") is False
    assert caller("c-unknown") is False
    assert caller(None) is False


# ── explorer cache isolation, retired parity, and batch_read contextvars ─────

def test_explorer_cache_does_not_leak_between_private_and_shared(seeded):
    from vecgrep.backend.privacy import audience

    with audience(private=True):
        priv_catalog = seeded.list_corpora()[0]
        priv_explore = seeded.explore("ext", query="private-doc")
    assert any("private-doc" in sid for sid in priv_catalog.sources)
    assert "private-doc" in repr(priv_explore)

    shared_catalog = seeded.list_corpora()[0]
    shared_explore = seeded.explore("ext", query="private-doc")
    assert all("private-doc" not in sid for sid in shared_catalog.sources)
    assert "private-doc" not in repr(shared_explore)


def test_retired_doc_parity_for_shared_and_private(svc, tmp_path):
    from vecgrep.backend.privacy import audience
    from vecgrep.backend.store.corpora import CorpusError

    d = tmp_path / "docs"
    svc.index(str(_doc(d / "active-doc.md", "albatross harbour active roster",
                       title="active-roster", status="active")), "ext")
    svc.index(str(_doc(d / "superseded-doc.md", "albatross harbour superseded roster",
                       title="old-roster", status="superseded")), "ext")
    svc.index(str(_doc(d / "retired-doc.md", "albatross harbour retired roster",
                       title="retired-roster", status="retired")), "ext")

    with audience(private=True):
        assert _names(svc.search("albatross harbour roster", corpus_name="ext", top_k=10)) == {"active-doc.md"}
        sup_outcome = svc.search_with_diagnostics(
            "albatross harbour roster", corpus_name="ext", include_superseded=True, top_k=10,
        )
        assert _names(sup_outcome.results) == {"active-doc.md", "superseded-doc.md"}
        assert sup_outcome.diagnostics.get("retired_excluded", 0) >= 1
        ret_hits = svc.search(
            "albatross harbour roster", corpus_name="ext",
            filters=["meta.status=retired"], top_k=10,
        )
        assert _names(ret_hits) == {"retired-doc.md"}
        ret_hit = ret_hits[0]
        assert svc.get_source("ext", ret_hit.source_id) is None
        assert svc.get_source("ext", ret_hit.source_id, include_retired=True) is not None
        assert svc.get_chunk_window("ext", ret_hit.chunk_id, 200) is None
        assert svc.get_chunk_window("ext", ret_hit.chunk_id, 200, include_retired=True) is not None
        assert all("retired-doc" not in g["source_id"] for g in svc.browse("ext", since="2000-01-01"))
        assert any(
            "retired-doc" in g["source_id"]
            for g in svc.browse("ext", since="2000-01-01", include_retired=True)
        )

    # Shared audience: retired doc stays invisible across every surface and flag.
    assert _names(svc.search("albatross harbour roster", corpus_name="ext", include_superseded=True, top_k=10)) == {
        "active-doc.md", "superseded-doc.md",
    }
    assert svc.search("albatross harbour roster", corpus_name="ext", filters=["meta.status=retired"], top_k=10) == []
    assert svc.get_source("ext", ret_hit.source_id) is None
    assert svc.get_source("ext", ret_hit.source_id, include_retired=True) is None
    assert svc.get_chunk_window("ext", ret_hit.chunk_id, 200) is None
    assert svc.get_chunk_window("ext", ret_hit.chunk_id, 200, include_retired=True) is None
    assert svc.browse("ext", source_path="*retired-doc*", include_retired=True) == []
    with pytest.raises(CorpusError, match="not found"):
        svc.related(ret_hit.chunk_id, "ext", top_k=5)
    assert all("retired-doc" not in sid for sid in svc.list_corpora()[0].sources)


def test_mcp_batch_read_preserves_private_oauth_context_and_audience_parity(seeded, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mcp.server.auth.middleware import auth_context

    from vecgrep.mcp import server

    d = tmp_path / "extra"
    seeded.index(str(_doc(d / "retired-note.md", "walrus retired archived note",
                          title="retired-walrus", status="retired")), "ext")
    monkeypatch.setattr(server, "_svc", lambda: seeded)
    monkeypatch.setenv("VECGREP_PRIVATE_OAUTH_CLIENTS", "owner-client")
    monkeypatch.setattr(server, "_PROVIDER", SimpleNamespace(store=SimpleNamespace(get_client=lambda _: None)))

    # Locate private + retired ids under private OAuth token.
    owner_user = SimpleNamespace(access_token=SimpleNamespace(client_id="owner-client", scopes=["read"]))
    tok = auth_context.auth_context_var.set(owner_user)
    try:
        priv_hit = next(h for h in seeded.search("walrus boundaries", corpus_name="ext", top_k=10)
                        if "private-doc" in h.source_id)
        ret_hit = next(h for h in seeded.search("walrus retired", corpus_name="ext",
                                                filters=["meta.status=retired"], top_k=10))

        # 3 concurrent calls trigger ThreadPoolExecutor in _run_batch_read.
        priv_batch = json.loads(server._run_batch_read([
            {"tool": "search", "arguments": {"query": "walrus household plan", "corpus": "ext",
                                             "include_superseded": True, "budget": False}},
            {"tool": "get_source", "arguments": {"corpus": "ext", "source_id": priv_hit.source_id}},
            {"tool": "get_chunk", "arguments": {"corpus": "ext", "chunk_id": ret_hit.chunk_id,
                                                "include_retired": True}},
            {"tool": "get_source", "arguments": {"corpus": "ext", "source_id": ret_hit.source_id}},
        ]))["results"]
    finally:
        auth_context.auth_context_var.reset(tok)

    search_res = priv_batch[0]["result"]
    assert "private-doc.md" in {os.path.basename(h["source_id"]) for h in search_res["hits"]}
    assert search_res["search_info"]["audience"] == "private"
    assert search_res["search_info"]["retired_excluded"] >= 1
    assert priv_batch[1]["result"]["metadata"]["title"] == "private-walrus-plan"
    assert priv_batch[2]["result"]["source_id"] == ret_hit.source_id
    assert "error" in priv_batch[3]["result"]

    # Budgeted mode also carries audience-scoped exclusion diagnostics.
    tok2 = auth_context.auth_context_var.set(owner_user)
    try:
        priv_budget = json.loads(server._run_search({
            "query": "walrus household plan",
            "corpus": "ext",
            "include_superseded": True,
            "budget": True,
        }))
    finally:
        auth_context.auth_context_var.reset(tok2)
    assert priv_budget["search_info"]["audience"] == "private"
    assert priv_budget["search_info"]["retired_excluded"] >= 1

    # Without the owner token, batch_read stays shared and reveals no exclusion counts.
    shared_batch = json.loads(server._run_batch_read([
        {"tool": "search", "arguments": {"query": "walrus household plan", "corpus": "ext",
                                         "include_superseded": True, "budget": False}},
        {"tool": "get_source", "arguments": {"corpus": "ext", "source_id": priv_hit.source_id}},
        {"tool": "get_chunk", "arguments": {"corpus": "ext", "chunk_id": priv_hit.chunk_id}},
        {"tool": "get_chunk", "arguments": {"corpus": "ext", "chunk_id": ret_hit.chunk_id,
                                            "include_retired": True}},
    ]))["results"]
    shared_search = shared_batch[0]["result"]
    assert {os.path.basename(h["source_id"]) for h in shared_search["hits"]} == {"public-doc.md"}
    assert shared_search["search_info"]["audience"] == "shared"
    for secret_key in ("retired_excluded", "expired_excluded", "withheld_count", "vector_below_floor_only"):
        assert secret_key not in shared_search["search_info"]
    assert "error" in shared_batch[1]["result"]
    assert "error" in shared_batch[2]["result"]
    assert "error" in shared_batch[3]["result"]


def test_shared_search_bm25_max_does_not_reflect_withheld_doc(svc, tmp_path):
    from vecgrep.backend.privacy import audience

    d = tmp_path / "docs"
    svc.index(str(_doc(
        d / "private-heavy.md",
        " ".join(["quartzite"] * 12) + " quarry ledger",
        tags="quarantine",
        title="heavy-quarry",
    )), "ext")
    svc.index(str(_doc(
        d / "public-light.md",
        "quartzite pebble note in garden",
        title="garden-note",
    )), "ext")

    with audience(private=True):
        priv_hits = svc.search("quartzite quarry", corpus_name="ext", mode="hybrid", explain=True, top_k=10)
        priv_max = max(h.explain.get("bm25_max", 0.0) for h in priv_hits)

    shared_hits = svc.search("quartzite quarry", corpus_name="ext", mode="hybrid", explain=True, top_k=10)
    assert _names(shared_hits) == {"public-light.md"}
    shared_max = shared_hits[0].explain["bm25_max"]
    assert shared_max == pytest.approx(shared_hits[0].explain["bm25_score"])
    assert shared_max < priv_max


def test_quoted_tags_and_retired_status_are_recognized():
    assert is_opt_in_only({"tags": "['opt-in-only', 'family']"})
    assert is_opt_in_only({"tags": ["'quarantine'"]})
    assert is_opt_in_only({"tags": ['"opt-in-only"']})
    assert is_retired({"status": '"retired"'})
    assert is_retired({"status": "'retired'"})
    assert not is_retired({"status": "'retired\""})
