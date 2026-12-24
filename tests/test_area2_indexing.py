"""Audit reproduction tests for Area 2: Indexing."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from vecgrep.backend.config import Settings
from vecgrep.backend.embed.base import EmbedBackend, EmbedBackendError
from vecgrep.backend.service import VecgrepService, _collection_for, _mass_loss


class _FakeEmbedder(EmbedBackend):
    name = "ollama"
    model = "nomic-embed-text"
    dim = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [(b / 127.5) - 1.0 for b in h[: self.dim]]
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out


def _make_service(tmp_path: Path, *, bm25_sqlite: bool = False) -> VecgrepService:
    settings = Settings(
        home=tmp_path / "vg_home",
        qdrant_url=None,
        bm25_backend="sqlite" if bm25_sqlite else "pickle",
    )
    svc = VecgrepService(settings=settings, ephemeral=False)
    svc._backend_cache["auto"] = _FakeEmbedder()
    return svc


def test_f_index_01_incremental_reindex_duplicates_bm25_and_retains_deleted_text(tmp_path: Path):
    """F-INDEX-01a: Incremental update appends duplicate chunk IDs into BM25Store without deleting
    old entries for modified chunks, leaving deleted text searchable in BM25 and hybrid modes."""
    svc = _make_service(tmp_path, bm25_sqlite=False)
    doc = tmp_path / "doc.md"
    sec1 = "# Section One\n\nThis first section stays completely unchanged across edits so chunk zero is reused.\n"
    sec2_old = "# Section Two\n\nThe old secret codename is XYZZYPLUGH and should vanish after editing.\n"
    doc.write_text(f"{sec1}\n{sec2_old}", encoding="utf-8")

    svc.index(str(doc), "notes", chunker_name="markdown_section")
    assert svc.store.count(_collection_for("notes")) == 2
    assert svc.bm25.count("notes") == 2

    # Edit Section Two while keeping Section One unchanged -> triggers incremental_update = True
    sec2_new = "# Section Two\n\nThe new replacement codename is FROBOZZ and replaces the old one.\n"
    doc.write_text(f"{sec1}\n{sec2_new}", encoding="utf-8")
    svc.index(str(doc), "notes", chunker_name="markdown_section")

    # Qdrant still has 2 chunks, but BM25Store appended 2 more without deleting the existing ones!
    assert svc.store.count(_collection_for("notes")) == 2
    assert svc.bm25.count("notes") == 2  # BUG: actual is 4!

    # Worse: searching for the deleted token "XYZZYPLUGH" still returns the deleted chunk text!
    ghost_hits = svc.search("XYZZYPLUGH", "notes", mode="hybrid")
    assert ghost_hits == []


def test_f_index_01_incremental_reindex_breaks_bm25_sqlite_on_next_search(tmp_path: Path):
    """F-INDEX-01b: When bm25_sqlite=True, incremental update appends duplicate rows in SQLite
    BM25, causing _ensure_bm25_loaded() on the very next search to raise CorpusError."""
    svc = _make_service(tmp_path, bm25_sqlite=True)
    doc = tmp_path / "doc.md"
    sec1 = "# Section One\n\nThis first section stays completely unchanged across edits so chunk zero is reused.\n"
    sec2_old = "# Section Two\n\nInitial version of section two before incremental edit.\n"
    doc.write_text(f"{sec1}\n{sec2_old}", encoding="utf-8")

    svc.index(str(doc), "notes", chunker_name="markdown_section")
    sec2_new = "# Section Two\n\nUpdated version of section two after incremental edit.\n"
    doc.write_text(f"{sec1}\n{sec2_new}", encoding="utf-8")
    svc.index(str(doc), "notes", chunker_name="markdown_section")

    # BUG: Next search raises CorpusError("BM25 SQLite index for 'notes' is missing or inconsistent...")
    hits = svc.search("Updated version", "notes", mode="hybrid")
    assert len(hits) >= 1


def test_f_index_02_directory_index_and_moved_file_leave_duplicate_sources(tmp_path: Path):
    """F-INDEX-02: Indexing a moved/renamed file inside a directory leaves the old path's chunks
    active in the corpus, returning duplicate hits for the same document."""
    svc = _make_service(tmp_path)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    p1 = docs_dir / "old_name.md"
    content = "# Architecture Decision\n\nWe selected SQLite WAL mode for local metadata persistence.\n"
    p1.write_text(content, encoding="utf-8")

    svc.index(str(docs_dir), "arch")
    assert svc.registry.get("arch").doc_count == 1

    # Rename file inside the watched/indexed directory and re-index the directory
    p2 = docs_dir / "new_name.md"
    p1.rename(p2)
    svc.index(str(docs_dir), "arch")

    # BUG: old_name.md is still in corpus.sources and its chunks remain in Qdrant & BM25
    corpus = svc.registry.get("arch")
    assert corpus.doc_count == 1
    assert str(p1.resolve()) not in corpus.sources


def test_source_loss_guard_uses_private_inventory_before_replacement(persistent_svc, make_doc):
    svc = persistent_svc
    files = [
        make_doc(f"archive/record-{i}.md", "---\nstatus: retired\n---\n" if i == 0
                 else f"Original indexed material for record {i}.")
        for i in range(51)
    ]
    root = files[0].parent
    svc.index(str(root), "archive")
    before = svc.registry.get("archive")
    assert len(before.sources) == 51
    assert len(svc.discovery_corpus("archive").sources) == 50
    root.rename(root.with_name("offline"))
    root.mkdir()

    failed = []
    assert svc.index(str(root), "archive", failed=failed) == (0, 0, 0)
    assert svc.registry.get("archive") == before
    assert svc.bm25.count("archive") == svc.store.count(_collection_for("archive")) == 51
    assert len(failed) == 1 and failed[0].startswith("source_loss_guard: refused=51 ")
    assert str(root) not in failed[0]

    # A changed survivor must not be replaced before the guard runs.
    extra = make_doc("offline/anchor.md", "Original anchor text remains searchable.")
    root.rmdir()
    extra.parent.rename(root)
    svc.index(str(root), "archive")
    before = svc.registry.get("archive")
    for path in files:
        path.unlink()
    (root / "anchor.md").write_text("Unexpected replacement text.")
    for batch in (False, True):
        failed = []
        if batch:
            svc.index_many([str(root)], "archive", failed=failed)
        else:
            svc.index(str(root), "archive", force=True, failed=failed)
        assert failed == ["source_loss_guard: refused=51 reason=mass_loss"]
        assert svc.registry.get("archive") == before
        assert svc.search("anchor", "archive", mode="bm25")


@pytest.mark.parametrize("fault", [
    "unmounted", "unreadable", "partial", "stat", "missing", "truncated", "listing",
])
def test_directory_guard_blocks_uncertain_inventory(svc, make_doc, monkeypatch, fault):
    dead = make_doc("root/dead.md", "Original evidence should survive.")
    live = make_doc("root/live.md", "A second registered source.")
    root = live.parent
    svc.index(str(root), "notes")
    before = svc.registry.get("notes")
    dead.unlink()
    if fault in {"unmounted", "missing"}:
        root.rename(root.with_name("offline"))
        if fault == "unmounted":
            root.mkdir()
    elif fault == "truncated":
        monkeypatch.setattr(os, "walk", lambda *a, **kw: iter([(str(root), [], [])]))
    elif fault == "listing":
        iterdir = Path.iterdir

        def denied_listing(path):
            if path == root:
                raise PermissionError("no listing")
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", denied_listing)
    elif fault == "partial":
        walk = os.walk

        def interrupted(path, *args, onerror=None, **kwargs):
            yield from walk(path, *args, **kwargs)
            if onerror:
                onerror(PermissionError("partial walk"))

        monkeypatch.setattr(os, "walk", interrupted)
    else:
        original = Path.stat

        def denied(path, *args, **kwargs):
            if path == (root if fault == "unreadable" else dead):
                raise PermissionError("no access")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", denied)
    failed = []
    svc.index(str(root), "notes", failed=failed)
    assert svc.registry.get("notes") == before
    assert len(failed) == 1 and failed[0].startswith("source_loss_guard:")
    assert str(dead) not in failed[0]


@pytest.mark.parametrize("missing,total,blocked", [
    (50, 51, False), (51, 51, True), (51, 1020, False), (51, 1019, True),
])
def test_source_loss_guard_threshold(missing, total, blocked):
    assert _mass_loss(missing, total) is blocked


def test_directory_guard_rechecks_before_pruning(svc, make_doc, monkeypatch):
    dead = make_doc("docs/dead.md", "A previously indexed source.")
    live = make_doc("docs/live.md", "An unchanged source survives.")
    svc.index(str(dead.parent), "notes")
    dead.unlink()
    live.write_text("An update during this pass.")
    upsert = svc.store.upsert

    def swap_root(*args, **kwargs):
        upsert(*args, **kwargs)
        dead.parent.rename(dead.parent.with_name("offline"))
        dead.parent.mkdir()

    monkeypatch.setattr(svc.store, "upsert", swap_root)
    failed = []
    svc.index(str(dead.parent), "notes", failed=failed)
    assert failed and failed[0].startswith("source_loss_guard:")
    assert set(svc.registry.get("notes").sources) == {str(dead), str(live)}


def test_directory_guard_preserves_registry_on_incomplete_source_list(svc, make_doc):
    first = make_doc("docs/first.md", "Original source for the test.")
    make_doc("docs/second.md", "Evidence omitted from the inventory.")
    svc.index(str(first.parent), "notes")
    damaged = svc.registry.get("notes")
    damaged.sources.remove(str(first))
    svc.registry.upsert(damaged)
    first.unlink()
    failed = []
    svc.index(str(first.parent), "notes", failed=failed)
    assert failed and "incomplete_registry" in failed[0]
    assert svc.reconcile()[0]["action"] == "purge_refused"
    assert svc.registry.get("notes") == damaged


def test_directory_guard_verifies_removal_outside_include(svc, make_doc):
    dead = make_doc("root/private.md", "---\nstatus: retired\n---\nWithheld evidence.")
    live = make_doc("root/live.txt", "Ordinary surviving source.")
    svc.index(str(dead.parent), "notes")
    dead.unlink()
    failed = []
    svc.index(str(dead.parent), "notes", include="*.txt", failed=failed)
    assert not failed
    assert svc.registry.get("notes").sources == [str(live)]
    assert svc.bm25.count("notes") == svc.store.count(_collection_for("notes")) == 1
    svc.delete_source("notes", str(live))
    assert not svc.registry.get("notes").sources


def test_f_index_03_bm25_bulk_unlinks_dirty_marker_on_exception(tmp_path: Path):
    """F-INDEX-03: BM25Store.bulk() deletes the .dirty crash marker in finally even when an
    exception aborts the block before _persist_now() runs."""
    svc = _make_service(tmp_path)
    with pytest.raises(RuntimeError, match="simulated crash mid-batch"), svc.bm25.bulk("notes"):
        svc.bm25.upsert(
            "notes",
            ["c1"],
            ["important indexed text that never reached disk"],
            [{"corpus": "notes", "source_id": "a.md", "chunk_index": 0, "text": "important"}],
        )
        raise RuntimeError("simulated crash mid-batch")

    # Because _persist_now("notes") was skipped on exception, the on-disk sidecar is missing/stale,
    # so "notes" MUST remain in dirty_corpora() so the next startup rebuilds BM25 from Qdrant.
    # BUG: finally unlinked the .dirty marker even though _persist_now never ran!
    assert "notes" in svc.bm25.dirty_corpora()


def test_f_index_04_migrate_corpus_destroys_live_corpus_on_mid_migration_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """F-INDEX-04: migrate_corpus deletes the live corpus before copying points from the temporary
    migration collection, without holding locks.write(name) or writing a crash journal. Any error
    during the post-delete copy permanently loses the corpus from the registry."""
    svc = _make_service(tmp_path)
    doc = tmp_path / "doc.md"
    doc.write_text("# Doc\n\nImportant content that must survive failed migration.\n", encoding="utf-8")
    svc.index(str(doc), "notes")
    assert svc.registry.has("notes")

    import vecgrep.backend.service as svc_mod

    replacement = _FakeEmbedder()
    replacement.model = "bge-m3"
    monkeypatch.setattr(svc_mod, "get_embed_backend", lambda *a, **kw: replacement)
    # Simulate an exception right after delete_corpus(name) when scrolling temp collection
    orig_client = svc.store.client
    orig_scroll = orig_client.scroll

    failed = False
    def _boom_scroll(*args, **kwargs):
        nonlocal failed
        if not failed and not svc.registry.has("notes") and kwargs.get("collection_name") == _collection_for("__migrate__notes__") and kwargs.get("with_vectors"):
            failed = True
            raise RuntimeError("simulated crash after delete_corpus during migration")
        return orig_scroll(*args, **kwargs)

    monkeypatch.setattr(orig_client, "scroll", _boom_scroll)
    with pytest.raises(RuntimeError, match="simulated crash"):
        svc.migrate_corpus("notes", to_backend="ollama", to_model="bge-m3")

    # Even after recovery, the original "notes" corpus was permanently deleted!
    svc.store.client.close()
    restored = _make_service(tmp_path)
    restored.recover_pending_mutations()
    assert restored.registry.has("notes")
    assert restored.store.count(_collection_for("notes")) == 1
    assert restored.registry.get("notes").embed_model == "bge-m3"
    assert restored.search("Important", "notes", mode="bm25")
    restored.store.client.close()



def test_f_index_05_failed_force_index_leaves_embed_cache_bypass_stuck_true(tmp_path: Path):
    """F-INDEX-05: _index_locked sets backend.bypass = True without try/finally; if indexing raises,
    the shared CachedBackend stays in bypass=True mode permanently."""
    calls = 0

    class _CountingEmbedder(_FakeEmbedder):
        should_fail = False

        def embed(self, texts: list[str]) -> list[list[float]]:
            nonlocal calls
            calls += 1
            if self.should_fail:
                raise EmbedBackendError("simulated transient ollama failure")
            return super().embed(texts)

    settings = Settings(home=tmp_path / "vg_home", qdrant_url=None)
    raw_backend = _CountingEmbedder()
    svc = VecgrepService(settings=settings, ephemeral=False)
    # Register CachedBackend wrapping raw_backend in svc._backend_cache
    from vecgrep.backend.embed.cache import CachedBackend

    assert svc._embed_cache is not None
    cached_backend = CachedBackend(raw_backend, svc._embed_cache)
    svc._backend_cache["ollama:nomic-embed-text"] = cached_backend
    svc._backend_cache["auto"] = cached_backend

    doc = tmp_path / "note.md"
    doc.write_text("# Note\n\nCached text for embedding cache verification test.\n", encoding="utf-8")

    # Initial index warms the embedding cache
    svc.index(str(doc), "notes")
    assert cached_backend.bypass is False

    # Now a force=True index fails mid-flight
    raw_backend.should_fail = True
    with pytest.raises(EmbedBackendError):
        svc.index(str(doc), "notes", force=True)

    # BUG: cached_backend.bypass was never restored to False!
    assert cached_backend.bypass is False


def test_unrelated_bad_inputs_do_not_block_new_files(svc, make_doc):
    good = make_doc("mixed/good.md", "an ordinary document")
    make_doc("mixed/bad.md", "---\nstatus: draft\nstatus: retired\n---\ninvalid")
    (good.parent / "broken.md").symlink_to(good.parent / "unavailable")
    failed = []
    svc.index(str(good.parent), "mixed", failed=failed)
    assert svc.registry.get("mixed").sources == [str(good)]
    assert failed


def test_verified_subtree_removal_with_a_live_sibling(svc, make_doc):
    kept = make_doc("tree/kept.md", "unchanged")
    gone = make_doc("tree/old/gone.md", "retired project")
    root = kept.parent
    svc.index(str(root), "tree")
    gone.parent.rename(root.parent / "elsewhere")
    fresh = make_doc("tree/new.md", "additional project")
    svc.index(str(root), "tree")
    assert set(svc.registry.get("tree").sources) == {str(kept), str(fresh)}


def test_redaction_failure_aborts_directory_index_instead_of_dropping_file(svc, make_doc, monkeypatch):
    """A failure inside redact_document during a directory walk must abort indexing, never silently drop the file."""
    from vecgrep.backend import service as service_mod

    first = make_doc("redact_err/a.md", "first clean document content")
    second = make_doc("redact_err/b.md", "second document triggering redaction error")

    orig_redact = service_mod.redact_document

    def _failing_redact(doc):
        if doc.source_id.endswith("b.md"):
            raise RuntimeError("simulated redaction crash")
        return orig_redact(doc)

    monkeypatch.setattr(service_mod, "redact_document", _failing_redact)
    with pytest.raises(RuntimeError, match="simulated redaction crash"):
        svc.index(str(first.parent), "redact_err")
    assert not svc.registry.has("redact_err") or str(second) not in svc.registry.get("redact_err").sources


def test_prewarm_loaded_docs_revalidates_on_file_edit(svc, make_doc):
    """Incremental re-index reuses prewarmed docs when unchanged and picks up edits when modified."""
    a = make_doc("reuse/a.md", "initial alpha body text")
    b = make_doc("reuse/b.md", "initial beta body text")
    root = a.parent

    d1, c1, s1 = svc.index(str(root), "reuse")
    assert d1 == 2 and c1 >= 2 and s1 == 0

    # Unchanged re-index skips both cleanly.
    d2, c2, s2 = svc.index(str(root), "reuse")
    assert d2 == 0 and c2 == 0 and s2 == 2

    # Editing a file invalidates stat version and updates indexed content.
    a.write_text("updated alpha gamma unique_marker_42\n", encoding="utf-8")
    d3, c3, s3 = svc.index(str(root), "reuse")
    assert d3 == 1 and c3 >= 1 and s3 == 1
    hits = svc.search("unique_marker_42", "reuse", mode="bm25")
    assert any(h.source_id == str(a) for h in hits)
