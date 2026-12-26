from __future__ import annotations

import hashlib
import multiprocessing
import threading
import time
from pathlib import Path

import pytest

from vecgrep.backend.mutation import CorpusLocks, LockTimeout, LockUpgradeError


def _col(name: str) -> str:
    from vecgrep.backend.service import _collection_for

    return _collection_for(name)


# ── test_mutation_locks ──

def _hold_writer(root: str, corpus: str, ready, release) -> None:
    locks = CorpusLocks(Path(root))
    with locks.write(corpus):
        ready.set()
        release.wait(10)


def _time_writer(root: str, corpus: str, ready, waiting, output) -> None:
    locks = CorpusLocks(Path(root))
    ready.wait(10)
    waiting.set()
    started = time.monotonic()
    with locks.write(corpus):
        output.put(time.monotonic() - started)


def test_same_corpus_writers_serialize_across_processes(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, waiting, release, output = ctx.Event(), ctx.Event(), ctx.Event(), ctx.Queue()
    first = ctx.Process(target=_hold_writer, args=(str(tmp_path), "notes", ready, release))
    second = ctx.Process(target=_time_writer, args=(str(tmp_path), "notes", ready, waiting, output))
    first.start()
    second.start()
    assert ready.wait(10)
    assert waiting.wait(10)
    time.sleep(0.2)
    assert output.empty()
    release.set()
    assert output.get(timeout=5) >= 0.15
    first.join(5)
    second.join(5)
    assert first.exitcode == second.exitcode == 0


def test_different_corpora_do_not_block_each_other(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    ready, waiting, release, output = ctx.Event(), ctx.Event(), ctx.Event(), ctx.Queue()
    first = ctx.Process(target=_hold_writer, args=(str(tmp_path), "alpha", ready, release))
    second = ctx.Process(target=_time_writer, args=(str(tmp_path), "beta", ready, waiting, output))
    first.start()
    second.start()
    assert output.get(timeout=10) < 0.15
    release.set()
    first.join(5)
    second.join(5)
    assert first.exitcode == second.exitcode == 0


def test_nested_writer_may_read_but_reader_cannot_upgrade(tmp_path):
    locks = CorpusLocks(tmp_path)
    with locks.write("notes"), locks.read("notes"):
        pass
    with locks.read("notes"), pytest.raises(LockUpgradeError), locks.write("notes"):
        pass


def test_reentrant_read_does_not_block_behind_a_queued_writer(tmp_path):
    """A thread already holding the read lock must be able to re-enter it.

    The queued writer it would otherwise wait for is itself waiting for this
    thread's reader count to reach zero, so waiting here never ends -- and the
    corpus stays unsearchable for every other caller until the process dies.
    """
    locks = CorpusLocks(tmp_path)
    holding = threading.Event()
    writer_queued = threading.Event()
    reentered = threading.Event()
    released = threading.Event()

    def reader():
        with locks.read("notes"):
            holding.set()
            writer_queued.wait(2)
            time.sleep(0.2)
            with locks.read("notes"):
                reentered.set()
        released.set()

    def writer():
        holding.wait(2)
        writer_queued.set()
        with locks.write("notes"):
            pass

    r = threading.Thread(target=reader, daemon=True)
    w = threading.Thread(target=writer, daemon=True)
    r.start()
    w.start()
    assert reentered.wait(3), "reentrant read blocked behind a queued writer"
    assert released.wait(3)
    w.join(3)
    assert not w.is_alive()


def test_read_admission_gives_up_while_a_writer_holds_the_lock(tmp_path):
    locks = CorpusLocks(tmp_path)
    holding, release = threading.Event(), threading.Event()

    def writer():
        with locks.write("notes"):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert holding.wait(2)
    started = time.monotonic()
    with pytest.raises(LockTimeout), locks.read("notes", timeout=0.3):
        pass
    assert time.monotonic() - started < 2
    release.set()
    t.join(5)


def _until(condition, seconds=2.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return False


def test_a_reader_queued_behind_a_writer_goes_before_the_next_writer(tmp_path):
    """Back-to-back writers used to keep a search out for every one of them."""
    locks = CorpusLocks(tmp_path)
    holding, release, second_queued = threading.Event(), threading.Event(), threading.Event()
    order: list[str] = []

    def first_writer():
        with locks.write("notes"):
            holding.set()
            release.wait(5)

    def reader():
        with locks.read("notes", timeout=5):
            order.append("reader")
            time.sleep(0.05)

    def second_writer():
        second_queued.set()
        with locks.write("notes"):
            order.append("writer")

    threads = [threading.Thread(target=first_writer, daemon=True)]
    threads[0].start()
    assert holding.wait(2)
    threads.append(threading.Thread(target=reader, daemon=True))
    threads[1].start()
    assert _until(lambda: locks.readers_waiting("notes"))
    threads.append(threading.Thread(target=second_writer, daemon=True))
    threads[2].start()
    assert second_queued.wait(2)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(5)
    assert order == ["reader", "writer"]
    assert not locks.readers_waiting("notes")


def test_a_new_reader_still_waits_behind_a_queued_writer(tmp_path):
    """A stream of searches must not keep an index out."""
    locks = CorpusLocks(tmp_path)
    reading, release, writer_queued = threading.Event(), threading.Event(), threading.Event()
    order: list[str] = []

    def first_reader():
        with locks.read("notes"):
            reading.set()
            release.wait(5)

    def writer():
        writer_queued.set()
        with locks.write("notes"):
            order.append("writer")
            time.sleep(0.05)

    def late_reader():
        with locks.read("notes", timeout=5):
            order.append("reader")

    threads = [threading.Thread(target=first_reader, daemon=True)]
    threads[0].start()
    assert reading.wait(2)
    threads.append(threading.Thread(target=writer, daemon=True))
    threads[1].start()
    assert writer_queued.wait(2)
    time.sleep(0.05)
    threads.append(threading.Thread(target=late_reader, daemon=True))
    threads[2].start()
    assert _until(lambda: locks.readers_waiting("notes"))
    release.set()
    for t in threads:
        t.join(5)
    assert order == ["writer", "reader"]


def test_a_queued_reader_that_gives_up_does_not_hold_the_next_writer(tmp_path):
    locks = CorpusLocks(tmp_path)
    holding, release = threading.Event(), threading.Event()

    def writer():
        with locks.write("notes"):
            holding.set()
            release.wait(5)

    def impatient_reader():
        with pytest.raises(LockTimeout), locks.read("notes", timeout=0.1):
            pass

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert holding.wait(2)
    r = threading.Thread(target=impatient_reader, daemon=True)
    r.start()
    r.join(2)
    release.set()
    t.join(5)
    with locks.write("notes", timeout=1):
        pass


def test_write_admission_gives_up_while_a_reader_holds_the_lock(tmp_path):
    locks = CorpusLocks(tmp_path)
    holding, release = threading.Event(), threading.Event()

    def reader():
        with locks.read("notes"):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    assert holding.wait(2)
    with pytest.raises(LockTimeout), locks.write("notes", timeout=0.3):
        pass
    release.set()
    t.join(5)


def test_a_timed_out_reader_leaves_the_lock_usable(tmp_path):
    """A give-up must not leave half-held state behind."""
    locks = CorpusLocks(tmp_path)
    holding, release = threading.Event(), threading.Event()

    def writer():
        with locks.write("notes"):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert holding.wait(2)
    with pytest.raises(LockTimeout), locks.read("notes", timeout=0.3):
        pass
    release.set()
    t.join(5)
    started = time.monotonic()
    with locks.read("notes", timeout=5):
        pass
    assert time.monotonic() - started < 2
    with locks.write("notes", timeout=5):
        pass


def test_cross_process_read_admission_is_bounded(tmp_path):
    """The file lock has to honour the deadline too, not just the thread lock."""
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    holder = ctx.Process(
        target=_hold_writer, args=(str(tmp_path), "notes", ready, release)
    )
    holder.start()
    assert ready.wait(5)
    started = time.monotonic()
    with pytest.raises(LockTimeout), CorpusLocks(tmp_path).read("notes", timeout=0.3):
        pass
    assert time.monotonic() - started < 2
    release.set()
    holder.join(5)
    assert holder.exitcode == 0


def test_no_timeout_still_waits_for_the_holder(tmp_path):
    """The default stays blocking: a caller that passes no timeout waits."""
    locks = CorpusLocks(tmp_path)
    holding, release = threading.Event(), threading.Event()
    acquired = threading.Event()

    def writer():
        with locks.write("notes"):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert holding.wait(2)

    def reader():
        with locks.read("notes"):
            acquired.set()

    r = threading.Thread(target=reader, daemon=True)
    r.start()
    assert not acquired.wait(0.4)
    release.set()
    assert acquired.wait(5)
    t.join(5)
    r.join(5)

# ── test_mutation_recovery ──

def test_search_waits_for_same_corpus_commit(persistent_svc, make_doc, monkeypatch):
    source = make_doc("doc.md", "old marker sentence")
    persistent_svc.index(str(source), "notes")
    source.write_text("new marker sentence")

    entered = threading.Event()
    release = threading.Event()
    original = persistent_svc.store.upsert

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(persistent_svc.store, "upsert", paused)
    writer = threading.Thread(
        target=lambda: persistent_svc.index(str(source), "notes", force=True), daemon=True
    )
    writer.start()
    assert entered.wait(5)

    finished = threading.Event()
    results = []

    def searcher():
        results.extend(persistent_svc.search("new marker", "notes"))
        finished.set()

    reader = threading.Thread(target=searcher, daemon=True)
    reader.start()
    time.sleep(0.15)
    assert not finished.is_set(), "search crossed a half-committed mutation"
    release.set()
    writer.join(5)
    reader.join(5)
    assert finished.is_set()
    assert results


def test_recovery_rolls_forward_after_qdrant_commit(persistent_svc, make_doc, monkeypatch):
    source = make_doc("doc.md", "old marker sentence")
    persistent_svc.index(str(source), "notes")
    source.write_text("new marker sentence")

    original = persistent_svc.bm25.upsert

    def fail_after_qdrant(*args, **kwargs):
        raise RuntimeError("fault after qdrant")

    monkeypatch.setattr(persistent_svc.bm25, "upsert", fail_after_qdrant)
    with pytest.raises(RuntimeError, match="fault after qdrant"):
        persistent_svc.index(str(source), "notes", force=True)
    record = persistent_svc.mutations.read("notes")
    assert record and record["phase"] == "qdrant_done"

    monkeypatch.setattr(persistent_svc.bm25, "upsert", original)
    assert persistent_svc.recover_pending_mutations() == ["notes"]
    assert persistent_svc.mutations.read("notes") is None
    assert persistent_svc.search("new marker", "notes")
    corpus = persistent_svc.registry.get("notes")
    assert corpus.source_hashes[str(source.resolve())] == hashlib.sha256(
        source.read_bytes()
    ).hexdigest()
    assert corpus.chunk_count == persistent_svc.store.count(_col("notes"))


def test_recovery_rolls_back_partial_qdrant_batch(persistent_svc, make_doc, monkeypatch):
    old_text = "Old one. Old two. Old three."
    source = make_doc("doc.md", old_text)
    persistent_svc.index(str(source), "notes")
    source.write_text("New one. New two. New three. New four.")

    original = persistent_svc.store.upsert

    def partial(collection, ids, vectors, payloads):
        original(collection, ids[:1], vectors[:1], payloads[:1])
        raise RuntimeError("fault in qdrant batch")

    monkeypatch.setattr(persistent_svc.store, "upsert", partial)
    with pytest.raises(RuntimeError, match="fault in qdrant batch"):
        persistent_svc.index(str(source), "notes", force=True)
    record = persistent_svc.mutations.read("notes")
    assert record and record["phase"] == "prepared"

    monkeypatch.setattr(persistent_svc.store, "upsert", original)
    assert persistent_svc.recover_pending_mutations() == ["notes"]
    payloads = list(persistent_svc.store.iter_payloads(_col("notes")))
    assert payloads
    # Only the carrier chunk holds the document, so assert on the carriers
    # rather than on every payload -- and check no chunk kept the new text.
    assert {p[1]["source_text"] for p in payloads if p[1].get("source_text")} == {
        old_text
    }
    assert all("New " not in (p[1].get("text") or "") for p in payloads)
    assert persistent_svc.search("Old two", "notes")


def test_incremental_delta_recovery_rolls_back_append_and_shrink(
    persistent_svc, make_doc, monkeypatch
):
    paragraphs = [
        f"Paragraph {i} records distinct archival notes about topic alpha-{i}. "
        f"Sentence two of entry {i} preserves stable boundaries."
        for i in range(40)
    ]
    base_text = "\n\n".join(paragraphs)
    source = make_doc("log.md", base_text)
    persistent_svc.index(str(source), "notes")
    source_id = str(source.resolve())
    initial_records = persistent_svc.store.source_records(_col("notes"), source_id)
    assert len(initial_records) >= 5

    original_upsert = persistent_svc.store.upsert

    def partial_upsert(collection, ids, vectors, payloads):
        original_upsert(collection, ids[:1], vectors[:1], payloads[:1])
        raise RuntimeError("fault in incremental upsert")

    # 1. Append tail and crash mid-upsert after partial write.
    appended_text = base_text + "\n\n" + (
        "Paragraph 999 brand-new tail nebula-append-marker that must roll back. "
        "Second sentence of the appended tail chunk."
    )
    source.write_text(appended_text)
    monkeypatch.setattr(persistent_svc.store, "upsert", partial_upsert)
    with pytest.raises(RuntimeError, match="fault in incremental upsert"):
        persistent_svc.index(str(source), "notes")
    record = persistent_svc.mutations.read("notes")
    assert record is not None
    assert record["phase"] == "prepared"
    assert record.get("restore_mode") == "delta"
    assert len(record["old_points"]) < len(initial_records)

    monkeypatch.setattr(persistent_svc.store, "upsert", original_upsert)
    assert persistent_svc.recover_pending_mutations() == ["notes"]
    assert persistent_svc.store.count(_col("notes")) == len(initial_records)
    restored = list(persistent_svc.store.iter_payloads(_col("notes")))
    assert {p[1]["source_text"] for p in restored if p[1].get("source_text")} == {base_text}
    assert all("nebula-append-marker" not in (p[1].get("text") or "") for p in restored)

    # 2. Shrink tail so delete_points removes stale tail chunks, then crash in upsert.
    shrunk_text = "\n\n".join(paragraphs[:15])
    source.write_text(shrunk_text)
    monkeypatch.setattr(persistent_svc.store, "upsert", partial_upsert)
    with pytest.raises(RuntimeError, match="fault in incremental upsert"):
        persistent_svc.index(str(source), "notes")
    record = persistent_svc.mutations.read("notes")
    assert record is not None and record.get("restore_mode") == "delta"

    monkeypatch.setattr(persistent_svc.store, "upsert", original_upsert)
    assert persistent_svc.recover_pending_mutations() == ["notes"]
    assert persistent_svc.store.count(_col("notes")) == len(initial_records)
    assert persistent_svc.search("alpha-39", "notes")

    # 3. Crash mid-patch_payload after updating part of the doc-level metadata -> revert all.
    chat_body = "\n\n".join(paragraphs[:20])
    chat_doc = make_doc(
        "2026-12-17.md",
        "---\nchannel: ops\ndate: 2026-12-17\nmessages: 20\n---\n\n" + chat_body,
    )
    persistent_svc.index(str(chat_doc), "chatlog")
    old_chat_records = persistent_svc.store.source_records(_col("chatlog"), str(chat_doc.resolve()))
    assert len(old_chat_records) >= 5
    real_patch = persistent_svc.store.patch_payload

    def partial_patch(col, point_ids, **kwargs):
        real_patch(col, point_ids[:2], **kwargs)
        raise RuntimeError("fault in patch_payload")

    chat_doc.write_text(
        "---\nchannel: ops\ndate: 2026-12-17\nmessages: 21\n---\n\n"
        + chat_body
        + "\n\nParagraph 999 tail-after-patch-fault that must roll back."
    )
    monkeypatch.setattr(persistent_svc.store, "patch_payload", partial_patch)
    with pytest.raises(RuntimeError, match="fault in patch_payload"):
        persistent_svc.index(str(chat_doc), "chatlog")
    monkeypatch.setattr(persistent_svc.store, "patch_payload", real_patch)
    assert persistent_svc.recover_pending_mutations() == ["chatlog"]
    recovered = [p for _, p in persistent_svc.store.iter_payloads(_col("chatlog"))]
    assert len(recovered) == len(old_chat_records)
    assert all(p["metadata"]["messages"] == "20" for p in recovered)


def test_recovery_completes_interrupted_delete(persistent_svc, make_doc, monkeypatch):
    source = make_doc("doc.md", "delete me marker")
    persistent_svc.index(str(source), "notes")

    original = persistent_svc.bm25.delete_by_source

    def fail_after_qdrant(*args, **kwargs):
        raise RuntimeError("fault during delete")

    monkeypatch.setattr(persistent_svc.bm25, "delete_by_source", fail_after_qdrant)
    with pytest.raises(RuntimeError, match="fault during delete"):
        persistent_svc.delete_source("notes", str(source.resolve()))
    monkeypatch.setattr(persistent_svc.bm25, "delete_by_source", original)

    assert persistent_svc.recover_pending_mutations() == ["notes"]
    assert persistent_svc.store.count(_col("notes")) == 0
    assert persistent_svc.registry.get("notes").chunk_count == 0
    assert not persistent_svc.bm25.search("notes", "delete", 10)


def test_journal_records_carry_metadata_not_the_whole_source_map(persistent_svc, make_doc, monkeypatch):
    """Recovery rebuilds sources/hashes from Qdrant, so the journal must not
    carry them: on a 5,791-source corpus that was a 4.4 MB fsync'd write, four
    times per source, 76% of an index run's bytes (2026-09-13)."""
    import json as _json
    for i in range(3):
        persistent_svc.index(str(make_doc(f"d{i}.md", f"marker {i}")), "notes")
    source = make_doc("d0.md", "changed marker")
    monkeypatch.setattr(persistent_svc.bm25, "upsert", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fault")))
    with pytest.raises(RuntimeError):
        persistent_svc.index(str(source), "notes", force=True)
    record = persistent_svc.mutations.read("notes")
    assert record and record["operation"] == "index_source"
    for key in ("corpus_before", "corpus_target"):
        assert record[key]["sources"] == [] and record[key]["source_hashes"] == {}
        assert record[key]["dim"] and record[key]["embed_model"]
    assert len(_json.dumps(record)) < 4000
    monkeypatch.undo()
    assert persistent_svc.recover_pending_mutations() == ["notes"]
    corpus = persistent_svc.registry.get("notes")
    assert len(corpus.sources) == 3 and len(corpus.source_hashes) == 3
    assert persistent_svc.search("changed marker", "notes")


def test_registry_is_saved_once_per_index_run_not_once_per_source(persistent_svc, make_doc, monkeypatch):
    """corpora.json was rewritten (2.4 MB, two fsyncs) after every source."""
    folder = make_doc("a.md", "alpha marker").parent
    for i in range(4):
        make_doc(f"b{i}.md", f"beta marker {i}")
    saves = {"n": 0}
    real_save = persistent_svc.registry._save

    def counted():
        saves["n"] += 1
        real_save()

    monkeypatch.setattr(persistent_svc.registry, "_save", counted)
    docs, _unused_chunks, skipped = persistent_svc.index(str(folder), "notes")
    assert docs >= 5
    assert saves["n"] == 1, f"registry saved {saves['n']}x for a {docs}-source run"
    corpus = persistent_svc.registry.get("notes")
    assert len(corpus.sources) == docs and len(corpus.source_hashes) == docs
    # a second run finds everything unchanged and saves at most once more
    # (updated_at moves); it must not go back to once per source
    _, _, skipped = persistent_svc.index(str(folder), "notes")
    assert skipped == docs and saves["n"] <= 2
    sidecars = persistent_svc.registry.sources_dir
    assert not any(Path(sid).is_relative_to(sidecars) for sid in persistent_svc.registry.get("notes").sources)


class _SimulatedSigkill(BaseException):
    pass


def _make_sqlite_service(vg_home: Path, stub_backend):
    from vecgrep.backend.config import Settings
    from vecgrep.backend.embed.cache import CachedBackend
    from vecgrep.backend.service import VecgrepService

    settings = Settings(home=vg_home, bm25_backend="sqlite")
    service = VecgrepService(settings=settings, ephemeral=False)
    assert service._embed_cache is not None
    service._backend_cache["auto"] = CachedBackend(stub_backend, service._embed_cache)
    return service


def test_deferred_saves_hard_crash_between_sources_recovers_existing_corpus_with_sqlite_bm25(
    vg_home, tmp_path, stub_backend
):
    """A SIGKILL between source N's mutations.finish() and source N+1's
    mutations.write() leaves Qdrant and SQLite BM25 ahead of corpora.json with
    no pending mutation journal. Startup recovery must reconcile corpora.json
    from the durable deferred-save marker so hybrid/BM25 search never bricks."""
    docs = tmp_path / "docs"
    docs.mkdir()
    doc_a = docs / "01_a.md"
    doc_a.write_text("Initial baseline document about basalt formations.")

    svc = _make_sqlite_service(vg_home, stub_backend)
    svc.index(str(doc_a), "notes")
    stale_corpora_bytes = svc.settings.corpora_file.read_bytes()
    stale_sidecars = {
        p.name: p.read_bytes() for p in svc.registry.sources_dir.glob("*.json")
    }
    stale_count = svc.registry.get("notes").chunk_count
    assert stale_count > 0

    doc_b = docs / "02_b.md"
    doc_b.write_text("Second document about obsidian volcanic glass.")
    doc_c = docs / "03_c.md"
    doc_c.write_text("Third document about granite batholiths.")

    # Simulate indexing doc_b inside deferred_saves, finishing its mutation
    # journal, and suffering SIGKILL before doc_c writes its journal or
    # deferred_saves flushes corpora.json.
    real_finish = svc.mutations.finish
    snapshot: dict[str, bytes] = {}

    def kill_after_first_finish(corpus_name: str) -> None:
        real_finish(corpus_name)
        if not snapshot:
            # Capture on-disk state at the exact post-finish crash boundary:
            # Qdrant + SQLite committed, journal unlinked, corpora.json stale,
            # dirty registry marker present.
            assert not svc.mutations.has(corpus_name)
            assert svc.registry.is_dirty(corpus_name)
            dirty_path = svc.registry._dirty_path(corpus_name)
            snapshot["dirty"] = dirty_path.read_bytes()
            raise _SimulatedSigkill("simulated SIGKILL before source N+1")

    svc.mutations.finish = kill_after_first_finish  # type: ignore[method-assign]
    with pytest.raises(_SimulatedSigkill, match="simulated SIGKILL"):
        svc.index(str(docs), "notes")

    # Undo deferred_saves's normal Python finally flush to reproduce a true
    # SIGKILL where finally never executed: restore stale corpora.json + its
    # sidecars and keep the dirty marker already fsynced before mutations.finish().
    svc.settings.corpora_file.write_bytes(stale_corpora_bytes)
    for p in svc.registry.sources_dir.glob("*.json"):
        p.unlink()
    for fname, raw in stale_sidecars.items():
        (svc.registry.sources_dir / fname).write_bytes(raw)
    dirty_path = svc.registry._dirty_path("notes")
    dirty_path.parent.mkdir(parents=True, exist_ok=True)
    dirty_path.write_bytes(snapshot["dirty"])
    svc.bm25.close_all()
    svc.store.client.close()

    # Restart: recover_pending_mutations() must repair corpora.json from Qdrant.
    svc2 = _make_sqlite_service(vg_home, stub_backend)
    try:
        assert not svc2.registry.is_dirty("notes")
        corpus = svc2.registry.get("notes")
        live = svc2.store.count(_col("notes"))
        assert live > stale_count
        assert corpus.chunk_count == live
        assert corpus.doc_count == 2
        assert str(doc_b.resolve()) in corpus.sources
        assert str(doc_b.resolve()) in corpus.source_hashes
        assert svc2.diagnose() == []
        hybrid_hits = svc2.search("obsidian volcanic", "notes", mode="hybrid")
        bm25_hits = svc2.search("obsidian volcanic", "notes", mode="bm25")
        assert hybrid_hits and any("02_b.md" in h.source_id for h in hybrid_hits)
        assert bm25_hits and any("02_b.md" in h.source_id for h in bm25_hits)
    finally:
        svc2.bm25.close_all()
        svc2.store.client.close()


def test_deferred_saves_hard_crash_between_sources_recovers_new_corpus_instead_of_orphaning(
    vg_home, tmp_path, stub_backend
):
    """A SIGKILL mid-batch on a brand-new corpus must not leave an orphan Qdrant
    collection and SQLite sidecar absent from corpora.json."""
    docs = tmp_path / "fresh"
    docs.mkdir()
    doc_1 = docs / "01_one.md"
    doc_1.write_text("# First Section\n\nQuartzite ridge mapped on day one.\n")
    doc_2 = docs / "02_two.md"
    doc_2.write_text("# Second Section\n\nFeldspar seam mapped on day two.\n")

    svc = _make_sqlite_service(vg_home, stub_backend)
    real_finish = svc.mutations.finish
    captured_dirty: dict[str, bytes] = {}

    def kill_after_first(corpus_name: str) -> None:
        real_finish(corpus_name)
        if not captured_dirty:
            assert not svc.mutations.has(corpus_name)
            assert svc.registry.is_dirty(corpus_name)
            captured_dirty["bytes"] = svc.registry._dirty_path(corpus_name).read_bytes()
            raise _SimulatedSigkill("simulated SIGKILL on new corpus")

    svc.mutations.finish = kill_after_first  # type: ignore[method-assign]
    with pytest.raises(_SimulatedSigkill, match="simulated SIGKILL"):
        svc.index(str(docs), "brandnew", chunker_name="markdown_section")

    # Simulate SIGKILL bypassing deferred_saves's finally flush: corpora.json
    # still has no entry for "brandnew", while the dirty marker survives.
    if svc.settings.corpora_file.exists():
        svc.settings.corpora_file.unlink()
    dirty_path = svc.registry._dirty_path("brandnew")
    dirty_path.parent.mkdir(parents=True, exist_ok=True)
    dirty_path.write_bytes(captured_dirty["bytes"])
    svc.bm25.close_all()
    svc.store.client.close()

    svc2 = _make_sqlite_service(vg_home, stub_backend)
    try:
        assert svc2.registry.has("brandnew")
        corpus = svc2.registry.get("brandnew")
        assert corpus.chunker == "markdown_section"
        assert corpus.doc_count == 1
        assert corpus.chunk_count == svc2.store.count(_col("brandnew")) > 0
        assert not svc2.registry.is_dirty("brandnew")
        assert svc2.diagnose() == []
        hits = svc2.search("quartzite ridge", "brandnew", mode="hybrid")
        assert hits and any("01_one.md" in h.source_id for h in hits)
    finally:
        svc2.bm25.close_all()
        svc2.store.client.close()


def test_search_lazily_recovers_dirty_deferred_registry_without_restart(
    vg_home, tmp_path, stub_backend
):
    """A long-lived server that does not restart must still recover when an
    external writer dies mid-deferred_saves and releases its file lock."""
    docs = tmp_path / "docs"
    docs.mkdir()
    doc_a = docs / "a.md"
    doc_a.write_text("Alpha document about dolomite limestone.")
    doc_b = docs / "b.md"
    doc_b.write_text("Beta document about travertine terraces.")

    svc = _make_sqlite_service(vg_home, stub_backend)
    try:
        svc.index(str(doc_a), "notes")
        stale_bytes = svc.settings.corpora_file.read_bytes()
        stale_sidecars = {
            p.name: p.read_bytes() for p in svc.registry.sources_dir.glob("*.json")
        }
        svc.index(str(doc_b), "notes")
        # Simulate another process crashing after committing doc_b to Qdrant and
        # SQLite BM25 and leaving the dirty marker, with corpora.json still stale.
        svc.registry._mark_dirty(svc.registry.get("notes"))
        svc.settings.corpora_file.write_bytes(stale_bytes)
        for p in svc.registry.sources_dir.glob("*.json"):
            p.unlink()
        for fname, raw in stale_sidecars.items():
            (svc.registry.sources_dir / fname).write_bytes(raw)
        svc.registry._loaded = False

        hits = svc.search("travertine terraces", "notes", mode="hybrid")
        assert hits and any("b.md" in h.source_id for h in hits)
        assert not svc.registry.is_dirty("notes")
        assert svc.registry.get("notes").doc_count == 2
        assert svc.diagnose() == []
    finally:
        svc.bm25.close_all()
        svc.store.client.close()

# ── test_search_lock_timeout ──

@pytest.fixture
def two_corpora(svc, make_doc):
    svc.index(str(make_doc("a.md", "alpha bravo charlie delta echo")), "corpus-a")
    svc.index(str(make_doc("b.md", "alpha bravo foxtrot golf hotel")), "corpus-b")
    return svc


@pytest.fixture
def blocked_corpus_b(two_corpora):
    """Hold corpus-b's write lock for the duration of the test."""
    svc = two_corpora
    holding, release = threading.Event(), threading.Event()

    def writer():
        with svc.locks.write("corpus-b"):
            holding.set()
            release.wait(30)

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    assert holding.wait(5)
    try:
        yield svc
    finally:
        release.set()
        t.join(5)


def test_unscoped_search_answers_from_the_corpora_it_can_reach(
    blocked_corpus_b, monkeypatch
):
    svc = blocked_corpus_b
    monkeypatch.setattr(svc.settings, "search_lock_timeout_s", 0.3)

    started = time.monotonic()
    outcome = svc.search_with_diagnostics("alpha bravo", top_k=5)
    elapsed = time.monotonic() - started

    assert elapsed < 10, "unscoped search waited on the blocked corpus"
    assert outcome.results, "the reachable corpus returned nothing"
    assert {hit.corpus for hit in outcome.results} == {"corpus-a"}
    assert [w.corpus for w in outcome.warnings] == ["corpus-b"]


def test_named_corpus_search_reports_instead_of_hanging(
    blocked_corpus_b, monkeypatch
):
    svc = blocked_corpus_b
    monkeypatch.setattr(svc.settings, "search_lock_timeout_s", 0.3)

    started = time.monotonic()
    with pytest.raises(LockTimeout):
        svc.search("alpha bravo", corpus_name="corpus-b", top_k=5)
    assert time.monotonic() - started < 10


def test_an_unblocked_corpus_is_untouched_by_the_timeout(two_corpora, monkeypatch):
    svc = two_corpora
    monkeypatch.setattr(svc.settings, "search_lock_timeout_s", 0.3)
    outcome = svc.search_with_diagnostics("alpha bravo", top_k=5)
    assert outcome.warnings == []
    assert {hit.corpus for hit in outcome.results} == {"corpus-a", "corpus-b"}
