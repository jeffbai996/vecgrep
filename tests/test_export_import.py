"""Export/import round-trip — guards against the lock-conflict + rename
issues we hit during initial development.
"""
from __future__ import annotations

import json
import os
import pickle
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from vecgrep.backend.store import CorpusError


def _write_unpickle_marker(path: str) -> None:
    Path(path).write_text("pickle-executed")


class _WriteOnUnpickle:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self):
        return _write_unpickle_marker, (str(self.path),)


def test_export_import_round_trip(persistent_svc, make_doc, tmp_path):
    p = make_doc("doc.md", "Cats sit on mats. Dogs chase squirrels.")
    persistent_svc.index(str(p), "test")

    archive = persistent_svc.export_corpus("test", tmp_path / "out.tar.gz")
    assert archive.is_file()
    assert archive.stat().st_size > 0

    persistent_svc.delete_corpus("test")
    assert not persistent_svc.list_corpora()

    restored = persistent_svc.import_corpus(archive, rename="restored")
    assert restored.name == "restored"
    assert restored.doc_count == 1

    hits = persistent_svc.search("cats", "restored", top_k=2)
    assert hits
    assert hits[0].corpus == "restored"
    from vecgrep.backend.service import _chunk_id, _collection_for

    pts = list(persistent_svc.store.iter_payloads(_collection_for("restored")))
    assert pts
    for pid, pl in pts:
        assert pl["corpus"] == "restored"
        assert pid == _chunk_id("restored", pl["source_id"], pl["chunk_index"])


def test_import_refuses_overwrite(persistent_svc, make_doc, tmp_path):
    p = make_doc("doc.md", "noop")
    persistent_svc.index(str(p), "test")
    archive = persistent_svc.export_corpus("test", tmp_path / "out.tar.gz")

    with pytest.raises(CorpusError):
        persistent_svc.import_corpus(archive)  # 'test' already exists -> must refuse


def test_import_missing_archive_raises(persistent_svc, tmp_path):
    with pytest.raises(CorpusError):
        persistent_svc.import_corpus(tmp_path / "does-not-exist.tar.gz")


@pytest.mark.parametrize(
    ("unsafe_name", "symlink_name"),
    [
        ("../../../../../escaped", "vecgrep__.."),
        ("__migrate__../../../../../escaped", "vecgrep____migrate__.."),
    ],
)
def test_import_rejects_archive_name_before_copying_outside_home(
    persistent_svc, vg_home, tmp_path, unsafe_name, symlink_name
):
    source = tmp_path / "malicious-archive"
    collection_root = source / "qdrant" / "collection"
    (collection_root / "deep" / "a" / "b" / "c" / "d" / "e").mkdir(
        parents=True
    )
    escaped_source = collection_root / "deep" / "a" / "escaped"
    escaped_source.mkdir(parents=True)
    (escaped_source / "owned.txt").write_text("archive-controlled")
    try:
        os.symlink("deep/a/b/c/d/e", collection_root / symlink_name)
    except OSError as exc:  # pragma: no cover - platform capability
        pytest.skip(f"symlink creation unavailable: {exc}")

    (source / "corpus.json").write_text(json.dumps({
        "name": unsafe_name,
        "embed_backend": "stub",
        "embed_model": "stub-1",
        "dim": 16,
    }))
    archive = tmp_path / "malicious.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for child in source.iterdir():
            bundle.add(child, arcname=child.name)

    with pytest.raises(CorpusError, match="Invalid corpus name"):
        persistent_svc.import_corpus(archive)

    assert not (vg_home.parent / "escaped").exists()
    persistent_svc.store.client.get_collections()


@pytest.mark.parametrize(
    "unsafe_name",
    ["../../../../../escaped", "__migrate__../../../../../escaped",
     "", "notes\n", "__ephemeral__"],
)
def test_import_rejects_unsafe_rename_before_copying(
    persistent_svc, make_doc, vg_home, tmp_path, unsafe_name
):
    persistent_svc.index(str(make_doc("doc.md", "alpha beta gamma")), "notes")
    archive = persistent_svc.export_corpus("notes", tmp_path / "notes.tar.gz")
    persistent_svc.delete_corpus("notes")

    with pytest.raises(CorpusError, match="Invalid corpus name"):
        persistent_svc.import_corpus(archive, rename=unsafe_name)

    assert not (vg_home.parent / "escaped").exists()
    persistent_svc.store.client.get_collections()


def test_import_rejects_tar_member_outside_staging(persistent_svc, tmp_path):
    archive = tmp_path / "traversal.tar.gz"
    payload = b"archive-controlled"
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("../escaped.txt")
        member.size = len(payload)
        bundle.addfile(member, BytesIO(payload))

    with pytest.raises(tarfile.FilterError):
        persistent_svc.import_corpus(archive)

    assert not (tmp_path / "escaped.txt").exists()
    persistent_svc.store.client.get_collections()


def test_import_never_loads_archive_bm25_pickle(persistent_svc, tmp_path):
    marker = tmp_path / "pickle-marker"
    source = tmp_path / "pickle-archive"
    source.mkdir()
    (source / "corpus.json").write_text(json.dumps({
        "name": "restored",
        "embed_backend": "stub",
        "embed_model": "stub-1",
        "dim": 16,
    }))
    (source / "bm25.pkl").write_bytes(pickle.dumps(_WriteOnUnpickle(marker)))
    archive = tmp_path / "pickle.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for child in source.iterdir():
            bundle.add(child, arcname=child.name)

    restored = persistent_svc.import_corpus(archive)

    assert restored.name == "restored"
    assert not marker.exists()

@pytest.mark.parametrize(
    "metadata",
    [{}, {"name": None}, {"name": 42}, {"name": []},
     {"name": "notes\n"}, {"name": "__ephemeral__"}, [], None],
)
def test_import_rejects_invalid_metadata_before_storage_mutation(
    persistent_svc, tmp_path, monkeypatch, metadata
):
    archive = tmp_path / "invalid-metadata.tar.gz"
    payload = json.dumps(metadata).encode()
    with tarfile.open(archive, "w:gz") as bundle:
        member = tarfile.TarInfo("corpus.json")
        member.size = len(payload)
        bundle.addfile(member, BytesIO(payload))

    def storage_must_stay_open():
        raise AssertionError("invalid metadata must be rejected before storage closes")

    with monkeypatch.context() as patch:
        patch.setattr(persistent_svc.store.client, "close", storage_must_stay_open)
        with pytest.raises(CorpusError, match="Invalid corpus name"):
            persistent_svc.import_corpus(archive)

    persistent_svc.store.client.get_collections()


def test_import_rename_does_not_register_corpus_when_rekey_count_mismatch(
    persistent_svc, make_doc, tmp_path, monkeypatch
):
    persistent_svc.index(str(make_doc("doc.md", "rename staging test text")), "orig")
    archive = persistent_svc.export_corpus("orig", tmp_path / "orig.tar.gz")
    persistent_svc.delete_corpus("orig")

    from vecgrep.backend.store.qdrant_store import QdrantStore

    orig_count = QdrantStore.count

    def short_dest_count(self, name: str) -> int:
        if name == "vecgrep__renamed":
            return 0
        return orig_count(self, name)

    monkeypatch.setattr(QdrantStore, "count", short_dest_count)
    with pytest.raises(CorpusError, match="incomplete"):
        persistent_svc.import_corpus(archive, rename="renamed")
    assert not persistent_svc.registry.has("renamed")
    # Staging collection uses a unique __import_tmp__<hex> name.
    names = persistent_svc.store.list_collections()
    assert any(n.startswith("__import_tmp__") for n in names)
    assert "vecgrep__renamed__import_tmp" not in names


def test_import_refuses_existing_collection_directory_collision(
    persistent_svc, make_doc, tmp_path
):
    persistent_svc.index(str(make_doc("doc.md", "collision test")), "orig")
    archive = persistent_svc.export_corpus("orig", tmp_path / "orig.tar.gz")
    persistent_svc.delete_corpus("orig")

    collision_dir = persistent_svc.settings.qdrant_path / "collection" / "vecgrep__orig"
    collision_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(CorpusError, match="already exists"):
        persistent_svc.import_corpus(archive)
