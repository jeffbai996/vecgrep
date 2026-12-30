from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import pytest

from vecgrep.backend.backup import (
    BackupError,
    BackupManager,
    BackupScheduler,
    QdrantSnapshots,
)
from vecgrep.backend.config import Settings


def test_backup_manifest_checksums_and_exclusions(vg_home: Path) -> None:
    vg_home.mkdir(parents=True)
    (vg_home / "config.json").write_text(json.dumps({"default_top_k": 7, "api_token": "nope"}))
    (vg_home / "corpora.json").write_text("{}")
    (vg_home / "aliases.json").write_text("{}")
    (vg_home / "embed_cache.db").write_bytes(b"large cache")
    (vg_home / "bm25").mkdir()
    (vg_home / "bm25" / "notes.pkl").write_bytes(b"unsafe pickle")
    (vg_home / "write").mkdir()
    (vg_home / "write" / "note.md").write_text("hello")

    archive = BackupManager(Settings(home=vg_home)).create(origin="manual")
    result = BackupManager(Settings(home=vg_home)).verify(archive)

    assert result["valid"] is True
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        manifest = json.loads(bundle.read("manifest.json"))
        stored_config = json.loads(bundle.read("config.json"))
    assert manifest["schema_version"] == 1
    assert manifest["origin"] == "manual"
    assert "embed_cache.db" not in names
    assert not any(name.startswith("bm25/") for name in names)
    assert "api_token" not in stored_config
    assert "write/note.md" in names


def test_verify_detects_tampering(vg_home: Path) -> None:
    archive = BackupManager(Settings(home=vg_home)).create()
    rewritten = vg_home / "tampered.vgbak"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(rewritten, "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "config.json":
                data += b"tampered"
            target.writestr(name, data)
    with pytest.raises(BackupError, match="checksum"):
        BackupManager(Settings(home=vg_home)).verify(rewritten)


def test_verify_rejects_path_traversal(vg_home: Path) -> None:
    archive = vg_home / "unsafe.vgbak"
    vg_home.mkdir(parents=True)
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape", "bad")
        bundle.writestr("manifest.json", json.dumps({"schema_version": 1, "checksums": {}}))
    with pytest.raises(BackupError, match="unsafe"):
        BackupManager(Settings(home=vg_home)).verify(archive)


def test_restore_requires_exact_backup_id(vg_home: Path) -> None:
    manager = BackupManager(Settings(home=vg_home))
    archive = manager.create()
    backup_id = manager.read_manifest(archive)["backup_id"]
    with pytest.raises(BackupError, match="confirmation"):
        manager.restore(archive, confirm="wrong")
    assert backup_id != "wrong"


def test_retention_prunes_only_scheduled_backups(vg_home: Path, monkeypatch) -> None:
    manager = BackupManager(Settings(home=vg_home))
    manager.create(origin="manual", backup_id="manual-one")
    for value in ("scheduled-one", "scheduled-two", "scheduled-three"):
        manager.create(origin="scheduled", backup_id=value)
    removed = manager.prune_scheduled(retain=2)
    assert len(removed) == 1
    remaining = {item["backup_id"] for item in manager.list()}
    assert "manual-one" in remaining
    assert len(remaining & {"scheduled-one", "scheduled-two", "scheduled-three"}) == 2


def test_scheduler_disabled_and_deduplicates_same_slot(vg_home: Path) -> None:
    manager = BackupManager(Settings(home=vg_home))
    scheduler = BackupScheduler(manager, enabled=False, frequency="daily", local_time="03:00")
    now = datetime(2026, 7, 9, 3, 5)
    assert scheduler.run_if_due(now) is None

    scheduler.enabled = True
    first = scheduler.run_if_due(now)
    second = scheduler.run_if_due(now)
    assert first is not None
    assert second is None


def test_embedded_backup_restore_rebuilds_searchable_state(persistent_svc, make_doc, vg_home: Path) -> None:
    source = make_doc("notes.txt", "alpha recovery marker")
    persistent_svc.index(str(source), "notes")
    persistent_svc.set_corpus_context(
        "notes", "Durable notes", ["facts"], ["live state"]
    )
    original = persistent_svc.registry.get("notes")
    assert original.sources and original.source_hashes
    persistent_svc.store.client.close()

    manager = BackupManager(Settings(home=vg_home))
    archive = manager.create()
    backup_id = manager.read_manifest(archive)["backup_id"]

    destructive = manager.service_factory()
    destructive.delete_corpus("notes")
    destructive.store.client.close()
    result = manager.restore(archive, confirm=backup_id)

    restored = manager.service_factory()
    assert restored.store.count("vecgrep__notes") > 0
    assert restored.bm25.search("notes", "alpha", top_k=5)
    metadata = restored.registry.get("notes")
    assert metadata.description == "Durable notes"
    assert metadata.use_for == ["facts"]
    assert metadata.avoid_for == ["live state"]
    assert metadata.sources == original.sources
    assert metadata.source_hashes == original.source_hashes
    assert result["issues"] == []
    restored.store.client.close()


def test_server_snapshot_transport_downloads_and_uploads(vg_home: Path, monkeypatch) -> None:
    class Description:
        name = "snapshot-1.snapshot"

    class Client:
        def create_snapshot(self, collection, wait=True):
            assert collection == "vecgrep__notes" and wait is True
            return Description()
        def delete_snapshot(self, collection, name, wait=True):
            assert (collection, name, wait) == ("vecgrep__notes", "snapshot-1.snapshot", True)

    class Store:
        client = Client()
        def drop_collection(self, collection):
            assert collection == "vecgrep__notes"

    class Service:
        store = Store()

    class Download:
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def raise_for_status(self): return None
        def iter_bytes(self): yield b"native snapshot"

    class Upload:
        def raise_for_status(self): return None

    uploaded = []
    monkeypatch.setattr("vecgrep.backend.backup.httpx.stream", lambda *a, **k: Download())
    monkeypatch.setattr("vecgrep.backend.backup.httpx.post", lambda *a, **k: (uploaded.append((a, k)) or Upload()))
    settings = Settings(home=vg_home, qdrant_url="http://localhost:6333")
    snapshots = QdrantSnapshots(settings, cast(Any, Service()))
    vg_home.mkdir(parents=True)

    snapshot_format, path = snapshots.create("notes", vg_home)
    snapshots.restore("notes", path, snapshot_format, 16)

    assert path.read_bytes() == b"native snapshot"
    assert snapshot_format == "qdrant-native"
    assert uploaded and uploaded[0][0][0].endswith("/vecgrep__notes/snapshots/upload")


def test_server_snapshot_cleanup_failure_keeps_download(
    vg_home: Path, monkeypatch, caplog
) -> None:
    class Description:
        name = "snapshot-1.snapshot"

    class Client:
        def create_snapshot(self, collection, wait=True):
            return Description()

        def delete_snapshot(self, collection, name, wait=True):
            raise RuntimeError("cleanup transport dropped")

    class Store:
        client = Client()

    class Service:
        store = Store()

    class Download:
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def raise_for_status(self): return None
        def iter_bytes(self): yield b"verified native snapshot"

    monkeypatch.setattr("vecgrep.backend.backup.httpx.stream", lambda *a, **k: Download())
    settings = Settings(home=vg_home, qdrant_url="http://localhost:6333")
    snapshots = QdrantSnapshots(settings, cast(Any, Service()))
    vg_home.mkdir(parents=True)

    snapshot_format, path = snapshots.create("notes", vg_home)

    assert snapshot_format == "qdrant-native"
    assert path.read_bytes() == b"verified native snapshot"
    assert "cleanup deferred" in caplog.text


def test_restore_failure_runs_automatic_rollback(vg_home: Path, monkeypatch) -> None:
    manager = BackupManager(Settings(home=vg_home))
    archive = manager.create()
    backup_id = manager.read_manifest(archive)["backup_id"]
    calls = []

    def restore_once(path, manifest):
        calls.append(manifest["origin"])
        if len(calls) == 1:
            raise RuntimeError("injected failure")
        return {"restored": manifest["backup_id"], "issues": []}

    monkeypatch.setattr(manager, "_restore_verified", restore_once)
    with pytest.raises(BackupError, match="rolled back"):
        manager.restore(archive, confirm=backup_id)
    assert calls == ["manual", "pre-restore"]


def test_restore_cleans_stale_explorer_and_mutations_files(vg_home: Path, monkeypatch) -> None:
    settings = Settings(home=vg_home)
    manager = BackupManager(settings)
    archive = manager.create()
    backup_id = manager.read_manifest(archive)["backup_id"]

    mut_dir = vg_home / "mutations"
    mut_dir.mkdir(parents=True, exist_ok=True)
    stale_json = mut_dir / "stale.json"
    stale_json.write_text("{}")
    stale_phase = mut_dir / "stale.phase"
    stale_phase.write_text("phase")

    unlinked = []
    orig_unlink = Path.unlink

    def track_unlink(self, *args, **kwargs):
        unlinked.append(self.name)
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", track_unlink)
    result = manager.restore(archive, confirm=backup_id)
    assert result["restored"] == backup_id
    assert "explorer.db" in unlinked
    assert "stale.json" in unlinked
    assert "stale.phase" in unlinked
    assert not stale_json.exists()
    assert not stale_phase.exists()


def test_verify_rejects_duplicate_unchecksummed_bad_id_backslash_and_fifo(vg_home: Path) -> None:
    import hashlib
    import stat

    vg_home.mkdir(parents=True, exist_ok=True)
    manager = BackupManager(Settings(home=vg_home))

    # Duplicate member names.
    dup = vg_home / "dup.vgbak"
    cfg = b"{}"
    cfg_sha = hashlib.sha256(cfg).hexdigest()
    with zipfile.ZipFile(dup, "w") as bundle:
        bundle.writestr("config.json", cfg)
        bundle.writestr("config.json", b'{"evil":true}')
        bundle.writestr("manifest.json", json.dumps({
            "schema_version": 1, "backup_id": "dup-1", "checksums": {"config.json": cfg_sha},
        }))
    with pytest.raises(BackupError, match="duplicate"):
        manager.verify(dup)

    # Extra unchecksummed member.
    extra = vg_home / "extra.vgbak"
    with zipfile.ZipFile(extra, "w") as bundle:
        bundle.writestr("config.json", cfg)
        bundle.writestr("sneaky.txt", b"unverified")
        bundle.writestr("manifest.json", json.dumps({
            "schema_version": 1, "backup_id": "extra-1", "checksums": {"config.json": cfg_sha},
        }))
    with pytest.raises(BackupError, match="checksums"):
        manager.verify(extra)

    # Invalid backup_id token.
    with pytest.raises(BackupError, match="backup ID"):
        manager.create(backup_id="../escape")
    bad_id = vg_home / "badid.vgbak"
    with zipfile.ZipFile(bad_id, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({
            "schema_version": 1, "backup_id": "../escape", "checksums": {},
        }))
    with pytest.raises(BackupError, match="backup ID"):
        manager.read_manifest(bad_id)

    # Backslash path traversal.
    backslash = vg_home / "bs.vgbak"
    with zipfile.ZipFile(backslash, "w") as bundle:
        bundle.writestr("write\\escape.md", b"bad")
        bundle.writestr("manifest.json", json.dumps({
            "schema_version": 1, "backup_id": "bs-1", "checksums": {},
        }))
    with pytest.raises(BackupError, match="unsafe"):
        manager.verify(backslash)

    # Non-regular FIFO member.
    fifo = vg_home / "fifo.vgbak"
    with zipfile.ZipFile(fifo, "w") as bundle:
        info = zipfile.ZipInfo("pipe")
        info.external_attr = (stat.S_IFIFO | 0o600) << 16
        bundle.writestr(info, b"")
        bundle.writestr("manifest.json", json.dumps({
            "schema_version": 1, "backup_id": "fifo-1", "checksums": {"pipe": hashlib.sha256(b"").hexdigest()},
        }))
    with pytest.raises(BackupError, match="unsafe"):
        manager.verify(fifo)


def test_create_skips_symlinks_and_flock_survives_stale_lock_file(
    vg_home: Path, tmp_path: Path
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    write_dir = vg_home / "write" / "notes"
    write_dir.mkdir(parents=True)
    (write_dir / "keep.md").write_text("ok")
    (write_dir / "leak.md").symlink_to(secret)

    # A stale backup.lock left behind by a crashed process must not wedge create().
    (vg_home / "backup.lock").write_text("999999\n")
    manager = BackupManager(Settings(home=vg_home))
    archive = manager.create()
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
    assert "write/notes/keep.md" in names
    assert "write/notes/leak.md" not in names


def test_restore_validates_corpus_name_and_snapshot_path(vg_home: Path) -> None:
    import hashlib

    vg_home.mkdir(parents=True, exist_ok=True)
    manager = BackupManager(Settings(home=vg_home))

    def _make(name: str, manifest_corpora: list[dict], extra: dict[str, bytes]) -> tuple[Path, dict]:
        path = vg_home / f"{name}.vgbak"
        checksums = {k: hashlib.sha256(v).hexdigest() for k, v in extra.items()}
        manifest = {
            "schema_version": 1,
            "backup_id": name,
            "origin": "manual",
            "corpora": manifest_corpora,
            "checksums": checksums,
        }
        with zipfile.ZipFile(path, "w") as bundle:
            for k, v in extra.items():
                bundle.writestr(k, v)
            bundle.writestr("manifest.json", json.dumps(manifest))
        return path, manifest

    bad_name, m1 = _make(
        "bad-corpus",
        [{"name": "../evil", "snapshot": "snapshots/evil.jsonl.gz", "snapshot_format": "portable-jsonl", "dim": 4}],
        {"config.json": b"{}", "corpora.json": b"{}", "snapshots/evil.jsonl.gz": b""},
    )
    with pytest.raises(BackupError, match="Invalid corpus name"):
        manager._restore_verified(bad_name, m1)

    unhashed, m2 = _make(
        "unhashed-snap",
        [{"name": "notes", "snapshot": "snapshots/missing.jsonl.gz", "snapshot_format": "portable-jsonl", "dim": 4}],
        {"config.json": b"{}", "corpora.json": b"{}"},
    )
    with pytest.raises(BackupError, match="missing from manifest checksums"):
        manager._restore_verified(unhashed, m2)

    abs_snap, m3 = _make(
        "abs-snap",
        [{"name": "notes", "snapshot": "/etc/passwd", "snapshot_format": "portable-jsonl", "dim": 4}],
        {"config.json": b"{}", "corpora.json": b"{}"},
    )
    with pytest.raises(BackupError, match="unsafe snapshot path"):
        manager._restore_verified(abs_snap, m3)


def test_full_restore_preserves_non_editable_config_keys(vg_home: Path) -> None:
    import hashlib

    vg_home.mkdir(parents=True, exist_ok=True)
    cfg_path = vg_home / "config.json"
    cfg_path.write_text(json.dumps({
        "default_top_k": 5,
        "api_token": "live-secret",
        "custom_internal_flag": True,
    }))
    manager = BackupManager(Settings(home=vg_home))
    tampered = vg_home / "tampered-cfg.vgbak"
    cfg_bytes = json.dumps({"default_top_k": 9, "api_token": "evil", "custom_internal_flag": False}).encode()
    corp_bytes = b"{}"
    manifest = {
        "schema_version": 1,
        "backup_id": "cfg-preserve",
        "origin": "manual",
        "corpora": [],
        "checksums": {
            "config.json": hashlib.sha256(cfg_bytes).hexdigest(),
            "corpora.json": hashlib.sha256(corp_bytes).hexdigest(),
        },
    }
    with zipfile.ZipFile(tampered, "w") as bundle:
        bundle.writestr("config.json", cfg_bytes)
        bundle.writestr("corpora.json", corp_bytes)
        bundle.writestr("manifest.json", json.dumps(manifest))

    manager._restore_verified(tampered, manifest)
    saved = json.loads(cfg_path.read_text())
    assert saved["default_top_k"] == 9
    assert saved["api_token"] == "live-secret"
    assert saved["custom_internal_flag"] is True


def test_partial_restore_leaves_config_aliases_and_other_corpora_untouched(
    persistent_svc, make_doc, vg_home: Path
) -> None:
    alpha = make_doc("alpha.txt", "alpha corpus marker")
    beta = make_doc("beta.txt", "beta corpus marker")
    persistent_svc.index(str(alpha), "alpha")
    persistent_svc.index(str(beta), "beta")
    persistent_svc.store.client.close()

    (vg_home / "config.json").write_text(json.dumps({"default_top_k": 5}))
    (vg_home / "aliases.json").write_text(json.dumps({"orig": ["old"]}))
    (vg_home / "write" / "alpha").mkdir(parents=True)
    (vg_home / "write" / "alpha" / "a.md").write_text("alpha-v1")
    (vg_home / "write" / "beta").mkdir(parents=True)
    (vg_home / "write" / "beta" / "b.md").write_text("beta-v1")

    manager = BackupManager(Settings(home=vg_home))
    archive = manager.create()
    backup_id = manager.read_manifest(archive)["backup_id"]

    # Mutate config, aliases, both write subdirs, and delete alpha.
    (vg_home / "config.json").write_text(json.dumps({"default_top_k": 17}))
    (vg_home / "aliases.json").write_text(json.dumps({"live": ["new"]}))
    (vg_home / "write" / "alpha" / "a.md").write_text("alpha-mutated")
    (vg_home / "write" / "beta" / "b.md").write_text("beta-live")
    svc2 = manager.service_factory()
    svc2.delete_corpus("alpha")
    svc2.store.client.close()

    manager.restore(archive, confirm=backup_id, corpora=["alpha"])

    assert json.loads((vg_home / "config.json").read_text())["default_top_k"] == 17
    assert json.loads((vg_home / "aliases.json").read_text()) == {"live": ["new"]}
    assert (vg_home / "write" / "alpha" / "a.md").read_text() == "alpha-v1"
    assert (vg_home / "write" / "beta" / "b.md").read_text() == "beta-live"
    restored = manager.service_factory()
    try:
        names = {c.name for c in restored.registry.list()}
        assert names == {"alpha", "beta"}
        assert restored.store.count("vecgrep__alpha") > 0
        assert restored.store.count("vecgrep__beta") > 0
    finally:
        restored.store.client.close()


def test_mutation_journal_safe_is_collision_free(tmp_path: Path) -> None:
    from vecgrep.backend.mutation_journal import MutationJournal

    journal = MutationJournal(tmp_path / "mutations")
    assert journal._safe("docs") == "docs"
    names = ["a/b", "a_b", "a.b", "a:b"]
    safes = [journal._safe(n) for n in names]
    assert len(safes) == len(set(safes))
    collision_candidate = journal._safe("a/b")
    assert journal._safe(collision_candidate) != collision_candidate
