"""Path moves must not hide duplicated source identities from diagnostics."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _move_to_symlink(svc, tmp_path, *, index_canonical=True):
    old_root = tmp_path / "snapshots"
    old_root.mkdir()
    old = old_root / "guide.md"
    old.write_text("Repository indexing preserves stable source identities.")
    svc.index(str(old), "fixture")
    real_root = tmp_path / "storage"
    old_root.rename(real_root)
    old_root.symlink_to(real_root, target_is_directory=True)
    real = real_root / old.name
    if index_canonical:
        # A directory index registers the resolved path beside the old one.
        # Indexing the single file would retire the old spelling instead.
        svc.index(str(old_root), "fixture")
    return old, real


def _alias_issues(svc, corpus="fixture"):
    return [i for i in svc.diagnose(corpora={corpus})
            if i["kind"] == "source_path_aliases"]


def test_doctor_detects_the_move_then_symlink_failure(svc, tmp_path):
    old, real = _move_to_symlink(svc, tmp_path)
    issues = _alias_issues(svc)
    assert len(issues) == 1
    issue = issues[0]
    assert issue["fixable"] is False
    assert issue["extra_sources"] == 1
    assert issue["groups"] == [{
        "canonical_source_id": str(real),
        "source_ids": sorted([str(old), str(real)]),
        "canonical_registered": True,
    }]


def test_doctor_reports_aliases_even_without_a_registered_canonical_path(svc, tmp_path):
    old, real = _move_to_symlink(svc, tmp_path, index_canonical=False)
    second_root = tmp_path / "second"
    second_root.mkdir()
    second = second_root / old.name
    second.write_text(real.read_text())
    svc.index(str(second), "fixture")
    second.unlink()
    second_root.rmdir()
    second_root.symlink_to(real.parent, target_is_directory=True)

    issue, = _alias_issues(svc)
    assert issue["groups"] == [{
        "canonical_source_id": str(real),
        "source_ids": sorted([str(old), str(second)]),
        "canonical_registered": False,
    }]


def test_fix_does_not_choose_or_delete_an_alias(persistent_svc, tmp_path, stub_backend):
    _move_to_symlink(persistent_svc, tmp_path)
    before = persistent_svc.registry.get("fixture")
    vectors = persistent_svc.store.source_counts("vecgrep__fixture")
    lexical = list(persistent_svc.bm25.iter_sources("fixture"))
    calls = stub_backend.calls

    actions = persistent_svc.reconcile(reindex=True, corpora={"fixture"})

    assert actions == [{"corpus": "fixture", "kind": "source_path_aliases",
                        "action": "needs_source_deduplication"}]
    assert persistent_svc.registry.get("fixture") == before
    assert persistent_svc.store.source_counts("vecgrep__fixture") == vectors
    assert list(persistent_svc.bm25.iter_sources("fixture")) == lexical
    assert stub_backend.calls == calls


def test_distinct_files_with_equal_content_are_not_path_aliases(svc, make_doc):
    for name in ("one.md", "two.md"):
        svc.index(str(make_doc(name, "Identical content in distinct source files.")), "fixture")
    assert _alias_issues(svc) == []


def test_hard_links_retain_distinct_canonical_path_identities(svc, make_doc):
    first = make_doc("one.md", "Two intentional hard-link names.")
    second = first.with_name("two.md")
    second.hardlink_to(first)
    for path in (first, second):
        svc.index(str(path), "fixture")
    assert _alias_issues(svc) == []


def test_missing_aliases_are_orphans_and_urls_are_not_files(svc, tmp_path):
    old, real = _move_to_symlink(svc, tmp_path)
    real.unlink()
    corpus = svc.registry.get("fixture")
    corpus.sources.append("https://example.test/guide.md")
    svc.registry.upsert(corpus)
    issues = svc.diagnose(corpora={"fixture"})
    assert not [i for i in issues if i["kind"] == "source_path_aliases"]
    assert {i["source_id"] for i in issues if i["kind"] == "orphaned_source"} == {
        str(old), str(real),
    }


def test_alias_detection_respects_corpus_selection(svc, tmp_path, make_doc):
    _move_to_symlink(svc, tmp_path)
    svc.index(str(make_doc("other.md", "Another corpus.")), "other")
    assert _alias_issues(svc, "other") == []


def _run_in_subprocess(args):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    done = subprocess.run([sys.executable, "-m", "vecgrep.cli.main", *args], cwd=root,
                          env=env, text=True, capture_output=True, timeout=30, check=False)
    return done.returncode, done.stdout, done.stderr


@pytest.fixture
def run_in_process(monkeypatch):
    """Invoke the CLI in this interpreter.

    `doctor` opens a service and leaves it for process exit to close, which
    would keep the local Qdrant folder locked for the next invocation here, so
    close every service the command opened as soon as it returns.
    """
    from click.testing import CliRunner

    from vecgrep.cli import main as cli_main

    opened = []
    real_service = cli_main.VecgrepService

    def tracking(*args, **kwargs):
        opened.append(real_service(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(cli_main, "VecgrepService", tracking)

    def run(args):
        try:
            result = CliRunner().invoke(cli_main.cli, args)
        finally:
            for service in opened:
                service.store.client.close()
            opened.clear()
        return result.exit_code, result.stdout, result.output

    return run


# One case goes through a real interpreter so the process exit status is
# checked end to end; the other drives the same command in-process, which is
# several seconds cheaper and covers the exit code and output just as well.
@pytest.mark.parametrize("fix, in_process", [
    pytest.param(False, False, id="real-process"),
    pytest.param(True, True, id="in-process-with-fix"),
])
def test_cli_reports_aliases_and_refuses_a_healthy_exit(persistent_svc, tmp_path, request, fix, in_process):
    run = request.getfixturevalue("run_in_process") if in_process else _run_in_subprocess
    _move_to_symlink(persistent_svc, tmp_path)
    persistent_svc.store.client.close()
    args = ["doctor", "--corpus", "fixture", "--require-healthy"]
    if fix:
        args.append("--fix")
    code, stdout, detail = run(args)
    assert code == 1, detail
    assert "source_path_aliases" in stdout
    assert "confirm canonical coverage" in stdout
    assert "vecgrep index <source>" not in stdout
    code, stdout, detail = run([*args, "--json"])
    assert code == 1, detail
    report = json.loads(stdout)
    assert report["remaining_issues"][0]["kind"] == "source_path_aliases"
