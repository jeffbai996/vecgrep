"""Contract test for BT-06: MutationJournal.finish() must unlink .json before .phase."""
from __future__ import annotations

from pathlib import Path

from vecgrep.backend.mutation_journal import MutationJournal


def test_bt06_finish_unlinks_json_before_phase(tmp_path: Path, monkeypatch) -> None:
    journal = MutationJournal(tmp_path / "mutations")
    journal.write({"corpus": "docs", "phase": "prepared", "old_points": []})
    journal.advance_phase("docs", "bm25_done")

    json_path = journal.path("docs")
    phase_path = journal.phase_path("docs")
    assert json_path is not None and phase_path is not None
    assert json_path.exists() and phase_path.exists()

    unlinked: list[str] = []
    real_unlink = Path.unlink

    def spy_unlink(self: Path, missing_ok: bool = False) -> None:
        if self in (json_path, phase_path):
            unlinked.append(self.name)
            # Simulate a crash right after the first unlink completes:
            if len(unlinked) == 1:
                real_unlink(self, missing_ok=missing_ok)
                raise SystemExit("simulated crash after first unlink")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", spy_unlink)
    try:
        journal.finish("docs")
    except SystemExit:
        pass

    assert len(unlinked) >= 1, "finish() did not unlink any journal files"
    assert unlinked[0] == json_path.name, (
        f"finish() unlinked {unlinked[0]!r} before {json_path.name!r}; "
        "a crash between unlinks leaves a stale 'prepared' intent that rolls back committed data"
    )
    assert journal.read("docs") is None, (
        "after simulated crash mid-finish(), journal.read() still reports a pending intent"
    )
