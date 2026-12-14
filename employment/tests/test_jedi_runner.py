from __future__ import annotations

import subprocess
from pathlib import Path

from employment import jedi_runner


class _DummyPopen:
    pid = 1234

    def terminate(self) -> None:
        return None

    def wait(self, timeout: int | None = None) -> None:
        return None

    def kill(self) -> None:
        return None


def test_failed_run_preserves_existing_outputs(monkeypatch, tmp_path: Path) -> None:
    output_dir = tmp_path / "jedi"
    output_dir.mkdir()
    sentinel = output_dir / "keep.txt"
    sentinel.write_text("old", encoding="utf-8")

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _DummyPopen())

    def _fail_run(cmd, capture_output, text, check):  # noqa: ANN001
        staged_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (staged_dir / "partial.txt").write_text("new", encoding="utf-8")
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=cmd,
            output="stdout",
            stderr="stderr",
        )

    monkeypatch.setattr(subprocess, "run", _fail_run)

    artifacts = jedi_runner.run_jedi_case(
        case_dir=tmp_path / "case",
        output_dir=output_dir,
    )

    assert artifacts.status == "failed"
    assert sentinel.exists()
    assert artifacts.staged_output_dir is not None
    assert (Path(artifacts.staged_output_dir) / "partial.txt").exists()


def test_successful_run_replaces_output_dir(monkeypatch, tmp_path: Path) -> None:
    output_dir = tmp_path / "jedi"
    output_dir.mkdir()
    (output_dir / "old.txt").write_text("old", encoding="utf-8")

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _DummyPopen())

    def _ok_run(cmd, capture_output, text, check):  # noqa: ANN001
        staged_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (staged_dir / "new.txt").write_text("new", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_run)

    artifacts = jedi_runner.run_jedi_case(
        case_dir=tmp_path / "case",
        output_dir=output_dir,
        coverage_only=True,
    )

    assert artifacts.status == "success"
    assert artifacts.staged_output_dir is None
    assert not (output_dir / "old.txt").exists()
    assert (output_dir / "new.txt").exists()


def test_successful_run_reports_monitor_log_under_final_output_dir(
    monkeypatch, tmp_path: Path
) -> None:
    output_dir = tmp_path / "jedi"

    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: _DummyPopen())

    def _ok_run(cmd, capture_output, text, check):  # noqa: ANN001
        staged_dir = Path(cmd[cmd.index("--output-dir") + 1])
        (staged_dir / "excel_popup_monitor.log").write_text("log", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_run)

    artifacts = jedi_runner.run_jedi_case(
        case_dir=tmp_path / "case",
        output_dir=output_dir,
    )

    assert artifacts.status == "success"
    assert artifacts.monitor_log is not None
    monitor_log_path = Path(artifacts.monitor_log)
    assert monitor_log_path.parent == output_dir
    assert monitor_log_path.exists()
