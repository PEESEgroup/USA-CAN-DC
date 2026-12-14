from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from employment import run_employment_case
from employment.jedi_runner import JediRunArtifacts
from employment.reporting import write_data_dictionary
from employment.standardize import CONSTRUCTION_MERGED_COLUMNS, OPERATING_MERGED_COLUMNS


def _invoke_main(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr("sys.argv", ["run_employment_case.py", *argv])
    run_employment_case.main()


def test_parser_allows_disabling_offshore_direct_runtime() -> None:
    parser = run_employment_case.build_arg_parser()
    args = parser.parse_args(
        ["--case-dir", "D:/case", "--no-jedi-offshore-direct-runtime"]
    )
    assert args.jedi_offshore_direct_runtime is False


def test_coverage_only_short_circuits_before_merge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    output_dir = tmp_path / "results"
    jedi_dir = output_dir / "jedi"

    def _fake_run_jedi_case(**_: object) -> JediRunArtifacts:
        jedi_dir.mkdir(parents=True, exist_ok=True)
        (jedi_dir / "build_coverage_report.csv").write_text("x\n1\n", encoding="utf-8")
        return JediRunArtifacts(
            command=["python"],
            monitor_command=None,
            monitor_pid=None,
            monitor_log=None,
            output_dir=str(jedi_dir),
            staged_output_dir=None,
            status="success",
            stdout_tail="",
            stderr_tail="",
        )

    monkeypatch.setattr(run_employment_case, "run_jedi_case", _fake_run_jedi_case)
    monkeypatch.setattr(
        run_employment_case,
        "load_aidc_results",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("should not load AIDC")
        ),
    )
    monkeypatch.setattr(
        run_employment_case,
        "load_jedi_results",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("should not load JEDI")
        ),
    )

    _invoke_main(
        monkeypatch,
        [
            "--case-dir",
            str(case_dir),
            "--output-dir",
            str(output_dir),
            "--jedi-output-dir",
            str(jedi_dir),
            "--run-jedi-only",
            "--jedi-coverage-only",
        ],
    )

    manifest = json.loads(
        (output_dir / "employment_run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["jedi_run"]["status"] == "success"
    assert (output_dir / "employment_run_log.md").read_text(encoding="utf-8").find(
        "coverage-only"
    ) >= 0


def test_jedi_failure_raises_with_root_cause_and_preserves_partial_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    output_dir = tmp_path / "results"
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()

    def _fake_run_jedi_case(**_: object) -> JediRunArtifacts:
        return JediRunArtifacts(
            command=["python"],
            monitor_command=None,
            monitor_pid=None,
            monitor_log=None,
            output_dir=str(output_dir / "jedi"),
            staged_output_dir=str(staged_dir),
            status="failed",
            stdout_tail="stdout tail",
            stderr_tail="stderr tail",
        )

    monkeypatch.setattr(run_employment_case, "run_jedi_case", _fake_run_jedi_case)

    with pytest.raises(RuntimeError, match="stderr tail"):
        _invoke_main(
            monkeypatch,
            [
                "--case-dir",
                str(case_dir),
                "--output-dir",
                str(output_dir),
                "--run-jedi-only",
            ],
        )

    manifest = json.loads(
        (output_dir / "employment_run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["jedi_run"]["status"] == "failed"
    assert manifest["jedi_run"]["staged_output_dir"] == str(staged_dir)


def test_reuse_existing_results_skips_reruns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    output_dir = tmp_path / "results"
    aidc_dir = output_dir / "aidc"
    jedi_dir = output_dir / "jedi"
    aidc_dir.mkdir(parents=True)
    jedi_dir.mkdir(parents=True)

    pd.DataFrame(
        {
            "impact_year": [2030],
            "st": ["TX"],
            "country": ["USA"],
            "scenario": ["base"],
            "direct_construction_job_years": [1.0],
            "indirect_construction_job_years": [1.0],
            "induced_construction_job_years": [1.0],
            "total_construction_job_years": [3.0],
            "total_construction_earnings_usd": [10.0],
            "total_construction_output_usd": [20.0],
            "economic_method_version": ["dc_calibrated_v2"],
        }
    ).to_csv(aidc_dir / "datacenter_construction_impacts_annual.csv", index=False)
    pd.DataFrame(
        {
            "impact_year": [2030],
            "st": ["TX"],
            "country": ["USA"],
            "scenario": ["base"],
            "direct_operating_jobs": [1.0],
            "indirect_operating_jobs": [1.0],
            "induced_operating_jobs": [1.0],
            "total_operating_jobs": [3.0],
            "total_operating_earnings_usd": [10.0],
            "total_operating_output_usd": [20.0],
            "economic_method_version": ["dc_calibrated_v2"],
        }
    ).to_csv(aidc_dir / "datacenter_operating_impacts_annual.csv", index=False)
    pd.DataFrame(
        {
            "impact_year": [2030],
            "tech": ["utility pv"],
            "st": ["TX"],
            "country": ["USA"],
            "construction_jobs_fte_direct": [1.0],
            "construction_jobs_fte_indirect": [1.0],
            "construction_jobs_fte_induced": [1.0],
            "construction_jobs_fte_total": [3.0],
            "construction_earnings_usd_total": [10.0],
            "construction_output_usd_total": [20.0],
            "construction_value_added_usd_total": [5.0],
        }
    ).to_csv(jedi_dir / "construction_impacts_annual.csv", index=False)
    pd.DataFrame(
        {
            "impact_year": [2030],
            "tech": ["utility pv"],
            "st": ["TX"],
            "country": ["USA"],
            "operating_jobs_fte_direct": [1.0],
            "operating_jobs_fte_indirect": [1.0],
            "operating_jobs_fte_induced": [1.0],
            "operating_jobs_fte_total": [3.0],
            "operating_earnings_usd_total": [10.0],
            "operating_output_usd_total": [20.0],
            "operating_value_added_usd_total": [5.0],
        }
    ).to_csv(jedi_dir / "operating_impacts_annual.csv", index=False)

    monkeypatch.setattr(
        run_employment_case,
        "run_aidc_case",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("AIDC should be reused")
        ),
    )
    monkeypatch.setattr(
        run_employment_case,
        "run_jedi_case",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("JEDI should be reused")
        ),
    )

    _invoke_main(
        monkeypatch,
        [
            "--case-dir",
            str(case_dir),
            "--output-dir",
            str(output_dir),
            "--aidc-output-dir",
            str(aidc_dir),
            "--jedi-output-dir",
            str(jedi_dir),
            "--reuse-existing-results",
        ],
    )

    assert (output_dir / "construction_impacts_annual.csv").exists()
    assert (output_dir / "operating_impacts_annual.csv").exists()


def test_data_dictionary_matches_merged_output_columns(tmp_path: Path) -> None:
    write_data_dictionary(tmp_path)
    dictionary = pd.read_csv(tmp_path / "employment_data_dictionary.csv")
    fields = set(dictionary["field"])
    expected = set(CONSTRUCTION_MERGED_COLUMNS) | set(OPERATING_MERGED_COLUMNS)
    assert expected.issubset(fields)
    assert "direct_construction_earnings_usd" not in fields
    assert {
        "jobs_indirect_tcpu",
        "jobs_induced_tcpu",
        "jobs_indirect_professional_services",
        "jobs_induced_professional_services",
    }.isdisjoint(fields)
