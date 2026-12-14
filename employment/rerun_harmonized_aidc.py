"""Stage and promote harmonized AIDC results without rerunning JEDI.

The command has two explicit phases.  ``stage`` writes every newly calculated
AIDC result below ``employment/results/rerun`` and verifies that all non-AIDC
rows are unchanged.  Only a separately invoked ``promote`` operation replaces
the AIDC portion of the live combined annual tables; it keeps a recoverable
copy of the pre-promotion tables under the rerun directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from employment.AIDC_employment.datacenter_employment.harmonized_aidc import (
    METHOD_VERSION,
    build_case,
)


PHASE_FILES = {
    "construction": "construction_impacts_annual.csv",
    "operating": "operating_impacts_annual.csv",
}
SCENARIOS = ("low", "base", "high")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cases(results_dir: Path, case_names: list[str] | None) -> list[str]:
    if case_names:
        return case_names
    return sorted(
        path.name
        for path in results_dir.iterdir()
        if path.is_dir()
        and path.name not in {"rerun", "_batch_logs"}
        and all((path / filename).exists() for filename in PHASE_FILES.values())
    )


def _aidc_rows(annual: pd.DataFrame, phase: str, columns: list[str]) -> pd.DataFrame:
    """Convert harmonized Type-II detail to the legacy merged-table schema.

    Direct employment remains the fixed public IT-MW calibration.  The I-O
    direct/indirect/induced jobs are rescaled together to that direct count,
    retaining the regional multiplier while preventing a second direct-job
    definition from entering the merged results.
    """
    io_phase = "operations" if phase == "operating" else phase
    frame = annual.loc[annual["phase"].eq(io_phase)].copy()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    metrics = ["jobs", "earnings_usd", "value_added_usd"]
    grouped = (
        frame.groupby(["case_name", "scenario", "impact_year", "st", "country", "effect"], as_index=False)[
            metrics
        ]
        .sum()
    )
    wide = grouped.pivot(
        index=["case_name", "scenario", "impact_year", "st", "country"],
        columns="effect",
        values=metrics,
    )
    wide.columns = [f"io_{metric}_{effect}" for metric, effect in wide.columns]
    wide = wide.reset_index()
    for effect in ("direct", "indirect", "induced"):
        for metric in metrics:
            column = f"io_{metric}_{effect}"
            if column not in wide:
                wide[column] = 0.0
    direct_col = (
        "direct_construction_job_years" if phase == "construction" else "direct_operating_fte"
    )
    direct_target = (
        frame.groupby(["case_name", "scenario", "impact_year", "st", "country"], as_index=False)[direct_col]
        .first()
        .rename(columns={direct_col: "jobs_direct"})
    )
    wide = wide.merge(
        direct_target, on=["case_name", "scenario", "impact_year", "st", "country"], validate="one_to_one"
    )
    io_direct = wide["io_jobs_direct"]
    if ((io_direct <= 0) & (wide["jobs_direct"] > 0)).any():
        raise ValueError(f"Non-positive I-O direct jobs in {phase} result")
    scale = wide["jobs_direct"].div(io_direct.where(io_direct != 0, 1.0))
    wide["jobs_indirect"] = wide["io_jobs_indirect"] * scale
    wide["jobs_induced"] = wide["io_jobs_induced"] * scale
    wide["jobs_indirect_induced"] = wide["jobs_indirect"] + wide["jobs_induced"]
    wide["jobs_total"] = wide["jobs_direct"] + wide["jobs_indirect_induced"]
    wide["earnings_total_usd"] = wide[
        ["io_earnings_usd_direct", "io_earnings_usd_indirect", "io_earnings_usd_induced"]
    ].sum(axis=1)
    wide["value_added_total_usd"] = wide[
        ["io_value_added_usd_direct", "io_value_added_usd_indirect", "io_value_added_usd_induced"]
    ].sum(axis=1)
    # Final demand is already producer-price demand, so it is the appropriate
    # AIDC campus gross-output diagnostic for this compatibility table.
    output = frame.groupby(["case_name", "scenario", "impact_year", "st", "country"], as_index=False)[
        "final_demand_2024_usd"
    ].first()
    wide = wide.merge(
        output, on=["case_name", "scenario", "impact_year", "st", "country"], validate="one_to_one"
    ).rename(columns={"final_demand_2024_usd": "output_total_usd"})
    vintage = frame.groupby(["st", "country"], as_index=False)["source_data_vintages"].first()
    wide = wide.merge(vintage, on=["st", "country"], validate="many_to_one")
    result = wide.copy()
    result["tech"] = "AIDC"
    result["source_currency"] = "USD"
    result["multiplier_source_currency"] = result["country"].map({"USA": "USD", "CAN": "CAD"})
    result["source_price_year"] = 2024
    result["fx_source_currency_per_usd"] = result["country"].map({"USA": 1.0, "CAN": 1.0})
    result["price_adjustment_factor"] = 1.0
    result["multiplier_data_year"] = result["country"].map({"USA": 2017, "CAN": 2022})
    result["multiplier_data_vintages"] = result["source_data_vintages"]
    result["deflator_source"] = "Harmonized AIDC I-O inputs expressed in 2024 USD"
    result["fx_application"] = "included_once_in_harmonized_response"
    result["monetary_basis_verified"] = True
    result["currency"] = "USD"
    result["price_year"] = 2024
    for column in columns:
        if column not in result:
            result[column] = pd.NA
    if (result["jobs_total"] < 0).any() or (result["value_added_total_usd"] < 0).any():
        raise ValueError(f"Negative harmonized {phase} impacts")
    return result[columns]


def _write_csv_atomically(frame: pd.DataFrame, path: Path) -> None:
    with tempfile.NamedTemporaryFile("w", delete=False, dir=path.parent, suffix=".csv", newline="") as tmp:
        temp_path = Path(tmp.name)
        frame.to_csv(tmp, index=False)
    os.replace(temp_path, path)


def _same_non_aidc(live: pd.DataFrame, staged: pd.DataFrame) -> bool:
    left = live.loc[~live["tech"].eq("AIDC")].reset_index(drop=True)
    right = staged.loc[~staged["tech"].eq("AIDC")].reset_index(drop=True)
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False
    for column in left.columns:
        a, b = left[column], right[column]
        a_number = pd.to_numeric(a, errors="coerce")
        b_number = pd.to_numeric(b, errors="coerce")
        # CSV serialization can change a last binary digit (and turn a numeric
        # metadata token such as 2022 into an integer).  Treat those as the
        # same preserved JEDI/non-AIDC data, while retaining a tight numeric
        # tolerance that catches any real result change.
        numeric = (a.notna() == a_number.notna()).all() and (b.notna() == b_number.notna()).all()
        if numeric:
            if not np.isclose(a_number, b_number, rtol=1e-12, atol=1e-9, equal_nan=True).all():
                return False
        elif not ((a.astype("string") == b.astype("string")) | (a.isna() & b.isna())).all():
            return False
    return True


def stage_case(results_dir: Path, rerun_dir: Path, case_name: str) -> dict[str, object]:
    live_dir = results_dir / case_name
    case_dir = Path("runs_save") / case_name
    if not case_dir.exists():
        raise FileNotFoundError(f"ReEDS case output missing: {case_dir}")
    target = rerun_dir / case_name
    target.mkdir(parents=True, exist_ok=True)
    annual_frames = []
    for scenario in SCENARIOS:
        scenario_dir = target / "harmonized" / scenario
        annual_path, _, _ = build_case(case_dir, output_dir=scenario_dir, scenario=scenario)
        annual_frames.append(pd.read_csv(annual_path, low_memory=False))
    annual = pd.concat(annual_frames, ignore_index=True)
    annual.to_csv(target / "aidc_harmonized_impacts_annual.csv", index=False)
    item: dict[str, object] = {"case_name": case_name, "method_version": METHOD_VERSION, "phases": {}}
    for phase, filename in PHASE_FILES.items():
        live = pd.read_csv(live_dir / filename, low_memory=False)
        replacement = _aidc_rows(annual, phase, live.columns.tolist())
        staged = pd.concat([live.loc[~live["tech"].eq("AIDC")], replacement], ignore_index=True)
        staged_path = target / filename
        _write_csv_atomically(staged, staged_path)
        scenario_path = target / f"{phase}_impacts_annual"
        for scenario in SCENARIOS:
            _write_csv_atomically(
                staged.loc[staged["scenario"].eq(scenario)], scenario_path.with_name(scenario_path.name + f"_{scenario}.csv")
            )
        if not _same_non_aidc(live, staged):
            raise AssertionError(f"Non-AIDC rows changed while staging {case_name}/{phase}")
        aidc = staged.loc[staged["tech"].eq("AIDC")]
        item["phases"][phase] = {
            "live_non_aidc_sha256": _sha256(live_dir / filename),
            "staged_sha256": _sha256(staged_path),
            "aidc_rows": int(len(aidc)),
            "aidc_value_added_usd": float(aidc["value_added_total_usd"].sum()),
        }
    (target / "aidc_rerun_validation.json").write_text(json.dumps(item, indent=2), encoding="utf-8")
    return item


def stage(results_dir: Path, rerun_dir: Path, case_names: list[str] | None) -> None:
    rerun_dir.mkdir(parents=True, exist_ok=True)
    records = [stage_case(results_dir, rerun_dir, name) for name in _cases(results_dir, case_names)]
    manifest = {"status": "validated", "method_version": METHOD_VERSION, "cases": records}
    (rerun_dir / "aidc_rerun_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Validated and staged {len(records)} AIDC cases in {rerun_dir}")


def promote(results_dir: Path, rerun_dir: Path) -> None:
    manifest_path = rerun_dir / "aidc_rerun_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "validated" or manifest.get("method_version") != METHOD_VERSION:
        raise ValueError("Rerun manifest is absent, incomplete, or uses a different method")
    backup_root = rerun_dir / "backup_before_promotion"
    # Revalidate every table before any live result is modified.  This makes
    # promotion all-or-nothing with respect to external changes after staging.
    validated: list[tuple[str, str, Path, Path]] = []
    for record in manifest["cases"]:
        case_name = record["case_name"]
        for phase, filename in PHASE_FILES.items():
            live_path = results_dir / case_name / filename
            staged_path = rerun_dir / case_name / filename
            live = pd.read_csv(live_path, low_memory=False)
            staged = pd.read_csv(staged_path, low_memory=False)
            if not _same_non_aidc(live, staged):
                raise AssertionError(f"Refusing promotion: non-AIDC rows differ for {case_name}/{phase}")
            validated.append((case_name, phase, live_path, staged_path))
    for case_name, phase, live_path, staged_path in validated:
        filename = live_path.name
        backup = backup_root / case_name / filename
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copy2(live_path, backup)
        _write_csv_atomically(pd.read_csv(staged_path, low_memory=False), live_path)
        for scenario in SCENARIOS:
            staged_scenario = rerun_dir / case_name / f"{phase}_impacts_annual_{scenario}.csv"
            live_scenario = results_dir / case_name / staged_scenario.name
            backup_scenario = backup_root / case_name / staged_scenario.name
            if not backup_scenario.exists():
                shutil.copy2(live_scenario, backup_scenario)
            _write_csv_atomically(pd.read_csv(staged_scenario, low_memory=False), live_scenario)
    print(f"Promoted AIDC rows for {len(manifest['cases'])} validated cases; backups are in {backup_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "promote"))
    parser.add_argument("--results-dir", type=Path, default=Path("employment/results"))
    parser.add_argument("--rerun-dir", type=Path, default=Path("employment/results/rerun"))
    parser.add_argument("--case", action="append", dest="cases")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.results_dir, args.rerun_dir, args.cases)
    else:
        promote(args.results_dir, args.rerun_dir)


if __name__ == "__main__":
    main()
