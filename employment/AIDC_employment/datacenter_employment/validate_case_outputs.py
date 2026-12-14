"""Build a lightweight validation report for single-case campus employment outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Read a pipeline output, treating a headerless empty file as no impacts."""
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _nonnegative_check(frame: pd.DataFrame, column: str) -> tuple[float, bool]:
    if frame.empty or column not in frame:
        return 0.0, True
    values = frame[column].dropna()
    return (float(values.min()) if not values.empty else 0.0, bool((values >= 0).all()))


def _append_spend_io_checks(
    rows: list[dict],
    frame: pd.DataFrame,
    phase: str,
    direct: str,
    indirect: str,
    induced: str,
    total: str,
) -> None:
    if (
        frame.empty
        or "impact_method" not in frame
        or not frame["impact_method"].eq("spend_io").any()
    ):
        return
    error = (frame[direct] + frame[indirect] + frame[induced] - frame[total]).abs()
    rows.append(
        {
            "check_id": f"{phase}_total_identity",
            "check_type": "internal_consistency",
            "metric": total,
            "scope": "spend_io_rows",
            "observed_value": float(error.max()),
            "benchmark_value": 1e-8,
            "comparison_method": "max abs(total - direct - indirect - induced) <= tolerance",
            "pass_flag": bool(error.max() <= 1e-8),
            "severity": "high",
            "notes": "",
        }
    )
    if phase == "construction" and "construction_benchmark_warning" in frame:
        benchmark_warnings = frame["construction_benchmark_warning"].fillna(False)
        rows.append(
            {
                "check_id": "construction_exact_state_benchmark",
                "check_type": "quality_control",
                "metric": "construction_benchmark_warning",
                "scope": "VA_MN_GA_exact_state_audits",
                "observed_value": int(benchmark_warnings.sum()),
                "benchmark_value": 0,
                "comparison_method": "exact-state total/direct relative error within 25 percent",
                "pass_flag": not bool(benchmark_warnings.any()),
                "severity": "high",
                "notes": "Warning only; spend-I/O employment is not silently rescaled.",
            }
        )
    excess = frame["local_final_demand_usd"] - frame["implied_total_spend_usd"]
    rows.append(
        {
            "check_id": f"{phase}_local_demand_bound",
            "check_type": "internal_consistency",
            "metric": "local_final_demand_usd",
            "scope": "spend_io_rows",
            "observed_value": float(excess.max()),
            "benchmark_value": 1e-6,
            "comparison_method": "max(local final demand - implied total spend) <= tolerance",
            "pass_flag": bool(excess.max() <= 1e-6),
            "severity": "high",
            "notes": "",
        }
    )
    reconciliation = frame["direct_reconciliation_ratio"].dropna()
    rows.append(
        {
            "check_id": f"{phase}_direct_reconciliation",
            "check_type": "quality_control",
            "metric": "direct_reconciliation_ratio",
            "scope": "spend_io_rows",
            "observed_value": float(reconciliation.mean()),
            "benchmark_value": 1.0,
            "comparison_method": "all values within 0.75 to 1.25",
            "pass_flag": bool(reconciliation.between(0.75, 1.25).all()),
            "severity": "high",
            "notes": "No silent multiplier adjustment is applied when this check fails.",
        }
    )


def build_validation_report(
    construction: pd.DataFrame,
    operations: pd.DataFrame,
    uncertainty: pd.DataFrame | None = None,
    campus: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    construction_min, construction_nonnegative = _nonnegative_check(
        construction, "direct_construction_job_years"
    )
    operations_min, operations_nonnegative = _nonnegative_check(
        operations, "direct_operating_jobs"
    )
    rows.append(
        {
            "check_id": "construction_nonnegative",
            "check_type": "internal_consistency",
            "metric": "direct_construction_job_years",
            "scope": "all_rows",
            "observed_value": construction_min,
            "benchmark_value": 0.0,
            "comparison_method": "min >= 0",
            "pass_flag": construction_nonnegative,
            "severity": "high",
            "notes": "",
        }
    )
    _append_spend_io_checks(
        rows,
        construction,
        "construction",
        "direct_construction_job_years",
        "indirect_construction_job_years",
        "induced_construction_job_years",
        "total_construction_job_years",
    )
    _append_spend_io_checks(
        rows,
        operations,
        "operations",
        "direct_operating_jobs",
        "indirect_operating_jobs",
        "induced_operating_jobs",
        "total_operating_jobs",
    )
    rows.append(
        {
            "check_id": "operations_nonnegative",
            "check_type": "internal_consistency",
            "metric": "direct_operating_jobs",
            "scope": "all_rows",
            "observed_value": operations_min,
            "benchmark_value": 0.0,
            "comparison_method": "min >= 0",
            "pass_flag": operations_nonnegative,
            "severity": "high",
            "notes": "",
        }
    )
    rows.append(
        {
            "check_id": "operations_monotonic_stock",
            "check_type": "structural",
            "metric": "mw_stock",
            "scope": "by_state",
            "observed_value": (
                float(operations["mw_stock"].min()) if not operations.empty else 0.0
            ),
            "benchmark_value": 1.0,
            "comparison_method": "is_monotonic_increasing for each state",
            "pass_flag": bool(
                all(
                    group.sort_values("impact_year")["mw_stock"].is_monotonic_increasing
                    for _, group in operations.groupby("st")
                )
            ),
            "severity": "medium",
            "notes": "",
        }
    )
    if uncertainty is not None and not uncertainty.empty:
        rows.append(
            {
                "check_id": "uncertainty_rows_present",
                "check_type": "artifact",
                "metric": "uncertainty_summary",
                "scope": "file",
                "observed_value": int(uncertainty.shape[0]),
                "benchmark_value": 1,
                "comparison_method": "row_count > 0",
                "pass_flag": bool(uncertainty.shape[0] > 0),
                "severity": "low",
                "notes": "",
            }
        )
    if campus is not None and not campus.empty:
        metadata_ok = (
            set(campus.get("currency", pd.Series(dtype=str)).astype(str)) == {"USD"}
            and set(pd.to_numeric(campus.get("price_year", pd.Series(dtype=float))))
            == {2024}
            and set(campus.get("capacity_basis", pd.Series(dtype=str)).astype(str))
            == {"IT"}
        )
        rows.append(
            {
                "check_id": "campus_monetary_capacity_basis",
                "check_type": "artifact",
                "metric": "currency_price_year_capacity_basis",
                "scope": "datacenter_campus_impacts_annual.csv",
                "observed_value": int(metadata_ok),
                "benchmark_value": 1,
                "comparison_method": "all rows are USD, 2024, IT",
                "pass_flag": bool(metadata_ok),
                "severity": "high",
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construction", type=Path, required=True)
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--uncertainty", type=Path, default=None)
    parser.add_argument("--campus", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    construction = _read_optional_csv(args.construction)
    operations = _read_optional_csv(args.operations)
    uncertainty = _read_optional_csv(args.uncertainty) if args.uncertainty else None
    campus = _read_optional_csv(args.campus) if args.campus else None
    report = build_validation_report(construction, operations, uncertainty, campus)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
