"""Build a low/base/high uncertainty summary from campus_employment.py's deterministic outputs.

This pipeline does not use Monte Carlo sampling. campus_employment.py already computes
construction and operations job-years/earnings/output once per scenario in SCENARIOS =
("low", "base", "high") -- each scenario evaluates the low/base/high triplet value for every
parameter directly, with no randomness. This module just reshapes those long-format per-scenario
rows (one row per impact_year x st x scenario) into a wide summary (one row per impact_year x st,
with _low/_base/_high suffixed columns per metric) for convenient reporting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONSTRUCTION_VALUE_COLS = [
    "direct_construction_job_years",
    "indirect_construction_job_years",
    "induced_construction_job_years",
    "total_construction_job_years",
    "direct_construction_earnings_usd",
    "indirect_construction_earnings_usd",
    "induced_construction_earnings_usd",
    "total_construction_earnings_usd",
    "direct_construction_output_usd",
    "indirect_construction_output_usd",
    "induced_construction_output_usd",
    "total_construction_output_usd",
    "direct_construction_value_added_usd",
    "indirect_construction_value_added_usd",
    "induced_construction_value_added_usd",
    "total_construction_value_added_usd",
]

OPERATING_VALUE_COLS = [
    "direct_operating_jobs",
    "indirect_operating_jobs",
    "induced_operating_jobs",
    "total_operating_jobs",
    "direct_operating_earnings_usd",
    "indirect_operating_earnings_usd",
    "induced_operating_earnings_usd",
    "total_operating_earnings_usd",
    "direct_operating_output_usd",
    "indirect_operating_output_usd",
    "induced_operating_output_usd",
    "total_operating_output_usd",
    "direct_operating_value_added_usd",
    "indirect_operating_value_added_usd",
    "induced_operating_value_added_usd",
    "total_operating_value_added_usd",
]

ID_COLS = ["impact_year", "st", "country"]


def _read_optional_csv(path: Path) -> pd.DataFrame:
    """Read a pipeline output, treating a headerless empty file as no impacts."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _pivot_scenarios(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Reshape long-format per-scenario rows into one row per ID_COLS combination, with each
    value column split into _low / _base / _high columns."""
    if df.empty:
        return pd.DataFrame(columns=ID_COLS)
    present_cols = [c for c in value_cols if c in df.columns]
    pivoted = df.pivot_table(
        index=ID_COLS, columns="scenario", values=present_cols, aggfunc="first"
    )
    pivoted.columns = [f"{col}_{scenario}" for col, scenario in pivoted.columns]
    return pivoted.reset_index()


def build_uncertainty_summary(
    construction: pd.DataFrame, operations: pd.DataFrame
) -> pd.DataFrame:
    for name, frame in (("construction", construction), ("operations", operations)):
        if frame.empty:
            continue
        if set(frame["currency"].dropna().astype(str)) != {"USD"} or set(
            pd.to_numeric(frame["price_year"], errors="raise").astype(int)
        ) != {2024}:
            raise ValueError(f"{name} uncertainty input must be constant 2024 USD")
    constr_wide = _pivot_scenarios(construction, CONSTRUCTION_VALUE_COLS)
    ops_wide = _pivot_scenarios(operations, OPERATING_VALUE_COLS)
    if constr_wide.empty and ops_wide.empty:
        return pd.DataFrame()
    if constr_wide.empty:
        result = ops_wide.sort_values(ID_COLS).reset_index(drop=True)
        result["currency"], result["price_year"] = "USD", 2024
        return result
    if ops_wide.empty:
        result = constr_wide.sort_values(ID_COLS).reset_index(drop=True)
        result["currency"], result["price_year"] = "USD", 2024
        return result
    merged = constr_wide.merge(ops_wide, on=ID_COLS, how="outer")
    result = merged.sort_values(ID_COLS).reset_index(drop=True)
    result["currency"], result["price_year"] = "USD", 2024
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construction", type=Path, required=True)
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    construction = _read_optional_csv(args.construction)
    operations = _read_optional_csv(args.operations)
    summary = build_uncertainty_summary(construction, operations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
