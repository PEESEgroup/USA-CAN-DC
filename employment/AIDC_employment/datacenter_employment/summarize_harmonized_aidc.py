"""Summarize AIDC-only harmonized impacts for an M0/M20... scenario sweep."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def summarize(
    case_dirs: dict[str, Path],
    output_path: Path,
    start_year: int = 2026,
    end_year: int = 2035,
) -> Path:
    totals: list[pd.DataFrame] = []
    for scenario, directory in case_dirs.items():
        path = directory / "aidc_harmonized_impacts_annual.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing harmonized AIDC output for {scenario}: {path}"
            )
        frame = pd.read_csv(path)
        frame = frame.loc[
            frame["effect"].eq("type_ii_total")
            & frame["impact_year"].between(start_year, end_year)
        ].copy()
        frame["scenario"] = scenario
        totals.append(
            frame.groupby(["scenario", "country"], as_index=False)[
                [
                    "type_i_total_jobs",
                    "type_i_total_value_added_usd",
                    "type_ii_total_jobs",
                    "type_ii_total_value_added_usd",
                ]
            ].sum()
        )
    result = pd.concat(totals, ignore_index=True)
    baseline = result.loc[result["scenario"].eq("M0")].set_index("country")
    if baseline.empty:
        raise ValueError("M0 baseline is required")
    metrics = [
        column
        for column in result
        if column.startswith(("type_i_total_", "type_ii_total_"))
    ]
    for metric in metrics:
        result[f"delta_vs_m0_{metric}"] = result.apply(
            lambda row: row[metric] - baseline.loc[row["country"], metric], axis=1
        )
    result["analysis_window"] = f"{start_year}-{end_year}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", action="append", required=True, metavar="SCENARIO=RESULT_DIR"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-year", type=int, default=2026)
    parser.add_argument("--end-year", type=int, default=2035)
    args = parser.parse_args(argv)
    cases = {}
    for item in args.case:
        scenario, sep, path = item.partition("=")
        if not sep or not scenario or not path:
            raise ValueError("--case must be SCENARIO=RESULT_DIR")
        cases[scenario] = Path(path)
    print(summarize(cases, args.output, args.start_year, args.end_year))


if __name__ == "__main__":
    main()
