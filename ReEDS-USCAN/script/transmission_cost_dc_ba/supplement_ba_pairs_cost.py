#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COST_COLS = {"r", "rr", "USD2004perMW"}


def build_new_regions(start: int = 137, end: int = 156) -> list[str]:
    return [f"p{i}" for i in range(start, end + 1)]


def load_cost_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COST_COLS - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns in cost CSV: {sorted(missing)}")

    df = df[["r", "rr", "USD2004perMW"]].copy()
    df["r"] = df["r"].astype(str)
    df["rr"] = df["rr"].astype(str)
    df["USD2004perMW"] = pd.to_numeric(df["USD2004perMW"], errors="coerce")
    df = df.dropna(subset=["USD2004perMW"])
    return df


def load_distance_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Distance matrix must be square, got shape={df.shape}")
    if set(df.index) != set(df.columns):
        raise ValueError("Distance matrix row/column region sets do not match")

    df = df.loc[df.index, df.index]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def compute_median_unit_cost(cost_df: pd.DataFrame, dist_df: pd.DataFrame) -> float:
    distances = []
    for row in cost_df.itertuples(index=False):
        r = row.r
        rr = row.rr
        if r not in dist_df.index or rr not in dist_df.columns:
            continue
        d = dist_df.loc[r, rr]
        if pd.isna(d) or d <= 0:
            continue
        distances.append(float(row.USD2004perMW) / float(d))

    if not distances:
        raise ValueError("No valid cost/distance pairs found for median unit-cost calculation")

    return float(np.median(np.array(distances, dtype=float)))


def supplement_cost_rows(
    base_cost_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    new_regions: list[str],
    median_unit_cost: float,
) -> pd.DataFrame:
    base_regions = sorted(set(base_cost_df["r"]).union(base_cost_df["rr"]))
    add_regions = [r for r in new_regions if r in dist_df.index and r not in base_regions]
    target_regions = base_regions + add_regions

    existing_pairs = set(zip(base_cost_df["r"], base_cost_df["rr"]))
    additions: list[dict[str, object]] = []

    add_set = set(add_regions)
    for r in target_regions:
        for rr in target_regions:
            if r == rr:
                continue
            if (r, rr) in existing_pairs:
                continue
            if (r not in add_set) and (rr not in add_set):
                continue
            if r not in dist_df.index or rr not in dist_df.columns:
                continue

            d = dist_df.loc[r, rr]
            if pd.isna(d) or d <= 0:
                continue

            additions.append(
                {
                    "r": r,
                    "rr": rr,
                    "USD2004perMW": float(d) * median_unit_cost,
                }
            )

    add_df = pd.DataFrame(additions, columns=["r", "rr", "USD2004perMW"])
    out_df = pd.concat([base_cost_df, add_df], ignore_index=True)
    return out_df, add_df


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Supplement DC BA pair costs with p137-p156 using distance matrix and median unit-distance cost."
        )
    )
    parser.add_argument(
        "--cost-raw",
        default=str(script_dir / "transmission_cost_dc_ba_raw.csv"),
        help="Input raw DC cost CSV path.",
    )
    parser.add_argument(
        "--distance-matrix",
        default=str(script_dir / "transmission_distance_ba_supplement.csv"),
        help="Input distance matrix CSV path.",
    )
    parser.add_argument(
        "--out-csv",
        default=str(script_dir / "transmission_cost_dc_ba.csv"),
        help="Output supplemented DC cost CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cost_raw = Path(args.cost_raw)
    dist_path = Path(args.distance_matrix)
    out_csv = Path(args.out_csv)

    if not cost_raw.exists():
        raise FileNotFoundError(f"Cost raw CSV not found: {cost_raw}")
    if not dist_path.exists():
        raise FileNotFoundError(f"Distance matrix CSV not found: {dist_path}")

    base_cost_df = load_cost_raw(cost_raw)
    dist_df = load_distance_matrix(dist_path)

    median_unit_cost = compute_median_unit_cost(base_cost_df, dist_df)
    out_df, add_df = supplement_cost_rows(
        base_cost_df=base_cost_df,
        dist_df=dist_df,
        new_regions=build_new_regions(137, 156),
        median_unit_cost=median_unit_cost,
    )

    out_df.to_csv(out_csv, index=False)

    print(f"Input cost raw: {cost_raw}")
    print(f"Input distance matrix: {dist_path}")
    print(f"Output CSV: {out_csv}")
    print(f"Median unit-distance cost: {median_unit_cost}")
    print(f"Base rows: {len(base_cost_df)}")
    print(f"Added rows: {len(add_df)}")
    print(f"Output rows: {len(out_df)}")


if __name__ == "__main__":
    main()
