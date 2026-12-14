#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_matrix(path: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"{name} matrix must be square, got shape={df.shape}")

    if set(df.index) != set(df.columns):
        raise ValueError(f"{name} row/column BA sets do not match")

    df = df.loc[df.index, df.index]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def align_matrices(cost_df: pd.DataFrame, dist_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    common = sorted(set(cost_df.index).intersection(dist_df.index))
    cost_only = sorted(set(cost_df.index) - set(common))
    dist_only = sorted(set(dist_df.index) - set(common))

    if not common:
        raise ValueError("No overlapping BA indices between cost and distance matrices")

    return cost_df.loc[common, common], dist_df.loc[common, common], cost_only, dist_only


def calc_unit_cost(cost_df: pd.DataFrame, dist_df: pd.DataFrame) -> pd.DataFrame:
    # Distance <= 0 is invalid for per-mile cost.
    valid_dist = dist_df.where(dist_df > 0)
    return cost_df / valid_dist


def upper_triangle_values(df: pd.DataFrame) -> pd.Series:
    arr = df.to_numpy(dtype=float)
    mask = np.triu(np.ones(arr.shape, dtype=bool), k=1)
    vals = arr[mask]
    vals = vals[~np.isnan(vals)]
    return pd.Series(vals)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Calculate unit-distance transmission cost from cost and distance matrices, "
            "then report mean and median over unique BA pairs."
        )
    )
    parser.add_argument(
        "--cost-matrix",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_matrix.csv"),
        help="Path to transmission cost matrix CSV.",
    )
    parser.add_argument(
        "--distance-matrix",
        default=str(script_dir / "transmission_distance_ba_supplement.csv"),
        help="Path to transmission distance matrix CSV.",
    )
    parser.add_argument(
        "--out-unit-matrix",
        default=str(script_dir / "transmission_unit_cost_per_mile_matrix.csv"),
        help="Output path for computed unit-distance cost matrix CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cost_path = Path(args.cost_matrix)
    dist_path = Path(args.distance_matrix)
    out_path = Path(args.out_unit_matrix)

    if not cost_path.exists():
        raise FileNotFoundError(f"Cost matrix not found: {cost_path}")
    if not dist_path.exists():
        raise FileNotFoundError(f"Distance matrix not found: {dist_path}")

    cost_df = load_matrix(cost_path, "Cost")
    dist_df = load_matrix(dist_path, "Distance")

    cost_aligned, dist_aligned, cost_only, dist_only = align_matrices(cost_df, dist_df)
    unit_df = calc_unit_cost(cost_aligned, dist_aligned)

    pair_values = upper_triangle_values(unit_df)
    if pair_values.empty:
        raise ValueError("No valid BA pair values found after alignment and filtering")

    mean_val = pair_values.mean()
    median_val = pair_values.median()

    unit_df.index.name = "r"
    unit_df.to_csv(out_path)

    print(f"Cost matrix: {cost_path}")
    print(f"Distance matrix: {dist_path}")
    print(f"Output unit-cost matrix: {out_path}")
    print(f"Aligned BA count: {len(unit_df.index)}")
    print(f"Cost-only BA count (dropped): {len(cost_only)}")
    print(f"Distance-only BA count (dropped): {len(dist_only)}")
    print(f"Valid unique BA pairs used: {len(pair_values)}")
    print(f"Mean unit-distance cost: {mean_val}")
    print(f"Median unit-distance cost: {median_val}")


if __name__ == "__main__":
    main()
