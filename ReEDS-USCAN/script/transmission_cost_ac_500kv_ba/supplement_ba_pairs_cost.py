#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_new_regions(start: int = 137, end: int = 156) -> list[str]:
    return [f"p{i}" for i in range(start, end + 1)]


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


def compute_median_unit_cost(cost_df: pd.DataFrame, dist_df: pd.DataFrame) -> float:
    common = sorted(set(cost_df.index).intersection(dist_df.index))
    if not common:
        raise ValueError("No overlapping BA indices between cost and distance matrices")

    c = cost_df.loc[common, common]
    d = dist_df.loc[common, common]

    unit = c / d.where(d > 0)
    arr = unit.to_numpy(dtype=float)
    mask = np.triu(np.ones(arr.shape, dtype=bool), k=1)
    vals = arr[mask]
    vals = vals[~np.isnan(vals)]

    if vals.size == 0:
        raise ValueError("No valid BA pairs for computing median unit-distance cost")

    return float(np.median(vals))


def supplement_cost_matrix(
    cost_df: pd.DataFrame,
    dist_df: pd.DataFrame,
    new_regions: list[str],
    median_unit_cost: float,
) -> tuple[pd.DataFrame, int]:
    base_regions = list(cost_df.index)
    to_add = [r for r in new_regions if r in dist_df.index and r not in base_regions]
    all_regions = base_regions + to_add

    out = pd.DataFrame(index=all_regions, columns=all_regions, dtype=float)
    out.loc[base_regions, base_regions] = cost_df.values

    filled = 0
    for i, r in enumerate(all_regions):
        for rr in all_regions[i + 1 :]:
            current = out.loc[r, rr]
            if pd.notna(current):
                continue

            if r not in dist_df.index or rr not in dist_df.columns:
                continue
            dist = dist_df.loc[r, rr]
            if pd.isna(dist) or dist <= 0:
                continue

            val = float(dist) * median_unit_cost
            out.loc[r, rr] = val
            out.loc[rr, r] = val
            filled += 1

    out.index.name = "r"
    return out, filled


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Supplement transmission_cost_ac_500kv_ba_matrix.csv with p137-p156 BA pairs "
            "using median unit-distance cost and transmission_distance_ba_supplement.csv."
        )
    )
    parser.add_argument(
        "--cost-matrix",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_matrix.csv"),
        help="Input cost matrix CSV.",
    )
    parser.add_argument(
        "--distance-matrix",
        default=str(script_dir / "transmission_distance_ba_supplement.csv"),
        help="Input distance matrix CSV.",
    )
    parser.add_argument(
        "--out-csv",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_matrix_supplement.csv"),
        help="Output supplemented cost matrix CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cost_path = Path(args.cost_matrix)
    dist_path = Path(args.distance_matrix)
    out_path = Path(args.out_csv)

    if not cost_path.exists():
        raise FileNotFoundError(f"Cost matrix not found: {cost_path}")
    if not dist_path.exists():
        raise FileNotFoundError(f"Distance matrix not found: {dist_path}")

    cost_df = load_matrix(cost_path, "Cost")
    dist_df = load_matrix(dist_path, "Distance")

    median_unit_cost = compute_median_unit_cost(cost_df, dist_df)
    supplemented_df, filled_pairs = supplement_cost_matrix(
        cost_df=cost_df,
        dist_df=dist_df,
        new_regions=build_new_regions(137, 156),
        median_unit_cost=median_unit_cost,
    )

    supplemented_df.to_csv(out_path)

    print(f"Cost matrix: {cost_path}")
    print(f"Distance matrix: {dist_path}")
    print(f"Output matrix: {out_path}")
    print(f"Median unit-distance cost used: {median_unit_cost}")
    print(f"Output shape: {supplemented_df.shape}")
    print(f"Filled BA pairs: {filled_pairs}")


if __name__ == "__main__":
    main()
