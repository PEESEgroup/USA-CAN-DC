#!/usr/bin/env python3
"""
Allocate Canada hydro BA totals to classes using class shares from hydcap.csv.

Rules:
  - Compute class shares within each tech from hydcap.csv by summing all BA columns.
  - Apply those shares to canada_low_head_hydro_ba_tech.csv for each tech and BA.
  - Keep tech/class rows aligned with hydcap.csv (same order, missing tech -> 0).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Allocate Canada hydro BA totals to tech-class rows."
    )
    parser.add_argument(
        "--hydcap",
        type=Path,
        default=root / "target_file" / "hydcap.csv",
        help="Path to hydcap.csv",
    )
    parser.add_argument(
        "--canada-tech-ba",
        type=Path,
        default=root / "target_file" / "canada_low_head_hydro_ba_tech.csv",
        help="Path to canada_low_head_hydro_ba_tech.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "target_file" / "canada_low_head_hydro_ba_tech_class.csv",
        help="Output CSV path",
    )
    return parser.parse_args()


def compute_class_shares(hydcap: pd.DataFrame) -> pd.DataFrame:
    ba_cols = [c for c in hydcap.columns if c not in {"tech", "class"}]
    ba_numeric = hydcap[ba_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    work = hydcap[["tech", "class"]].copy()
    work["row_total"] = ba_numeric.sum(axis=1)

    class_totals = work.groupby(["tech", "class"], as_index=False)["row_total"].sum()
    class_totals = class_totals.rename(columns={"row_total": "class_total"})

    tech_totals = class_totals.groupby("tech", as_index=False)["class_total"].sum()
    tech_totals = tech_totals.rename(columns={"class_total": "tech_total"})

    shares = class_totals.merge(tech_totals, on="tech", how="left")
    shares["share"] = 0.0
    nonzero = shares["tech_total"] > 0
    shares.loc[nonzero, "share"] = (
        shares.loc[nonzero, "class_total"] / shares.loc[nonzero, "tech_total"]
    )
    return shares[["tech", "class", "share"]]


def allocate(
    hydcap: pd.DataFrame, shares: pd.DataFrame, canada_tech_ba: pd.DataFrame
) -> pd.DataFrame:
    if "tech" not in canada_tech_ba.columns:
        raise ValueError("canada_low_head_hydro_ba_tech.csv must contain 'tech' column")

    ba_cols = [c for c in canada_tech_ba.columns if c != "tech"]
    canada = canada_tech_ba.copy()
    canada[ba_cols] = canada[ba_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Base output rows follow hydcap tech/class exactly (same rows and order).
    out = hydcap[["tech", "class"]].copy()
    out = out.merge(shares, on=["tech", "class"], how="left")
    out["share"] = out["share"].fillna(0.0)
    out["_row_id"] = range(len(out))

    canada_long = canada.melt(id_vars=["tech"], var_name="ba", value_name="capacity")
    merged = out.merge(canada_long, on="tech", how="left")
    merged["capacity"] = merged["capacity"].fillna(0.0)
    merged["allocated"] = merged["share"] * merged["capacity"]

    wide = (
        merged.pivot(index="_row_id", columns="ba", values="allocated")
        .reindex(columns=ba_cols)
        .fillna(0.0)
        .reset_index()
    )

    result = out.merge(wide, on="_row_id", how="left").drop(columns=["share", "_row_id"])
    result[ba_cols] = result[ba_cols].fillna(0.0)
    return result


def main() -> None:
    args = parse_args()
    hydcap = pd.read_csv(args.hydcap)
    canada_tech_ba = pd.read_csv(args.canada_tech_ba)

    shares = compute_class_shares(hydcap)
    result = allocate(hydcap, shares, canada_tech_ba)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(f"Input rows (hydcap): {len(hydcap)}")
    print(f"Output rows: {len(result)}")
    print(f"Canada BA columns: {len(result.columns) - 2}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
