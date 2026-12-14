#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {"r", "rr", "USD2004perMW_forward"}


def load_input(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    df = df[["r", "rr", "USD2004perMW_forward"]].copy()
    df["r"] = df["r"].astype(str)
    df["rr"] = df["rr"].astype(str)
    df["USD2004perMW_forward"] = pd.to_numeric(df["USD2004perMW_forward"], errors="coerce")
    df = df.dropna(subset=["USD2004perMW_forward"])
    return df


def build_symmetric_matrix(df: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    regions = sorted(set(df["r"]).union(df["rr"]))
    matrix = pd.DataFrame(index=regions, columns=regions, dtype=float)

    pair_value: dict[tuple[str, str], float] = {}

    for row in df.itertuples(index=False):
        a = row.r
        b = row.rr
        v = float(row.USD2004perMW_forward)

        key = (a, b) if a <= b else (b, a)
        old = pair_value.get(key)
        if old is not None and abs(old - v) > tol:
            raise ValueError(
                f"Conflicting values for pair {key}: {old} vs {v}. "
                "Please clean input data first."
            )
        pair_value[key] = v

    for (a, b), v in pair_value.items():
        matrix.loc[a, b] = v
        matrix.loc[b, a] = v

    matrix.index.name = "r"
    return matrix


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Transform transmission_cost_ac_500kv_ba_raw.csv into a symmetric matrix using "
            "r/rr as row-column indices and USD2004perMW_forward as cell values."
        )
    )
    parser.add_argument(
        "--in-csv",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_raw.csv"),
        help="Input raw CSV path.",
    )
    parser.add_argument(
        "--out-csv",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_matrix.csv"),
        help="Output matrix CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_csv = Path(args.in_csv)
    out_csv = Path(args.out_csv)

    if not in_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_csv}")

    df = load_input(in_csv)
    matrix = build_symmetric_matrix(df)

    matrix.to_csv(out_csv)

    print(f"Input CSV: {in_csv}")
    print(f"Output matrix CSV: {out_csv}")
    print(f"Input rows used: {len(df)}")
    print(f"Matrix shape: {matrix.shape}")


if __name__ == "__main__":
    main()
