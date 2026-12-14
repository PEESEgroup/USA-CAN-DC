#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import pandas as pd


def load_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Matrix must be square, got shape={df.shape}")
    if set(df.index) != set(df.columns):
        raise ValueError("Row/column BA sets do not match")

    # Align columns to row order for deterministic pair traversal.
    df = df.loc[df.index, df.index]
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def matrix_to_raw(df: pd.DataFrame) -> pd.DataFrame:
    regions = list(df.index)
    records = []

    for i, r in enumerate(regions):
        for rr in regions[i + 1 :]:
            v = df.loc[r, rr]
            if pd.isna(v):
                continue
            val = float(v)
            records.append(
                {
                    "r": r,
                    "rr": rr,
                    "tscbin": "t0",
                    "binwidth_USD2004": 1_000_000_000_000.0,
                    "USD2004perMW_forward": val,
                    "USD2004perMW_reverse": val,
                }
            )

    out = pd.DataFrame(
        records,
        columns=[
            "r",
            "rr",
            "tscbin",
            "binwidth_USD2004",
            "USD2004perMW_forward",
            "USD2004perMW_reverse",
        ],
    )
    return out


def _to_fixed_bytes(values: list[str], min_width: int = 1) -> tuple[list[bytes], str]:
    width = max([min_width] + [len(v) for v in values])
    dtype = f"S{width}"
    encoded = [v.encode("utf-8") for v in values]
    return encoded, dtype


def write_h5_from_raw(df: pd.DataFrame, out_h5: Path) -> None:
    required = [
        "r",
        "rr",
        "tscbin",
        "binwidth_USD2004",
        "USD2004perMW_forward",
        "USD2004perMW_reverse",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Raw dataframe missing columns: {missing}")

    r_vals = df["r"].astype(str).tolist()
    rr_vals = df["rr"].astype(str).tolist()
    tscbin_vals = df["tscbin"].astype(str).tolist()

    r_encoded, r_dtype = _to_fixed_bytes(r_vals, min_width=1)
    rr_encoded, rr_dtype = _to_fixed_bytes(rr_vals, min_width=1)
    tscbin_encoded, tscbin_dtype = _to_fixed_bytes(tscbin_vals, min_width=1)

    data_cols = ["binwidth_USD2004", "USD2004perMW_forward", "USD2004perMW_reverse"]
    data = df[data_cols].to_numpy(dtype="float64")

    col_encoded, col_dtype = _to_fixed_bytes(data_cols, min_width=1)
    index_names = ["r", "rr", "tscbin"]
    index_encoded, index_dtype = _to_fixed_bytes(index_names, min_width=1)

    tmp_h5 = out_h5.with_suffix(out_h5.suffix + ".tmp")
    with h5py.File(tmp_h5, "w") as f:
        f.create_dataset("columns", data=col_encoded, dtype=col_dtype)
        f.create_dataset("data", data=data, dtype="float64")
        f.create_dataset("index_0", data=r_encoded, dtype=r_dtype)
        f.create_dataset("index_1", data=rr_encoded, dtype=rr_dtype)
        f.create_dataset("index_2", data=tscbin_encoded, dtype=tscbin_dtype)
        f.create_dataset("index_names", data=index_encoded, dtype=index_dtype)

    tmp_h5.replace(out_h5)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Convert supplemented cost matrix to raw pair format and write back to "
            "inputs/transmission/transmission_cost_ac_500kv_ba.h5"
        )
    )
    parser.add_argument(
        "--in-matrix",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_matrix_supplement.csv"),
        help="Input supplemented matrix CSV.",
    )
    parser.add_argument(
        "--out-raw-csv",
        default=str(script_dir / "transmission_cost_ac_500kv_ba_supplement.csv"),
        help="Output raw-format CSV path.",
    )
    parser.add_argument(
        "--out-h5",
        default="inputs/transmission/transmission_cost_ac_500kv_ba.h5",
        help="Output H5 path to overwrite.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_matrix = Path(args.in_matrix)
    out_raw_csv = Path(args.out_raw_csv)
    out_h5 = Path(args.out_h5)

    if not in_matrix.exists():
        raise FileNotFoundError(f"Input matrix not found: {in_matrix}")

    out_raw_csv.parent.mkdir(parents=True, exist_ok=True)
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    matrix_df = load_matrix(in_matrix)
    raw_df = matrix_to_raw(matrix_df)

    raw_df.to_csv(out_raw_csv, index=False)
    write_h5_from_raw(raw_df, out_h5)

    print(f"Input matrix: {in_matrix}")
    print(f"Output raw CSV: {out_raw_csv}")
    print(f"Output H5: {out_h5}")
    print(f"Matrix shape: {matrix_df.shape}")
    print(f"Raw rows written: {len(raw_df)}")


if __name__ == "__main__":
    main()
