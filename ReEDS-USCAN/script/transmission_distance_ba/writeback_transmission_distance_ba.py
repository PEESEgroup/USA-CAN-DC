#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import pandas as pd


def _to_fixed_bytes(values: list[str], min_width: int = 1) -> tuple[list[bytes], str]:
    width = max([min_width] + [len(v) for v in values])
    dtype = f"S{width}"
    encoded = [v.encode("utf-8") for v in values]
    return encoded, dtype


def load_matrix(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, index_col=0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Matrix must be square, got shape={df.shape}")

    if set(df.index) != set(df.columns):
        raise ValueError("Row/column region sets do not match")

    # Keep row order as matrix order and align columns to the same order.
    df = df.loc[df.index, df.index]

    # Ensure numeric data.
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def write_h5(df: pd.DataFrame, out_h5: Path) -> None:
    regions = df.index.tolist()
    columns = df.columns.tolist()

    index_encoded, index_dtype = _to_fixed_bytes(regions, min_width=1)
    col_encoded, col_dtype = _to_fixed_bytes(columns, min_width=1)

    tmp_h5 = out_h5.with_suffix(out_h5.suffix + ".tmp")

    with h5py.File(tmp_h5, "w") as f:
        f.create_dataset("column_names", data=[b"rr"], dtype="S2")
        f.create_dataset("columns", data=col_encoded, dtype=col_dtype)
        f.create_dataset("data", data=df.to_numpy(dtype="float64"), dtype="float64")
        f.create_dataset("index_0", data=index_encoded, dtype=index_dtype)
        f.create_dataset("index_names", data=[b"r"], dtype="S1")

    tmp_h5.replace(out_h5)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Write supplemented transmission distance matrix CSV back to H5 format."
    )
    parser.add_argument(
        "--in-csv",
        default=str(script_dir / "transmission_distance_ba_supplement.csv"),
        help="Input supplemented matrix CSV path.",
    )
    parser.add_argument(
        "--out-h5",
        default="inputs/transmission/transmission_distance_ba.h5",
        help="Output H5 path to overwrite.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    in_csv = Path(args.in_csv)
    out_h5 = Path(args.out_h5)

    if not in_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_csv}")

    out_h5.parent.mkdir(parents=True, exist_ok=True)

    df = load_matrix(in_csv)
    write_h5(df, out_h5)

    print(f"Input CSV: {in_csv}")
    print(f"Output H5: {out_h5}")
    print(f"Written shape: {df.shape}")


if __name__ == "__main__":
    main()
