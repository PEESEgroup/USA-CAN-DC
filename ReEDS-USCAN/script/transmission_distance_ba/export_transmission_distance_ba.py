#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import pandas as pd


def decode_values(values) -> list[str]:
    decoded = []
    for v in values:
        if isinstance(v, bytes):
            decoded.append(v.decode("utf-8", errors="replace"))
        else:
            decoded.append(str(v))
    return decoded


def collect_metadata(h5f: h5py.File) -> pd.DataFrame:
    rows = []

    def visitor(name: str, obj) -> None:
        if isinstance(obj, h5py.Dataset):
            rows.append(
                {
                    "dataset": name,
                    "shape": "x".join(str(i) for i in obj.shape),
                    "dtype": str(obj.dtype),
                }
            )

    h5f.visititems(visitor)
    return pd.DataFrame(rows).sort_values("dataset").reset_index(drop=True)


def print_metadata(metadata: pd.DataFrame) -> None:
    print("Datasets in H5:")
    for row in metadata.itertuples(index=False):
        print(f"- {row.dataset}: shape={row.shape}, dtype={row.dtype}")


def build_wide_dataframe(h5f: h5py.File) -> pd.DataFrame:
    required = {"data", "columns", "index_0"}
    missing = [k for k in required if k not in h5f]
    if missing:
        raise KeyError(f"Missing required datasets: {missing}")

    data = h5f["data"][:]
    columns = decode_values(h5f["columns"][:])
    index = decode_values(h5f["index_0"][:])

    if data.shape != (len(index), len(columns)):
        raise ValueError(
            "Unexpected shape mismatch: "
            f"data={data.shape}, index={len(index)}, columns={len(columns)}"
        )

    return pd.DataFrame(data, index=index, columns=columns)


def export(h5_path: Path, out_csv: Path) -> None:
    with h5py.File(h5_path, "r") as h5f:
        metadata = collect_metadata(h5f)
        wide_df = build_wide_dataframe(h5f)
    print_metadata(metadata)

    wide_out = wide_df.copy()
    wide_out.index.name = "r"
    wide_out.to_csv(out_csv)

    print(f"Input H5: {h5_path}")
    print(f"Raw CSV: {out_csv}")
    print(f"Wide shape: {wide_df.shape}")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Export raw transmission_distance_ba.h5 matrix into a single CSV file."
    )
    parser.add_argument(
        "--h5",
        default="inputs/transmission/transmission_distance_ba.h5",
        help="Path to the source HDF5 file.",
    )
    parser.add_argument(
        "--out-csv",
        default=str(script_dir / "transmission_distance_ba_raw.csv"),
        help="Output CSV path. Default writes to the script directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    h5_path = Path(args.h5)
    out_csv = Path(args.out_csv)

    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    export(h5_path=h5_path, out_csv=out_csv)


if __name__ == "__main__":
    main()
