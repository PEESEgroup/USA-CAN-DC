#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


BA_MIN = 137
BA_MAX = 156
HOURS_PER_WEATHER_YEAR = 8760
CHUNK_ROWS = 100_000


def _decode_bytes(values) -> list[str]:
    out = []
    for v in values:
        out.append(v.decode("utf-8") if isinstance(v, bytes) else str(v))
    return out


def _encode_strings(values: list[str], dtype) -> np.ndarray:
    return np.array([v.encode("utf-8") for v in values], dtype=dtype)


def _load_ba_profiles(ba_src: Path | pd.DataFrame, years: np.ndarray, ba_target: list[str]) -> np.ndarray:
    if isinstance(ba_src, pd.DataFrame):
        df = ba_src[["ba", "year", "annual_hour_ending", "demand_MWh"]].copy()
    else:
        df = pd.read_parquet(ba_src, columns=["ba", "year", "annual_hour_ending", "demand_MWh"])
    required = {"ba", "year", "annual_hour_ending", "demand_MWh"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in parquet: {sorted(missing)}")

    df["year"] = df["year"].astype(int)
    df["annual_hour_ending"] = df["annual_hour_ending"].astype(int)
    df["demand_MWh"] = pd.to_numeric(df["demand_MWh"], errors="raise")

    bas = sorted(df["ba"].astype(str).unique(), key=lambda s: int(str(s)[1:]))
    if bas != ba_target:
        raise ValueError(f"BA list mismatch. Expected {ba_target}, got {bas}")

    counts = df.groupby(["ba", "year"])["annual_hour_ending"].nunique()
    if not (counts == HOURS_PER_WEATHER_YEAR).all():
        bad = counts[counts != HOURS_PER_WEATHER_YEAR]
        raise ValueError(f"Each ba-year must have 8760 hours. Bad groups:\n{bad}")

    pivot = (
        df.pivot_table(
            index=["year", "annual_hour_ending"],
            columns="ba",
            values="demand_MWh",
            aggfunc="first",
        )
        .sort_index()
        .loc[:, ba_target]
    )

    if pivot.isna().any().any():
        raise ValueError("Found missing ba-year-hour values in parquet input.")

    years_needed = sorted(set(int(y) for y in years.tolist()))
    years_have = sorted(set(int(y) for y in pivot.index.get_level_values("year").unique().tolist()))
    missing_years = sorted(set(years_needed) - set(years_have))
    if missing_years:
        raise ValueError(f"Missing model years in BA parquet: {missing_years}")

    profiles = np.empty((len(years_needed), HOURS_PER_WEATHER_YEAR, len(ba_target)), dtype=np.float64)
    for yi, y in enumerate(years_needed):
        ydf = pivot.loc[y]
        ydf = ydf.reindex(range(1, HOURS_PER_WEATHER_YEAR + 1))
        if ydf.isna().any().any():
            raise ValueError(f"Year {y} missing hour indices in BA parquet.")
        profiles[yi, :, :] = ydf.to_numpy(dtype=np.float64)
    return profiles


def supplement_h5(
    h5_path: Path,
    ba_src: Path | pd.DataFrame,
    output_h5: Path | None = None,
) -> Path:
    ba_target = [f"p{i}" for i in range(BA_MIN, BA_MAX + 1)]
    output_h5 = output_h5 or h5_path
    inplace = output_h5.resolve() == h5_path.resolve()
    tmp_out = output_h5.with_suffix(output_h5.suffix + ".tmp")

    with h5py.File(h5_path, "r") as src:
        src_cols = _decode_bytes(src["columns"][:])
        src_data = src["data"]
        index_0 = src["index_0"][:]

        years_unique = np.array(sorted(set(int(y) for y in index_0.tolist())), dtype=int)
        profiles = _load_ba_profiles(ba_src, years_unique, ba_target)

        # Map each row to (model_year_idx, hour_in_weather_year_idx)
        year_to_idx = {y: i for i, y in enumerate(years_unique.tolist())}
        year_idx_per_row = np.array([year_to_idx[int(y)] for y in index_0], dtype=np.int16)
        hour_idx_per_row = np.empty(len(index_0), dtype=np.int16)
        for y in years_unique:
            pos = np.where(index_0 == y)[0]
            n = len(pos)
            if n % HOURS_PER_WEATHER_YEAR != 0:
                raise ValueError(
                    f"Rows for model year {y} are {n}, not divisible by {HOURS_PER_WEATHER_YEAR}."
                )
            hour_idx_per_row[pos] = (np.arange(n, dtype=np.int32) % HOURS_PER_WEATHER_YEAR).astype(np.int16)

        # Existing vs added columns
        existing_col_idx = {c: i for i, c in enumerate(src_cols)}
        replace_bas = [b for b in ba_target if b in existing_col_idx]
        add_bas = [b for b in ba_target if b not in existing_col_idx]
        out_cols = src_cols + add_bas

        replace_src_pos = np.array([ba_target.index(b) for b in replace_bas], dtype=np.int16)
        replace_dst_pos = np.array([existing_col_idx[b] for b in replace_bas], dtype=np.int32)
        add_src_pos = np.array([ba_target.index(b) for b in add_bas], dtype=np.int16)

        with h5py.File(tmp_out, "w") as dst:
            # Copy index datasets unchanged
            for k in ["index_0", "index_1", "index_names"]:
                dst.create_dataset(k, data=src[k][:], dtype=src[k].dtype)
            # Write columns with updated list
            dst.create_dataset("columns", data=_encode_strings(out_cols, src["columns"].dtype))

            # Create output data dataset
            nrows = src_data.shape[0]
            ncols = len(out_cols)
            data_kwargs = {
                "dtype": src_data.dtype,
                "chunks": src_data.chunks,
                "compression": src_data.compression,
                "compression_opts": src_data.compression_opts,
                "shuffle": src_data.shuffle,
                "fletcher32": src_data.fletcher32,
                "fillvalue": src_data.fillvalue,
            }
            if src_data.scaleoffset is not None:
                data_kwargs["scaleoffset"] = src_data.scaleoffset
            dst_data = dst.create_dataset("data", shape=(nrows, ncols), **data_kwargs)

            for start in range(0, nrows, CHUNK_ROWS):
                end = min(start + CHUNK_ROWS, nrows)
                old_chunk = src_data[start:end, :]
                ba_chunk = profiles[
                    year_idx_per_row[start:end],
                    hour_idx_per_row[start:end],
                    :,
                ]

                if len(replace_bas):
                    old_chunk[:, replace_dst_pos] = ba_chunk[:, replace_src_pos]

                if len(add_bas):
                    out_chunk = np.concatenate([old_chunk, ba_chunk[:, add_src_pos]], axis=1)
                else:
                    out_chunk = old_chunk

                dst_data[start:end, :] = out_chunk

    if inplace:
        os.replace(tmp_out, h5_path)
        return h5_path
    os.replace(tmp_out, output_h5)
    return output_h5


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Supplement Canadian BA hourly load (p137-p156) into EER load hourly h5."
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=script_dir / "EER_IRAlow_load_hourly.h5",
        help="Target input h5 file.",
    )
    parser.add_argument(
        "--ba-parquet",
        type=Path,
        default=script_dir / "can-ba-load-hourly.parquet",
        help="Canadian BA hourly parquet file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=script_dir / "EER_IRAlow_uscan_load_hourly.h5",
        help="Output h5 path. Default writes EER_IRAlow_uscan_load_hourly.h5.",
    )
    args = parser.parse_args()

    if not args.h5.exists():
        raise FileNotFoundError(f"H5 file not found: {args.h5}")
    if not args.ba_parquet.exists():
        raise FileNotFoundError(f"BA parquet not found: {args.ba_parquet}")

    out = supplement_h5(args.h5, args.ba_parquet, args.output)
    print(f"Supplemented H5 written to: {out}")


if __name__ == "__main__":
    main()
