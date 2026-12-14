from __future__ import annotations

import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "ouputs"
TARGET_DIR = ROOT / "target_file"
RESULT_DIR = ROOT / "result_file"
CAN_DIR = ROOT / "can_file"

AB_SK_STRESS_CSV = CAN_DIR / "AB_SK_stress_periods.csv"

# Province → BA set mapping (derived from hierarchy_usacan.csv)
PROVINCE_BA: dict[str, set[str]] = {
    "AB": {"p140", "p141"},
    "SK": {"p142"},
}

CONFIGS = [
    {
        "source_csv": OUTPUT_DIR / "solar_class_ba_cf_2021.csv",
        "target_h5": TARGET_DIR / "upv-reference_ba.h5",
        "result_h5": RESULT_DIR / "upv-reference_ba.h5",
    },
    {
        "source_csv": OUTPUT_DIR / "wind_ons_class_ba_cf_2021.csv",
        "target_h5": TARGET_DIR / "wind-ons-reference_ba.h5",
        "result_h5": RESULT_DIR / "wind-ons-reference_ba.h5",
        "stress_csv": AB_SK_STRESS_CSV,
    },
    {
        "source_csv": OUTPUT_DIR / "wind_ofs_class_ba_cf_2021.csv",
        "target_h5": TARGET_DIR / "wind-ofs_radial-reference_ba.h5",
        "result_h5": RESULT_DIR / "wind-ofs_radial-reference_ba.h5",
    },
]


def load_year_template(path: Path) -> tuple[np.ndarray, list[str]]:
    frame = pd.read_csv(path)
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float64, copy=True)
    shifted = np.roll(values, -6, axis=0)
    columns = frame.columns[1:].tolist()
    return shifted, columns


def _day_of_year_2021(month: int, day: int) -> int:
    """Return 0-indexed day-of-year for the given month/day in 2021."""
    return (datetime.date(2021, month, day) - datetime.date(2021, 1, 1)).days


def replace_stress_period_days(
    shifted: np.ndarray,
    columns: list[str],
    stress_csv_path: Path,
) -> np.ndarray:
    """
    For AB and SK wind BA columns, overwrite each stress-period day's 24 hours
    with the full-day data from the nearest non-stress day (per province).
    Replacements always read from the original shifted array so that no
    substitution can chain into another.
    """
    stress_df = pd.read_csv(stress_csv_path)
    original = shifted  # source is always the pre-replacement data
    result = shifted.copy()

    for province, ba_set in PROVINCE_BA.items():
        col_mask = np.array(
            [
                len(col.split("|")) == 2 and col.split("|")[1] in ba_set
                for col in columns
            ],
            dtype=bool,
        )
        if not col_mask.any():
            continue

        prov_rows = stress_df[stress_df["province"] == province]
        if prov_rows.empty:
            continue

        stress_days: set[int] = {
            _day_of_year_2021(int(r["month"]), int(r["day"]))
            for _, r in prov_rows.iterrows()
        }
        non_stress_days = np.array(sorted(set(range(365)) - stress_days), dtype=np.int64)

        for stress_day in stress_days:
            distances = np.abs(non_stress_days - stress_day)
            nearest_day = int(non_stress_days[np.argmin(distances)])
            result[stress_day * 24 : stress_day * 24 + 24, col_mask] = (
                original[nearest_day * 24 : nearest_day * 24 + 24, col_mask]
            )

    return result


def build_repeated_profiles(index_strings: list[str], year_template: np.ndarray) -> np.ndarray:
    index = pd.to_datetime(index_strings)
    years = index.year.to_numpy(dtype=np.int64)
    unique_years, counts = np.unique(years, return_counts=True)

    if not np.all(counts == year_template.shape[0]):
        raise ValueError(
            f"Target file does not have {year_template.shape[0]} rows for every year: "
            f"{dict(zip(unique_years.tolist(), counts.tolist(), strict=True))}"
        )

    repeated = np.empty((len(index_strings), year_template.shape[1]), dtype=np.float64)
    start = 0
    for count in counts:
        repeated[start : start + count] = year_template
        start += count
    return repeated


def copy_with_appended_columns(source_h5: Path, result_h5: Path, appended_data: np.ndarray, appended_columns: list[str]) -> None:
    result_h5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(source_h5, "r") as src, h5py.File(result_h5, "w") as dst:
        index_strings = [x.decode("utf-8") for x in src["index_0"][:]]
        if appended_data.shape[0] != len(index_strings):
            raise ValueError(f"Row count mismatch for {source_h5.name}")

        original_columns = [x.decode("utf-8") for x in src["columns"][:]]
        new_columns = original_columns + appended_columns
        column_width = max(len(col) for col in new_columns)
        column_dtype = f"S{column_width}"

        dst.create_dataset("index_0", data=src["index_0"][:], dtype=src["index_0"].dtype)
        dst.create_dataset("index_names", data=src["index_names"][:], dtype=src["index_names"].dtype)
        dst.create_dataset("columns", data=np.array(new_columns, dtype=column_dtype), dtype=column_dtype)

        src_data = src["data"]
        row_chunk = src_data.chunks[0] if src_data.chunks else min(2048, src_data.shape[0])
        data_ds = dst.create_dataset(
            "data",
            shape=(src_data.shape[0], src_data.shape[1] + appended_data.shape[1]),
            dtype=src_data.dtype,
            compression=src_data.compression,
            compression_opts=src_data.compression_opts,
            chunks=src_data.chunks,
        )

        for start in range(0, src_data.shape[0], row_chunk):
            end = min(start + row_chunk, src_data.shape[0])
            original_chunk = src_data[start:end]
            appended_chunk = appended_data[start:end]
            data_ds[start:end] = np.hstack([original_chunk, appended_chunk]).astype(src_data.dtype, copy=False)


def main() -> None:
    for config in CONFIGS:
        template, appended_columns = load_year_template(config["source_csv"])

        if "stress_csv" in config:
            template = replace_stress_period_days(template, appended_columns, config["stress_csv"])

        with h5py.File(config["target_h5"], "r") as src:
            index_strings = [x.decode("utf-8") for x in src["index_0"][:]]

        appended_data = build_repeated_profiles(index_strings, template)
        copy_with_appended_columns(
            source_h5=config["target_h5"],
            result_h5=config["result_h5"],
            appended_data=appended_data,
            appended_columns=appended_columns,
        )


if __name__ == "__main__":
    main()
