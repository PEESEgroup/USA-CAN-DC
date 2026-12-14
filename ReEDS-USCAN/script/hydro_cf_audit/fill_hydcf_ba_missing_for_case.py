from __future__ import annotations

from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = ROOT / "script" / "hydro_cf_audit"
H5_PATH = ROOT / "inputs" / "hydro" / "hydcf_ba.h5"
CASE_DIR = ROOT / "runs" / "v20260318_main3_Baseline"
CASE_HYDCF = CASE_DIR / "inputs_case" / "hydcf.csv"
CASE_TAG = "v20260318_main3_all_years"
TARGET_YEARS = list(range(2010, 2025))
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def load_hydcf_frame(h5_path: Path) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as f:
        years = f["index_0"][:].astype(int)
        techs = [x.decode() if isinstance(x, bytes) else str(x) for x in f["index_1"][:]]
        months = [x.decode() if isinstance(x, bytes) else str(x) for x in f["index_2"][:]]
        regions = [x.decode() if isinstance(x, bytes) else str(x) for x in f["columns"][:]]
        data = f["data"][:]

    index = pd.MultiIndex.from_arrays(
        [years, pd.Index(techs).str.lower(), pd.Index(months).str.upper()],
        names=["year", "tech", "month"],
    )
    return pd.DataFrame(data=data, index=index, columns=regions, dtype=np.float32)


def write_hydcf_frame(h5_path: Path, hydcf: pd.DataFrame) -> None:
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("columns", data=np.array(hydcf.columns.astype(str), dtype="S8"))
        f.create_dataset("data", data=hydcf.to_numpy(dtype=np.float32))
        f.create_dataset("index_0", data=hydcf.index.get_level_values("year").to_numpy(dtype=np.int64))
        f.create_dataset(
            "index_1",
            data=np.array(hydcf.index.get_level_values("tech").astype(str), dtype="S16"),
        )
        f.create_dataset(
            "index_2",
            data=np.array(hydcf.index.get_level_values("month").astype(str), dtype="S8"),
        )
        f.create_dataset("index_names", data=np.array(["t", "*i", "month"], dtype="S8"))


def backup_file(path: Path) -> Path:
    backup_path = path.with_suffix(path.suffix + ".bak")
    if not backup_path.exists():
        shutil.copy2(path, backup_path)
    return backup_path


def get_case_missing(case_hydcf: Path) -> pd.DataFrame:
    df = pd.read_csv(case_hydcf)
    df["*i"] = df["*i"].astype(str).str.lower()
    df["r"] = df["r"].astype(str)
    df["month"] = df["month"].astype(str).str.upper()

    used_pairs = (
        df.loc[:, ["*i", "r"]]
        .drop_duplicates()
        .rename(columns={"*i": "tech", "r": "region"})
        .sort_values(["tech", "region"])
    )

    records = []
    for row in used_pairs.itertuples(index=False):
        for year in TARGET_YEARS:
            present_months = set(
                df.loc[(df["r"] == row.region) & (df["*i"] == row.tech) & (df["t"] == year), "month"]
            )
            for month in MONTHS:
                if month not in present_months:
                    records.append(
                        {"year": year, "tech": row.tech, "region": row.region, "month": month}
                    )
    return pd.DataFrame(records)


def get_forced_missing_rows() -> pd.DataFrame:
    return pd.DataFrame(columns=["year", "tech", "region", "month"])


def fill_missing_values(hydcf: pd.DataFrame, missing: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fill_records = []

    required_index = pd.MultiIndex.from_frame(
        missing[["year", "tech", "month"]].drop_duplicates().assign(
            tech=lambda d: d["tech"].str.lower(),
            month=lambda d: d["month"].str.upper(),
        ),
        names=["year", "tech", "month"],
    )
    missing_index = required_index.difference(hydcf.index)
    if len(missing_index):
        add_rows = pd.DataFrame(index=missing_index, columns=hydcf.columns, dtype=np.float32)
        hydcf = pd.concat([hydcf, add_rows]).sort_index()

    for row in missing.itertuples(index=False):
        key = (int(row.year), str(row.tech).lower(), str(row.month).upper())
        region = str(row.region)

        if region not in hydcf.columns:
            fill_records.append(
                {
                    "year": row.year,
                    "tech": row.tech,
                    "region": region,
                    "month": row.month,
                    "method": "not_found_in_source_shape",
                    "filled_value": np.nan,
                }
            )
            continue

        current = hydcf.at[key, region]
        if pd.notna(current):
            fill_records.append(
                {
                    "year": row.year,
                    "tech": row.tech,
                    "region": region,
                    "month": row.month,
                    "method": "already_present",
                    "filled_value": float(current),
                }
            )
            continue

        filled_value = np.nan
        method = "unfilled"

        same_time_mask = (
            (hydcf.index.get_level_values("year") == key[0])
            & (hydcf.index.get_level_values("month") == key[2])
            & (hydcf.index.get_level_values("tech") != key[1])
        )
        peer_values = hydcf.loc[same_time_mask, region]
        peer_values = peer_values[pd.notna(peer_values)]
        if len(peer_values):
            filled_value = float(peer_values.mean())
            method = "same_year_month_region_other_hydro_tech_mean"

        if pd.isna(filled_value):
            other_years = hydcf.loc[
                (hydcf.index.get_level_values("tech") == key[1])
                & (hydcf.index.get_level_values("month") == key[2]),
                region,
            ]
            other_years = other_years[
                pd.notna(other_years)
                & (other_years.index.get_level_values("year") != key[0])
            ]
            if len(other_years):
                filled_value = float(other_years.mean())
                method = "other_year_same_tech_region_month_mean"

        if pd.notna(filled_value):
            hydcf.at[key, region] = np.float32(filled_value)

        fill_records.append(
            {
                "year": row.year,
                "tech": row.tech,
                "region": region,
                "month": row.month,
                "method": method,
                "filled_value": filled_value,
            }
        )

    fill_log = pd.DataFrame(fill_records)
    return hydcf, fill_log


def summarize_remaining(hydcf: pd.DataFrame, missing: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    remaining = []
    for row in missing.itertuples(index=False):
        key = (int(row.year), str(row.tech).lower(), str(row.month).upper())
        region = str(row.region)
        if key not in hydcf.index or region not in hydcf.columns or pd.isna(hydcf.at[key, region]):
            remaining.append(
                {"year": row.year, "tech": row.tech, "region": region, "month": row.month}
            )

    remaining_df = pd.DataFrame(remaining)
    if remaining_df.empty:
        by_pair = pd.DataFrame(
            columns=["year", "tech", "region", "remaining_months", "remaining_month_count"]
        )
    else:
        by_pair = (
            remaining_df.groupby(["year", "tech", "region"], as_index=False)
            .agg(
                remaining_months=("month", lambda s: ",".join(sorted(s))),
                remaining_month_count=("month", "size"),
            )
            .sort_values(["year", "tech", "region"])
        )
    return remaining_df, by_pair


def main() -> None:
    missing = get_case_missing(CASE_HYDCF)
    forced_missing = get_forced_missing_rows()
    if not forced_missing.empty:
        missing = (
            pd.concat([missing, forced_missing], ignore_index=True)
            .drop_duplicates(subset=["year", "tech", "region", "month"])
        )
    missing["tech"] = missing["tech"].str.lower()
    missing["month"] = missing["month"].str.upper()
    missing["region"] = missing["region"].astype(str)

    hydcf = load_hydcf_frame(H5_PATH)

    backup_path = backup_file(H5_PATH)
    hydcf, fill_log = fill_missing_values(hydcf, missing)
    write_hydcf_frame(H5_PATH, hydcf)
    remaining, remaining_by_pair = summarize_remaining(hydcf, missing)

    fill_log.to_csv(AUDIT_DIR / f"hydcf_ba_fill_log_{CASE_TAG}.csv", index=False)
    remaining.to_csv(
        AUDIT_DIR / f"hydcf_ba_remaining_missing_year_tech_region_month_{CASE_TAG}.csv",
        index=False,
    )
    remaining_by_pair.to_csv(
        AUDIT_DIR / f"hydcf_ba_remaining_missing_by_pair_{CASE_TAG}.csv",
        index=False,
    )
    pd.DataFrame(
        {
            "metric": [
                f"missing_input_rows_{CASE_TAG}",
                f"filled_rows_{CASE_TAG}",
                f"remaining_missing_rows_{CASE_TAG}",
                f"remaining_pairs_{CASE_TAG}",
            ],
            "value": [
                len(missing),
                int(
                    fill_log["method"].isin(
                        [
                            "same_year_month_region_other_hydro_tech_mean",
                            "other_year_same_tech_region_month_mean",
                        ]
                    ).sum()
                ),
                len(remaining),
                len(remaining_by_pair),
            ],
        }
    ).to_csv(AUDIT_DIR / f"hydcf_ba_fill_summary_{CASE_TAG}.csv", index=False)

    print(f"Backed up original file to {backup_path}")
    print(fill_log["method"].value_counts(dropna=False).to_string())
    print(f"Remaining missing rows: {len(remaining)}")


if __name__ == "__main__":
    main()
