from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "source_file"
OUTPUT_DIR = ROOT / "ouputs"
REF_DIR = ROOT / "ref_file"

COUNTY2ZONE_FILE = SOURCE_DIR / "county2zone.csv"
LAND_H5_FILE = SOURCE_DIR / "interconnection_land.h5"
OFFSHORE_H5_FILE = SOURCE_DIR / "interconnection_offshore.h5"

SOLAR_SUPPLYCURVE_FILE = SOURCE_DIR / "supplycurve_upv-reference.csv"
WIND_ONS_SUPPLYCURVE_FILE = SOURCE_DIR / "supplycurve_wind-ons-reference.csv"
WIND_OFS_SUPPLYCURVE_FILE = SOURCE_DIR / "supplycurve_wind-ofs-reference.csv"

SOLAR_PARQUET_FILE = OUTPUT_DIR / "solar_sc_point_cf_2021.parquet"
WIND_ONS_PARQUET_FILE = OUTPUT_DIR / "wind_ons_sc_point_cf_2021.parquet"
WIND_OFS_PARQUET_FILE = OUTPUT_DIR / "wind_ofs_sc_point_cf_2021.parquet"

SOLAR_REF_FILE = REF_DIR / "upv-reference_ba_canada_required_class_ba.csv"
WIND_ONS_REF_FILE = REF_DIR / "wind-ons-reference_ba_canada_required_class_ba.csv"
WIND_OFS_REF_FILE = REF_DIR / "wind-ofs_radial-reference_ba_canada_required_class_ba.csv"

MIN_SC_POINT_GID = 500000


def load_interconnection_mapping(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        mapping = pd.DataFrame(
            {
                "sc_point_gid": data["sc_point_gid"][:].astype(np.int64),
                "FIPS": pd.Series(data["FIPS"][:]).str.decode("utf-8"),
            }
        )
    mapping["FIPS"] = mapping["FIPS"].str.zfill(5)
    return mapping.loc[mapping["sc_point_gid"] >= MIN_SC_POINT_GID].reset_index(drop=True)


def load_supplycurve(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["sc_point_gid", "class", "capacity"])
    frame["sc_point_gid"] = frame["sc_point_gid"].astype(np.int64)
    frame["class"] = frame["class"].astype(int)
    frame["capacity"] = frame["capacity"].astype(np.float64)
    return frame


def build_gid_to_class_ba(
    interconnection_file: Path,
    supplycurve_file: Path,
) -> pd.DataFrame:
    gid_to_fips = load_interconnection_mapping(interconnection_file)
    fips_to_ba = pd.read_csv(COUNTY2ZONE_FILE, usecols=["FIPS", "ba"], dtype={"FIPS": str, "ba": str})
    supplycurve = load_supplycurve(supplycurve_file)

    merged = gid_to_fips.merge(fips_to_ba, on="FIPS", how="left").merge(supplycurve, on="sc_point_gid", how="inner")
    merged = merged.dropna(subset=["ba"]).copy()
    merged["class_ba"] = merged["class"].astype(str) + "|" + merged["ba"]
    return merged[["sc_point_gid", "class", "capacity", "ba", "class_ba"]]


def load_target_class_ba(path: Path) -> list[str]:
    return pd.read_csv(path, usecols=["class_ba"])["class_ba"].tolist()


def aggregate_one(
    parquet_file: Path,
    gid_mapping: pd.DataFrame,
    target_class_ba: list[str],
    output_file: Path,
) -> None:
    ts = pd.read_parquet(parquet_file)
    hours = ts.iloc[:, 0].to_numpy()
    gid_columns = np.array([int(col) for col in ts.columns[1:]], dtype=np.int64)

    mapping = gid_mapping.set_index("sc_point_gid").reindex(gid_columns)
    valid_mask = mapping["capacity"].notna().to_numpy()

    selected_gids = gid_columns[valid_mask]
    selected_mapping = mapping.loc[selected_gids].copy()
    selected_ts = ts.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)[:, valid_mask]

    group_to_idx = {name: idx for idx, name in enumerate(target_class_ba)}
    selected_mapping = selected_mapping.loc[selected_mapping["class_ba"].isin(group_to_idx)].copy()

    keep_mask = np.isin(selected_gids, selected_mapping.index.to_numpy(dtype=np.int64))
    selected_gids = selected_gids[keep_mask]
    selected_ts = selected_ts[:, keep_mask]
    selected_mapping = selected_mapping.loc[selected_gids]

    weight_matrix = np.zeros((len(selected_gids), len(target_class_ba)), dtype=np.float64)
    row_idx = np.arange(len(selected_gids))
    col_idx = selected_mapping["class_ba"].map(group_to_idx).to_numpy(dtype=np.int64)
    capacities = selected_mapping["capacity"].to_numpy(dtype=np.float64)
    weight_matrix[row_idx, col_idx] = capacities

    capacity_sums = weight_matrix.sum(axis=0)
    weighted_sum = selected_ts.astype(np.float64) @ weight_matrix

    aggregated = np.full((len(hours), len(target_class_ba)), np.nan, dtype=np.float64)
    nonzero = capacity_sums > 0
    aggregated[:, nonzero] = weighted_sum[:, nonzero] / capacity_sums[nonzero]

    result = pd.DataFrame(aggregated, columns=target_class_ba)
    result.insert(0, "UTC", hours)
    result.to_csv(output_file, index=False)


def main() -> None:
    solar_mapping = build_gid_to_class_ba(LAND_H5_FILE, SOLAR_SUPPLYCURVE_FILE)
    wind_ons_mapping = build_gid_to_class_ba(LAND_H5_FILE, WIND_ONS_SUPPLYCURVE_FILE)
    wind_ofs_mapping = build_gid_to_class_ba(OFFSHORE_H5_FILE, WIND_OFS_SUPPLYCURVE_FILE)

    aggregate_one(
        SOLAR_PARQUET_FILE,
        solar_mapping,
        load_target_class_ba(SOLAR_REF_FILE),
        OUTPUT_DIR / "solar_class_ba_cf_2021.csv",
    )
    aggregate_one(
        WIND_ONS_PARQUET_FILE,
        wind_ons_mapping,
        load_target_class_ba(WIND_ONS_REF_FILE),
        OUTPUT_DIR / "wind_ons_class_ba_cf_2021.csv",
    )
    aggregate_one(
        WIND_OFS_PARQUET_FILE,
        wind_ofs_mapping,
        load_target_class_ba(WIND_OFS_REF_FILE),
        OUTPUT_DIR / "wind_ofs_class_ba_cf_2021.csv",
    )


if __name__ == "__main__":
    main()
