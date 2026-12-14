from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from plot_hydcf_ba import MONTH_ORDER, plot_hydcf


DEFAULT_HIERARCHY = Path("script/hydro_cf/hierarchy_usacan.csv")
DEFAULT_PARQUET = Path("script/hydro_cf/hydro-capacity-factor.parquet")
DEFAULT_INPUT_H5 = Path("script/hydro_cf/hydcf_ba.h5")
DEFAULT_OUTPUT_H5 = Path("script/hydro_cf/hydcf_ba_revise.h5")
DEFAULT_PLOT_DIR = Path("script/hydro_cf/plots_revise")
ANCHOR_YEARS = (2013, 2021)


def _resolve(repo_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _fixed_width_utf8(values: list[str]) -> np.ndarray:
    strings = [str(value) for value in values]
    max_length = max((len(value.encode("utf-8")) for value in strings), default=1)
    return np.array([value.encode("utf-8") for value in strings], dtype=f"S{max_length}")


def load_h5_frame(h5_path: Path) -> tuple[pd.DataFrame, list[str], list[str], str]:
    with h5py.File(h5_path, "r") as handle:
        columns = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in handle["columns"][:]]
        index_names = [
            item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in handle["index_names"][:]
        ]
        index_arrays = []
        for key in ("index_0", "index_1", "index_2"):
            values = []
            for item in handle[key][:]:
                values.append(item.decode("utf-8") if isinstance(item, bytes) else item)
            index_arrays.append(values)
        data_dtype = str(handle["data"].dtype)
        data = handle["data"][:]

    frame = pd.DataFrame(
        data,
        columns=columns,
        index=pd.MultiIndex.from_arrays(index_arrays, names=index_names),
    ).reset_index()
    frame = frame.rename(columns={"t": "year", "*i": "tech", "month": "month"})
    frame["year"] = frame["year"].astype(int)
    frame["month"] = frame["month"].astype(str)
    return frame, columns, index_names, data_dtype


def load_canada_ba_mapping(hierarchy_path: Path) -> pd.DataFrame:
    hierarchy = pd.read_csv(hierarchy_path, usecols=["ba", "st", "country"])
    mapping = hierarchy.loc[hierarchy["country"] == "CAN", ["ba", "st"]].drop_duplicates()
    mapping = mapping.sort_values(["st", "ba"]).reset_index(drop=True)
    return mapping


def monthly_province_means(parquet_path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(parquet_path, columns=["province", "year", "local_time", "capacity_factor"]).copy()
    frame["local_time"] = pd.to_datetime(frame["local_time"])
    frame["capacity_factor"] = pd.to_numeric(frame["capacity_factor"], errors="coerce")
    frame["month"] = frame["local_time"].dt.strftime("%b").str.upper()
    frame["month"] = pd.Categorical(frame["month"], categories=MONTH_ORDER, ordered=True)

    means = (
        frame.groupby(["province", "year", "month"], observed=True)["capacity_factor"]
        .mean()
        .reset_index()
        .sort_values(["province", "year", "month"])
    )
    return means


def build_blend_weights(all_years: list[int], anchor_years: tuple[int, int] = ANCHOR_YEARS) -> dict[int, float]:
    target_years = sorted(year for year in all_years if year not in anchor_years)
    count = len(target_years)
    if count == 0:
        return {}
    return {year: (count - idx) / (count + 1) for idx, year in enumerate(target_years)}


def expand_monthly_means(monthly_means: pd.DataFrame, all_years: list[int]) -> tuple[pd.DataFrame, dict[int, float]]:
    year_2013, year_2021 = ANCHOR_YEARS
    base_2013 = monthly_means.loc[monthly_means["year"] == year_2013, ["province", "month", "capacity_factor"]].rename(
        columns={"capacity_factor": "cf_2013"}
    )
    base_2021 = monthly_means.loc[monthly_means["year"] == year_2021, ["province", "month", "capacity_factor"]].rename(
        columns={"capacity_factor": "cf_2021"}
    )
    anchors = base_2013.merge(base_2021, on=["province", "month"], how="inner")

    blend_weights = build_blend_weights(all_years, ANCHOR_YEARS)
    synthetic_rows: list[pd.DataFrame] = []
    for year, weight in blend_weights.items():
        current = anchors.copy()
        current["year"] = year
        current["capacity_factor"] = current["cf_2013"] * weight + current["cf_2021"] * (1.0 - weight)
        synthetic_rows.append(current[["province", "year", "month", "capacity_factor"]])

    expanded = pd.concat([monthly_means] + synthetic_rows, ignore_index=True)
    expanded = expanded.sort_values(["province", "year", "month"]).reset_index(drop=True)
    return expanded, blend_weights


def revise_hydcf(
    hierarchy_path: Path,
    parquet_path: Path,
    input_h5_path: Path,
    output_h5_path: Path,
) -> tuple[list[str], list[str], dict[int, float]]:
    mapping = load_canada_ba_mapping(hierarchy_path)
    monthly_means = monthly_province_means(parquet_path)
    h5_frame, columns, index_names, data_dtype = load_h5_frame(input_h5_path)
    all_years = sorted(h5_frame["year"].unique().tolist())
    expanded_means, blend_weights = expand_monthly_means(monthly_means, all_years)

    monthly_lookup = expanded_means.rename(columns={"province": "st"})
    update_table = mapping.merge(monthly_lookup, on="st", how="left")

    missing_provinces = sorted(update_table.loc[update_table["capacity_factor"].isna(), "st"].dropna().unique().tolist())
    missing_bas = sorted(update_table.loc[update_table["capacity_factor"].isna(), "ba"].dropna().unique().tolist())

    updates = update_table.dropna(subset=["capacity_factor"]).copy()
    updates["year"] = updates["year"].astype(int)
    updates["month"] = updates["month"].astype(str)

    revised = h5_frame.copy()
    for ba, group in updates.groupby("ba", sort=True):
        if ba not in revised.columns:
            continue
        value_map = {
            (int(row.year), str(row.month)): float(row.capacity_factor)
            for row in group.itertuples(index=False)
        }
        target_rows = revised["year"].isin(sorted(group["year"].unique())) & revised["month"].isin(MONTH_ORDER)
        for row_idx in revised.index[target_rows]:
            key = (int(revised.at[row_idx, "year"]), str(revised.at[row_idx, "month"]))
            if key in value_map:
                revised.at[row_idx, ba] = value_map[key]

    output_h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5_path, "w") as handle:
        handle.create_dataset("columns", data=_fixed_width_utf8(columns))
        numeric = revised[columns].to_numpy(dtype=data_dtype)
        handle.create_dataset("data", data=numeric)
        for pos, name in enumerate(index_names):
            source_name = {"t": "year", "*i": "tech", "month": "month"}[name]
            values = revised[source_name].tolist()
            sample = values[0]
            if isinstance(sample, str):
                handle.create_dataset(f"index_{pos}", data=_fixed_width_utf8(values))
            else:
                handle.create_dataset(f"index_{pos}", data=values)
        handle.create_dataset("index_names", data=_fixed_width_utf8(index_names))

    return missing_provinces, missing_bas, blend_weights


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Revise hydcf_ba.h5 with monthly provincial means from hydro-capacity-factor.parquet."
    )
    parser.add_argument("--hierarchy", type=Path, default=DEFAULT_HIERARCHY, help="Path to hierarchy_usacan.csv.")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET, help="Path to hydro-capacity-factor.parquet.")
    parser.add_argument("--input-h5", type=Path, default=DEFAULT_INPUT_H5, help="Path to source hydcf_ba.h5.")
    parser.add_argument("--output-h5", type=Path, default=DEFAULT_OUTPUT_H5, help="Path to revised hydcf_ba.h5.")
    parser.add_argument("--plot-dir", type=Path, default=DEFAULT_PLOT_DIR, help="Directory to save revised plots.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    hierarchy_path = _resolve(repo_root, args.hierarchy)
    parquet_path = _resolve(repo_root, args.parquet)
    input_h5_path = _resolve(repo_root, args.input_h5)
    output_h5_path = _resolve(repo_root, args.output_h5)
    plot_dir = _resolve(repo_root, args.plot_dir)

    for path in (hierarchy_path, parquet_path, input_h5_path):
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

    missing_provinces, missing_bas, blend_weights = revise_hydcf(
        hierarchy_path=hierarchy_path,
        parquet_path=parquet_path,
        input_h5_path=input_h5_path,
        output_h5_path=output_h5_path,
    )

    if missing_provinces:
        print(f"Missing provincial data for: {', '.join(missing_provinces)}")
    if missing_bas:
        print(f"Left unchanged BA columns: {', '.join(missing_bas)}")
    if blend_weights:
        formatted = ", ".join(f"{year}:{weight:.6f}" for year, weight in sorted(blend_weights.items()))
        print(f"Blend weights a by year: {formatted}")

    print(f"Saved revised H5: {output_h5_path}")
    plot_hydcf(output_h5_path, plot_dir)
    print(f"Saved revised plots to: {plot_dir}")


if __name__ == "__main__":
    main()
