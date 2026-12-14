from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_hydcf_ba import MONTH_ORDER, plot_hydcf


DEFAULT_HIERARCHY = Path("script/hydro_cf/hierarchy_usacan.csv")
DEFAULT_CANADA_CF = Path("script/hydro_cf/Canada_hydro_capped.csv")
DEFAULT_INPUT_H5 = Path("script/hydro_cf/hydcf_ba.h5")
DEFAULT_OUTPUT_H5 = Path("script/hydro_cf/hydcf_ba_canada_actual.h5")
DEFAULT_PLOT_DIR = Path("script/hydro_cf/plots_canada_actual")
TARGET_TECHS = ["hydD", "hydED", "hydEND", "hydND", "hydNPD", "hydNPND", "hydSD", "hydSND", "hydUD", "hydUND"]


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
    return mapping.sort_values(["st", "ba"]).reset_index(drop=True)


def load_canada_monthly_cf(canada_cf_path: Path, valid_years: list[int]) -> pd.DataFrame:
    frame = pd.read_csv(canada_cf_path, usecols=["Province", "Type of electricity generation", "capacity_factor"]).copy()
    frame = frame.rename(columns={"Province": "st"})
    parsed = pd.to_datetime(frame["Type of electricity generation"], format="%y-%b", errors="coerce")
    bad_dates = frame.loc[parsed.isna(), "Type of electricity generation"].drop_duplicates().tolist()
    if bad_dates:
        raise ValueError(f"Could not parse month labels in {canada_cf_path}: {bad_dates[:10]}")

    frame["year"] = parsed.dt.year.astype(int)
    frame["month"] = parsed.dt.strftime("%b").str.upper()
    frame["capacity_factor"] = pd.to_numeric(frame["capacity_factor"], errors="coerce")
    frame = frame.loc[frame["year"].isin(valid_years)].copy()
    frame = frame[["st", "year", "month", "capacity_factor"]].sort_values(["st", "year", "month"]).reset_index(drop=True)
    return frame


def expand_missing_tech_year_rows(
    frame: pd.DataFrame,
    techs: list[str],
    valid_years: list[int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    existing_index = set(zip(frame["tech"], frame["year"], frame["month"]))
    added_rows: list[pd.Series] = []
    added_counts = {tech: 0 for tech in techs}

    for tech in techs:
        tech_frame = frame.loc[frame["tech"] == tech].copy()
        if tech_frame.empty:
            continue
        source_years = sorted(tech_frame["year"].unique().tolist())
        month_templates = {
            month: tech_frame.loc[tech_frame["month"] == month].sort_values("year")
            for month in MONTH_ORDER
        }
        for year in valid_years:
            for month in MONTH_ORDER:
                key = (tech, year, month)
                if key in existing_index:
                    continue
                candidates = month_templates.get(month)
                if candidates is None or candidates.empty:
                    continue
                source_year = min(candidates["year"].tolist(), key=lambda candidate_year: abs(candidate_year - year))
                template_row = candidates.loc[candidates["year"] == source_year].iloc[0].copy()
                template_row["year"] = year
                template_row["tech"] = tech
                template_row["month"] = month
                added_rows.append(template_row)
                added_counts[tech] += 1
                existing_index.add(key)

    if added_rows:
        frame = pd.concat([frame, pd.DataFrame(added_rows)], ignore_index=True)
        frame = frame.sort_values(["tech", "year", "month"]).reset_index(drop=True)
    return frame, added_counts


def write_h5_frame(
    revised: pd.DataFrame,
    columns: list[str],
    index_names: list[str],
    data_dtype: str,
    output_h5_path: Path,
) -> None:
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


def revise_hydcf_canada_actual(
    hierarchy_path: Path,
    canada_cf_path: Path,
    input_h5_path: Path,
    output_h5_path: Path,
) -> tuple[dict[str, int], dict[str, int], list[str], list[str], pd.DataFrame]:
    mapping = load_canada_ba_mapping(hierarchy_path)
    h5_frame, columns, index_names, data_dtype = load_h5_frame(input_h5_path)
    valid_years = sorted(h5_frame["year"].unique().tolist())
    canada_cf = load_canada_monthly_cf(canada_cf_path, valid_years)

    update_table = mapping.merge(canada_cf, on="st", how="left")
    missing_provinces = sorted(update_table.loc[update_table["capacity_factor"].isna(), "st"].dropna().unique().tolist())
    missing_bas = sorted(update_table.loc[update_table["capacity_factor"].isna(), "ba"].dropna().unique().tolist())

    updates = update_table.dropna(subset=["capacity_factor"]).copy()
    updates["year"] = updates["year"].astype(int)
    updates["month"] = updates["month"].astype(str)

    revised = h5_frame.copy()
    target_techs = [tech for tech in TARGET_TECHS if tech in revised["tech"].unique()]
    revised, added_row_counts = expand_missing_tech_year_rows(revised, target_techs, valid_years)
    canada_ba_columns = sorted(mapping["ba"].unique().tolist())
    modified_counts = {ba: 0 for ba in canada_ba_columns}

    for ba, group in updates.groupby("ba", sort=True):
        if ba not in revised.columns:
            continue
        value_map = {
            (int(row.year), str(row.month)): float(row.capacity_factor)
            for row in group.itertuples(index=False)
        }
        target_rows = revised["tech"].isin(target_techs)
        for row_idx in revised.index[target_rows]:
            key = (int(revised.at[row_idx, "year"]), str(revised.at[row_idx, "month"]))
            if key in value_map:
                revised.at[row_idx, ba] = value_map[key]
                modified_counts[ba] += 1

    write_h5_frame(revised, columns, index_names, data_dtype, output_h5_path)
    return modified_counts, added_row_counts, missing_provinces, missing_bas, mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Revise hydcf_ba.h5 with provincial monthly CF values from Canada_hydro_capped.csv."
    )
    parser.add_argument("--hierarchy", type=Path, default=DEFAULT_HIERARCHY, help="Path to hierarchy_usacan.csv.")
    parser.add_argument("--canada-cf", type=Path, default=DEFAULT_CANADA_CF, help="Path to Canada_hydro_capped.csv.")
    parser.add_argument("--input-h5", type=Path, default=DEFAULT_INPUT_H5, help="Path to source hydcf_ba.h5.")
    parser.add_argument("--output-h5", type=Path, default=DEFAULT_OUTPUT_H5, help="Path to revised H5.")
    parser.add_argument("--plot-dir", type=Path, default=DEFAULT_PLOT_DIR, help="Directory to save revised plots.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    hierarchy_path = _resolve(repo_root, args.hierarchy)
    canada_cf_path = _resolve(repo_root, args.canada_cf)
    input_h5_path = _resolve(repo_root, args.input_h5)
    output_h5_path = _resolve(repo_root, args.output_h5)
    plot_dir = _resolve(repo_root, args.plot_dir)

    for path in (hierarchy_path, canada_cf_path, input_h5_path):
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

    modified_counts, added_row_counts, missing_provinces, missing_bas, mapping = revise_hydcf_canada_actual(
        hierarchy_path=hierarchy_path,
        canada_cf_path=canada_cf_path,
        input_h5_path=input_h5_path,
        output_h5_path=output_h5_path,
    )

    if missing_provinces:
        print(f"Missing provincial CF data for: {', '.join(missing_provinces)}")
    if missing_bas:
        print(f"Left unchanged BA columns: {', '.join(missing_bas)}")

    updated_bas = [ba for ba, count in modified_counts.items() if count > 0]
    print(f"Updated Canadian BA columns: {', '.join(updated_bas)}")
    added_techs = [tech for tech, count in added_row_counts.items() if count > 0]
    if added_techs:
        print(f"Expanded tech-year-month rows: {', '.join(added_techs)}")
    for tech in sorted(added_row_counts):
        print(f"{tech} added rows: {added_row_counts[tech]}")
    for ba in sorted(modified_counts):
        province = mapping.loc[mapping["ba"] == ba, "st"].iloc[0]
        print(f"{ba} ({province}) modified cells: {modified_counts[ba]}")

    print(f"Saved revised H5: {output_h5_path}")
    plot_hydcf(output_h5_path, plot_dir, tech_filter=TARGET_TECHS)
    print(f"Saved revised plots to: {plot_dir}")


if __name__ == "__main__":
    main()
