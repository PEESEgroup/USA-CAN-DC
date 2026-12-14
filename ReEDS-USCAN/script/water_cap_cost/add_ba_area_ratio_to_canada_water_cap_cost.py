#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd
import shapefile
from shapely.geometry import shape as shapely_shape


CANADA_COUNTRY_VALUES = {"can", "canada"}


def load_canada_ba_st_mapping(hierarchy_csv: Path) -> pd.DataFrame:
    hierarchy = pd.read_csv(hierarchy_csv)
    required = {"ba", "st", "country"}
    missing = required - set(hierarchy.columns)
    if missing:
        raise ValueError(f"Missing columns in hierarchy file: {sorted(missing)}")

    mapping = hierarchy.copy()
    mapping["country_norm"] = mapping["country"].astype(str).str.strip().str.lower()
    mapping = mapping[mapping["country_norm"].isin(CANADA_COUNTRY_VALUES)]
    mapping["ba"] = mapping["ba"].astype(str).str.strip().str.lower()
    mapping["st"] = mapping["st"].astype(str).str.strip().str.upper()
    mapping = mapping[["ba", "st"]].drop_duplicates()

    if mapping.empty:
        raise ValueError("No Canadian ba-st mapping found in hierarchy file.")
    return mapping


def load_ba_area(shapefile_path: Path) -> pd.DataFrame:
    reader = shapefile.Reader(str(shapefile_path))
    field_names = [f[0] for f in reader.fields[1:]]
    if "rb" not in field_names:
        raise ValueError("Shapefile is missing required 'rb' field.")

    rb_idx = field_names.index("rb")
    rows = []
    for rec, shp in zip(reader.records(), reader.shapes()):
        ba = str(rec[rb_idx]).strip().lower()
        geom_area = shapely_shape(shp.__geo_interface__).area
        rows.append({"ba": ba, "area": float(geom_area)})

    area_df = pd.DataFrame(rows)
    area_df = area_df.groupby("ba", as_index=False)["area"].sum()
    return area_df


def build_canada_ba_area_ratio(mapping_df: pd.DataFrame, ba_area_df: pd.DataFrame) -> pd.DataFrame:
    merged = mapping_df.merge(ba_area_df, on="ba", how="left")
    missing_area = merged[merged["area"].isna()]["ba"].drop_duplicates().tolist()
    if missing_area:
        raise ValueError(f"Missing area for ba in shapefile: {missing_area}")

    merged["st_total_area"] = merged.groupby("st")["area"].transform("sum")
    merged["area_ratio"] = merged["area"] / merged["st_total_area"]
    return merged[["st", "ba", "area_ratio"]]


def expand_canada_water_cap_cost(input_csv: Path, ba_ratio_df: pd.DataFrame, output_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    if "r" not in df.columns:
        raise ValueError("Input water cap cost file is missing required 'r' column.")

    # Allow safe re-runs by rebuilding ba/area_ratio from scratch.
    had_expanded_cols = any(col in df.columns for col in ("ba", "area_ratio"))
    for col in ("ba", "area_ratio"):
        if col in df.columns:
            df = df.drop(columns=[col])
    if had_expanded_cols:
        df = df.drop_duplicates()

    df["r"] = df["r"].astype(str).str.strip().str.upper()
    expanded = df.merge(ba_ratio_df, left_on="r", right_on="st", how="left")

    missing_st = expanded[expanded["ba"].isna()]["r"].drop_duplicates().tolist()
    if missing_st:
        raise ValueError(f"No ba mapping found for r values: {missing_st}")

    expanded = expanded.drop(columns=["st"])

    cols = expanded.columns.tolist()
    cols.remove("ba")
    cols.remove("area_ratio")
    r_idx = cols.index("r")
    reordered = cols[: r_idx + 1] + ["ba", "area_ratio"] + cols[r_idx + 1 :]
    expanded = expanded[reordered]

    expanded.to_csv(output_csv, index=False, float_format="%.12f")
    return expanded


def validate_ratios(ba_ratio_df: pd.DataFrame) -> None:
    ratio_sum = ba_ratio_df.groupby("st", as_index=False)["area_ratio"].sum()
    off = ratio_sum[(ratio_sum["area_ratio"] - 1.0).abs() > 1e-8]
    if not off.empty:
        raise ValueError(f"Area ratios do not sum to 1 for states: {off.to_dict(orient='records')}")


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Add ba and area_ratio columns to canada_water_cap_cost_long.csv."
    )
    parser.add_argument(
        "--hierarchy",
        default=str(here / "hierarchy_usacan.csv"),
        help="Path to hierarchy_usacan.csv",
    )
    parser.add_argument(
        "--shapefile",
        default=str(here.parent.parent / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"),
        help="Path to US_CAN_MEX_PCA.shp",
    )
    parser.add_argument(
        "--input",
        default=str(here / "canada_water_cap_cost_long.csv"),
        help="Path to canada_water_cap_cost_long.csv",
    )
    parser.add_argument(
        "--output",
        default=str(here / "canada_water_cap_cost_long.csv"),
        help="Output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hierarchy_csv = Path(args.hierarchy)
    shapefile_path = Path(args.shapefile)
    input_csv = Path(args.input)
    output_csv = Path(args.output)

    mapping_df = load_canada_ba_st_mapping(hierarchy_csv)
    ba_area_df = load_ba_area(shapefile_path)
    ba_ratio_df = build_canada_ba_area_ratio(mapping_df, ba_area_df)
    validate_ratios(ba_ratio_df)
    input_rows = pd.read_csv(input_csv).shape[0]
    expanded = expand_canada_water_cap_cost(input_csv, ba_ratio_df, output_csv)

    print(f"Wrote: {output_csv}")
    print(f"Input rows: {input_rows}")
    print(f"Output rows: {expanded.shape[0]}")
    print(f"Unique ba: {expanded['ba'].nunique()}")


if __name__ == "__main__":
    main()
