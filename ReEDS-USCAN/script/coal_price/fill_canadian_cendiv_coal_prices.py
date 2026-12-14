from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPEFILE = REPO_ROOT / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
HIERARCHY = REPO_ROOT / "inputs" / "hierarchy_usacan.csv"
TARGET_CSV = REPO_ROOT / "script" / "coal_price" / "coal_AEO_2025_reference.csv"

CANADA_CENDIVS = [
    "British_Columbia",
    "Alberta",
    "Saskatchewan",
    "Manitoba",
    "Ontario",
    "Quebec",
    "New_Brunswick",
    "Nova_Scotia",
    "Newfoundland",
    "Prince_Edward",
]


def build_canada_to_us_mapping() -> dict[str, list[str]]:
    geo = gpd.read_file(SHAPEFILE)[["rb", "country", "geometry"]]
    geo["country"] = geo["country"].str.upper()

    hierarchy = pd.read_csv(HIERARCHY, usecols=["ba", "cendiv", "country"])
    hierarchy["country"] = hierarchy["country"].str.upper()

    merged = geo.merge(hierarchy, left_on="rb", right_on="ba", how="inner")
    merged = merged.set_geometry("geometry")

    can = merged[merged["country_x"] == "CAN"].copy()
    us = merged[merged["country_x"] == "USA"].copy()

    adjacency: dict[str, set[str]] = defaultdict(set)
    for _, can_row in can.iterrows():
        touching_us = us[us.geometry.touches(can_row.geometry)]
        if not touching_us.empty:
            adjacency[can_row["cendiv"]].update(touching_us["cendiv"].dropna().tolist())

    can_by_cendiv = can.dissolve(by="cendiv")
    us_by_cendiv = us.dissolve(by="cendiv")

    canada_to_us: dict[str, list[str]] = {}
    for cendiv in CANADA_CENDIVS:
        neighbors = sorted(adjacency.get(cendiv, set()))
        if neighbors:
            canada_to_us[cendiv] = neighbors
            continue

        distances = us_by_cendiv.distance(can_by_cendiv.loc[cendiv, "geometry"])
        nearest_us_cendiv = distances.sort_values().index[0]
        canada_to_us[cendiv] = [nearest_us_cendiv]

    return canada_to_us


def fill_canadian_columns(output_path: Path | None = None) -> Path:
    canada_to_us = build_canada_to_us_mapping()
    coal_df = pd.read_csv(TARGET_CSV)

    for can_cendiv, us_cendivs in canada_to_us.items():
        missing = [c for c in us_cendivs if c not in coal_df.columns]
        if missing:
            raise ValueError(f"Missing US cendiv columns in target CSV: {missing}")
        coal_df[can_cendiv] = coal_df[us_cendivs].mean(axis=1)

    destination = output_path or TARGET_CSV
    coal_df.to_csv(destination, index=False)

    print("Filled Canadian cendiv columns with neighboring/nearest US cendiv values:")
    for can_cendiv in CANADA_CENDIVS:
        print(f"  {can_cendiv} <- {', '.join(canada_to_us[can_cendiv])}")
    print(f"Output written to: {destination}")

    return destination

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fill Canadian cendiv coal prices from neighboring/nearest US cendiv values."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path. Defaults to in-place overwrite of coal_AEO_2025_reference.csv.",
    )
    args = parser.parse_args()
    fill_canadian_columns(output_path=args.output)
