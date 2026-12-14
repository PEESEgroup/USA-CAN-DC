#!/usr/bin/env python3
"""
Aggregate Canadian low-head hydro potential by BA (rb) and tech type.

Inputs:
  - source_file/Low_Head_Hydro_Potential_Sites_in_Canada.gdb
  - ../../inputs/shapefiles/US_CAN_MEX_PCA/US_CAN_MEX_PCA.shp

Output:
  - target_file/canada_low_head_hydro_ba_tech.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Aggregate Low Head Hydro Potential sites to Canadian BA + tech CSV."
    )
    parser.add_argument(
        "--gdb",
        type=Path,
        default=root / "source_file" / "Low_Head_Hydro_Potential_Sites_in_Canada.gdb",
        help="Path to Low_Head_Hydro_Potential_Sites_in_Canada.gdb",
    )
    parser.add_argument(
        "--pca-shp",
        type=Path,
        default=root.parent.parent
        / "inputs"
        / "shapefiles"
        / "US_CAN_MEX_PCA"
        / "US_CAN_MEX_PCA.shp",
        help="Path to US_CAN_MEX_PCA shapefile",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "target_file" / "canada_low_head_hydro_ba_tech.csv",
        help="Output CSV path",
    )
    return parser.parse_args()


def parse_capacity(value: object) -> float:
    """Parse TotalInstCap values that may include text/units/commas."""
    if value is None:
        return 0.0
    text = str(value).strip()
    if not text:
        return 0.0
    match = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not match:
        return 0.0
    return float(match.group(0).replace(",", ""))


def read_hydro_points(gdb_path: Path) -> gpd.GeoDataFrame:
    layers = gpd.list_layers(gdb_path)["name"].tolist()
    if not layers:
        raise RuntimeError(f"No layers found in {gdb_path}")

    frames: list[pd.DataFrame] = []
    for layer in layers:
        df = gpd.read_file(gdb_path, layer=layer, ignore_geometry=True)
        frames.append(df)

    hydro = pd.concat(frames, ignore_index=True)
    hydro = hydro.copy()
    hydro["YCord"] = pd.to_numeric(hydro["YCord"], errors="coerce")
    hydro["XCord"] = pd.to_numeric(hydro["XCord"], errors="coerce")
    hydro = hydro.dropna(subset=["YCord", "XCord"])

    hydro["cap_mw"] = hydro["TotalInstCap"].apply(parse_capacity)
    dam_yes = hydro["Dam"].fillna("").astype(str).str.strip().str.lower().eq("yes")
    hydro["tech"] = dam_yes.map({True: "hydNPND", False: "hydSND"})

    geometry = [Point(xy) for xy in zip(hydro["XCord"], hydro["YCord"])]
    return gpd.GeoDataFrame(hydro, geometry=geometry, crs="EPSG:4326")


def read_canada_pcas(shp_path: Path) -> gpd.GeoDataFrame:
    pca = gpd.read_file(shp_path)
    pca["country"] = pca["country"].fillna("").astype(str).str.strip().str.lower()
    can = pca[pca["country"] == "can"].copy()
    can = can[["rb", "geometry"]].rename(columns={"rb": "ba"})
    can["ba"] = can["ba"].astype(str)
    return can


def aggregate(hydro_points: gpd.GeoDataFrame, can_pcas: gpd.GeoDataFrame) -> pd.DataFrame:
    if hydro_points.crs != can_pcas.crs:
        hydro_points = hydro_points.to_crs(can_pcas.crs)

    joined = gpd.sjoin(
        hydro_points[["tech", "cap_mw", "geometry"]],
        can_pcas[["ba", "geometry"]],
        how="inner",
        predicate="within",
    )

    grouped = joined.groupby(["tech", "ba"], as_index=False)["cap_mw"].sum()

    # Output as wide table: first column tech, remaining columns are BA names.
    all_bas = sorted(can_pcas["ba"].unique())
    out = (
        grouped.pivot(index="tech", columns="ba", values="cap_mw")
        .reindex(index=["hydNPND", "hydSND"], columns=all_bas)
        .fillna(0.0)
        .reset_index()
    )
    out.columns.name = None
    return out


def main() -> None:
    args = parse_args()
    if not args.gdb.exists():
        raise FileNotFoundError(f"GDB not found: {args.gdb}")
    if not args.pca_shp.exists():
        raise FileNotFoundError(f"PCA shapefile not found: {args.pca_shp}")

    hydro_points = read_hydro_points(args.gdb)
    can_pcas = read_canada_pcas(args.pca_shp)
    result = aggregate(hydro_points, can_pcas)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(f"Hydro points: {len(hydro_points)}")
    print(f"Canada BAs: {can_pcas['ba'].nunique()}")
    print(f"Rows written: {len(result)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
