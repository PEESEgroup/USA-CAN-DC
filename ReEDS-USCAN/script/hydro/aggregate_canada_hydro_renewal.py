#!/usr/bin/env python3
"""
Aggregate hydro_renewal.csv to Canada BA and tech totals.

Mapping:
  - hydro_daily   -> hydUND (不可调度)
  - hydro_monthly -> hydUD  (可调度)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point


GEN_TYPE_TO_TECH = {
    "hydro_daily": "hydUND",
    "hydro_monthly": "hydUD",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Aggregate hydro_renewal capacity by Canada BA and tech."
    )
    parser.add_argument(
        "--renewal-csv",
        type=Path,
        default=root / "source_file" / "hydro_renewal.csv",
        help="Path to hydro_renewal.csv",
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
        default=root / "target_file" / "canada_hydro_renewal_ba_tech.csv",
        help="Output CSV path",
    )
    return parser.parse_args()


def read_hydro_points(csv_path: Path) -> gpd.GeoDataFrame:
    df = pd.read_csv(csv_path)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["facility_installed_capacity"] = pd.to_numeric(
        df["facility_installed_capacity"], errors="coerce"
    )
    df = df.dropna(subset=["latitude", "longitude", "facility_installed_capacity"]).copy()

    df["gen_type"] = df["gen_type"].fillna("").astype(str).str.strip().str.lower()
    df = df[df["gen_type"].isin(GEN_TYPE_TO_TECH)].copy()
    df["tech"] = df["gen_type"].map(GEN_TYPE_TO_TECH)
    df["capacity_mw"] = df["facility_installed_capacity"]

    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    return gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")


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
        hydro_points[["tech", "capacity_mw", "geometry"]],
        can_pcas[["ba", "geometry"]],
        how="inner",
        predicate="within",
    )
    grouped = joined.groupby(["tech", "ba"], as_index=False)["capacity_mw"].sum()

    # Output as wide table: first column tech, remaining columns are BA names.
    all_bas = sorted(can_pcas["ba"].unique())
    out = (
        grouped.pivot(index="tech", columns="ba", values="capacity_mw")
        .reindex(index=["hydUD", "hydUND"], columns=all_bas)
        .fillna(0.0)
        .reset_index()
    )
    out.columns.name = None
    return out


def main() -> None:
    args = parse_args()
    if not args.renewal_csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.renewal_csv}")
    if not args.pca_shp.exists():
        raise FileNotFoundError(f"Shapefile not found: {args.pca_shp}")

    hydro_points = read_hydro_points(args.renewal_csv)
    can_pcas = read_canada_pcas(args.pca_shp)
    result = aggregate(hydro_points, can_pcas)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(f"Hydro renewal points used: {len(hydro_points)}")
    print(f"Canada BA count: {can_pcas['ba'].nunique()}")
    print(f"Rows written: {len(result)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
