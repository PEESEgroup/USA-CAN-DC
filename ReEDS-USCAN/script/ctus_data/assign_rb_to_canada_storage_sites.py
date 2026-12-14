from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd


DEFAULT_INPUT_CSV = Path("script/ctus_data/canada_carbon_storage_sites.csv")
DEFAULT_PCA_SHP = Path("inputs/shapefiles/US_CAN_MEX_PCA/US_CAN_MEX_PCA.shp")
DEFAULT_OUTPUT_CSV = DEFAULT_INPUT_CSV


def assign_rb(input_csv: Path, pca_shp: Path, output_csv: Path) -> None:
    sites = pd.read_csv(input_csv)

    required_site_cols = {"latitude", "longitude"}
    if not required_site_cols.issubset(sites.columns):
        missing = required_site_cols - set(sites.columns)
        raise ValueError(f"Missing required columns in {input_csv}: {sorted(missing)}")

    pca = gpd.read_file(pca_shp)
    if "rb" not in pca.columns:
        raise ValueError(f"Column 'rb' not found in shapefile: {pca_shp}")

    points = gpd.GeoDataFrame(
        sites.copy(),
        geometry=gpd.points_from_xy(sites["longitude"], sites["latitude"]),
        crs="EPSG:4326",
    ).to_crs(pca.crs)

    joined = gpd.sjoin(points, pca[["rb", "geometry"]], how="left", predicate="intersects")

    out = sites.copy()
    out["rb"] = joined["rb"].values

    missing_rb = out["rb"].isna().sum()
    if missing_rb > 0:
        sample_cols = [c for c in ["site", "project_name", "latitude", "longitude"] if c in out.columns]
        sample = out.loc[out["rb"].isna(), sample_cols].head(5)
        raise ValueError(
            f"Failed to assign rb for {missing_rb} rows. Sample:\n{sample.to_string(index=False)}"
        )

    out.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Assigned rb for {len(out)} rows.")
    print(f"Output: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assign rb to canada_carbon_storage_sites.csv using US_CAN_MEX_PCA polygons."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_CSV, help="Input CSV path")
    parser.add_argument("--pca-shp", type=Path, default=DEFAULT_PCA_SHP, help="PCA shapefile path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path")
    args = parser.parse_args()

    assign_rb(args.input, args.pca_shp, args.output)


if __name__ == "__main__":
    main()
