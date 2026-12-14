from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = Path(__file__).with_name("datacenter_sitting_capex.csv")
DEFAULT_OUTPUT = Path(__file__).with_name("datacenter_sitting_capex_with_ba.csv")
DEFAULT_SHAPEFILE = REPO_ROOT / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
PROJECTED_CRS = "ESRI:102008"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign ReEDS BA codes to data centers from longitude/latitude coordinates."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input CSV path. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=DEFAULT_SHAPEFILE,
        help=f"BA shapefile path. Default: {DEFAULT_SHAPEFILE}",
    )
    parser.add_argument(
        "--overwrite-input",
        action="store_true",
        help="Overwrite the input CSV instead of writing a separate output file.",
    )
    return parser.parse_args()


def load_ba_shapes(shapefile: Path) -> gpd.GeoDataFrame:
    ba_shapes = gpd.read_file(shapefile)
    ba_shapes["country"] = ba_shapes["country"].str.lower()
    ba_shapes = ba_shapes.loc[ba_shapes["country"].isin(["usa", "can"]), ["rb", "geometry"]].copy()
    return ba_shapes.to_crs("EPSG:4326")


def build_points(df: pd.DataFrame) -> gpd.GeoDataFrame:
    required_cols = {"longitude", "latitude"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")

    return gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )


def assign_ba(points: gpd.GeoDataFrame, ba_shapes: gpd.GeoDataFrame) -> pd.DataFrame:
    points = points.drop(columns=["ba"], errors="ignore")
    joined = gpd.sjoin(
        points,
        ba_shapes.rename(columns={"rb": "ba"}),
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")

    missing_mask = joined["ba"].isna()
    if missing_mask.any():
        points_projected = points.to_crs(PROJECTED_CRS)
        ba_shapes_projected = ba_shapes.to_crs(PROJECTED_CRS)
        nearest = gpd.sjoin_nearest(
            points_projected.loc[missing_mask, ["geometry"]],
            ba_shapes_projected.rename(columns={"rb": "ba"}),
            how="left",
        ).drop(columns=["index_right"], errors="ignore")
        joined.loc[missing_mask, "ba"] = nearest["ba"].values

    return pd.DataFrame(joined.drop(columns="geometry"))


def main() -> None:
    args = parse_args()
    input_path = args.input
    output_path = input_path if args.overwrite_input else args.output

    df = pd.read_csv(input_path)
    points = build_points(df)
    ba_shapes = load_ba_shapes(args.shapefile)
    output = assign_ba(points, ba_shapes)

    output.to_csv(output_path, index=False)

    missing_count = int(output["ba"].isna().sum())
    print(f"Wrote {len(output)} rows to {output_path}")
    print(f"Rows still missing ba: {missing_count}")


if __name__ == "__main__":
    main()
