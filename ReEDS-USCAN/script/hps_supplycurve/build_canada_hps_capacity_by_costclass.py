from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


def assign_cost_class_by_power_cost(df: pd.DataFrame, n_bins: int = 15) -> pd.Series:
    """Split all rows into n_bins equal-count buckets by power_cost; labels are 1..n_bins."""
    ordered = df.sort_values("power_cost", kind="mergesort")
    n = len(ordered)
    if n == 0:
        return pd.Series(dtype="Int64")
    ranks = np.arange(1, n + 1)
    bucket = ((ranks - 1) * n_bins // n) + 1
    return pd.Series(bucket, index=ordered.index, dtype="Int64")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    source_dir = root / "script" / "hps_supplycurve" / "source_file"
    shp_path = root / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
    out_path = root / "script" / "hps_supplycurve" / "re100_canada_capacity_by_ba_cost_class.csv"

    csv_files = [
        source_dir / "re100_canada_greenfield_points.csv",
        source_dir / "re100_canada_bluefield_points.csv",
    ]

    points = pd.concat((pd.read_csv(p) for p in csv_files), ignore_index=True)

    points = points[points["layer"].astype(str).str.endswith("_18h")].copy()
    points = points[points["class"].isin(["AA"])].copy()
    points = points.dropna(subset=["longitude", "latitude", "energy", "power_cost"])
    points["capacity"] = points["energy"] / 18.0 * 1000.0
    points["cost_class"] = assign_cost_class_by_power_cost(points, n_bins=15)

    canada_regions = gpd.read_file(shp_path)
    canada_regions = canada_regions[canada_regions["country"] == "can"][["rb", "geometry"]].copy()
    canada_regions = canada_regions.rename(columns={"rb": "ba"})

    gpoints = gpd.GeoDataFrame(
        points,
        geometry=gpd.points_from_xy(points["longitude"], points["latitude"]),
        crs="EPSG:4326",
    )
    if canada_regions.crs is not None and gpoints.crs != canada_regions.crs:
        gpoints = gpoints.to_crs(canada_regions.crs)

    joined = gpd.sjoin(
        gpoints,
        canada_regions,
        how="inner",
        predicate="within",
    )

    cost_row = (
        joined.groupby("cost_class")["power_cost"]
        .median()
        .reindex(range(1, 16))
    )

    agg = (
        joined.groupby(["ba", "cost_class"], as_index=False)["capacity"]
        .sum()
        .pivot(index="ba", columns="cost_class", values="capacity")
        .reindex(columns=range(1, 16), fill_value=0.0)
        .fillna(0.0)
        .sort_index()
    )
    agg.columns = [str(c) for c in agg.columns]
    agg = (agg / 10.0).round() * 10.0
    agg.loc["cost"] = cost_row.values
    try:
        agg.to_csv(out_path, float_format="%.6f")
        saved_path = out_path
    except PermissionError:
        saved_path = out_path.with_name(f"{out_path.stem}_new{out_path.suffix}")
        agg.to_csv(saved_path, float_format="%.6f")

    print(f"Saved: {saved_path}")
    print(f"Rows (ba): {len(agg)}")


if __name__ == "__main__":
    main()
