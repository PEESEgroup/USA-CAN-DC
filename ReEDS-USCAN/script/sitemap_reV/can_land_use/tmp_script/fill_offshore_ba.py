from pathlib import Path

import geopandas as gpd
import pandas as pd


def ensure_epsg4326(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
    elif gdf.crs.to_string().upper() != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / "can_gid_cell_offshore_points.csv"
    offshore_geojson = project_root / "geojson_ba" / "can_offshore.geojson"

    if not csv_path.exists():
        raise FileNotFoundError(f"missing file: {csv_path}")
    if not offshore_geojson.exists():
        raise FileNotFoundError(f"missing file: {offshore_geojson}")

    points_df = pd.read_csv(csv_path)
    required_cols = {"latitude", "longitude"}
    missing_cols = required_cols - set(points_df.columns)
    if missing_cols:
        raise ValueError(f"csv missing required columns: {sorted(missing_cols)}")

    points_gdf = gpd.GeoDataFrame(
        points_df.copy(),
        geometry=gpd.points_from_xy(points_df["longitude"], points_df["latitude"]),
        crs="EPSG:4326",
    )
    offshore_gdf = ensure_epsg4326(gpd.read_file(offshore_geojson))

    if "ba" not in offshore_gdf.columns:
        raise ValueError(f"geojson missing required column: ba ({offshore_geojson})")

    hits = gpd.sjoin(
        points_gdf[["geometry"]],
        offshore_gdf[["ba", "geometry"]],
        how="left",
        predicate="intersects",
    )
    ba_by_point = hits.groupby(level=0)["ba"].first()

    points_df["ba"] = points_df.index.to_series().map(ba_by_point)
    points_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    assigned = points_df["ba"].notna().sum()
    unassigned = points_df["ba"].isna().sum()
    print(f"updated: {csv_path}")
    print(f"assigned ba: {assigned}")
    print(f"unassigned ba: {unassigned}")
    print(f"ba values: {sorted(points_df['ba'].dropna().unique().tolist())}")


if __name__ == "__main__":
    main()
