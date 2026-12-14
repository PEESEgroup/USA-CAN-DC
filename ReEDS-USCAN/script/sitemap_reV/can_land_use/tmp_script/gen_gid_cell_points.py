from pathlib import Path
from typing import Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point


LON_RANGE: Tuple[float, float] = (-139.0, -47.8)
LAT_RANGE: Tuple[float, float] = (40.5, 62.75)
LON_STEP = 0.25
LAT_STEP = 0.2
GID_START = 500001


def find_geojson_path(project_root: Path, name: str) -> Path:
    path = project_root / "geojson" / name
    if not path.exists():
        raise FileNotFoundError(f"未找到文件: {path}")
    return path


def to_epsg4326(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
    elif gdf.crs.to_string().upper() != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf


def build_grid_points() -> gpd.GeoDataFrame:
    lons = np.round(np.arange(LON_RANGE[0], LON_RANGE[1] + LON_STEP / 2, LON_STEP), 10)
    lats = np.round(np.arange(LAT_RANGE[0], LAT_RANGE[1] + LAT_STEP / 2, LAT_STEP), 10)
    points = [Point(float(lon), float(lat)) for lat in lats for lon in lons]
    gdf = gpd.GeoDataFrame(geometry=points, crs="EPSG:4326")
    gdf["longitude"] = gdf.geometry.x.round(6)
    gdf["latitude"] = gdf.geometry.y.round(6)
    return gdf


def filter_points_in_merged_region(
    points_gdf: gpd.GeoDataFrame, ba_gdf: gpd.GeoDataFrame, offshore_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    merged_region = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries(
            list(ba_gdf.geometry.dropna()) + list(offshore_gdf.geometry.dropna()),
            crs="EPSG:4326",
        )
    )
    merged_region = merged_region[~merged_region.geometry.is_empty].copy()
    hits = gpd.sjoin(points_gdf, merged_region, how="inner", predicate="intersects")
    return points_gdf.loc[hits.index.unique()].copy()


def assign_sc_point_gid(points_gdf: gpd.GeoDataFrame, start_gid: int) -> gpd.GeoDataFrame:
    points_gdf = points_gdf.sort_values(["latitude", "longitude"]).reset_index(drop=True).copy()
    points_gdf["sc_point_gid"] = np.arange(start_gid, start_gid + len(points_gdf), dtype=int)
    return points_gdf


def attach_fips(points_gdf: gpd.GeoDataFrame, fips_gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    fips_lookup = fips_gdf[["FIPS", "geometry"]].copy()
    base = points_gdf[["sc_point_gid", "latitude", "longitude", "geometry"]].copy()

    within = gpd.sjoin(base[["sc_point_gid", "geometry"]], fips_lookup, how="left", predicate="within")
    within = within[["sc_point_gid", "FIPS"]].copy()
    within = within.sort_values(["sc_point_gid", "FIPS"]).drop_duplicates(
        subset=["sc_point_gid"], keep="first"
    )

    out = base.merge(within, on="sc_point_gid", how="left")

    missing_mask = out["FIPS"].isna()
    if missing_mask.any():
        nearest = gpd.sjoin_nearest(
            gpd.GeoDataFrame(out.loc[missing_mask, ["sc_point_gid", "geometry"]], crs="EPSG:4326").to_crs(3347),
            fips_lookup.to_crs(3347),
            how="left",
            distance_col="dist_m",
        )[["sc_point_gid", "FIPS"]]
        nearest = nearest.sort_values(["sc_point_gid", "FIPS"]).drop_duplicates(
            subset=["sc_point_gid"], keep="first"
        )
        out = out.merge(
            nearest.rename(columns={"FIPS": "FIPS_nearest"}),
            on="sc_point_gid",
            how="left",
        )
        out["FIPS"] = out["FIPS"].fillna(out["FIPS_nearest"])
        out = out.drop(columns=["FIPS_nearest"])

    out_df = out[["sc_point_gid", "latitude", "longitude", "FIPS"]].copy()
    out_df["FIPS"] = out_df["FIPS"].fillna("").astype(str)
    return out_df


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    ba_path = find_geojson_path(project_root, "can_ba.geojson")
    offshore_path = find_geojson_path(project_root, "can_offshore.geojson")
    fips_path = find_geojson_path(project_root, "can_fips.geojson")

    out_points_csv = project_root / "can_gid_cell_points.csv"

    ba_gdf = to_epsg4326(gpd.read_file(ba_path))
    offshore_gdf = to_epsg4326(gpd.read_file(offshore_path))
    fips_gdf = to_epsg4326(gpd.read_file(fips_path))

    grid_points = build_grid_points()
    kept_points = filter_points_in_merged_region(grid_points, ba_gdf, offshore_gdf)
    kept_points = assign_sc_point_gid(kept_points, GID_START)

    points_with_fips_df = attach_fips(kept_points, fips_gdf)
    points_with_fips_df.to_csv(out_points_csv, index=False, encoding="utf-8-sig")

    print(f"grid total points: {len(grid_points)}")
    print(f"points in merged region: {len(kept_points)}")
    print(f"output points csv: {out_points_csv}")


if __name__ == "__main__":
    main()
