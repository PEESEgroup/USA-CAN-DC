from pathlib import Path
from typing import List, Optional

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import voronoi_polygons
from shapely.geometry import GeometryCollection, MultiPoint, Point


METRIC_CRS = "EPSG:3347"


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


def load_gid_points(project_root: Path) -> gpd.GeoDataFrame:
    points_csv = project_root / "can_gid_cell_points.csv"
    cells_csv = project_root / "can_gid_cells.csv"
    if not points_csv.exists():
        raise FileNotFoundError(f"未找到文件: {points_csv}")

    points_df = pd.read_csv(points_csv)
    required_cols = {"sc_point_gid", "latitude", "longitude"}
    missing = required_cols - set(points_df.columns)
    if missing:
        raise ValueError(f"can_gid_cell_points.csv 缺少字段: {sorted(missing)}")

    points_df = points_df[["sc_point_gid", "latitude", "longitude"]].copy()
    points_df["sc_point_gid"] = points_df["sc_point_gid"].astype(int)
    points_df["latitude"] = points_df["latitude"].astype(float)
    points_df["longitude"] = points_df["longitude"].astype(float)

    if cells_csv.exists():
        cells_df = pd.read_csv(cells_csv)
        if {"sc_point_gid", "FIPS"}.issubset(cells_df.columns):
            points_df = points_df.merge(
                cells_df[["sc_point_gid", "FIPS"]].drop_duplicates("sc_point_gid"),
                on="sc_point_gid",
                how="left",
            )
        else:
            points_df["FIPS"] = ""
    else:
        points_df["FIPS"] = ""

    points_df["FIPS"] = points_df["FIPS"].fillna("").astype(str)
    geom = gpd.points_from_xy(points_df["longitude"], points_df["latitude"])
    return gpd.GeoDataFrame(points_df, geometry=geom, crs="EPSG:4326")


def update_points_grid_area(
    project_root: Path,
    land_regions: gpd.GeoDataFrame,
    offshore_regions: gpd.GeoDataFrame,
) -> Path:
    points_csv = project_root / "can_gid_cell_points.csv"
    points_df = pd.read_csv(points_csv)
    if "sc_point_gid" not in points_df.columns:
        raise ValueError("can_gid_cell_points.csv 缺少字段: sc_point_gid")

    area_frames: List[pd.DataFrame] = []
    for gdf in [land_regions, offshore_regions]:
        if gdf.empty:
            continue
        area_frames.append(gdf[["sc_point_gid", "grid_area_sq_km"]].copy())

    if area_frames:
        area_df = pd.concat(area_frames, ignore_index=True)
        area_df = (
            area_df.groupby("sc_point_gid", as_index=False)["grid_area_sq_km"]
            .sum()
            .round(6)
        )
    else:
        area_df = pd.DataFrame(columns=["sc_point_gid", "grid_area_sq_km"])

    points_df["sc_point_gid"] = points_df["sc_point_gid"].astype(int)
    points_df = points_df.merge(area_df, on="sc_point_gid", how="left")
    points_df["grid_area_sq_km"] = points_df["grid_area_sq_km"].fillna(0.0).round(6)
    points_df.to_csv(points_csv, index=False, encoding="utf-8-sig")
    return points_csv


def points_in_region(points_gdf: gpd.GeoDataFrame, region_geom) -> gpd.GeoDataFrame:
    candidate_idx = points_gdf.sindex.query(region_geom, predicate="intersects")
    if len(candidate_idx) == 0:
        return points_gdf.iloc[0:0].copy()
    candidate = points_gdf.iloc[candidate_idx].copy()
    mask = candidate.geometry.apply(region_geom.covers)
    return candidate[mask].copy()


def clip_to_polygonal(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    return gdf


def split_one_region_by_points(
    region_geom,
    region_points: gpd.GeoDataFrame,
) -> Optional[gpd.GeoDataFrame]:
    if region_points.empty:
        return None

    attrs = ["sc_point_gid", "latitude", "longitude", "FIPS", "geometry"]

    if len(region_points) == 1:
        rec = region_points.iloc[0]
        out = gpd.GeoDataFrame(
            [
                {
                    "sc_point_gid": int(rec["sc_point_gid"]),
                    "latitude": float(rec["latitude"]),
                    "longitude": float(rec["longitude"]),
                    "FIPS": str(rec["FIPS"]),
                    "geometry": region_geom,
                }
            ],
            crs="EPSG:4326",
        )
        return clip_to_polygonal(out)

    multipoint = MultiPoint(list(region_points.geometry))
    vor = voronoi_polygons(multipoint, extend_to=region_geom.envelope)
    if isinstance(vor, GeometryCollection):
        vor_cells = list(vor.geoms)
    else:
        vor_cells = [vor]

    clipped_rows: List[dict] = []
    for i, cell in enumerate(vor_cells):
        clipped = cell.intersection(region_geom)
        if clipped.is_empty:
            continue
        clipped_rows.append({"cell_idx": i, "geometry": clipped})

    if not clipped_rows:
        return None

    clipped_gdf = gpd.GeoDataFrame(clipped_rows, crs="EPSG:4326")
    clipped_gdf = clip_to_polygonal(clipped_gdf)
    if clipped_gdf.empty:
        return None

    rep_points = clipped_gdf[["cell_idx", "geometry"]].copy()
    rep_points["geometry"] = rep_points.geometry.representative_point()
    rep_points = gpd.GeoDataFrame(rep_points, crs="EPSG:4326")

    nearest = gpd.sjoin_nearest(
        rep_points.to_crs(METRIC_CRS),
        region_points[attrs].to_crs(METRIC_CRS),
        how="left",
        distance_col="dist_m",
    )
    nearest = nearest.sort_values(["cell_idx", "dist_m", "sc_point_gid"]).drop_duplicates(
        subset=["cell_idx"], keep="first"
    )
    nearest = nearest[
        ["cell_idx", "sc_point_gid", "latitude", "longitude", "FIPS"]
    ].copy()

    out = clipped_gdf.merge(nearest, on="cell_idx", how="left")
    out = out.drop(columns=["cell_idx"])
    out["sc_point_gid"] = out["sc_point_gid"].astype(int)
    out["latitude"] = out["latitude"].astype(float)
    out["longitude"] = out["longitude"].astype(float)
    out["FIPS"] = out["FIPS"].fillna("").astype(str)
    return out


def build_regions_for_layer(
    layer_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    layer_gdf = clip_to_polygonal(layer_gdf)
    layer_gdf = layer_gdf.explode(index_parts=False).reset_index(drop=True)
    if layer_gdf.empty:
        return gpd.GeoDataFrame(
            columns=["sc_point_gid", "latitude", "longitude", "FIPS", "grid_area_sq_km", "geometry"],
            crs="EPSG:4326",
        )

    point_sindex = points_gdf.sindex
    _ = point_sindex  # Ensure spatial index is built once.

    out_parts: List[gpd.GeoDataFrame] = []
    for idx, geom in enumerate(layer_gdf.geometry):
        region_points = points_in_region(points_gdf, geom)
        if region_points.empty:
            continue
        part = split_one_region_by_points(geom, region_points)
        if part is None or part.empty:
            continue
        part["source_region_idx"] = idx
        out_parts.append(part)

    if not out_parts:
        return gpd.GeoDataFrame(
            columns=["sc_point_gid", "latitude", "longitude", "FIPS", "grid_area_sq_km", "geometry"],
            crs="EPSG:4326",
        )

    out = gpd.GeoDataFrame(pd.concat(out_parts, ignore_index=True), crs="EPSG:4326")
    out = clip_to_polygonal(out)
    out["grid_area_sq_km"] = (out.to_crs(METRIC_CRS).geometry.area / 1_000_000).round(6)
    out = out[out["grid_area_sq_km"] > 0].copy()
    out = out.sort_values(["sc_point_gid", "source_region_idx"]).reset_index(drop=True)
    out = out[
        ["sc_point_gid", "latitude", "longitude", "FIPS", "grid_area_sq_km", "geometry"]
    ].copy()
    return out


def tooltip_fields(gdf: gpd.GeoDataFrame) -> List[str]:
    return [c for c in gdf.columns if c != "geometry"]


def add_geojson_layer(
    fmap: folium.Map,
    gdf: gpd.GeoDataFrame,
    layer_name: str,
    style: dict,
    show: bool = True,
) -> None:
    fields = tooltip_fields(gdf)
    tooltip = folium.GeoJsonTooltip(fields=fields, aliases=fields, sticky=False) if fields else None

    folium.GeoJson(
        gdf.__geo_interface__,
        name=layer_name,
        show=show,
        style_function=lambda _f, s=style: s,
        highlight_function=lambda _f, s=style: {
            "color": s["color"],
            "weight": s["weight"] + 0.8,
            "fillColor": s["fillColor"],
            "fillOpacity": min(s["fillOpacity"] + 0.15, 0.95),
        },
        tooltip=tooltip,
    ).add_to(fmap)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    ba_path = find_geojson_path(project_root, "can_ba.geojson")
    offshore_path = find_geojson_path(project_root, "can_offshore.geojson")

    land_out_path = project_root / "geojson" / "can_gid_regions_land.geojson"
    offshore_out_path = project_root / "geojson" / "can_gid_regions_offshore.geojson"
    out_html = Path(__file__).resolve().with_name("gid_cell_regions_map.html")

    points_gdf = load_gid_points(project_root)
    ba_gdf = to_epsg4326(gpd.read_file(ba_path))
    offshore_gdf = to_epsg4326(gpd.read_file(offshore_path))

    land_regions = build_regions_for_layer(ba_gdf, points_gdf)
    offshore_regions = build_regions_for_layer(offshore_gdf, points_gdf)

    land_regions.to_file(land_out_path, driver="GeoJSON")
    offshore_regions.to_file(offshore_out_path, driver="GeoJSON")
    updated_points_csv = update_points_grid_area(project_root, land_regions, offshore_regions)

    m = folium.Map(location=[52.0, -95.0], zoom_start=4, tiles="CartoDB positron")
    add_geojson_layer(
        m,
        ba_gdf,
        layer_name="can_ba",
        style={"color": "#1f77b4", "weight": 1.2, "fillColor": "#1f77b4", "fillOpacity": 0.12},
        show=True,
    )
    add_geojson_layer(
        m,
        offshore_gdf,
        layer_name="can_offshore",
        style={"color": "#2ca02c", "weight": 1.2, "fillColor": "#2ca02c", "fillOpacity": 0.12},
        show=True,
    )
    add_geojson_layer(
        m,
        land_regions,
        layer_name="can_gid_regions_land",
        style={"color": "#d62728", "weight": 0.6, "fillColor": "#d62728", "fillOpacity": 0.22},
        show=True,
    )
    add_geojson_layer(
        m,
        offshore_regions,
        layer_name="can_gid_regions_offshore",
        style={"color": "#ff7f0e", "weight": 0.6, "fillColor": "#ff7f0e", "fillOpacity": 0.24},
        show=True,
    )
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_html))

    print(f"input points: {len(points_gdf)}")
    print(f"land regions: {len(land_regions)}")
    print(f"offshore regions: {len(offshore_regions)}")
    print(f"land output: {land_out_path}")
    print(f"offshore output: {offshore_out_path}")
    print(f"updated points csv: {updated_points_csv}")
    print(f"html output: {out_html}")


if __name__ == "__main__":
    main()
