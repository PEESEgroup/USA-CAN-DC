from pathlib import Path
from typing import List, Tuple

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod
from shapely.geometry import Point, box


STEP = 0.2
HALF_STEP = STEP / 2
METRIC_CRS = "EPSG:3347"
GEOD = Geod(ellps="WGS84")
GID_START = 500001


def find_geojson_path(project_root: Path, name: str) -> Path:
    path = project_root / "geojson" / name
    if not path.exists():
        raise FileNotFoundError(f"未找到文件: {path}")
    return path


def to_epsg4326(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
    if gdf.crs.to_string().upper() != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    return gdf


def aligned_axis_values(min_v: float, max_v: float) -> np.ndarray:
    start = np.floor(min_v / STEP) * STEP
    end = np.ceil(max_v / STEP) * STEP
    return np.round(np.arange(start, end + STEP / 2, STEP), 10)


def get_grid_axes(ba_gdf: gpd.GeoDataFrame, offshore_gdf: gpd.GeoDataFrame) -> Tuple[np.ndarray, np.ndarray]:
    minx1, miny1, maxx1, maxy1 = ba_gdf.total_bounds
    minx2, miny2, maxx2, maxy2 = offshore_gdf.total_bounds
    minx = min(minx1, minx2)
    miny = min(miny1, miny2)
    maxx = max(maxx1, maxx2)
    maxy = max(maxy1, maxy2)
    return aligned_axis_values(minx, maxx), aligned_axis_values(miny, maxy)


def build_grid_points(lons: np.ndarray, lats: np.ndarray) -> gpd.GeoDataFrame:
    points = [Point(lon, lat) for lat in lats for lon in lons]
    return gpd.GeoDataFrame(geometry=points, crs="EPSG:4326")


def build_grid_cells(lons: np.ndarray, lats: np.ndarray) -> gpd.GeoDataFrame:
    rows = []
    cell_id = 0
    for lat in lats:
        for lon in lons:
            rows.append(
                {
                    "cell_id": cell_id,
                    "longitude": round(float(lon), 6),
                    "latitude": round(float(lat), 6),
                    "geometry": box(
                        float(lon - HALF_STEP),
                        float(lat - HALF_STEP),
                        float(lon + HALF_STEP),
                        float(lat + HALF_STEP),
                    ),
                }
            )
            cell_id += 1

    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def grid_cell_area_sq_km(lat: float, lon: float) -> float:
    lons = [
        lon - HALF_STEP,
        lon + HALF_STEP,
        lon + HALF_STEP,
        lon - HALF_STEP,
        lon - HALF_STEP,
    ]
    lats = [
        lat - HALF_STEP,
        lat - HALF_STEP,
        lat + HALF_STEP,
        lat + HALF_STEP,
        lat - HALF_STEP,
    ]
    area_sq_m, _ = GEOD.polygon_area_perimeter(lons, lats)
    return abs(area_sq_m) / 1_000_000


def build_gid_cells_for_region(
    grid_cells_gdf: gpd.GeoDataFrame, region_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    region_gdf = region_gdf[region_gdf.geometry.notna()].copy()
    region_gdf = region_gdf[~region_gdf.geometry.is_empty].copy()
    region_gdf = region_gdf.explode(index_parts=False).reset_index(drop=True)
    region_gdf["geometry"] = region_gdf.geometry.make_valid()
    region_gdf["region_id"] = np.arange(len(region_gdf), dtype=int)
    region_gdf = region_gdf[["region_id", "geometry"]].copy()

    sidx = grid_cells_gdf.sindex
    clipped_parts: List[gpd.GeoDataFrame] = []

    for poly in region_gdf.geometry:
        candidate_idx = sidx.query(poly, predicate="intersects")
        if len(candidate_idx) == 0:
            continue
        candidates = grid_cells_gdf.iloc[candidate_idx][["cell_id", "longitude", "latitude", "geometry"]].copy()
        candidates["geometry"] = candidates.geometry.intersection(poly)
        candidates = candidates[candidates.geometry.notna()].copy()
        candidates = candidates[~candidates.geometry.is_empty].copy()
        candidates["geometry"] = candidates.geometry.make_valid()
        candidates = candidates[candidates.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
        if not candidates.empty:
            clipped_parts.append(candidates)

    if not clipped_parts:
        return gpd.GeoDataFrame(columns=["latitude", "longitude", "grid_area_sq_km", "geometry"], crs="EPSG:4326")

    clipped = gpd.GeoDataFrame(pd.concat(clipped_parts, ignore_index=True), crs="EPSG:4326")
    clipped["grid_area_sq_km"] = (
        clipped.to_crs(METRIC_CRS).geometry.area / 1_000_000
    ).round(6)
    clipped = clipped[clipped["grid_area_sq_km"] > 0].copy()
    return clipped[["latitude", "longitude", "grid_area_sq_km", "geometry"]].copy()


def tooltip_fields(gdf: gpd.GeoDataFrame) -> List[str]:
    return [col for col in gdf.columns if col != "geometry"]


def assign_sc_point_gid(gdf: gpd.GeoDataFrame, start_gid: int) -> Tuple[gpd.GeoDataFrame, int]:
    gdf = gdf.reset_index(drop=True).copy()
    gdf["sc_point_gid"] = np.arange(start_gid, start_gid + len(gdf), dtype=int)
    next_gid = start_gid + len(gdf)
    return gdf, next_gid


def add_geojson_layer(
    fmap: folium.Map,
    gdf: gpd.GeoDataFrame,
    layer_name: str,
    style: dict,
    is_points: bool = False,
) -> None:
    tooltip = None
    fields = tooltip_fields(gdf)
    if fields:
        tooltip = folium.GeoJsonTooltip(fields=fields, aliases=fields, sticky=False)

    if is_points:
        layer = folium.GeoJson(
            gdf.__geo_interface__,
            name=layer_name,
            marker=folium.CircleMarker(
                radius=2,
                color=style["color"],
                fill=True,
                fill_color=style["color"],
                fill_opacity=0.85,
                weight=0.5,
            ),
            tooltip=tooltip,
        )
    else:
        layer = folium.GeoJson(
            gdf.__geo_interface__,
            name=layer_name,
            style_function=lambda _f, s=style: s,
            tooltip=tooltip,
        )
    layer.add_to(fmap)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    ba_path = find_geojson_path(project_root, "can_ba.geojson")
    offshore_path = find_geojson_path(project_root, "can_offshore.geojson")
    land_out_path = project_root / "geojson" / "can_gid_land.geojson"
    offshore_out_path = project_root / "geojson" / "can_gid_offshore.geojson"
    out_html = Path(__file__).resolve().with_name("gid_cell_region.html")

    ba_gdf = to_epsg4326(gpd.read_file(ba_path))
    offshore_gdf = to_epsg4326(gpd.read_file(offshore_path))
    lons, lats = get_grid_axes(ba_gdf, offshore_gdf)
    grid_points_gdf = build_grid_points(lons, lats)
    grid_cells_gdf = build_grid_cells(lons, lats)
    land_gid_gdf = build_gid_cells_for_region(grid_cells_gdf, ba_gdf)
    offshore_gid_gdf = build_gid_cells_for_region(grid_cells_gdf, offshore_gdf)
    land_gid_gdf, next_gid = assign_sc_point_gid(land_gid_gdf, GID_START)
    offshore_gid_gdf, _ = assign_sc_point_gid(offshore_gid_gdf, next_gid)

    land_gid_gdf.to_file(land_out_path, driver="GeoJSON")
    offshore_gid_gdf.to_file(offshore_out_path, driver="GeoJSON")

    m = folium.Map(location=[52.0, -95.0], zoom_start=4, tiles="CartoDB positron")

    add_geojson_layer(
        m,
        ba_gdf,
        layer_name="can_ba",
        style={"color": "#1f77b4", "weight": 1.3, "fillColor": "#1f77b4", "fillOpacity": 0.18},
    )
    add_geojson_layer(
        m,
        offshore_gdf,
        layer_name="can_offshore",
        style={"color": "#2ca02c", "weight": 1.2, "fillColor": "#2ca02c", "fillOpacity": 0.16},
    )
    add_geojson_layer(
        m,
        land_gid_gdf,
        layer_name="can_gid_land",
        style={"color": "#d62728", "weight": 0.6, "fillColor": "#d62728", "fillOpacity": 0.2},
    )
    add_geojson_layer(
        m,
        offshore_gid_gdf,
        layer_name="can_gid_offshore",
        style={"color": "#ff7f0e", "weight": 0.6, "fillColor": "#ff7f0e", "fillOpacity": 0.22},
    )

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_html))

    print(f"can_ba features: {len(ba_gdf)}")
    print(f"can_offshore features: {len(offshore_gdf)}")
    print(f"grid total points: {len(grid_points_gdf)}")
    print(f"grid total cells: {len(grid_cells_gdf)}")
    print(f"land gid cells: {len(land_gid_gdf)}")
    print(f"offshore gid cells: {len(offshore_gid_gdf)}")
    print(f"land output: {land_out_path}")
    print(f"offshore output: {offshore_out_path}")
    print(f"generated html: {out_html}")


if __name__ == "__main__":
    main()
