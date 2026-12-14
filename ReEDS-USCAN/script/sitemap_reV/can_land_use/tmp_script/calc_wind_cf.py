from pathlib import Path
from typing import Iterable

import branca.colormap as bcm
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import mapping


def find_existing_path(candidates: Iterable[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("未找到所需文件，请检查路径与文件名")


def validate_columns(df: pd.DataFrame, required: set[str], file_label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{file_label} 缺少字段: {sorted(missing)}")


def valid_mask(data: np.ndarray, nodata: float | None) -> np.ndarray:
    mask = np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        mask &= data != nodata
    return mask


def nearest_valid_value(
    src: rasterio.io.DatasetReader,
    row: int,
    col: int,
    nodata: float | None,
    max_radius: int = 512,
) -> float:
    h, w = src.height, src.width
    row = min(max(row, 0), h - 1)
    col = min(max(col, 0), w - 1)

    radii = []
    r = 1
    while r <= max_radius:
        radii.append(r)
        r *= 2
    if radii[-1] != max_radius:
        radii.append(max_radius)

    for radius in radii:
        r0 = max(0, row - radius)
        r1 = min(h, row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(w, col + radius + 1)
        if r0 >= r1 or c0 >= c1:
            continue

        window = Window(c0, r0, c1 - c0, r1 - r0)
        arr = src.read(1, window=window, masked=True)
        data = np.asarray(arr.filled(np.nan), dtype=float)
        ok = valid_mask(data, nodata)
        if not ok.any():
            continue

        rr, cc = np.where(ok)
        g_row = rr + r0
        g_col = cc + c0
        dist2 = (g_row - row) ** 2 + (g_col - col) ** 2
        best = int(np.argmin(dist2))
        return float(data[rr[best], cc[best]])

    return float("nan")


def region_mean_or_nearest(
    src: rasterio.io.DatasetReader,
    geom,
    nodata: float | None,
) -> tuple[float, bool]:
    minx, miny, maxx, maxy = geom.bounds
    window = from_bounds(minx, miny, maxx, maxy, src.transform)
    window = window.round_offsets().round_lengths()

    raster_window = Window(0, 0, src.width, src.height)
    window = window.intersection(raster_window)

    if window.width > 0 and window.height > 0:
        arr = src.read(1, window=window, masked=True)
        data = np.asarray(arr.filled(np.nan), dtype=float)
        w_transform = src.window_transform(window)
        inside = geometry_mask(
            [mapping(geom)],
            out_shape=data.shape,
            transform=w_transform,
            invert=True,
            all_touched=False,
        )
        ok = inside & valid_mask(data, nodata)
        if ok.any():
            return float(data[ok].mean()), False

    rep = geom.representative_point()
    row, col = src.index(rep.x, rep.y)
    nearest = nearest_valid_value(src, row, col, nodata)
    return nearest, True


def point_sample_or_nearest(
    src: rasterio.io.DatasetReader,
    lon: float,
    lat: float,
    nodata: float | None,
) -> float:
    sample = next(src.sample([(lon, lat)]))
    val = float(sample[0])
    if np.isfinite(val) and (nodata is None or not np.isfinite(nodata) or val != nodata):
        return val
    row, col = src.index(lon, lat)
    return nearest_valid_value(src, row, col, nodata)


def build_map(points_df: pd.DataFrame, out_html: Path) -> None:
    vis = points_df.dropna(subset=["latitude", "longitude", "wind_cf"]).copy()
    if vis.empty:
        raise ValueError("没有可绘制的 wind_cf 点")

    vmin = float(vis["wind_cf"].min())
    vmax = float(vis["wind_cf"].max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6

    m = folium.Map(location=[56.0, -96.0], zoom_start=4, tiles="CartoDB positron")
    colormap = bcm.LinearColormap(
        colors=["#313695", "#74add1", "#ffffbf", "#f46d43", "#a50026"],
        vmin=vmin,
        vmax=vmax,
        caption="wind_cf",
    )
    colormap.add_to(m)

    for row in vis.itertuples(index=False):
        val = float(row.wind_cf)
        folium.CircleMarker(
            location=[float(row.latitude), float(row.longitude)],
            radius=2,
            weight=0,
            fill=True,
            fill_opacity=0.85,
            fill_color=colormap(val),
            tooltip=f"gid={row.sc_point_gid}, wind_cf={val:.6f}",
        ).add_to(m)

    m.save(str(out_html))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    points_path = project_root / "can_gid_cell_points.csv"

    tif_path = find_existing_path(
        [
            project_root / "CAN_capacity-factor_IEC2.tif",
            project_root / "can_wind_capacity-factor_IEC2.tif",
        ]
    )

    land_geojson = find_existing_path(
        [
            project_root / "can_gid_regions_land.geojson",
            project_root / "geojson" / "can_gid_regions_land.geojson",
        ]
    )
    offshore_geojson = find_existing_path(
        [
            project_root / "can_gid_regions_offshore.geojson",
            project_root / "geojson" / "can_gid_regions_offshore.geojson",
        ]
    )

    out_html = Path(__file__).resolve().with_name("gid_cell_points_wind_cf_map.html")

    points_df = pd.read_csv(points_path)
    validate_columns(points_df, {"sc_point_gid", "latitude", "longitude"}, "can_gid_cell_points.csv")

    land_gdf = gpd.read_file(land_geojson)
    offshore_gdf = gpd.read_file(offshore_geojson)
    regions = pd.concat([land_gdf, offshore_gdf], ignore_index=True)
    if regions.empty:
        raise ValueError("区域文件为空")
    if regions.crs is None:
        regions = gpd.GeoDataFrame(regions, geometry="geometry", crs="EPSG:4326")
    elif str(regions.crs).upper() != "EPSG:4326":
        regions = gpd.GeoDataFrame(regions, geometry="geometry").to_crs("EPSG:4326")

    validate_columns(regions, {"sc_point_gid", "geometry"}, "can_gid_regions_*.geojson")
    regions = gpd.GeoDataFrame(regions[["sc_point_gid", "geometry"]].copy(), geometry="geometry", crs="EPSG:4326")
    regions = regions[regions.geometry.notna() & (~regions.geometry.is_empty)].copy()
    regions["geometry"] = regions.geometry.make_valid()
    regions = regions[regions.geometry.notna() & (~regions.geometry.is_empty)].copy()
    regions = regions.dissolve(by="sc_point_gid", as_index=False)

    region_wind = []
    fallback_count = 0

    with rasterio.open(tif_path) as src:
        nodata = src.nodata

        for idx, row in regions.iterrows():
            val, used_fallback = region_mean_or_nearest(src, row.geometry, nodata)
            region_wind.append((int(row.sc_point_gid), float(val)))
            if used_fallback:
                fallback_count += 1
            if (idx + 1) % 1000 == 0:
                print(f"processed regions: {idx + 1}/{len(regions)}")

        region_wind_df = pd.DataFrame(region_wind, columns=["sc_point_gid", "wind_cf"])

        if "wind_cf" not in points_df.columns:
            points_df["wind_cf"] = np.nan

        points_df = points_df.merge(
            region_wind_df,
            on="sc_point_gid",
            how="left",
            suffixes=("", "_from_region"),
        )

        points_df["wind_cf"] = points_df["wind_cf_from_region"].combine_first(points_df["wind_cf"])
        points_df = points_df.drop(columns=["wind_cf_from_region"])

        # If some points still have no region-derived value, use point nearest fallback.
        miss = points_df["wind_cf"].isna() & points_df["latitude"].notna() & points_df["longitude"].notna()
        miss_idx = points_df.index[miss]
        if len(miss_idx) > 0:
            for i in miss_idx:
                lon = float(points_df.at[i, "longitude"])
                lat = float(points_df.at[i, "latitude"])
                points_df.at[i, "wind_cf"] = point_sample_or_nearest(src, lon, lat, nodata)

    points_df.to_csv(points_path, index=False, encoding="utf-8-sig")
    build_map(points_df, out_html)

    assigned = int(points_df["wind_cf"].notna().sum())
    print(f"tif: {tif_path}")
    print(f"regions: {len(regions)}")
    print(f"region fallback count (nearest): {fallback_count}")
    print(f"assigned wind_cf rows: {assigned}/{len(points_df)}")
    print(f"updated csv: {points_path}")
    print(f"html map: {out_html}")


if __name__ == "__main__":
    main()
