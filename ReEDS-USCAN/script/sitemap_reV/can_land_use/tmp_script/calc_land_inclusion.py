from pathlib import Path
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import shape

METRIC_CRS = "EPSG:3347"


def ensure_geo_df(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"未找到文件: {path}")

    try:
        gdf = gpd.read_file(path)
    except Exception:
        try:
            gdf = gpd.read_file(path, engine="fiona")
        except Exception:
            with path.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            feats = obj.get("features", [])
            geoms = []
            for feat in feats:
                geom = feat.get("geometry")
                if geom is not None:
                    geoms.append(shape(geom))
            gdf = gpd.GeoDataFrame({"geometry": geoms}, geometry="geometry", crs="EPSG:4326")

    if gdf.empty:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326, allow_override=True)
    elif str(gdf.crs).upper() != "EPSG:4326":
        gdf = gdf.to_crs(epsg=4326)

    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    return gdf


def load_target_parts_metric(paths: list[Path]) -> gpd.GeoDataFrame:
    frames = []
    for p in paths:
        gdf = ensure_geo_df(p)
        if gdf.empty:
            continue
        parts = gdf[["geometry"]].explode(index_parts=False).reset_index(drop=True)
        parts = parts[parts.geometry.notna() & (~parts.geometry.is_empty)].copy()
        if not parts.empty:
            frames.append(parts)

    if not frames:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=METRIC_CRS)

    all_parts = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    all_parts = all_parts.to_crs(METRIC_CRS)
    all_parts = all_parts[all_parts.geometry.notna() & (~all_parts.geometry.is_empty)].copy()
    all_parts = all_parts.reset_index(drop=True)
    all_parts["part_id"] = all_parts.index.astype(int)
    return all_parts


def overlap_ratio_by_sjoin(regions_metric: gpd.GeoDataFrame, targets_metric: gpd.GeoDataFrame) -> pd.Series:
    ratio = pd.Series(0.0, index=regions_metric.index, dtype=float)
    if targets_metric.empty:
        return ratio

    joined = gpd.sjoin(
        regions_metric[["geometry"]],
        targets_metric[["part_id", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    if joined.empty:
        return ratio

    region_geom = regions_metric.geometry
    target_geom = targets_metric.geometry

    # Compute area only for candidate intersecting pairs.
    area_pairs = np.empty(len(joined), dtype=float)
    left_idx = joined.index.to_numpy()
    right_idx = joined["index_right"].to_numpy()
    for i, (li, ri) in enumerate(zip(left_idx, right_idx)):
        area_pairs[i] = region_geom.iloc[li].intersection(target_geom.iloc[ri]).area

    inter_df = pd.DataFrame({"idx": left_idx, "inter_area": area_pairs})
    inter_area_sum = inter_df.groupby("idx", as_index=True)["inter_area"].sum()

    region_area = regions_metric.geometry.area
    ratio.loc[inter_area_sum.index] = (inter_area_sum / region_area.loc[inter_area_sum.index]).clip(0.0, 1.0)
    return ratio


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    points_csv = project_root / "can_gid_cell_points.csv"
    regions_land_path = project_root / "geojson_gid_cell" / "can_gid_regions_land.geojson"
    landuse_dir = project_root / "geojson_landuse"
    out_csv = project_root / "can_gid_cell_land_points.csv"

    if not points_csv.exists():
        raise FileNotFoundError(f"未找到文件: {points_csv}")
    if not regions_land_path.exists():
        raise FileNotFoundError(f"未找到文件: {regions_land_path}")
    if not landuse_dir.exists():
        raise FileNotFoundError(f"未找到目录: {landuse_dir}")

    points_df = pd.read_csv(points_csv)
    required_cols = {"sc_point_gid", "class"}
    missing = required_cols - set(points_df.columns)
    if missing:
        raise ValueError(f"can_gid_cell_points.csv 缺少字段: {sorted(missing)}")

    land_points = points_df[points_df["class"].astype(str).str.lower().eq("land")].copy()

    regions = ensure_geo_df(regions_land_path)
    if "sc_point_gid" not in regions.columns:
        raise ValueError("can_gid_regions_land.geojson 缺少字段: sc_point_gid")

    regions = regions[["sc_point_gid", "geometry"]].copy()
    regions["sc_point_gid"] = regions["sc_point_gid"].astype(int)
    regions = regions.dissolve(by="sc_point_gid", as_index=False)
    regions_metric = regions.to_crs(METRIC_CRS)

    all_landuse_files = sorted(landuse_dir.glob("*.geojson"))
    if not all_landuse_files:
        raise FileNotFoundError(f"{landuse_dir} 下没有 .geojson 文件")

    aboriginal = landuse_dir / "aboriginal_lands.geojson"
    protected = landuse_dir / "protected_conserved_area.geojson"
    metro = landuse_dir / "metropolitan_areas_agglomerations.geojson"
    water = landuse_dir / "waterbody.geojson"

    slope_candidates = [
        landuse_dir / "slope_inclusion.geojson",
        landuse_dir / "can3d30_slope_ge10.geojson",
    ]
    slope = next((p for p in slope_candidates if p.exists()), None)
    if slope is None:
        raise FileNotFoundError("未找到坡度图层，期望 slope_inclusion.geojson 或 can3d30_slope_ge10.geojson")

    print("loading target layers...")
    protected_targets = load_target_parts_metric([aboriginal, protected])
    landuse_targets = load_target_parts_metric([metro, water])
    slope_targets = load_target_parts_metric([slope])

    print("computing overlap ratios...")
    protected_ratio = overlap_ratio_by_sjoin(regions_metric, protected_targets)
    landuse_ratio = overlap_ratio_by_sjoin(regions_metric, landuse_targets)
    slope_ratio = overlap_ratio_by_sjoin(regions_metric, slope_targets)

    inclusion_df = pd.DataFrame(
        {
            "sc_point_gid": regions_metric["sc_point_gid"].astype(int).to_numpy(),
            "protected_inclusion": (1.0 - protected_ratio).clip(0.0, 1.0).round(6).to_numpy(),
            "landuse_inclusion": (1.0 - landuse_ratio).clip(0.0, 1.0).round(6).to_numpy(),
            "slope_inclusion": (1.0 - slope_ratio).clip(0.0, 1.0).round(6).to_numpy(),
        }
    )

    out_df = land_points.merge(inclusion_df, on="sc_point_gid", how="left")
    out_df["protected_inclusion"] = out_df["protected_inclusion"].fillna(1.0)
    out_df["landuse_inclusion"] = out_df["landuse_inclusion"].fillna(1.0)
    out_df["slope_inclusion"] = out_df["slope_inclusion"].fillna(1.0)

    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"land points: {len(land_points)}")
    print(f"land regions: {len(regions_metric)}")
    print(f"landuse geojson files read: {len(all_landuse_files)}")
    print(f"slope layer used: {slope}")
    print(f"output: {out_csv}")


if __name__ == "__main__":
    main()
