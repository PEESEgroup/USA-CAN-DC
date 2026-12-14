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
            attrs = []
            for feat in feats:
                geom = feat.get("geometry")
                if geom is None:
                    continue
                geoms.append(shape(geom))
                attrs.append(feat.get("properties", {}))
            gdf = gpd.GeoDataFrame(attrs, geometry=geoms, crs="EPSG:4326")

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


def filter_by_gridcode(gdf: gpd.GeoDataFrame, op: str, value: float) -> gpd.GeoDataFrame:
    if "gridcode" not in gdf.columns:
        raise ValueError("目标图层缺少字段: gridcode")

    out = gdf.copy()
    out["gridcode"] = pd.to_numeric(out["gridcode"], errors="coerce")
    out = out[out["gridcode"].notna()].copy()

    if op == "<=":
        out = out[out["gridcode"] <= value].copy()
    elif op == ">=":
        out = out[out["gridcode"] >= value].copy()
    else:
        raise ValueError(f"不支持的操作符: {op}")

    return out[["geometry"]].copy()


def overlap_ratio_by_sjoin(regions_metric: gpd.GeoDataFrame, targets_metric: gpd.GeoDataFrame) -> pd.Series:
    ratio = pd.Series(0.0, index=regions_metric.index, dtype=float)
    if targets_metric.empty:
        return ratio

    targets_metric = targets_metric.reset_index(drop=True).copy()
    targets_metric["tid"] = targets_metric.index.astype(int)

    joined = gpd.sjoin(
        regions_metric[["geometry"]],
        targets_metric[["tid", "geometry"]],
        how="inner",
        predicate="intersects",
    )
    if joined.empty:
        return ratio

    reg_geom = regions_metric.geometry
    tar_geom = targets_metric.geometry
    pair_area = np.empty(len(joined), dtype=float)

    left_idx = joined.index.to_numpy()
    right_idx = joined["index_right"].to_numpy()
    for i, (li, ri) in enumerate(zip(left_idx, right_idx)):
        a = reg_geom.iloc[li]
        b = tar_geom.iloc[ri]
        try:
            pair_area[i] = a.intersection(b).area
        except Exception:
            pair_area[i] = a.buffer(0).intersection(b.buffer(0)).area

    inter_df = pd.DataFrame({"idx": left_idx, "inter_area": pair_area})
    inter_sum = inter_df.groupby("idx", as_index=True)["inter_area"].sum()

    region_area = regions_metric.geometry.area
    ratio.loc[inter_sum.index] = (inter_sum / region_area.loc[inter_sum.index]).clip(0.0, 1.0)
    return ratio


def clean_metric_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["geometry"] = out.geometry.make_valid()
    out = out[out.geometry.notna() & (~out.geometry.is_empty)].copy()
    return out


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    points_csv = project_root / "can_gid_cell_points.csv"
    offshore_regions_path = project_root / "geojson_gid_cell" / "can_gid_regions_offshore.geojson"

    offshore_dir_candidates = [
        project_root / "geojson_offshore",
        project_root / "geojson_offshoreuse",
    ]
    offshore_dir = next((p for p in offshore_dir_candidates if p.exists()), None)
    if offshore_dir is None:
        raise FileNotFoundError("未找到 geojson_offshore 或 geojson_offshoreuse 目录")

    species_path = offshore_dir / "species_ecological.geojson"
    vessel_path = offshore_dir / "vessel_density.geojson"
    depth_path = offshore_dir / "water_depth.geojson"

    out_csv = project_root / "can_gid_cell_offshore_points.csv"

    points_df = pd.read_csv(points_csv)
    required_cols = {"sc_point_gid", "class"}
    missing = required_cols - set(points_df.columns)
    if missing:
        raise ValueError(f"can_gid_cell_points.csv 缺少字段: {sorted(missing)}")

    offshore_points = points_df[points_df["class"].astype(str).str.lower().eq("offshore")].copy()

    regions = ensure_geo_df(offshore_regions_path)
    if "sc_point_gid" not in regions.columns:
        raise ValueError("can_gid_regions_offshore.geojson 缺少字段: sc_point_gid")

    regions = regions[["sc_point_gid", "geometry"]].copy()
    regions["sc_point_gid"] = regions["sc_point_gid"].astype(int)
    regions = regions.dissolve(by="sc_point_gid", as_index=False)
    regions_metric = regions.to_crs(METRIC_CRS)

    # Read all files in offshore directory (as requested), while using specific layers for calculation.
    all_geojson = sorted(offshore_dir.glob("*.geojson"))
    if not all_geojson:
        raise FileNotFoundError(f"{offshore_dir} 下没有 .geojson 文件")

    species = ensure_geo_df(species_path)
    vessel = ensure_geo_df(vessel_path)
    depth = ensure_geo_df(depth_path)

    species_sel = filter_by_gridcode(species, "<=", 5)
    vessel_sel = filter_by_gridcode(vessel, ">=", 2)
    depth_le1 = filter_by_gridcode(depth, "<=", 1)
    depth_le2 = filter_by_gridcode(depth, "<=", 2)

    regions_metric = clean_metric_gdf(regions_metric)
    species_metric = clean_metric_gdf(species_sel.to_crs(METRIC_CRS))
    vessel_metric = clean_metric_gdf(vessel_sel.to_crs(METRIC_CRS))
    depth_le1_metric = clean_metric_gdf(depth_le1.to_crs(METRIC_CRS))
    depth_le2_metric = clean_metric_gdf(depth_le2.to_crs(METRIC_CRS))

    marine_ratio = overlap_ratio_by_sjoin(regions_metric, species_metric)
    shipping_ratio = overlap_ratio_by_sjoin(regions_metric, vessel_metric)
    depth_ratio = overlap_ratio_by_sjoin(regions_metric, depth_le1_metric)
    depth2_ratio = overlap_ratio_by_sjoin(regions_metric, depth_le2_metric)

    result_df = pd.DataFrame(
        {
            "sc_point_gid": regions_metric["sc_point_gid"].astype(int).to_numpy(),
            "marine_protected_inclusion": (1.0 - marine_ratio).clip(0.0, 1.0).round(6).to_numpy(),
            "shipping_inclusion": (1.0 - shipping_ratio).clip(0.0, 1.0).round(6).to_numpy(),
            "depth_inclusion": (1.0 - depth_ratio).clip(0.0, 1.0).round(6).to_numpy(),
            "technology": np.where(depth2_ratio.to_numpy() > 0.5, "floating", "fixed"),
        }
    )

    out_df = offshore_points.merge(result_df, on="sc_point_gid", how="left")
    out_df["marine_protected_inclusion"] = out_df["marine_protected_inclusion"].fillna(1.0)
    out_df["shipping_inclusion"] = out_df["shipping_inclusion"].fillna(1.0)
    out_df["depth_inclusion"] = out_df["depth_inclusion"].fillna(1.0)
    out_df["technology"] = out_df["technology"].fillna("fixed")

    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print(f"offshore dir used: {offshore_dir}")
    print(f"offshore points: {len(offshore_points)}")
    print(f"offshore regions: {len(regions_metric)}")
    print(f"geojson files read in offshore dir: {len(all_geojson)}")
    print(f"floating count: {(out_df['technology'] == 'floating').sum()}")
    print(f"fixed count: {(out_df['technology'] == 'fixed').sum()}")
    print(f"output: {out_csv}")


if __name__ == "__main__":
    main()
