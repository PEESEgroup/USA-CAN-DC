from pathlib import Path

import geopandas as gpd
import pandas as pd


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


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    points_csv = project_root / "can_gid_cell_points.csv"
    ba_path = find_geojson_path(project_root, "can_ba.geojson")
    offshore_path = find_geojson_path(project_root, "can_offshore.geojson")

    if not points_csv.exists():
        raise FileNotFoundError(f"未找到文件: {points_csv}")

    points_df = pd.read_csv(points_csv)
    required_cols = {"latitude", "longitude"}
    missing = required_cols - set(points_df.columns)
    if missing:
        raise ValueError(f"can_gid_cell_points.csv 缺少字段: {sorted(missing)}")

    points_gdf = gpd.GeoDataFrame(
        points_df.copy(),
        geometry=gpd.points_from_xy(points_df["longitude"], points_df["latitude"]),
        crs="EPSG:4326",
    )

    ba_gdf = to_epsg4326(gpd.read_file(ba_path))
    offshore_gdf = to_epsg4326(gpd.read_file(offshore_path))

    points_df["class"] = ""

    ba_hits = gpd.sjoin(
        points_gdf[["geometry"]],
        ba_gdf[["geometry"]],
        how="inner",
        predicate="intersects",
    )
    points_df.loc[ba_hits.index.unique(), "class"] = "land"

    offshore_hits = gpd.sjoin(
        points_gdf[["geometry"]],
        offshore_gdf[["geometry"]],
        how="inner",
        predicate="intersects",
    )
    # 如果有重叠，offshore 作为更具体范围覆盖 land。
    points_df.loc[offshore_hits.index.unique(), "class"] = "offshore"

    points_df.to_csv(points_csv, index=False, encoding="utf-8-sig")

    print(f"updated file: {points_csv}")
    print(f"land points: {(points_df['class'] == 'land').sum()}")
    print(f"offshore points: {(points_df['class'] == 'offshore').sum()}")
    print(f"unclassified points: {(points_df['class'] == '').sum()}")


if __name__ == "__main__":
    main()
