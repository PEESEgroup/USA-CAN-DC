from pathlib import Path

import branca.colormap as bcm
import folium
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree


def validate_columns(df: pd.DataFrame, required: set[str], file_label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{file_label} 缺少字段: {sorted(missing)}")


def prepare_source_points(pv_df: pd.DataFrame) -> pd.DataFrame:
    pv_df = pv_df[["lat", "lon", "pv_cf"]].copy()
    pv_df["lat"] = pd.to_numeric(pv_df["lat"], errors="coerce")
    pv_df["lon"] = pd.to_numeric(pv_df["lon"], errors="coerce")
    pv_df["pv_cf"] = pd.to_numeric(pv_df["pv_cf"], errors="coerce")
    pv_df = pv_df.dropna(subset=["lat", "lon", "pv_cf"]).copy()

    # Collapse duplicate coordinates to a single pv_cf value for stable interpolation.
    pv_df = pv_df.groupby(["lat", "lon"], as_index=False)["pv_cf"].mean()
    if pv_df.empty:
        raise ValueError("can_pv_cf.csv 无有效数据")
    return pv_df


def interpolate_land_pv_cf(
    points_df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> tuple[pd.Series, int, int]:
    out = pd.Series(np.nan, index=points_df.index, dtype=float)
    land_mask = points_df["class"].astype(str).str.lower().eq("land")
    if not land_mask.any():
        return out, 0, 0

    land = points_df.loc[land_mask, ["latitude", "longitude"]].copy()
    land["latitude"] = pd.to_numeric(land["latitude"], errors="coerce")
    land["longitude"] = pd.to_numeric(land["longitude"], errors="coerce")

    valid_land_mask = land["latitude"].notna() & land["longitude"].notna()
    valid_land = land.loc[valid_land_mask].copy()
    if valid_land.empty:
        return out, int(land_mask.sum()), 0

    src_xy = source_df[["lat", "lon"]].to_numpy(dtype=float)
    src_val = source_df["pv_cf"].to_numpy(dtype=float)

    interpolator = LinearNDInterpolator(src_xy, src_val)

    qry_xy = valid_land[["latitude", "longitude"]].to_numpy(dtype=float)
    interp_values = interpolator(qry_xy)
    interp_values = np.asarray(interp_values, dtype=float)

    missing_interp = np.isnan(interp_values)
    nearest_count = int(missing_interp.sum())
    if nearest_count > 0:
        tree = cKDTree(src_xy)
        _, nn_idx = tree.query(qry_xy[missing_interp], k=1)
        interp_values[missing_interp] = src_val[nn_idx]

    out.loc[valid_land.index] = interp_values
    return out, int(land_mask.sum()), nearest_count


def draw_html(points_df: pd.DataFrame, html_path: Path) -> None:
    land = points_df[points_df["class"].astype(str).str.lower().eq("land")].copy()
    land = land.dropna(subset=["latitude", "longitude", "pv_cf"]).copy()
    if land.empty:
        raise ValueError("无可绘制的 land 点（缺少有效 latitude/longitude/pv_cf）")

    vmin = float(land["pv_cf"].min())
    vmax = float(land["pv_cf"].max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-6

    m = folium.Map(location=[56.0, -96.0], zoom_start=4, tiles="CartoDB positron")

    colormap = bcm.LinearColormap(
        colors=["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
        vmin=vmin,
        vmax=vmax,
        caption="pv_cf",
    )
    colormap.add_to(m)

    for row in land.itertuples(index=False):
        val = float(row.pv_cf)
        folium.CircleMarker(
            location=[float(row.latitude), float(row.longitude)],
            radius=2,
            weight=0,
            fill=True,
            fill_opacity=0.85,
            fill_color=colormap(val),
            tooltip=f"gid={row.sc_point_gid}, pv_cf={val:.6f}",
        ).add_to(m)

    m.save(str(html_path))


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    points_path = project_root / "can_gid_cell_points.csv"
    pv_path = project_root / "can_pv_cf.csv"
    out_html = Path(__file__).resolve().with_name("gid_cell_points_pv_cf_map.html")

    if not points_path.exists():
        raise FileNotFoundError(f"未找到文件: {points_path}")
    if not pv_path.exists():
        raise FileNotFoundError(f"未找到文件: {pv_path}")

    points_df = pd.read_csv(points_path)
    pv_df = pd.read_csv(pv_path)

    validate_columns(points_df, {"sc_point_gid", "latitude", "longitude", "class"}, "can_gid_cell_points.csv")
    validate_columns(pv_df, {"lat", "lon", "pv_cf"}, "can_pv_cf.csv")

    source_df = prepare_source_points(pv_df)
    interp_series, land_count, nearest_count = interpolate_land_pv_cf(points_df, source_df)

    if "pv_cf" not in points_df.columns:
        points_df["pv_cf"] = np.nan
    points_df.loc[interp_series.dropna().index, "pv_cf"] = interp_series.dropna()

    points_df.to_csv(points_path, index=False, encoding="utf-8-sig")
    draw_html(points_df, out_html)

    assigned = int(points_df[points_df["class"].astype(str).str.lower().eq("land")]["pv_cf"].notna().sum())
    print(f"land points: {land_count}")
    print(f"assigned pv_cf: {assigned}")
    print(f"nearest fallback count: {nearest_count}")
    print(f"updated csv: {points_path}")
    print(f"html map: {out_html}")


if __name__ == "__main__":
    main()
