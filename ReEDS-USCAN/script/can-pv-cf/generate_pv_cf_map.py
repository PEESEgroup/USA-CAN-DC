from __future__ import annotations

import argparse
from pathlib import Path

import folium
import h5py
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Color points by the cf column in supplycurve_upv-reference.csv, "
            "join latitude/longitude from interconnection_land.h5, and export an HTML map."
        )
    )
    parser.add_argument(
        "--csv",
        default="supplycurve_upv-reference.csv",
        help="CSV file containing sc_point_gid and cf columns.",
    )
    parser.add_argument(
        "--h5",
        default="interconnection_land.h5",
        help="HDF5 file containing sc_point_gid, latitude, and longitude datasets under /data.",
    )
    parser.add_argument(
        "--html",
        default="pv_cf_map.html",
        help="Output HTML map path.",
    )
    parser.add_argument(
        "--merged-csv",
        default="pv_cf_points.csv",
        help="Optional merged CSV output path.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional cap on plotted points for quicker testing.",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=3.0,
        help="Circle marker radius.",
    )
    return parser.parse_args()


def load_cf_table(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=["sc_point_gid", "cf"])
    df = df.dropna(subset=["sc_point_gid", "cf"]).copy()
    df["sc_point_gid"] = df["sc_point_gid"].astype(np.int64)
    df["cf"] = df["cf"].astype(np.float64)
    return df


def load_coordinates(h5_path: Path) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as handle:
        root = handle["data"]
        df = pd.DataFrame(
            {
                "sc_point_gid": root["sc_point_gid"][:].astype(np.int64),
                "latitude": root["latitude"][:].astype(np.float64),
                "longitude": root["longitude"][:].astype(np.float64),
            }
        )

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["latitude", "longitude"])
    return df


def build_plot_table(cf_df: pd.DataFrame, coord_df: pd.DataFrame, max_points: int | None) -> tuple[pd.DataFrame, int]:
    merged = cf_df.merge(coord_df, on="sc_point_gid", how="left")
    missing_count = int(merged["latitude"].isna().sum())
    merged = merged.dropna(subset=["latitude", "longitude"]).copy()
    merged = merged.sort_values("cf", ascending=False).reset_index(drop=True)

    if max_points is not None:
        merged = merged.head(max_points).copy()

    return merged, missing_count


def build_map(df: pd.DataFrame, html_path: Path, radius: float) -> None:
    center_lat = float(df["latitude"].mean())
    center_lon = float(df["longitude"].mean())
    cf_min = float(df["cf"].min())
    cf_max = float(df["cf"].max())

    colormap = LinearColormap(
        colors=["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
        vmin=cf_min,
        vmax=cf_max,
        caption="Capacity Factor (cf)",
    )

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles="CartoDB positron")

    for row in df.itertuples(index=False):
        color = colormap(row.cf)
        popup_html = (
            f"sc_point_gid: {row.sc_point_gid}<br>"
            f"lat/lon: {row.latitude:.4f}, {row.longitude:.4f}<br>"
            f"cf: {row.cf:.4f}"
        )
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=radius,
            weight=0.3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(fmap)

    colormap.add_to(fmap)
    fmap.save(html_path)


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv)
    h5_path = Path(args.h5)
    html_path = Path(args.html)
    merged_csv_path = Path(args.merged_csv)

    cf_df = load_cf_table(csv_path)
    coord_df = load_coordinates(h5_path)
    plot_df, missing_count = build_plot_table(cf_df, coord_df, args.max_points)

    if plot_df.empty:
        raise ValueError("No points could be plotted after joining cf values with HDF5 coordinates.")

    plot_df.to_csv(merged_csv_path, index=False)
    build_map(plot_df, html_path, args.radius)

    print(f"Input CSV rows: {len(cf_df)}")
    print(f"Matched rows plotted: {len(plot_df)}")
    print(f"Rows missing coordinates in HDF5: {missing_count}")
    print(f"CF range: {plot_df['cf'].min():.6f} to {plot_df['cf'].max():.6f}")
    print(f"Merged CSV saved to: {merged_csv_path.resolve()}")
    print(f"HTML map saved to: {html_path.resolve()}")


if __name__ == "__main__":
    main()
