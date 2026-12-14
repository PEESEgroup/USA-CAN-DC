"""Plot the three Canadian offshore-wind study areas on one map."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path(__file__).resolve().parent
REGIONS_FILE = BASE_DIR / "can_offshore.geojson"
PROVINCES_FILE = ROOT / "result_plot" / "GIS-data" / "canada_provinces.geojson"
OUTPUT_FILE = BASE_DIR / "canada_offshore_wind_three_regions.png"

REGION_INFO = {
    "oNL": "#3b7ddd",
    "oNS": "#e68613",
    "oQC": "#8a63b8",
}


def coordinate_ticks(lower: float, upper: float, step: float) -> np.ndarray:
    """Return evenly spaced longitude or latitude tick values."""
    return np.arange(np.ceil(lower / step) * step, upper + step * 0.01, step)


def add_graticule(ax, bounds) -> None:
    """Add straight longitude/latitude grid lines and degree labels."""
    minx, miny, maxx, maxy = bounds
    longitudes = coordinate_ticks(minx, maxx, step=5)
    latitudes = coordinate_ticks(miny, maxy, step=2)
    for longitude in longitudes:
        ax.axvline(longitude, color="#6f6f6f", linewidth=0.4, alpha=0.55, zorder=0)
    for latitude in latitudes:
        ax.axhline(latitude, color="#6f6f6f", linewidth=0.4, alpha=0.55, zorder=0)
    ax.set_xticks(longitudes)
    ax.set_yticks(latitudes)
    ax.set_xticklabels([f"{abs(longitude):.0f}°W" for longitude in longitudes])
    ax.set_yticklabels([f"{latitude:.0f}°N" for latitude in latitudes])
    ax.tick_params(axis="both", labelsize=12, length=3, width=0.5, color="#555555")


def main():
    # EPSG:4326 keeps meridians vertical and parallels horizontal.
    regions = gpd.read_file(REGIONS_FILE).to_crs("EPSG:4326")
    provinces = gpd.read_file(PROVINCES_FILE).to_crs("EPSG:4326")
    regions = regions.loc[regions["ba"].isin(REGION_INFO)].copy()
    if set(regions["ba"]) != set(REGION_INFO):
        raise ValueError("can_offshore.geojson must contain oNL, oNS, and oQC")

    fig, ax = plt.subplots(figsize=(10.5, 8.1), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#dcecf5")

    # A regional basemap gives the offshore polygons geographic context.
    provinces.plot(ax=ax, color="#ece9e2", edgecolor="#aaa69d", linewidth=0.55, zorder=1)
    for region, color in REGION_INFO.items():
        area = regions.loc[regions["ba"] == region]
        area.plot(ax=ax, color=color, edgecolor="#303030", linewidth=0.85, alpha=0.62, zorder=3)
        point = area.geometry.union_all().representative_point()
        ax.text(
            point.x,
            point.y,
            region,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="#202020",
            zorder=5,
        )

    xmin, ymin, xmax, ymax = regions.total_bounds
    pad_x = (xmax - xmin) * 0.10
    pad_y = (ymax - ymin) * 0.13
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect(1 / np.cos(np.deg2rad((ymin + ymax) / 2)))
    add_graticule(ax, regions.total_bounds)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
