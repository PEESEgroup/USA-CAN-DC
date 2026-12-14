#!/usr/bin/env python3
"""Filter NRCan low-head hydro sites to Canada's ten provinces and plot them.

Run ``download_data.py`` first to create ``data/low_head_hydro_all.geojson``.
The map uses Natural Earth's 1:50m provincial boundaries, which Cartopy will
download automatically the first time it is run.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DATA_DIR = HERE / "data"
INPUT_FILE = DATA_DIR / "low_head_hydro_all.geojson"
FILTERED_FILE = DATA_DIR / "low_head_hydro_ten_provinces_off_grid_undeveloped.geojson"
# PDF keeps province boundaries, points, grid lines, legends, and labels as
# individual vector objects for editing or lossless scaling.
OUTPUT_FILE = HERE / "canada_ten_provinces_low_head_hydro.pdf"
PROVINCES_PATH = REPO_ROOT / "result_plot" / "GIS-data" / "canada_provinces.geojson"
TARGET_CRS = "EPSG:4326"
MAP_PADDING_DEGREES = 0.5
GRATICULE_COLOR = "#6F6F6F"
GRATICULE_LINEWIDTH = 0.35
GRATICULE_FONTSIZE = 6.5

# The ten Canadian provinces; Yukon, Northwest Territories, and Nunavut are
# intentionally excluded.
TEN_PROVINCES = {"AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE", "QC", "SK"}
# NRCan's source layer labels Newfoundland and Labrador with the legacy code
# ``NF``; it is normalized to the current postal code ``NL`` in the output.
SOURCE_REGION_CODES = TEN_PROVINCES | {"NF"}

# ``TotalInstCap`` is supplied by NRCan in kW; convert it to MW for the map.
CAPACITY_FIELD = "TotalInstCap"
CAPACITY_UNIT = "MW"
BUBBLE_MIN_AREA = 5.0
BUBBLE_AREA_PER_CAPACITY = 3.0
EXISTING_DAM_COLOR = "#338EC1"
NO_DAM_COLOR = "#54A24B"
# Match the native 2,161-pixel width and 7-point legend typography used by
# result_plot/5-AIDC-siting/final_plot/AIDC_siting_country_composite.png.
PNG_DPI = 300
FIGURE_WIDTH_PX = 2161
FIGURE_HEIGHT_PX = 1350
LEGEND_FONTSIZE = 7.0


def bubble_area(capacity: float) -> float:
    """Return a marker area (points squared), proportional to source capacity."""
    return BUBBLE_MIN_AREA + BUBBLE_AREA_PER_CAPACITY * max(capacity, 0.0)


def coordinate_ticks(lower: float, upper: float, step: float) -> np.ndarray:
    """Return evenly spaced longitude or latitude values within the map extent."""
    return np.arange(np.ceil(lower / step) * step, upper + step * 0.01, step)


def add_graticule(ax: plt.Axes, bounds: np.ndarray) -> None:
    """Add straight EPSG:4326 longitude/latitude grid lines and degree labels."""
    min_x, min_y, max_x, max_y = bounds
    longitudes = coordinate_ticks(min_x, max_x, step=10)
    latitudes = coordinate_ticks(min_y, max_y, step=5)
    for longitude in longitudes:
        ax.axvline(longitude, color=GRATICULE_COLOR, linewidth=GRATICULE_LINEWIDTH, alpha=0.55, zorder=0)
    for latitude in latitudes:
        ax.axhline(latitude, color=GRATICULE_COLOR, linewidth=GRATICULE_LINEWIDTH, alpha=0.55, zorder=0)
    ax.set_xticks(longitudes)
    ax.set_yticks(latitudes)
    ax.set_xticklabels([f"{abs(longitude):.0f}°W" for longitude in longitudes])
    ax.set_yticklabels([f"{latitude:.0f}°N" for latitude in latitudes])
    ax.tick_params(axis="both", labelsize=GRATICULE_FONTSIZE, length=2.5, width=0.35, color=GRATICULE_COLOR)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            # Embed TrueType fonts so labels remain editable text in the PDF.
            "pdf.fonttype": 42,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
        }
    )
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. Run download_data.py and its generated "
            "download_low_head_hydro.py downloader first."
        )

    with INPUT_FILE.open(encoding="utf-8") as file:
        hydro = json.load(file)

    sites = []
    for feature in hydro["features"]:
        properties = feature.get("properties", {})
        if properties.get("SiteRegion") not in SOURCE_REGION_CODES:
            continue
        if str(properties.get("GridConnected") or "").strip().lower() == "yes":
            continue
        comment = str(properties.get("SiteComment") or "").lower()
        if "existing site" in comment or "partially developed" in comment:
            continue
        site = {**feature, "properties": {**properties}}
        if site["properties"]["SiteRegion"] == "NF":
            site["properties"]["SiteRegion"] = "NL"
        sites.append(site)
    filtered = {"type": "FeatureCollection", "features": sites}
    with FILTERED_FILE.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(filtered, file, ensure_ascii=False, indent=2)
        file.write("\n")

    # Geographic coordinates keep longitude and latitude lines straight.
    provinces = gpd.read_file(PROVINCES_PATH).to_crs(TARGET_CRS)
    points = gpd.GeoDataFrame.from_features(sites, crs="EPSG:4326").to_crs(TARGET_CRS)
    points = gpd.clip(points, provinces)
    points["capacity_mw"] = pd.to_numeric(
        points[CAPACITY_FIELD].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    ).fillna(0.0) / 1_000
    points["bubble_area"] = points["capacity_mw"].map(bubble_area)
    points["has_dam"] = points["Dam"].fillna("").str.strip().str.lower().eq("yes")

    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_PX / PNG_DPI, FIGURE_HEIGHT_PX / PNG_DPI))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.99, bottom=0.075)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    provinces.plot(ax=ax, color="#F4F1EA", edgecolor="#4A4A4A", linewidth=0.55)
    no_dam_points = points.loc[~points["has_dam"]]
    dam_points = points.loc[points["has_dam"]]
    ax.scatter(
        no_dam_points.geometry.x,
        no_dam_points.geometry.y,
        s=no_dam_points["bubble_area"],
        color=NO_DAM_COLOR,
        edgecolors="white",
        linewidths=0.15,
        alpha=0.72,
        zorder=3,
    )
    ax.scatter(
        dam_points.geometry.x,
        dam_points.geometry.y,
        s=dam_points["bubble_area"],
        color=EXISTING_DAM_COLOR,
        edgecolors="white",
        linewidths=0.15,
        alpha=0.72,
        zorder=3,
    )

    min_x, min_y, max_x, max_y = provinces.total_bounds
    ax.set_xlim(min_x - MAP_PADDING_DEGREES, max_x + MAP_PADDING_DEGREES)
    ax.set_ylim(min_y - MAP_PADDING_DEGREES, max_y + MAP_PADDING_DEGREES)
    ax.set_aspect(1 / np.cos(np.deg2rad((min_y + max_y) / 2)))
    add_graticule(ax, provinces.total_bounds)
    dam_legend = ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=EXISTING_DAM_COLOR, label="Existing dam"),
            Line2D([], [], marker="o", linestyle="", color=NO_DAM_COLOR, label="No dam"),
        ],
        title="Dam status",
        loc="lower left",
        bbox_to_anchor=(0.18, 0.02),
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        title_fontsize=LEGEND_FONTSIZE,
        labelcolor="black",
    )
    ax.add_artist(dam_legend)
    legend_capacities = [1, 10, 100]
    bubble_handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="#808080",
            markeredgecolor="white",
            alpha=0.72,
            markersize=(bubble_area(capacity) ** 0.5),
            label=f"{capacity:g} {CAPACITY_UNIT}",
        )
        for capacity in legend_capacities
    ]
    ax.legend(
        handles=bubble_handles,
        title="Capacity",
        loc="lower left",
        bbox_to_anchor=(0.02, 0.02),
        frameon=False,
        fontsize=LEGEND_FONTSIZE,
        title_fontsize=LEGEND_FONTSIZE,
        labelspacing=1.1,
        labelcolor="black",
    )
    fig.savefig(OUTPUT_FILE, format="pdf", facecolor="white")
    plt.close(fig)
    print(f"Filtered sites: {len(sites):,}")
    print(f"GeoJSON: {FILTERED_FILE}")
    print(f"Map: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
