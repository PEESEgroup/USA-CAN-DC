"""Plot wind and photovoltaic capacity factors for Canada's ten provinces.

The maps use geographic longitude/latitude coordinates so meridians and
parallels are straight. Values are clipped strictly to the ten provincial
polygons (AB, BC, MB, NB, NL, NS, ON, PE, QC, and SK).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import Normalize
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PROVINCES_PATH = REPO_ROOT / "result_plot" / "GIS-data" / "canada_provinces.geojson"
WIND_PATH = HERE / "CAN_capacity-factor_IEC2.tif"
PV_PATH = REPO_ROOT / "script" / "can-pv-cf" / "PVOUT.tif"
OUTPUT_DIR = HERE / "output"
TARGET_CRS = "EPSG:4326"
RESOLUTION_DEGREES = 0.075
PNG_DPI = 300
# Match the width and colorbar typography used in the AIDC country composite.
FIGURE_WIDTH_IN = 2161 / PNG_DPI
COLORBAR_LABEL_FONTSIZE = 7.5
COLORBAR_TICK_FONTSIZE = 7.0
GRATICULE_COLOR = "#6F6F6F"
GRATICULE_LINEWIDTH = 0.35
GRATICULE_FONTSIZE = 6.5


def province_grid() -> tuple[gpd.GeoDataFrame, rasterio.Affine, int, int]:
    """Load the province boundary and build a common longitude/latitude grid."""
    provinces = gpd.read_file(PROVINCES_PATH).to_crs(TARGET_CRS)
    minx, miny, maxx, maxy = provinces.total_bounds
    padding = 0.5
    minx, miny, maxx, maxy = minx - padding, miny - padding, maxx + padding, maxy + padding
    width = int(np.ceil((maxx - minx) / RESOLUTION_DEGREES))
    height = int(np.ceil((maxy - miny) / RESOLUTION_DEGREES))
    transform = from_origin(minx, maxy, RESOLUTION_DEGREES, RESOLUTION_DEGREES)
    return provinces, transform, width, height


def read_and_clip(
    path: Path,
    provinces: gpd.GeoDataFrame,
    transform: rasterio.Affine,
    width: int,
    height: int,
    *,
    scale: float = 1.0,
) -> np.ma.MaskedArray:
    """Reproject a source raster then mask every location outside the provinces."""
    if not path.exists():
        raise FileNotFoundError(f"Missing capacity-factor raster: {path}")

    destination = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.open(path) as source:
        reproject(
            source=rasterio.band(source, 1),
            destination=destination,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )

    inside_provinces = geometry_mask(
        provinces.geometry,
        out_shape=destination.shape,
        transform=transform,
        invert=True,
    )
    destination *= scale
    return np.ma.masked_invalid(np.where(inside_provinces, destination, np.nan))


def _coordinate_ticks(lower: float, upper: float, step: float) -> np.ndarray:
    """Return evenly spaced geographic-coordinate ticks within a map extent."""
    return np.arange(np.ceil(lower / step) * step, upper + step * 0.01, step)


def add_graticule(ax: plt.Axes, provinces: gpd.GeoDataFrame) -> None:
    """Add straight longitude/latitude grid lines and degree labels."""
    geographic_bounds = provinces.to_crs("EPSG:4326").total_bounds
    minlon, minlat, maxlon, maxlat = geographic_bounds
    longitudes = _coordinate_ticks(minlon, maxlon, step=10)
    latitudes = _coordinate_ticks(minlat, maxlat, step=5)
    transformer = Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)

    # In EPSG:4326, meridians and parallels map directly to vertical and
    # horizontal lines, respectively.
    latitude_samples = np.linspace(minlat - 2, maxlat + 2, 300)
    longitude_samples = np.linspace(minlon - 2, maxlon + 2, 300)
    for longitude in longitudes:
        x, y = transformer.transform(np.full_like(latitude_samples, longitude), latitude_samples)
        ax.plot(x, y, color=GRATICULE_COLOR, linewidth=GRATICULE_LINEWIDTH, alpha=0.55, zorder=0)
    for latitude in latitudes:
        x, y = transformer.transform(longitude_samples, np.full_like(longitude_samples, latitude))
        ax.plot(x, y, color=GRATICULE_COLOR, linewidth=GRATICULE_LINEWIDTH, alpha=0.55, zorder=0)

    # The secondary axes keep labels legible while the grid itself remains in
    # the map's projected coordinate system.
    x_reference, _ = transformer.transform(longitudes, np.full_like(longitudes, minlat))
    _, y_reference = transformer.transform(np.full_like(latitudes, minlon), latitudes)
    ax.set_xticks(x_reference)
    ax.set_yticks(y_reference)
    ax.set_xticklabels([f"{abs(longitude):.0f}°W" for longitude in longitudes])
    ax.set_yticklabels([f"{latitude:.0f}°N" for latitude in latitudes])
    ax.tick_params(axis="both", labelsize=GRATICULE_FONTSIZE, length=2.5, width=0.35, color=GRATICULE_COLOR)
    ax.set_axisbelow(True)


def draw_map(
    values: np.ma.MaskedArray,
    provinces: gpd.GeoDataFrame,
    transform: rasterio.Affine,
    *,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    output_stem: str,
    cmap: str,
) -> None:
    """Render a publication-ready provincial map in PNG and editable SVG."""
    west, south, east, north = rasterio.transform.array_bounds(values.shape[0], values.shape[1], transform)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_IN, 4.5))
    fig.subplots_adjust(left=0.065, right=0.88, top=0.99, bottom=0.075)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    image = ax.imshow(
        values,
        extent=(west, east, south, north),
        origin="upper",
        cmap=cmap,
        norm=Normalize(vmin=vmin, vmax=vmax),
        interpolation="nearest",
        zorder=1,
    )
    provinces.boundary.plot(ax=ax, color="#4A4A4A", linewidth=0.55, zorder=2)
    add_graticule(ax, provinces)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.012, shrink=0.60)
    colorbar.set_label(colorbar_label, fontsize=COLORBAR_LABEL_FONTSIZE)
    colorbar.ax.tick_params(labelsize=COLORBAR_TICK_FONTSIZE)

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{output_stem}.png", dpi=PNG_DPI, transparent=True)
    fig.savefig(OUTPUT_DIR / f"{output_stem}.svg", transparent=True)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42})
    provinces, transform, width, height = province_grid()

    wind_cf = read_and_clip(WIND_PATH, provinces, transform, width, height)
    # Global Solar Atlas PVOUT is average daily kWh per installed kWp.  Dividing
    # by 24 h/day converts it to a dimensionless average capacity factor.
    pv_cf = read_and_clip(PV_PATH, provinces, transform, width, height, scale=1 / 24)

    draw_map(
        wind_cf,
        provinces,
        transform,
        colorbar_label="Wind capacity factor",
        vmin=0.10,
        vmax=0.60,
        output_stem="canada_ten_provinces_wind_capacity_factor",
        cmap="Blues",
    )
    draw_map(
        pv_cf,
        provinces,
        transform,
        colorbar_label="Solar capacity factor",
        vmin=0.08,
        vmax=0.22,
        output_stem="canada_ten_provinces_pv_capacity_factor",
        cmap="YlOrRd",
    )
    print(f"Maps written to: {OUTPUT_DIR}")
    print(f"Wind CF range: {wind_cf.min():.3f}–{wind_cf.max():.3f}")
    print(f"PV CF range: {pv_cf.min():.3f}–{pv_cf.max():.3f}")


if __name__ == "__main__":
    main()
