from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
import numpy as np

from generate_state_server_capacity import (
    build_server_power,
    build_state_capacity,
    load_inputs,
    validate_inputs,
)


DEFAULT_OUTPUT_FILE = "mid_case_2030_server_power_map.png"
DEFAULT_SCENARIO = "mid-case"
DEFAULT_YEAR = 2030
STATE_CODE_MAP = {
    "pei": "PE",
    "nfi": "NL",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the AI server power distribution map for a given scenario and year."
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the input CSV files.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FILE,
        help="Output image file name.",
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help="Scenario to plot.",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=DEFAULT_YEAR,
        help="Year to plot.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output image if it already exists.",
    )
    return parser.parse_args()


def load_state_geometries(repo_root: Path) -> gpd.GeoDataFrame:
    shp_path = repo_root / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
    if not shp_path.exists():
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    gdf = gpd.read_file(shp_path)
    gdf["country"] = gdf["country"].astype(str).str.lower()
    gdf = gdf.loc[gdf["country"].isin(["usa", "can"])].copy()
    gdf["region"] = gdf["st"].astype(str).str.lower().map(STATE_CODE_MAP).fillna(gdf["st"].astype(str))
    gdf["region"] = gdf["region"].astype(str).str.upper()
    gdf = gdf[["country", "region", "geometry"]]
    gdf = gdf.dissolve(by=["country", "region"], as_index=False)
    return gdf


def plot_server_power_map(
    *,
    workdir: Path,
    output_path: Path,
    scenario: str,
    year: int,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Map output already exists: {output_path}")

    repo_root = workdir.parent.parent.resolve()
    inputs = load_inputs(workdir)
    validate_inputs(inputs)
    state_capacity = build_state_capacity(inputs)
    power = build_server_power(state_capacity, inputs["pue"])
    power_target = power.loc[(power["scenario"] == scenario) & (power["year"] == year)].copy()
    if power_target.empty:
        raise ValueError(f"No data found for scenario='{scenario}' and year={year}.")

    geometry = load_state_geometries(repo_root)
    plot_data = geometry.merge(power_target, on="region", how="left", validate="one_to_one")
    plot_data["server_power_gw"] = plot_data["server_power_gw"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(15, 8))
    zero_power = plot_data.loc[np.isclose(plot_data["server_power_gw"], 0.0)].copy()
    positive_power = plot_data.loc[plot_data["server_power_gw"] > 0.0].copy()

    if not zero_power.empty:
        zero_power.plot(
            color="#e6e6e6",
            linewidth=0.35,
            edgecolor="#4a4a4a",
            ax=ax,
        )

    if not positive_power.empty:
        max_power = float(positive_power["server_power_gw"].max())
        colorbar_max = int(np.ceil(max_power))
        color_norm = colors.PowerNorm(gamma=0.5, vmin=0.0, vmax=float(colorbar_max))
        colorbar_ticks = np.arange(0, colorbar_max + 1, 1, dtype=float)
        positive_power.plot(
            column="server_power_gw",
            cmap="YlOrRd",
            linewidth=0.35,
            edgecolor="#4a4a4a",
            legend=False,
            ax=ax,
            norm=color_norm,
        )
        colorbar_norm = colors.Normalize(vmin=0.0, vmax=float(colorbar_max))
        colorbar_sm = ScalarMappable(norm=colorbar_norm, cmap="YlOrRd")
        colorbar_sm.set_array([])
        cbar = fig.colorbar(colorbar_sm, ax=ax, shrink=0.7)
        cbar.set_label("AI server power (GW)")
        cbar.set_ticks(colorbar_ticks)
        cbar.set_ticklabels([str(int(tick)) for tick in colorbar_ticks])

    ax.set_title(f"AI Server Power Distribution in {year} ({scenario})")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    args = parse_args()
    workdir = args.workdir.resolve()
    output_path = workdir / args.output
    plot_server_power_map(
        workdir=workdir,
        output_path=output_path,
        scenario=args.scenario,
        year=args.year,
        overwrite=args.overwrite,
    )
    print(f"Wrote {output_path.name}.")


if __name__ == "__main__":
    run()
