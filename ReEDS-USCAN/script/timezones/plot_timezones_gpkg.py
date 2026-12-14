from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pyogrio


DEFAULT_INPUT = Path("inputs/shapefiles/timezones.gpkg")
DEFAULT_OUTPUT = Path("script/timezones/timezones_map.png")


def _pick_layer(gpkg_path: Path, layer: str | None) -> str:
    if layer:
        return layer
    layers = pyogrio.list_layers(gpkg_path)
    if len(layers) == 0:
        raise ValueError(f"No layers found in {gpkg_path}")
    return str(layers[0][0])


def plot_timezones(
    gpkg_path: Path,
    output_png: Path,
    layer: str | None = None,
    show: bool = False,
    annotate: bool = True,
) -> None:
    selected_layer = _pick_layer(gpkg_path, layer)
    gdf = gpd.read_file(gpkg_path, layer=selected_layer)

    required_cols = {"zone", "utc"}
    if not required_cols.issubset(gdf.columns):
        missing = required_cols - set(gdf.columns)
        raise ValueError(f"Missing required columns in {gpkg_path}: {sorted(missing)}")

    gdf = gdf.to_crs(4326)
    gdf = gdf.sort_values("zone").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, 8), dpi=150)
    gdf.plot(
        column="zone",
        categorical=True,
        legend=True,
        linewidth=0.4,
        edgecolor="black",
        alpha=0.9,
        cmap="tab20",
        ax=ax,
        legend_kwds={"title": "Timezone", "loc": "lower left"},
    )

    if annotate:
        reps = gdf.representative_point()
        for (_, row), point in zip(gdf.iterrows(), reps):
            ax.text(
                point.x,
                point.y,
                f"{row['zone']}\nUTC{row['utc']}",
                fontsize=7,
                ha="center",
                va="center",
                color="black",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.6, "pad": 1.0},
            )

    ax.set_title("Time Zones from inputs/shapefiles/timezones.gpkg", fontsize=13)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linewidth=0.2, color="#aaaaaa", alpha=0.6)
    ax.set_aspect("equal")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_png, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print(f"Layer: {selected_layer}")
    print(f"Saved: {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize timezones.gpkg as a colored map.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input GPKG path.")
    parser.add_argument("--layer", type=str, default=None, help="Layer name in GPKG.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path.")
    parser.add_argument("--show", action="store_true", help="Display map window after plotting.")
    parser.add_argument(
        "--no-annotate",
        action="store_true",
        help="Disable zone/UTC text annotations.",
    )
    args = parser.parse_args()

    plot_timezones(
        gpkg_path=args.input,
        output_png=args.output,
        layer=args.layer,
        show=args.show,
        annotate=not args.no_annotate,
    )


if __name__ == "__main__":
    main()
