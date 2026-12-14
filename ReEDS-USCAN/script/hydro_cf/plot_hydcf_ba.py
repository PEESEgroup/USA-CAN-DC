from __future__ import annotations

import argparse
import math
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_INPUT = Path("script/hydro_cf/hydcf_ba.h5")
DEFAULT_OUTPUT_DIR = Path("script/hydro_cf/plots")
MONTH_ORDER = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def load_hdf_frame(h5_path: Path) -> pd.DataFrame:
    with h5py.File(h5_path, "r") as handle:
        columns = [item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in handle["columns"][:]]
        index_names = [
            item.decode("utf-8") if isinstance(item, bytes) else str(item) for item in handle["index_names"][:]
        ]
        index_arrays = []
        for key in ("index_0", "index_1", "index_2"):
            values = []
            for item in handle[key][:]:
                values.append(item.decode("utf-8") if isinstance(item, bytes) else item)
            index_arrays.append(values)

        frame = pd.DataFrame(
            handle["data"][:],
            columns=columns,
            index=pd.MultiIndex.from_arrays(index_arrays, names=index_names),
        )

    frame = frame.rename_axis(index={"t": "year", "*i": "tech", "month": "month"}).reset_index()
    frame["year"] = frame["year"].astype(int)
    frame["month"] = pd.Categorical(frame["month"], categories=MONTH_ORDER, ordered=True)
    frame = frame.sort_values(["tech", "year", "month"]).reset_index(drop=True)
    return frame


def target_columns(frame: pd.DataFrame, start: int = 130, end: int = 156) -> tuple[list[str], list[str]]:
    wanted = [f"p{i}" for i in range(start, end + 1)]
    present = [column for column in wanted if column in frame.columns]
    missing = [column for column in wanted if column not in frame.columns]
    if not present:
        raise ValueError(f"No target columns found in range {wanted[0]}-{wanted[-1]}")
    return present, missing


def plot_heatmaps(frame: pd.DataFrame, columns: list[str], output_dir: Path, tech: str) -> None:
    ncols = 4
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.0 * nrows), dpi=150)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, column in enumerate(columns):
        ax = axes_flat[idx]
        pivot = frame.pivot(index="year", columns="month", values=column)
        pivot = pivot.reindex(columns=MONTH_ORDER)
        image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_title(column)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(year) for year in pivot.index], fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    for idx in range(len(columns), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"{tech}: p130-p156 heatmaps", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{tech}_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def plot_monthly_lines(frame: pd.DataFrame, columns: list[str], output_dir: Path, tech: str) -> None:
    ncols = 4
    nrows = math.ceil(len(columns) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.0 * nrows), dpi=150, sharex=True)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx, column in enumerate(columns):
        ax = axes_flat[idx]
        for year, group in frame.groupby("year", sort=True):
            group = group.sort_values("month")
            ax.plot(group["month"].astype(str), group[column], linewidth=1.0, alpha=0.7, label=str(year))
        ax.set_title(column)
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(True, alpha=0.25)

    for idx in range(len(columns), len(axes_flat)):
        axes_flat[idx].axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(7, len(labels)), fontsize=7, frameon=False)

    fig.suptitle(f"{tech}: p130-p156 monthly lines by year", fontsize=14)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{tech}_monthly_lines.png", bbox_inches="tight")
    plt.close(fig)


def plot_hydcf(h5_path: Path, output_dir: Path, tech_filter: list[str] | None = None) -> None:
    frame = load_hdf_frame(h5_path)
    columns, missing = target_columns(frame)

    if missing:
        print(f"Missing columns in source file: {', '.join(missing)}")

    techs = sorted(frame["tech"].unique())
    if tech_filter:
        techs = [tech for tech in techs if tech in tech_filter]
        unknown = sorted(set(tech_filter) - set(frame["tech"].unique()))
        if unknown:
            print(f"Ignoring unknown tech values: {', '.join(unknown)}")

    if not techs:
        raise ValueError("No tech values selected for plotting.")

    for tech in techs:
        tech_frame = frame[frame["tech"] == tech].copy()
        tech_dir = output_dir / tech
        plot_heatmaps(tech_frame, columns, tech_dir, tech)
        plot_monthly_lines(tech_frame, columns, tech_dir, tech)
        print(f"Saved plots for {tech}: {tech_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot p130-p156 data from hydcf_ba.h5.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path to hydcf_ba.h5.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory to save plots.")
    parser.add_argument(
        "--tech",
        nargs="+",
        default=None,
        help="Optional tech values to plot, for example: hydED hydND",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    input_path = args.input if args.input.is_absolute() else repo_root / args.input
    output_dir = args.output_dir if args.output_dir.is_absolute() else repo_root / args.output_dir

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    plot_hydcf(input_path, output_dir, args.tech)


if __name__ == "__main__":
    main()
