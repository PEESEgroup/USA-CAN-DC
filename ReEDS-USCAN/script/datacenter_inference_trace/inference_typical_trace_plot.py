"""Plot stacked hourly inference demand for weekday and weekend typical days."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PDF_DIR = ROOT / "pdf"
DAY_TYPES = ("weekday", "weekend")
DISPLAY_NAMES = {"weekday": "Workday trace", "weekend": "Weekend trace"}
COMPONENTS = ("conversation", "coding")
COLORS = {"conversation": "#4C78A8", "coding": "#F2A541"}
LABELS = {"conversation": "Conversation", "coding": "Coding"}

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read_data(day_type: str) -> pd.DataFrame:
    """Load one validated, plot-ready day-type trace."""
    path = DATA_DIR / f"inference_typical_trace_{day_type}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Plot data not found: {path}. Run the process script first.")
    data = pd.read_csv(path).sort_values("hour")
    required = {"day_type", "hour", "conversation", "coding", "combined"}
    if not required.issubset(data.columns):
        raise ValueError(f"{path.name} does not contain the required columns.")
    if data["hour"].tolist() != list(range(24)):
        raise ValueError(f"{path.name} must contain one row for each hour from 0 to 23.")
    return data


def draw_panel(ax: plt.Axes, data: pd.DataFrame, panel_label: str, day_type: str, ymax: float) -> None:
    """Draw a zero-gap stacked-bar panel."""
    hours = data["hour"].to_numpy()
    bottom = np.zeros(len(data))
    for component in COMPONENTS:
        ax.bar(
            hours,
            data[component],
            bottom=bottom,
            width=1.0,
            align="edge",
            color=COLORS[component],
            edgecolor="none",
            label=LABELS[component],
        )
        bottom += data[component].to_numpy()

    ax.set_xlim(0, 24)
    ax.set_ylim(0, ymax)
    ax.set_xticks(np.arange(0, 25, 3))
    ax.set_xlabel("Hour")
    ax.set_title(DISPLAY_NAMES[day_type], loc="left", pad=4)
    ax.text(
        -0.14,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=7,
        va="bottom",
    )
    ax.tick_params(direction="out", length=3, width=0.8, pad=2)


def save_figure(fig: plt.Figure, output_stem: Path) -> None:
    """Save transparent PNG and editable vector PDF outputs."""
    PDF_DIR.mkdir(exist_ok=True)
    fig.savefig(ROOT / f"{output_stem.name}.png", dpi=600, transparent=True, bbox_inches="tight")
    fig.savefig(PDF_DIR / f"{output_stem.name}.pdf", transparent=True, bbox_inches="tight")


def make_combined_figure(data_by_day: dict[str, pd.DataFrame], ymax: float) -> None:
    """Create the required two-panel figure at the 180 mm composite width."""
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 2.45), sharey=True, layout="constrained")
    fig.patch.set_alpha(0)
    for ax, (panel_label, day_type) in zip(axes, zip(("a", "b"), DAY_TYPES)):
        ax.patch.set_alpha(0)
        draw_panel(ax, data_by_day[day_type], panel_label, day_type, ymax)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper right", ncol=1)
    axes[0].set_ylabel("Normalized inference demand")
    save_figure(fig, ROOT / "inference_typical_trace")
    plt.close(fig)


def make_single_panel(data: pd.DataFrame, day_type: str, ymax: float) -> None:
    """Create a standalone panel matching its counterpart in the combined figure."""
    fig, ax = plt.subplots(figsize=((180 / 25.4 - 0.35) / 2, 2.45), layout="constrained")
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    draw_panel(ax, data, "", day_type, ymax)
    ax.set_ylabel("Normalized inference demand")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper right", ncol=1)
    save_figure(fig, ROOT / f"inference_typical_trace_{day_type}")
    plt.close(fig)


def main() -> None:
    data_by_day = {day_type: read_data(day_type) for day_type in DAY_TYPES}
    ymax = float(np.ceil(max(data["combined"].max() for data in data_by_day.values()) / 0.01) * 0.01)
    make_combined_figure(data_by_day, 2.0)
    for day_type, data in data_by_day.items():
        make_single_panel(data, day_type, ymax)


if __name__ == "__main__":
    main()
