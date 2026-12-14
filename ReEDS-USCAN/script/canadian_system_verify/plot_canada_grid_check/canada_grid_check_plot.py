"""
Plot the 2x2 composite comparing published (ECCC), Statistics Canada, and
ReEDS-USCAN model results for the 10 Canadian provinces, 2022 and 2024:

    a  Electricity generation, 2022      b  Electricity generation, 2024
    c  Generation carbon intensity, 2022 d  Generation carbon intensity, 2024

Generation panels (a/b) show three bars per province -- Published (ECCC),
StatCan (Table 25-10-0021-01), Model (ReEDS-USCAN) -- since StatCan provides
an independent generation cross-check. Intensity panels (c/d) show two bars
-- Published, Model -- since StatCan does not publish an official
carbon-intensity figure.

Reads data/{generation,intensity}_{2022,2024}.csv (written by
canada_grid_check_process.py). Writes:

    canada_grid_check_composite.png / .pdf   -- the 2x2 composite
    canada_grid_check_<metric>_<year>.png / .pdf  -- matching standalone panels

into this folder / pdf/, following result_plot/README.md's plotting
standard (180 mm composite width, Arial, 7 pt, transparent backgrounds,
vector PDF, bold 7 pt lower-case panel letters top-left).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = TASK_DIR / "data"
PDF_DIR = TASK_DIR / "pdf"

FIGURE_WIDTH_MM = 180.0
FONT_SIZE_PT = 7.0

PUBLISHED_COLOR = "#80acd5"  # blue
STATCAN_COLOR = "#9dcb8e"    # green
MODEL_COLOR = "#ef97a2"      # red
GRID_COLOR = "#DDDDDD"

SERIES = [
    {"key": "published", "color": PUBLISHED_COLOR, "label": "ECCC"},
    {"key": "statcan", "color": STATCAN_COLOR, "label": "StatCan"},
    {"key": "model", "color": MODEL_COLOR, "label": "ReEDS-USCAN-PC"},
]

PROVINCE_ORDER = ["NL", "PE", "NS", "NB", "QC", "ON", "MB", "SK", "AB", "BC"]

PANELS = [
    {"letter": "a", "metric": "generation", "year": 2022},
    {"letter": "b", "metric": "generation", "year": 2024},
    {"letter": "c", "metric": "intensity", "year": 2022},
    {"letter": "d", "metric": "intensity", "year": 2024},
]

METRIC_TITLE = {
    "generation": "Electricity generation",
    "intensity": "Generation carbon intensity",
}
METRIC_YLABEL = {
    "generation": "Electricity generation (TWh)",
    "intensity": r"Generation intensity (g CO2e kWh$^{-1}$)",
}
# data/generation_*.csv values are in GWh (source units); convert to TWh at plot time.
METRIC_UNIT_SCALE = {
    "generation": 1.0 / 1000.0,
    "intensity": 1.0,
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": FONT_SIZE_PT,
            "axes.labelsize": FONT_SIZE_PT,
            "axes.titlesize": FONT_SIZE_PT,
            "xtick.labelsize": FONT_SIZE_PT,
            "ytick.labelsize": FONT_SIZE_PT,
            "legend.fontsize": FONT_SIZE_PT,
            "axes.linewidth": 0.75,
            "axes.unicode_minus": False,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "figure.facecolor": "none",
            "savefig.facecolor": "none",
        }
    )


def load_panel_data(metric: str, year: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{metric}_{year}.csv")
    df["province_code"] = pd.Categorical(df["province_code"], categories=PROVINCE_ORDER, ordered=True)
    return df.sort_values("province_code").reset_index(drop=True)


def draw_panel(ax: plt.Axes, metric: str, year: int, letter: str, show_legend: bool) -> None:
    df = load_panel_data(metric, year)
    scale = METRIC_UNIT_SCALE[metric]
    x = range(len(df))
    series = [s for s in SERIES if s["key"] in df.columns]
    n = len(series)
    bar_width = 0.36 if n == 2 else 0.26
    offsets = [(i - (n - 1) / 2) * bar_width for i in range(n)]

    for s, offset in zip(series, offsets):
        ax.bar(
            [i + offset for i in x], df[s["key"]] * scale, width=bar_width,
            color=s["color"], edgecolor="none", label=s["label"], zorder=3,
        )

    ax.set_xticks(list(x))
    ax.set_xticklabels(df["province_code"].tolist())
    ax.set_xlim(-0.65, len(df) - 0.35)
    ax.set_ylabel(METRIC_YLABEL[metric])
    ax.set_title(f"{METRIC_TITLE[metric]}, {year}", loc="left", fontweight="bold")

    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    ax.tick_params(axis="both", width=0.75, length=2.5)
    ax.axhline(0, color="#666666", linewidth=0.6, zorder=2)

    ax.text(
        -0.14, 1.06, letter, transform=ax.transAxes,
        fontsize=FONT_SIZE_PT, fontweight="bold", va="bottom", ha="left",
    )

    if show_legend:
        ax.legend(frameon=False, loc="upper left", handlelength=1.2, handleheight=0.9, borderaxespad=0.2)


def plot_composite() -> None:
    configure_matplotlib()
    fig_width_in = FIGURE_WIDTH_MM / 25.4
    fig_height_in = 100.0 / 25.4

    fig, axes = plt.subplots(2, 2, figsize=(fig_width_in, fig_height_in))
    fig.patch.set_alpha(0)

    for panel, ax in zip(PANELS, axes.flat):
        ax.set_facecolor("none")
        draw_panel(ax, panel["metric"], panel["year"], panel["letter"], show_legend=(panel["letter"] == "a"))

    fig.tight_layout(pad=0.6, w_pad=1.4, h_pad=1.2)

    fig.savefig(TASK_DIR / "canada_grid_check_composite.png", dpi=300, transparent=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_DIR / "canada_grid_check_composite.pdf", format="pdf", transparent=True)
    plt.close(fig)


def plot_single_panels() -> None:
    configure_matplotlib()
    panel_width_in = (FIGURE_WIDTH_MM / 2) / 25.4
    panel_height_in = 52.0 / 25.4

    for panel in PANELS:
        fig, ax = plt.subplots(figsize=(panel_width_in, panel_height_in))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        draw_panel(ax, panel["metric"], panel["year"], panel["letter"], show_legend=True)
        fig.tight_layout(pad=0.5)

        stem = f"canada_grid_check_{panel['metric']}_{panel['year']}"
        fig.savefig(TASK_DIR / f"{stem}.png", dpi=300, transparent=True)
        fig.savefig(PDF_DIR / f"{stem}.pdf", format="pdf", transparent=True)
        plt.close(fig)


def main() -> None:
    missing = [
        DATA_DIR / f"{panel['metric']}_{panel['year']}.csv" for panel in PANELS
        if not (DATA_DIR / f"{panel['metric']}_{panel['year']}.csv").exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing panel data: {missing}. Run canada_grid_check_process.py first.")

    plot_composite()
    plot_single_panels()
    print(f"Wrote: {TASK_DIR / 'canada_grid_check_composite.png'}")
    print(f"Wrote: {PDF_DIR / 'canada_grid_check_composite.pdf'}")
    for panel in PANELS:
        stem = f"canada_grid_check_{panel['metric']}_{panel['year']}"
        print(f"Wrote: {TASK_DIR / stem}.png")


if __name__ == "__main__":
    main()
