#!/usr/bin/env python3
"""Regenerate the scenario-dependent figures from the current pipeline results.

Run after scripts/run_pipeline.py. Overwrites the PNGs that depict low/mid/high
scenario capacity or the Canada ratio path -- i.e. everything whose content
changes when the underlying GPU demand scenario mapping changes. Source-material
crops (digitized literature figures) are left untouched.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Fixed categorical color order (validated palette, slots 1-3): never reassigned per-chart.
COLOR = {"low": "#2a78d6", "mid": "#eb6834", "high": "#1baf7a"}
LABEL_CN = {"low": "低情景", "mid": "中情景", "high": "高情景"}

plt.rcParams.update({
    "font.family": "Microsoft YaHei" if any("YaHei" in f.name for f in matplotlib.font_manager.fontManager.ttflist) else "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8a86",
    "axes.grid": True,
    "grid.color": "#e5e4df",
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})

SCENARIO_BAND_ALPHA = 0.25
# Scenario-band colors specified for the two countries. Curve colors are their
# lower-lightness counterparts, preserving hue while maintaining contrast.
COUNTRY_BAND_COLORS = {"United States": "#80ACD5", "Canada": "#EF97A2"}
COUNTRY_COLORS = {"United States": "#536F8A", "Canada": "#9B6269"}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def line_chart(years, series: dict[str, list[float]], title: str, ylabel: str, dest: Path, note: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for sid in ("low", "mid", "high"):
        ax.plot(years, series[sid], color=COLOR[sid], linewidth=2, marker="o", markersize=4, label=LABEL_CN[sid])
    ax.axvline(2030, color="#c3c2b7", linewidth=1, linestyle="--")
    ymax = max(max(v) for v in series.values())
    ax.text(2030, ymax * 0.98, " 2022–2030自下而上 | 2031–2035自上而下 ", fontsize=7, color="#8a8a86",
            ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
    ax.set_title(title, fontsize=12, color="#0b0b0b", loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color="#52514e")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(2))
    ax.tick_params(labelsize=8, colors="#52514e")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    if note:
        fig.text(0.01, -0.02, note, fontsize=7, color="#8a8a86", ha="left")
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


def bar_chart(years, series: dict[str, list[float]], title: str, ylabel: str, dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    width = 0.26
    x = range(len(years))
    for i, sid in enumerate(("low", "mid", "high")):
        offsets = [xi + (i - 1) * width for xi in x]
        ax.bar(offsets, series[sid], width=width, color=COLOR[sid], label=LABEL_CN[sid])
    ax.set_xticks(list(x))
    ax.set_xticklabels(years, fontsize=8, color="#52514e")
    ax.set_title(title, fontsize=12, color="#0b0b0b", loc="left")
    ax.set_ylabel(ylabel, fontsize=9, color="#52514e")
    ax.axhline(0, color="#8a8a86", linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


def two_country_scenario_chart(
    years: list[int],
    us_series: dict[str, list[float]],
    canada_series: dict[str, list[float]],
    ylabel: str,
    dest: Path,
) -> None:
    """Plot the three scenarios for the U.S. and Canada in aligned subplots."""
    # Two 3.6 × 3.6 in country panels, matching aidc_capacity_plot.py.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True)
    panel_labels = ("a", "b")
    for ax, country, series, panel_label in zip(
        axes, ("United States", "Canada"), (us_series, canada_series), panel_labels
    ):
        ax.fill_between(
            years,
            series["low"],
            series["high"],
            color=COUNTRY_BAND_COLORS[country],
            alpha=SCENARIO_BAND_ALPHA,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            years,
            series["mid"],
            color=COUNTRY_COLORS[country],
            linewidth=1.8,
            marker="o",
            markersize=3.2,
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=2,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")
        ax.set_title(country, fontfamily="Arial", fontsize=9, color="black", loc="left", pad=6)
        ax.annotate(
            panel_label,
            xy=(-0.18, 1), xycoords="axes fraction",
            xytext=(0, 6), textcoords="offset points",
            fontfamily="Arial", fontsize=7, fontweight="bold",
            color="black", ha="right", va="baseline",
        )
        ax.set_xlabel("Year", fontfamily="Arial", fontsize=9, color="black")
        ax.set_ylabel(ylabel, fontfamily="Arial", fontsize=9, color="black")
        ax.set_xlim(2022, 2035)
        ax.set_xticks(range(2022, 2036, 2))
        ax.set_box_aspect(1)
        ax.margins(x=0)
        ax.tick_params(direction="out", length=3, width=0.8, labelsize=8, colors="black")
        for tick_label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            tick_label.set_fontfamily("Arial")
        ax.grid(False)
        ax.legend(
            handles=[
                Patch(facecolor=COUNTRY_BAND_COLORS[country], alpha=SCENARIO_BAND_ALPHA, edgecolor="none",
                      label="Low–high range"),
                Line2D([], [], color=COUNTRY_COLORS[country], linewidth=1.8, label="Mid projection"),
            ],
            frameon=False,
            prop={"family": "Arial", "size": 8},
            loc="upper left",
            handlelength=2.0,
        )
        ax.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(dest, dpi=600, bbox_inches="tight")
    fig.savefig(dest.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    combined = read_csv(RESULTS / "us_canada_capacity_2022_2035.csv")
    net_addition = read_csv(RESULTS / "us_canada_capacity_net_addition_2022_2035.csv")
    canada_ratio_early = read_csv(RESULTS / "stage3_capacity_scenarios" / "canada_ratio_path.csv")
    canada_ratio_late_rows = read_csv(RESULTS / "stage4_topdown_2031_2035" / "canada_capacity_2030_2035.csv")
    annual_new = read_csv(RESULTS / "stage4_topdown_2031_2035" / "annual_new_capacity_2022_2035.csv")

    years = [int(r["year"]) for r in combined]

    us_stock = {sid: [float(r[f"us_{sid}_year_end_rated_it_capacity_gw"]) for r in combined] for sid in ("low", "mid", "high")}
    ca_stock = {sid: [float(r[f"canada_{sid}_year_end_rated_it_capacity_gw"]) for r in combined] for sid in ("low", "mid", "high")}
    us_net = {sid: [float(r[f"us_{sid}_net_addition_rated_it_capacity_gw"]) for r in net_addition] for sid in ("low", "mid", "high")}
    ca_net = {sid: [float(r[f"canada_{sid}_net_addition_rated_it_capacity_gw"]) for r in net_addition] for sid in ("low", "mid", "high")}

    # Primary end-to-end outputs paired with the two consolidated CSV tables.
    two_country_scenario_chart(
        years, us_stock, ca_stock, "Accumulative AI-server capacity (GW)",
        RESULTS / "us_canada_stock_2022_2035.png",
    )
    two_country_scenario_chart(
        years, us_net, ca_net, "GW/year",
        RESULTS / "us_canada_net_addition_2022_2035.png",
    )

    line_chart(years, us_stock, "美国低/中/高情景年末在役额定IT容量（2022–2035）", "GW-IT",
               FIGURES / "stage3_us_it_capacity_scenarios.png")
    line_chart(years, ca_stock, "加拿大低/中/高情景年末在役额定IT容量（对角组合情景，2022–2035）", "GW-IT",
               FIGURES / "stage3_canada_capacity_scenarios.png",
               note="加拿大/美国比例锚点年份为2035年；2024年前按2024年基准比例（1/56）回溯")
    line_chart(years, us_stock, "美国低/中/高情景年末在役额定IT容量：2026–2035细节", "GW-IT",
               FIGURES / "stage4_us_capacity_2026_2035.png")

    ca_late_years = sorted({int(r["year"]) for r in canada_ratio_late_rows})
    ca_late = {sid: [] for sid in ("low", "mid", "high")}
    for y in ca_late_years:
        for sid in ("low", "mid", "high"):
            match = [r for r in canada_ratio_late_rows if r["scenario_id"] == sid and int(r["year"]) == y][0]
            ca_late[sid].append(float(match["canada_active_rated_it_capacity_gw"]))
    line_chart(ca_late_years, ca_late, "加拿大低/中/高情景在役额定IT容量：2030–2035细节", "GW-IT",
               FIGURES / "stage4_canada_capacity_2030_2035.png")

    ratio_by_year_sid: dict[tuple[int, str], float] = {}
    for r in canada_ratio_early:
        ratio_by_year_sid[(int(r["year"]), r["ratio_scenario"])] = float(r["ratio_percent"])
    for r in canada_ratio_late_rows:
        ratio_by_year_sid[(int(r["year"]), r["scenario_id"])] = float(r["project_canada_us_ratio"]) * 100.0
    ratio_years = sorted({y for y, _ in ratio_by_year_sid})
    ratio_pct = {sid: [ratio_by_year_sid[(y, sid)] for y in ratio_years] for sid in ("low", "mid", "high")}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for sid in ("low", "mid", "high"):
        ax.plot(ratio_years, ratio_pct[sid], color=COLOR[sid], linewidth=2, marker="o", markersize=4, label=LABEL_CN[sid])
    ax.set_title("加拿大/美国容量相对比例路径（端点归一化Logistic；2024年1/56 → 2035年8%/10%/12%）", fontsize=11, color="#0b0b0b", loc="left")
    ax.set_ylabel("比例（%）", fontsize=9, color="#52514e")
    ax.tick_params(labelsize=8, colors="#52514e")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "stage3_canada_ratio_path.png", bbox_inches="tight")
    plt.close(fig)

    an_years = sorted({int(r["year"]) for r in annual_new})
    an_series = {sid: [] for sid in ("low", "mid", "high")}
    for y in an_years:
        for sid in ("low", "mid", "high"):
            match = [r for r in annual_new if r["scenario_id"] == sid and int(r["year"]) == y][0]
            an_series[sid].append(float(match["new_rated_it_capacity_gw"]))
    line_chart(an_years, an_series, "年度新投运（毛增量）额定IT容量：2022–2030自下而上 / 2031–2035扩散函数外推", "GW/年",
               FIGURES / "stage4_annual_new_capacity_2022_2035.png")

    bar_chart(years, us_net, "美国年度净增量额定IT容量（本年存量−上年存量，含退役影响）", "GW/年",
              FIGURES / "stage_us_net_addition_2022_2035.png")

    bar_chart(years, ca_net, "加拿大年度净增量额定IT容量（本年存量−上年存量，含退役影响）", "GW/年",
              FIGURES / "stage_canada_net_addition_2022_2035.png")

    print("Scenario figures written to", FIGURES)
    print("Consolidated U.S./Canada stock and net-addition figures written to", RESULTS)


if __name__ == "__main__":
    main()
