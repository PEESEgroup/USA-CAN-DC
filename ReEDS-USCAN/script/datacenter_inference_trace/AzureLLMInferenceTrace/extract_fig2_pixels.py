"""Extract Figure 2 curves directly from the rendered paper page.

The coordinates below calibrate the Fig. 2 plot rectangle in the supplied
200-dpi page rendering. Red and neutral-grey pixels are traced separately.
The x-axis is converted to 168 one-hour positions; because the printed curve
is sampled every four hours, intervening hourly values are linear readings of
the plotted line, not additional measurements.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
PAGE_IMAGE = ROOT / "paper_page-04.png"
OUTPUT = ROOT / "output"

# Pixel calibration of the inner axes box: x=0 h / 168 h and y=0 / 1 TPS.
X_LEFT, X_RIGHT = 952, 1527
Y_TOP, Y_BOTTOM = 567, 724
HOURS = np.arange(168)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def trace_curve(mask: np.ndarray, trace_bottom: int = Y_BOTTOM) -> tuple[np.ndarray, np.ndarray]:
    """Trace a colored line using the median detected y pixel per x column."""
    x_values, y_values = [], []
    for x in range(X_LEFT, X_RIGHT + 1):
        rows = np.flatnonzero(mask[Y_TOP:trace_bottom + 1, x]) + Y_TOP
        if len(rows):
            x_values.append(x)
            y_values.append(float(np.median(rows)))
    if len(x_values) < 100:
        raise RuntimeError("Too few curve pixels found; check image calibration or color thresholds.")
    return np.asarray(x_values), np.asarray(y_values)


def trace_dark_curve(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trace the black Conversation line with a continuity-constrained path."""
    # The published curve is black at its centre, while its anti-aliased edge
    # is grey. This deliberately excludes the light dotted grid.
    r, g, b = (rgb[:, :, i] for i in range(3))
    dark_neutral = (r < 105) & (np.abs(r - g) < 8) & (np.abs(g - b) < 8)
    ymin, ymax = 575, 707  # omit the black plot frame and x-axis labels
    ys = np.arange(ymin, ymax + 1)
    xs = np.arange(X_LEFT, X_RIGHT + 1)
    cost = np.full((len(xs), len(ys)), np.inf)
    parent = np.zeros((len(xs), len(ys)), dtype=np.int16)
    cost[0] = np.where(dark_neutral[ys, xs[0]], 0.0, 2.8)
    for i, x in enumerate(xs[1:], start=1):
        previous = cost[i - 1]
        for j, y in enumerate(ys):
            transition = previous + 0.10 * np.abs(ys - y)
            parent[i, j] = int(np.argmin(transition))
            emission = 0.0 if dark_neutral[y, x] else 2.8
            cost[i, j] = transition[parent[i, j]] + emission
    path = np.empty(len(xs), dtype=float)
    j = int(np.argmin(cost[-1]))
    for i in range(len(xs) - 1, -1, -1):
        path[i] = ys[j]
        if i:
            j = int(parent[i, j])
    return xs, path


def pixel_to_series(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_hour = X_LEFT + HOURS * (X_RIGHT - X_LEFT) / 168
    y_pixel = np.interp(x_hour, x, y)
    return np.clip((Y_BOTTOM - y_pixel) / (Y_BOTTOM - Y_TOP), 0, 1)


def extract() -> pd.DataFrame:
    rgb = np.asarray(Image.open(PAGE_IMAGE).convert("RGB"), dtype=np.int16)
    r, g, b = (rgb[:, :, i] for i in range(3))
    # Figure 2 Coding is red; neutral grey selects Conversation while avoiding
    # black axes/text and light-grey dotted grid lines.
    red = (r > 100) & (g < 100) & (b < 100) & ((r - g) > 70)
    red_x, red_y = trace_curve(red)
    grey_x, grey_y = trace_dark_curve(rgb)
    return pd.DataFrame({
        "hour": HOURS,
        "coding_normalized_tps": pixel_to_series(red_x, red_y),
        "conversation_normalized_tps": pixel_to_series(grey_x, grey_y),
    })


def plot(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.7, 1.82), constrained_layout=True)
    ax.plot(data["hour"], data["coding_normalized_tps"], color="#ff4b55", linewidth=1.0, label="Coding")
    # Recreate the visible x markers at the paper's four-hour sampling points.
    marker_data = data[data["hour"] % 4 == 0]
    ax.plot(marker_data["hour"], marker_data["coding_normalized_tps"], linestyle="none", marker="x", color="#ff4b55", markersize=4.5, markeredgewidth=0.7)
    ax.plot(data["hour"], data["conversation_normalized_tps"], color="#555555", linewidth=1.0, label="Conversation")
    ax.set_xlim(0, 167)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_yticklabels([f"{x:.2f}" for x in [0, .25, .5, .75, 1]])
    ax.set_ylabel("Normalized TPS")
    ax.set_xlabel("Time [h]")
    ax.set_xticks(np.arange(0, 168, 24))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.grid(axis="both", color="#c8c8c8", linewidth=.55, linestyle=":")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.27), ncol=2, handlelength=2.1, frameon=False)
    for suffix, kwargs in {"png": {"dpi": 600}, "svg": {}, "pdf": {}}.items():
        fig.savefig(OUTPUT / f"DynamoLLM_Fig2_pixel_extracted.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    Image.open(PAGE_IMAGE).crop((X_LEFT - 8, Y_TOP - 8, X_RIGHT + 9, Y_BOTTOM + 9)).save(OUTPUT / "DynamoLLM_Fig2_plot_crop.png")
    data = extract()
    data.to_csv(OUTPUT / "DynamoLLM_Fig2_pixel_extracted_hourly.csv", index=False, float_format="%.6f")
    plot(data)
    print(data.describe().loc[["min", "max", "mean"]].round(4).to_string())


if __name__ == "__main__":
    main()
