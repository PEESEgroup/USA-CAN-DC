"""Plot the hourly sum of the two pixel-extracted Fig. 2 series."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
INPUT = OUTPUT / "DynamoLLM_Fig2_pixel_extracted_hourly.csv"
UTC_OFFSET_HOURS = -6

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


def main() -> None:
    data = pd.read_csv(INPUT)
    expected = {"hour", "coding_normalized_tps", "conversation_normalized_tps"}
    if len(data) != 168 or not expected.issubset(data.columns):
        raise ValueError("Expected the 168-hour pixel-extracted Fig. 2 CSV.")

    data["combined_normalized_tps"] = data["coding_normalized_tps"] + data["conversation_normalized_tps"]
    # Convert the weekly UTC-aligned sequence to UTC-6 local time.  For
    # example, the original hour 14 is displayed at local Monday 08:00.
    value_columns = ["coding_normalized_tps", "conversation_normalized_tps", "combined_normalized_tps"]
    data[value_columns] = data[value_columns].iloc[np.roll(np.arange(len(data)), UTC_OFFSET_HOURS)].to_numpy()
    data["hour"] = np.arange(len(data))
    data["local_utc_offset_hours"] = UTC_OFFSET_HOURS
    data.to_csv(OUTPUT / "DynamoLLM_Fig2_combined_hourly.csv", index=False, float_format="%.6f")

    fig, ax = plt.subplots(figsize=(6.4, 2.15), constrained_layout=True)
    ax.bar(
        data["hour"], data["conversation_normalized_tps"], width=0.92,
        color="#6b7280", edgecolor="none", label="Conversation",
    )
    ax.bar(
        data["hour"], data["coding_normalized_tps"], width=0.92,
        bottom=data["conversation_normalized_tps"], color="#ff5a5f",
        edgecolor="none", label="Coding",
    )
    ax.set_xlim(-0.5, 167.5)
    ax.set_ylim(0, data["combined_normalized_tps"].max() * 1.08)
    ax.set_ylabel("Sum of normalized TPS")
    ax.set_xlabel("Time [h]")
    ax.set_xticks(np.arange(0, 168, 24))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.55, linestyle=":")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2, frameon=False)

    for suffix, kwargs in {"png": {"dpi": 600}, "svg": {}, "pdf": {}, "tiff": {"dpi": 600}}.items():
        fig.savefig(OUTPUT / f"DynamoLLM_Fig2_combined_hourly_bars.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
