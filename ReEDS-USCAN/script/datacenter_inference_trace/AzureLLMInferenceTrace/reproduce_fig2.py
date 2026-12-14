"""Reproduce DynamoLLM (HPCA 2025) Figure 2 from the Azure trace CSVs.

The paper defines load as tokens per second (TPS), normalized independently
to the weekly peak of each workload.  Each request contributes its prompt and
generated tokens. The traces are aggregated in four-hour windows and
normalized independently to each workload's weekly peak.
"""

from __future__ import annotations

from pathlib import Path
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
CHUNK_ROWS = 1_000_000
BIN_HOURS = 4
TRACES = {
    "Coding": (ROOT / "AzureLLMInferenceTrace_code_1week.csv", "#ff4b55", "x"),
    "Conversation": (ROOT / "AzureLLMInferenceTrace_conv_1week.csv", "#555555", None),
}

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


def aggregate_trace(path: Path) -> pd.DataFrame:
    """Return four-hour TPS from a large CSV without loading it all at once."""
    parts: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=["TIMESTAMP", "ContextTokens", "GeneratedTokens"], chunksize=CHUNK_ROWS):
        # Parsing tens of millions of full, sub-second timestamps dominates
        # runtime.  An hourly key retains all information required for this
        # figure; it is converted to timestamps only after aggregation.
        hour = chunk["TIMESTAMP"].str.slice(0, 13)
        tokens = chunk["ContextTokens"] + chunk["GeneratedTokens"]
        parts.append(pd.DataFrame({"hour": hour, "tokens": tokens}).groupby("hour", as_index=False).sum())

    hourly = pd.concat(parts, ignore_index=True).groupby("hour", as_index=False)["tokens"].sum()
    hourly["window"] = pd.to_datetime(hourly.pop("hour"), format="%Y-%m-%d %H", utc=True).dt.floor(f"{BIN_HOURS}h")
    totals = hourly.groupby("window", as_index=False)["tokens"].sum().sort_values("window")
    totals["tps"] = totals["tokens"] / (BIN_HOURS * 60 * 60)
    totals["normalized_tps"] = totals["tps"] / totals["tps"].max()
    totals["elapsed_hours"] = (totals["window"] - totals["window"].iloc[0]).dt.total_seconds() / 3600
    return totals


def plot(series: dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(5.7, 1.82), constrained_layout=True)
    for name, (_, color, marker) in TRACES.items():
        data = series[name]
        ax.plot(
            data["elapsed_hours"], data["normalized_tps"],
            color=color, linewidth=1.0, marker=marker, markersize=4.5,
            markeredgewidth=0.7, label=name,
        )

    ax.set_xlim(0, 167)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels([f"{x:.2f}" for x in [0, 0.25, 0.50, 0.75, 1.00]])
    ax.set_ylabel("Normalized TPS")
    ax.set_xlabel("Time [h]")
    ax.set_xticks(np.arange(0, 168, 24))
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.grid(axis="both", color="#c8c8c8", linewidth=0.55, linestyle=":")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.27), ncol=2, handlelength=2.1, frameon=False)

    OUTPUT.mkdir(exist_ok=True)
    for suffix, kwargs in {
        "png": {"dpi": 600}, "svg": {}, "pdf": {}, "tiff": {"dpi": 600},
    }.items():
        fig.savefig(OUTPUT / f"DynamoLLM_Fig2_reproduced.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    series = {name: aggregate_trace(path) for name, (path, _, _) in TRACES.items()}
    plot(series)
    statistics = {
        name: {
            "peak_tps": float(data["tps"].max()),
            "mean_tps": float(data["tps"].mean()),
            "minimum_tps": float(data["tps"].min()),
            "peak_to_mean": float(data["tps"].max() / data["tps"].mean()),
            "peak_to_minimum": float(data["tps"].max() / data["tps"].min()),
            "windows": int(len(data)),
        }
        for name, data in series.items()
    }
    pd.concat([data.assign(workload=name) for name, data in series.items()]).to_csv(OUTPUT / "DynamoLLM_Fig2_source_data.csv", index=False)
    (OUTPUT / "DynamoLLM_Fig2_statistics.json").write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
