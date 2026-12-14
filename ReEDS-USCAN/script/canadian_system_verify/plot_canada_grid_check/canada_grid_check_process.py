"""
Prepare per-subplot source data for canada_grid_check_plot.py.

Reads the already-extracted published-vs-model comparison produced by
../scripts/download_canada_electricity_data.py (ECCC/StatCan) and
../scripts/extract_model_results.py (ReEDS-USCAN case v0810_G0-T0-S0-M0),
and reshapes it into one CSV per subplot under data/:

    generation_2022.csv, generation_2024.csv   (published, statcan, model)
    intensity_2022.csv, intensity_2024.csv     (published, model)

StatCan Table 25-10-0021-01 generation is included as a third, independent
series on the generation panels only -- StatCan does not publish an official
carbon-intensity figure, so the intensity panels stay published-vs-model.

A single merged table (all metrics/years) is also written to process/ for
traceability.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TASK_DIR = Path(__file__).resolve().parent
PROJECT_DIR = TASK_DIR.parent
PROCESS_DIR = TASK_DIR / "process"
DATA_DIR = TASK_DIR / "data"

SOURCE_CSV = PROJECT_DIR / "data" / "processed" / "canada_provincial_model_vs_published_2022_2024.csv"
VALIDATION_CSV = PROJECT_DIR / "data" / "processed" / "canada_provincial_electricity_validation_2022_2024.csv"

# Geographic display order (Atlantic -> Central -> Prairies -> West), matching
# the order used in the project's earlier comparison artifact.
PROVINCE_ORDER = ["NL", "PE", "NS", "NB", "QC", "ON", "MB", "SK", "AB", "BC"]

YEARS = [2022, 2024]

METRICS = {
    "generation": {
        "published_col": "electricity_generation_GWh",
        "model_col": "model_generation_GWh",
        "statcan_col": "statcan_generation_GWh",
    },
    "intensity": {
        "published_col": "generation_intensity_gCO2e_per_kWh",
        "model_col": "model_generation_intensity_gCO2e_per_kWh",
        "statcan_col": None,
    },
}


def main() -> None:
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(
            f"Missing {SOURCE_CSV}. Run scripts/download_canada_electricity_data.py "
            "and scripts/extract_model_results.py first."
        )
    if not VALIDATION_CSV.exists():
        raise FileNotFoundError(
            f"Missing {VALIDATION_CSV}. Run scripts/download_canada_electricity_data.py first."
        )
    df = pd.read_csv(SOURCE_CSV)
    statcan = pd.read_csv(VALIDATION_CSV)[["province", "year", "statcan_generation_GWh"]]
    df = df.merge(statcan, on=["province", "year"], how="left", validate="one_to_one")
    if df["statcan_generation_GWh"].isna().any():
        raise RuntimeError("Missing StatCan generation values after merge")

    PROCESS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df["province_order"] = df["province_code"].map({p: i for i, p in enumerate(PROVINCE_ORDER)})
    df = df.sort_values(["province_order", "year"]).drop(columns=["province_order"])
    merged_out = PROCESS_DIR / "canada_grid_check_merged.csv"
    df.to_csv(merged_out, index=False)
    print(f"Wrote {merged_out} ({len(df)} rows)")

    for metric_key, cols in METRICS.items():
        for year in YEARS:
            columns = ["province_code", "province", cols["published_col"], cols["model_col"]]
            rename = {cols["published_col"]: "published", cols["model_col"]: "model"}
            if cols["statcan_col"] is not None:
                columns.append(cols["statcan_col"])
                rename[cols["statcan_col"]] = "statcan"
            sub = df[df["year"] == year][columns].copy()
            sub = sub.rename(columns=rename)
            sub["province_code"] = pd.Categorical(sub["province_code"], categories=PROVINCE_ORDER, ordered=True)
            sub = sub.sort_values("province_code").reset_index(drop=True)
            if len(sub) != len(PROVINCE_ORDER):
                raise RuntimeError(f"{metric_key} {year}: expected {len(PROVINCE_ORDER)} provinces, got {len(sub)}")
            out_path = DATA_DIR / f"{metric_key}_{year}.csv"
            sub.to_csv(out_path, index=False)
            print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
