"""
Extract Canadian provincial electricity generation and GHG emissions for
2022 and 2024 from a ReEDS-USCAN model run, and compare against the
published ECCC/StatCan data assembled by download_canada_electricity_data.py.

Run from the project root (canadian_system_verify/):

    python scripts/extract_model_results.py [--case PATH]

Model region ('r') granularity for Canada in this run is sub-provincial for
some provinces (e.g. BC_N/BC_S, ON_E/ON_GTA/ON_N, QC_N/QC_S,
NL_LBR/NL_NFL); these are summed to the province level below.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
PUBLISHED_CSV = DATA_PROCESSED / "canada_provincial_electricity_2022_2024.csv"

DEFAULT_CASE = Path(r"D:\ReEDS-USCAN\runs_save\v0810_G0-T0-S0-M0\v0810_G0-T0-S0-M0")

TARGET_YEARS = [2022, 2024]

# Map ReEDS model region ('r') to the 10 Canadian provinces. Several
# provinces are split into multiple model regions in this run.
SUBREGION_TO_PROVINCE = {
    "AB": "Alberta",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NS": "Nova Scotia",
    "PE": "Prince Edward Island",
    "SK": "Saskatchewan",
    "BC_N": "British Columbia",
    "BC_S": "British Columbia",
    "NL_LBR": "Newfoundland and Labrador",
    "NL_NFL": "Newfoundland and Labrador",
    "ON_E": "Ontario",
    "ON_GTA": "Ontario",
    "ON_N": "Ontario",
    "QC_N": "Quebec",
    "QC_S": "Quebec",
}
PROVINCE_CODE = {
    "Newfoundland and Labrador": "NL",
    "Prince Edward Island": "PE",
    "Nova Scotia": "NS",
    "New Brunswick": "NB",
    "Quebec": "QC",
    "Ontario": "ON",
    "Manitoba": "MB",
    "Saskatchewan": "SK",
    "Alberta": "AB",
    "British Columbia": "BC",
}


def log(msg: str) -> None:
    print(f"[extract_model_results] {msg}")


def load_model_generation(case_dir: Path) -> pd.DataFrame:
    path = case_dir / "outputs" / "gen_ann.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing model output: {path}")
    df = pd.read_csv(path)
    df = df[df["t"].isin(TARGET_YEARS)]
    df["province"] = df["r"].map(SUBREGION_TO_PROVINCE)
    df = df.dropna(subset=["province"])
    grp = df.groupby(["province", "t"], as_index=False)["Value"].sum()
    grp["model_generation_GWh"] = grp["Value"] / 1000.0  # MWh -> GWh
    return grp[["province", "t", "model_generation_GWh"]].rename(columns={"t": "year"})


def load_model_emissions(case_dir: Path) -> pd.DataFrame:
    """Direct (process/combustion) CO2e emissions by region, matching ECCC's
    facility-level (NAICS 22111) accounting boundary -- i.e. excluding
    upstream fuel-cycle emissions."""
    path = case_dir / "outputs" / "emit_r.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing model output: {path}")
    df = pd.read_csv(path)
    df = df[
        (df["t"].isin(TARGET_YEARS))
        & (df["eall"] == "CO2e")
        & (df["etype"] == "process")
    ]
    df["province"] = df["r"].map(SUBREGION_TO_PROVINCE)
    df = df.dropna(subset=["province"])
    grp = df.groupby(["province", "t"], as_index=False)["Value"].sum()
    grp["model_GHG_emissions_ktCO2e"] = grp["Value"] / 1000.0  # tonnes -> kt
    return grp[["province", "t", "model_GHG_emissions_ktCO2e"]].rename(columns={"t": "year"})


def build_model_frame(case_dir: Path) -> pd.DataFrame:
    provinces = sorted(set(SUBREGION_TO_PROVINCE.values()))
    index = pd.MultiIndex.from_product([provinces, TARGET_YEARS], names=["province", "year"])
    base = pd.DataFrame(index=index).reset_index()

    gen = load_model_generation(case_dir)
    emit = load_model_emissions(case_dir)

    out = base.merge(gen, on=["province", "year"], how="left")
    out = out.merge(emit, on=["province", "year"], how="left")
    # Absence of an emissions row means the model reported (near-)zero
    # process CO2e for that region/year (sparse output format), not missing data.
    out["model_GHG_emissions_ktCO2e"] = out["model_GHG_emissions_ktCO2e"].fillna(0.0)
    if out["model_generation_GWh"].isna().any():
        missing = out[out["model_generation_GWh"].isna()]
        raise RuntimeError(f"Missing model generation for:\n{missing}")

    out["model_generation_intensity_gCO2e_per_kWh"] = (
        out["model_GHG_emissions_ktCO2e"] * 1000.0 / out["model_generation_GWh"]
    )
    out["province_code"] = out["province"].map(PROVINCE_CODE)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    args = parser.parse_args()

    if not PUBLISHED_CSV.exists():
        raise FileNotFoundError(
            f"Published dataset not found at {PUBLISHED_CSV}. "
            "Run scripts/download_canada_electricity_data.py first."
        )
    published = pd.read_csv(PUBLISHED_CSV)

    log(f"Reading model case: {args.case}")
    model = build_model_frame(args.case)

    merged = published.merge(
        model[
            [
                "province",
                "year",
                "model_generation_GWh",
                "model_GHG_emissions_ktCO2e",
                "model_generation_intensity_gCO2e_per_kWh",
            ]
        ],
        on=["province", "year"],
        how="left",
    )

    merged["generation_abs_diff_GWh"] = (
        merged["model_generation_GWh"] - merged["electricity_generation_GWh"]
    )
    merged["generation_pct_diff"] = (
        merged["generation_abs_diff_GWh"] / merged["electricity_generation_GWh"] * 100.0
    )
    merged["emissions_abs_diff_ktCO2e"] = (
        merged["model_GHG_emissions_ktCO2e"] - merged["electricity_GHG_emissions_ktCO2e"]
    )
    merged["emissions_pct_diff"] = (
        merged["emissions_abs_diff_ktCO2e"] / merged["electricity_GHG_emissions_ktCO2e"] * 100.0
    )
    merged["intensity_abs_diff_gCO2e_per_kWh"] = (
        merged["model_generation_intensity_gCO2e_per_kWh"]
        - merged["generation_intensity_gCO2e_per_kWh"]
    )
    merged["intensity_pct_diff"] = (
        merged["intensity_abs_diff_gCO2e_per_kWh"]
        / merged["generation_intensity_gCO2e_per_kWh"]
        * 100.0
    )

    out_cols = [
        "province",
        "province_code",
        "year",
        "electricity_generation_GWh",
        "model_generation_GWh",
        "generation_abs_diff_GWh",
        "generation_pct_diff",
        "electricity_GHG_emissions_ktCO2e",
        "model_GHG_emissions_ktCO2e",
        "emissions_abs_diff_ktCO2e",
        "emissions_pct_diff",
        "generation_intensity_gCO2e_per_kWh",
        "model_generation_intensity_gCO2e_per_kWh",
        "intensity_abs_diff_gCO2e_per_kWh",
        "intensity_pct_diff",
    ]
    merged = merged[out_cols].sort_values(["province", "year"]).reset_index(drop=True)

    out_path = DATA_PROCESSED / "canada_provincial_model_vs_published_2022_2024.csv"
    merged.to_csv(out_path, index=False)
    log(f"Wrote {out_path} ({len(merged)} rows)")

    pd.set_option("display.width", 200)
    print("\n=== Model vs. published comparison ===")
    print(merged.to_string(index=False))


if __name__ == "__main__":
    main()
