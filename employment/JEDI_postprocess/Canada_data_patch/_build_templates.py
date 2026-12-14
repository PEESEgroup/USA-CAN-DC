"""One-off helper used to generate the initial Canada_data_patch template CSVs.

Not part of the production pipeline. Computes suggested starting values from:
- inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv (existing Canadian units)
- JEDI_postprocess/LoCaTED/data/energy_system/nameplate_capacity/all_cap_fac_scenarios.csv (US reference)

Re-run only if you want to regenerate the templates from scratch (this will overwrite any
manual edits already made to the patch CSVs).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
EMPLOYMENT_ROOT = Path(__file__).resolve().parents[2]
PATCH_DIR = Path(__file__).resolve().parent
LOCATED_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "LoCaTED"

PROVINCES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
}

ALL_TECHS = [
    "biopower", "coal", "csp", "geothermal", "hydro", "land-based wind",
    "ng-cc", "ng-ct", "offshore wind", "pumped storage", "rooftop pv", "utility pv",
]

# Techs whose value in the US reference table does NOT vary by state (single national
# constant repeated for every state) -- for these the "suggested" Canada value is simply
# that same constant, propagated to every province.
NATIONALLY_UNIFORM_TECHS = {"land-based wind", "offshore wind", "rooftop pv", "utility pv", "pumped storage"}

TECH_RAW_MAP = {
    "hydED": "hydro", "hydEND": "hydro", "wind-ons": "land-based wind", "gas-ct": "ng-ct",
    "gas-cc": "ng-cc", "upv": "utility pv", "biopower": "biopower", "coal-new": "coal",
    "coal-igcc": "coal", "pumped-hydro": "pumped storage",
}


def main() -> None:
    us = pd.read_csv(LOCATED_DIR / "data" / "energy_system" / "nameplate_capacity" / "all_cap_fac_scenarios.csv")
    us_piv = us.pivot_table(index="tech", columns="scenario", values="value", aggfunc="mean")
    ratio_low = (us_piv["low"] / us_piv["mid"]).to_dict()
    ratio_high = (us_piv["high"] / us_piv["mid"]).to_dict()
    uniform_value = {
        tech: {"low": us_piv.loc[tech, "low"], "mid": us_piv.loc[tech, "mid"], "high": us_piv.loc[tech, "high"]}
        for tech in NATIONALLY_UNIFORM_TECHS
    }

    units = pd.read_csv(REPO_ROOT / "inputs" / "capacity_exogenous" / "ReEDS_generator_database_final_EIA-NEMS.csv")
    can_units = units[units["TSTATE"].isin(PROVINCES)].copy()
    can_units["mapped_tech"] = can_units["tech"].map(TECH_RAW_MAP)
    can_units = can_units[can_units["mapped_tech"].notna()]

    province_median = can_units.groupby(["TSTATE", "mapped_tech"])["summer_power_capacity_MW"].median()
    canada_median = can_units.groupby("mapped_tech")["summer_power_capacity_MW"].median()

    rows = []
    for province, province_name in PROVINCES.items():
        for tech in ALL_TECHS:
            if tech in NATIONALLY_UNIFORM_TECHS:
                for scenario in ["low", "mid", "high"]:
                    rows.append({
                        "province": province,
                        "province_name": province_name,
                        "tech": tech,
                        "scenario": scenario,
                        "suggested_value_mw": round(uniform_value[tech][scenario], 3),
                        "value_mw": round(uniform_value[tech][scenario], 3),
                        "data_basis": "us_national_constant",
                        "notes": (
                            "US reference table uses one nationwide constant for this tech "
                            "(does not vary by state), so the same constant is propagated here."
                        ),
                    })
                continue

            mid_val = None
            basis = "no_data_please_fill_in"
            note = "No existing Canadian unit found for this tech/province in ReEDS_generator_database; please research and fill in manually."
            if (province, tech) in province_median.index:
                mid_val = float(province_median.loc[(province, tech)])
                basis = "province_existing_unit_median"
                note = (
                    f"Median size (MW) of existing {tech} units in {province} from "
                    "inputs/capacity_exogenous/ReEDS_generator_database_final_EIA-NEMS.csv. "
                    "Treat as a rough starting point, not a calibrated JEDI input."
                )
            elif tech in canada_median.index:
                mid_val = float(canada_median.loc[tech])
                basis = "canada_wide_existing_unit_median"
                note = (
                    f"No existing {tech} unit found in {province}; used the all-Canada median "
                    f"{tech} unit size as a placeholder. Please replace with a province-specific estimate if possible."
                )

            for scenario in ["low", "mid", "high"]:
                if mid_val is None:
                    rows.append({
                        "province": province,
                        "province_name": province_name,
                        "tech": tech,
                        "scenario": scenario,
                        "suggested_value_mw": "",
                        "value_mw": "",
                        "data_basis": basis,
                        "notes": note,
                    })
                else:
                    ratio = {"low": ratio_low.get(tech, 1.0), "mid": 1.0, "high": ratio_high.get(tech, 1.0)}[scenario]
                    rows.append({
                        "province": province,
                        "province_name": province_name,
                        "tech": tech,
                        "scenario": scenario,
                        "suggested_value_mw": round(mid_val * ratio, 3),
                        "value_mw": round(mid_val * ratio, 3),
                        "data_basis": basis,
                        "notes": note,
                    })

    nameplate = pd.DataFrame(rows)
    nameplate.to_csv(PATCH_DIR / "canada_nameplate_capacity_patch.csv", index=False)

    gas_rows = [
        {
            "province": p,
            "province_name": n,
            "local_gas_share_pct": "",
            "data_basis": "no_data_please_fill_in",
            "notes": "Share (0-100) of natural gas consumed by power plants in this province that is also produced in-province. No Canadian source found in this repo; see README for suggested sources.",
        }
        for p, n in PROVINCES.items()
    ]
    pd.DataFrame(gas_rows).to_csv(PATCH_DIR / "canada_local_gas_share_patch.csv", index=False)

    coal_rows = [
        {
            "province": p,
            "province_name": n,
            "local_coal_share_pct": "",
            "data_basis": "no_data_please_fill_in",
            "notes": "Share (0-100) of coal consumed by power plants in this province that is also mined in-province. No Canadian source found in this repo; see README for suggested sources.",
        }
        for p, n in PROVINCES.items()
    ]
    pd.DataFrame(coal_rows).to_csv(PATCH_DIR / "canada_local_coal_share_patch.csv", index=False)

    print("wrote", len(nameplate), "nameplate rows")


if __name__ == "__main__":
    main()
