"""One-off script: derive the US-northern-border-state retention recalibration
for Canada's construction-anchor indirect/induced multipliers, per user
request, and write the small override CSV consumed by spend_io.py.

Method
------
1. For each of 13 US states bordering Canada, compute (via public_bea_lq_io.py)
   its actual (state-level FAF5/wage-LQ-discounted) construction
   indirect/direct and induced/direct ratio, and its "national" (lps=1,
   no regional discount) counterpart. Average the ACTUAL ratios across the
   13 states -> the target mean each recalibrated country-average must hit.
2. For each of Canada's 10 provinces, pull StatCan Table 36-10-0595-01's
   "All provinces" (undiscounted, national) Non-residential building
   construction [BS23B000] indirect/direct and induced/direct ratio --
   Canada's own "no regional discount" baseline, structurally analogous to
   step 1's US national figure.
3. Solve a single scalar k_indirect (resp. k_induced) so that
   mean_p(canada_all_provinces_ratio[p] * k) exactly equals the US
   border-state mean from step 1. Since mean is linear, k = US_mean /
   mean_p(canada_all_provinces_ratio).
4. Apply k to every province's own "All provinces" ratio (not to the
   existing within-province StatCan ratio -- k is calibrated against the
   national/undiscounted baseline, the same starting point the US
   comparison used) to get each province's new indirect/induced ratio,
   then multiply by the province's own (unchanged) direct_mult from
   jedi_province_io_multipliers_can.csv to get new indirect_mult/induced_mult.
   Earnings/output/value-added multiplier columns are scaled by the same
   ratio (new_mult / old_within_province_mult) to keep $-per-job internally
   consistent, since only the jobs retention was independently recalibrated.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODULE_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from employment.AIDC_employment.datacenter_employment.public_bea_lq_io import (
    DEFAULT_NORMALIZED_DIR,
    PublicBEALQIO,
)
from employment.AIDC_employment.datacenter_employment.calibration import DataCenterCalibration
from employment.AIDC_employment.datacenter_employment.assumptions import AssumptionRegister
from employment.AIDC_employment.datacenter_employment.spend_io import (
    DEFAULT_CAN_CONSTRUCTION_RETENTION_PATH,
)

STATCAN_36100595 = (
    REPO_ROOT
    / "employment"
    / "JEDI_postprocess"
    / "Canada_data"
    / "can_source_data"
    / "statcan_36100595"
    / "36100595.csv"
)
CAN_MULT_CSV = REPO_ROOT / "employment" / "shared_data" / "jedi_province_io_multipliers_can.csv"
OUT_CSV = DEFAULT_CAN_CONSTRUCTION_RETENTION_PATH

BORDER_STATES = ["AK", "WA", "ID", "MT", "ND", "MN", "MI", "OH", "PA", "NY", "VT", "NH", "ME"]
NAME_TO_ABBR = {
    "Alberta": "AB",
    "British Columbia": "BC",
    "Manitoba": "MB",
    "New Brunswick": "NB",
    "Newfoundland and Labrador": "NL",
    "Nova Scotia": "NS",
    "Ontario": "ON",
    "Prince Edward Island": "PE",
    "Quebec": "QC",
    "Saskatchewan": "SK",
}


def us_border_actual_means() -> tuple[float, float]:
    assumptions = AssumptionRegister.load()
    calibration = DataCenterCalibration.from_assumptions(assumptions)
    indirect_ratios = []
    induced_ratios = []
    for region in BORDER_STATES:
        model = PublicBEALQIO.load(DEFAULT_NORMALIZED_DIR, calibration=calibration)
        summary, _ = model.construction_impacts(region, 1.0)
        indirect_ratios.append(
            summary["indirect_construction_job_years"] / summary["direct_construction_job_years"]
        )
        induced_ratios.append(
            summary["induced_construction_job_years"] / summary["direct_construction_job_years"]
        )
    return sum(indirect_ratios) / len(indirect_ratios), sum(induced_ratios) / len(induced_ratios)


def canada_all_provinces_ratios() -> pd.DataFrame:
    df = pd.read_csv(STATCAN_36100595, low_memory=False)
    df = df[
        (df["REF_DATE"] == 2022)
        & (df["Variable"] == "Jobs")
        & (df["Industry"] == "Non-residential building construction [BS23B000]")
        & (df["Geographical coverage"] == "All provinces")
        & (df["GEO"].isin(NAME_TO_ABBR))
    ]
    piv = df.pivot_table(index="GEO", columns="Multiplier type", values="VALUE")
    piv = piv.rename(index=NAME_TO_ABBR)
    piv["indirect_ratio"] = piv["Indirect multiplier"] / piv["Direct multiplier"]
    piv["induced_ratio"] = piv["Induced multiplier"] / piv["Direct multiplier"]
    return piv[["indirect_ratio", "induced_ratio"]].loc[list(NAME_TO_ABBR.values())]


def main() -> None:
    us_indirect_mean, us_induced_mean = us_border_actual_means()
    print(f"US border-state mean actual indirect ratio: {us_indirect_mean:.6f}")
    print(f"US border-state mean actual induced ratio:  {us_induced_mean:.6f}")

    can_ratios = canada_all_provinces_ratios()
    k_indirect = us_indirect_mean / can_ratios["indirect_ratio"].mean()
    k_induced = us_induced_mean / can_ratios["induced_ratio"].mean()
    print(f"k_indirect = {k_indirect:.6f}")
    print(f"k_induced  = {k_induced:.6f}")

    existing = pd.read_csv(CAN_MULT_CSV)
    existing = existing[existing["industry"] == "construction"].set_index("region")

    can_ratios["new_indirect_ratio"] = can_ratios["indirect_ratio"] * k_indirect
    can_ratios["new_induced_ratio"] = can_ratios["induced_ratio"] * k_induced

    rows = []
    for region in NAME_TO_ABBR.values():
        old = existing.loc[region]
        direct_mult = float(old["direct_mult"])
        new_indirect_mult = direct_mult * float(can_ratios.loc[region, "new_indirect_ratio"])
        new_induced_mult = direct_mult * float(can_ratios.loc[region, "new_induced_ratio"])
        r_indirect = new_indirect_mult / float(old["indirect_mult"])
        r_induced = new_induced_mult / float(old["induced_mult"])
        rows.append(
            {
                "region": region,
                "industry": "construction",
                "direct_mult": direct_mult,
                "indirect_mult": new_indirect_mult,
                "induced_mult": new_induced_mult,
                "indirect_earnings_mult": float(old["indirect_earnings_mult"]) * r_indirect,
                "induced_earnings_mult": float(old["induced_earnings_mult"]) * r_induced,
                "indirect_output_mult": float(old["indirect_output_mult"]) * r_indirect,
                "induced_output_mult": float(old["induced_output_mult"]) * r_induced,
                "indirect_value_added_mult": float(old["indirect_value_added_mult"]) * r_indirect,
                "induced_value_added_mult": float(old["induced_value_added_mult"]) * r_induced,
                "old_indirect_mult_within_province": float(old["indirect_mult"]),
                "old_induced_mult_within_province": float(old["induced_mult"]),
                "canada_all_provinces_indirect_ratio": float(
                    can_ratios.loc[region, "indirect_ratio"]
                ),
                "canada_all_provinces_induced_ratio": float(
                    can_ratios.loc[region, "induced_ratio"]
                ),
                "k_indirect": k_indirect,
                "k_induced": k_induced,
                "us_border_state_mean_indirect_ratio": us_indirect_mean,
                "us_border_state_mean_induced_ratio": us_induced_mean,
                "source": (
                    "Derived: StatCan 36-10-0595-01 'All provinces' (undiscounted) "
                    "Non-residential building construction [BS23B000] ratio, rescaled by a "
                    "single national factor so the 10-province mean matches the mean of "
                    "13 US border states' actual public_bea_lq_io.py construction ratio "
                    "(AK,WA,ID,MT,ND,MN,MI,OH,PA,NY,VT,NH,ME); see "
                    "build_canada_construction_retention_recalibration.py for the derivation."
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")
    print(out[["region", "direct_mult", "indirect_mult", "induced_mult"]].to_string(index=False))
    new_indirect_ratio_mean = (out["indirect_mult"] / out["direct_mult"]).mean()
    new_induced_ratio_mean = (out["induced_mult"] / out["direct_mult"]).mean()
    print(f"\ncheck: new 10-province mean indirect ratio = {new_indirect_ratio_mean:.6f} (target {us_indirect_mean:.6f})")
    print(f"check: new 10-province mean induced ratio  = {new_induced_ratio_mean:.6f} (target {us_induced_mean:.6f})")


if __name__ == "__main__":
    main()
