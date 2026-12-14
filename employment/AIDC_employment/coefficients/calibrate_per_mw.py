"""
Standalone calibration script: estimate data-center construction and operations
employment from critical-IT-load MW (and optionally sq ft / capex), using the
transferable coefficient library in transferable_coefficients.csv and
project_level_tuples.csv built from ../sources/ (methodology formerly documented in
../doc/Data Center Employment.md, removed; superseded by ../Employment-deep-research-report.md
and ../NE-SI-methodology.md).

Status: secondary cross-check material. ../datacenter_employment/config/assumptions.yml is the
production parameter set for the actual ReEDS-integrated pipeline; see README.md in this folder.

Usage:
    python calibrate_per_mw.py --mw 50 100 250
    python calibrate_per_mw.py --mw 224 --scenario high --multiplier 3.0
    python calibrate_per_mw.py --mw 540 --sqft 1650000 --capex 5000
    python calibrate_per_mw.py --validate
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COEF_CSV = HERE / "transferable_coefficients.csv"
TUPLES_CSV = HERE / "project_level_tuples.csv"

# Size-bucket boundaries (MW), matching the Hamm Institute model. The 15-20 MW gap
# in the source table is split at its midpoint.
BUCKET_BOUNDS = [
    (0, 17.5, "Small"),
    (17.5, 50, "Medium"),
    (50, 100, "Large"),
    (100, float("inf"), "Hyperscale"),
]

DEFAULT_MULTIPLIER = 2.0  # Hamm Institute conservative total-employment multiplier
DEFAULT_DURATION_YEARS = 2  # construction duration D
DEFAULT_ALPHA = 0.6  # average-to-peak construction workforce ratio


def bucket_for_mw(mw: float) -> str:
    for lo, hi, name in BUCKET_BOUNDS:
        if lo <= mw < hi:
            return name
    return "Hyperscale"


def load_size_bucket_table() -> pd.DataFrame:
    df = pd.read_csv(COEF_CSV)
    return df[df["table"] == "size_bucket_model"].copy()


def coefficient(bucket_df: pd.DataFrame, bucket: str, phase: str, scenario: str) -> float:
    row = bucket_df[(bucket_df["facility_scale"] == bucket) & (bucket_df["phase"] == phase)]
    if row.empty:
        raise ValueError(f"No coefficient found for bucket={bucket} phase={phase}")
    col = {"low": "low", "mid": "mid", "high": "high"}[scenario]
    return float(row.iloc[0][col])


def estimate_from_mw(
    mw: float,
    scenario: str = "mid",
    multiplier: float = DEFAULT_MULTIPLIER,
    duration_years: float = DEFAULT_DURATION_YEARS,
    alpha: float = DEFAULT_ALPHA,
) -> dict:
    bucket_df = load_size_bucket_table()
    bucket = bucket_for_mw(mw)
    wc = coefficient(bucket_df, bucket, "construction", scenario)
    wo = coefficient(bucket_df, bucket, "operations", scenario)

    peak_construction_jobs = wc * mw
    avg_annual_construction_jobs = alpha * peak_construction_jobs
    construction_job_years = avg_annual_construction_jobs * duration_years
    operations_fte = wo * mw

    return {
        "mw": mw,
        "bucket": bucket,
        "scenario": scenario,
        "construction_workers_per_mw": wc,
        "operations_fte_per_mw": wo,
        "peak_construction_jobs_direct": peak_construction_jobs,
        "avg_annual_construction_jobs_direct": avg_annual_construction_jobs,
        "construction_job_years_direct": construction_job_years,
        "operations_fte_direct": operations_fte,
        "peak_construction_jobs_total": peak_construction_jobs * multiplier,
        "operations_fte_total": operations_fte * multiplier,
        "multiplier_applied": multiplier,
    }


def estimate_from_sqft(mw: float, sqft: float) -> dict:
    """Per-square-foot cross-check anchors (operations phase only)."""
    sqft_per_job = 5000 if bucket_for_mw(mw) == "Hyperscale" else 1600
    return {
        "sqft": sqft,
        "sqft_per_job_anchor": sqft_per_job,
        "operations_jobs_from_sqft": sqft / sqft_per_job,
    }


def estimate_from_capex(capex_usd_m: float, construction_share: float = 0.20,
                         jobs_per_1m_construction: float = 8.8) -> dict:
    """Georgia DOAA coefficient (8.5-9.1 jobs per $1M construction output),
    applied only to the construction-output share of total capex (JLARC: 20%;
    Mangum: 32%). Default uses JLARC's 20% share and the midpoint 8.8 jobs/$1M.
    """
    construction_output = capex_usd_m * construction_share
    return {
        "capex_usd_m": capex_usd_m,
        "construction_share_assumed": construction_share,
        "construction_output_usd_m": construction_output,
        "construction_jobs_from_capex": construction_output * jobs_per_1m_construction,
    }


def validate_against_project_tuples(scenario: str = "mid") -> pd.DataFrame:
    """Cross-check the size-bucket model against disclosed project tuples.
    Rows flagged in `notes` as cumulative/blended are kept but marked unreliable.
    """
    tuples = pd.read_csv(TUPLES_CSV)
    rows = []
    for _, t in tuples.iterrows():
        if pd.isna(t["mw"]):
            continue
        est = estimate_from_mw(t["mw"], scenario=scenario)
        rows.append({
            "project": t["project"],
            "mw": t["mw"],
            "bucket": est["bucket"],
            "model_construction_workers_per_mw": est["construction_workers_per_mw"],
            "disclosed_construction_jobs_per_mw": t.get("construction_jobs_per_mw"),
            "model_operations_fte_per_mw": est["operations_fte_per_mw"],
            "disclosed_ops_fte_per_mw": t.get("ops_fte_per_mw"),
            "notes": t.get("notes"),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mw", type=float, nargs="+", help="Critical IT load (MW) of one or more facilities")
    parser.add_argument("--scenario", choices=["low", "mid", "high"], default="mid")
    parser.add_argument("--multiplier", type=float, default=DEFAULT_MULTIPLIER,
                         help=f"Total-employment multiplier applied to direct jobs (default {DEFAULT_MULTIPLIER})")
    parser.add_argument("--duration-years", type=float, default=DEFAULT_DURATION_YEARS)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                         help="Average-to-peak construction workforce ratio")
    parser.add_argument("--sqft", type=float, default=None, help="Optional gross sq ft, paired with first --mw value")
    parser.add_argument("--capex", type=float, default=None, help="Optional capex in $M, paired with first --mw value")
    parser.add_argument("--validate", action="store_true", help="Cross-check model against disclosed project tuples")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write results as CSV")
    args = parser.parse_args()

    if args.validate:
        result = validate_against_project_tuples(scenario=args.scenario)
        pd.set_option("display.width", 160)
        print(result.to_string(index=False))
        if args.out:
            result.to_csv(args.out, index=False)
            print(f"\nWrote {args.out}")
        return

    if not args.mw:
        parser.error("--mw is required unless --validate is set")

    results = [
        estimate_from_mw(mw, scenario=args.scenario, multiplier=args.multiplier,
                          duration_years=args.duration_years, alpha=args.alpha)
        for mw in args.mw
    ]
    df = pd.DataFrame(results)
    pd.set_option("display.width", 160)
    print(df.to_string(index=False))

    if args.sqft is not None:
        print("\nPer-sq-ft cross-check (first --mw value):")
        print(estimate_from_sqft(args.mw[0], args.sqft))

    if args.capex is not None:
        print("\nPer-$M-capex cross-check (Georgia coefficient):")
        print(estimate_from_capex(args.capex))

    if args.out:
        df.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
