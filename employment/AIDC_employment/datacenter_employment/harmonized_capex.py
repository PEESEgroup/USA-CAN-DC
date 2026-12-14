"""Build the common, public hyperscale-CAPEX benchmark used by harmonized I-O."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parent / "coefficients" / "public_hyperscale_capex_benchmarks.csv"


def build_capex_benchmark(path: Path = DEFAULT_SOURCE) -> tuple[float, pd.DataFrame]:
    """Return the audited median CAPEX/MW and its retained public observations.

    The source table must include a publication year and a 2024-USD conversion
    factor.  This intentionally rejects undated press releases rather than
    silently treating nominal dollars from different years as comparable.
    """
    raw = pd.read_csv(path)
    required = {
        "project",
        "facility_type",
        "capex_per_mw_usd_m",
        "source_year",
        "usd_to_2024_factor",
        "public_source",
        "include_main_result",
    }
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"CAPEX benchmark source missing columns: {sorted(missing)}")
    work = raw.copy()
    work["capex_per_mw_usd_m"] = pd.to_numeric(
        work["capex_per_mw_usd_m"], errors="coerce"
    )
    work["source_year"] = pd.to_numeric(work["source_year"], errors="coerce")
    work["usd_to_2024_factor"] = pd.to_numeric(
        work["usd_to_2024_factor"], errors="coerce"
    )
    work["include_main_result"] = work["include_main_result"].astype(bool)
    valid = work.loc[
        work["include_main_result"]
        & work["facility_type"]
        .astype(str)
        .str.contains("hyperscale", case=False, na=False)
        & work["capex_per_mw_usd_m"].gt(0)
        & work["source_year"].notna()
        & work["usd_to_2024_factor"].gt(0)
    ].copy()
    if valid.empty:
        raise ValueError("No dated public hyperscale CAPEX observations are eligible")
    valid["capex_per_mw_2024_usd"] = (
        valid["capex_per_mw_usd_m"] * 1_000_000 * valid["usd_to_2024_factor"]
    )
    valid["inclusion_reason"] = "dated_public_hyperscale_usd_observation"
    return float(valid["capex_per_mw_2024_usd"].median()), valid
