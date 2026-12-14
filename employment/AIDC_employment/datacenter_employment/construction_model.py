"""Construction job-years for data-center IT capacity additions.

Two estimation methods, both assigning each MW increment's lifecycle job-years to the fixed
construction window immediately before its commissioning year:

1. ``compute_construction_job_years_from_intensity`` -- **primary method.** Applies the
   SI methodology's lifecycle coefficient, which already incorporates peak workforce,
   average-to-peak ratio, two-year duration, and the facility-MW to MW-IT PUE conversion:

       direct_construction_job_years = mw_increment * direct_construction_job_years_per_mw_it

2. ``compute_construction_job_years`` -- CAPEX fallback, demoted to a secondary/sensitivity-only
   method per the DC report's own cascade (CAPEX fallback is its *tertiary* specification, used
   only when no labor count -- disclosed or MW-anchored -- is available):

       capex_million = mw_increment * dollar_per_mw_construction / 1e6
       direct_construction_job_years = capex_million * beta_local * eta_constr

   ``dollar_per_mw_construction`` has no audited source (see config/assumptions.yml) -- this path
   is retained for sensitivity comparison via ``--construction-method capex``, not as the default.

ReEDS's ``datacenter_it_inv.csv`` reports the MW commissioned in each modeled year. The solve-year
gap is retained as audit metadata but does not multiply or spread lifecycle job-years. A two-year
construction duration assigns 50% to each of the two calendar years before commissioning, making
both the total and its timing independent of the temporal resolution of the ReEDS solve.
Under endogenous siting (``Sw_DatacenterDeploymentType`` 1 or 2), ReEDS may in principle reallocate
IT load away from a state between consecutive modeled years, which would show up here as a
negative ``mw_increment``. This has not been observed in any explored case (v0626_G0-F0-S0 and the
full v0626_G3-F25-S* batch all have zero negative rows), but it is reachable in theory under the
model's siting constraints, so negative increments are clipped to zero (with a logged warning)
rather than producing negative "construction" job-years, which would not correspond to anything
physically meaningful -- relocating IT load away from a state is not data-center decommissioning
labor and is out of scope for this pipeline's construction module.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def compute_year_gaps(modeled_years: list[int]) -> dict[int, int]:
    """Map each modeled year to the calendar-year gap since the previous modeled year.

    The earliest modeled year has no preceding modeled year to define a gap against; it is
    treated as a single calendar-year build (gap=1) -- see ``is_first_observed_increment``.
    """
    years = sorted(set(modeled_years))
    gaps: dict[int, int] = {}
    for i, year in enumerate(years):
        gaps[year] = 1 if i == 0 else year - years[i - 1]
    return gaps


def _prepare_increment_frame(
    it_inv: pd.DataFrame, modeled_years: list[int]
) -> pd.DataFrame:
    """Shared prep for both construction methods: rename, clip negative increments (endogenous
    resiting), attach the calendar-year gap to the next modeled year, and flag the first
    observed increment. Returns one row per (st, t) increment."""
    df = it_inv.rename(columns={"Value": "mw_increment"}).copy()
    negative_mask = df["mw_increment"] < 0
    if negative_mask.any():
        logger.warning(
            "%d datacenter_it_inv.csv row(s) have negative MW increments (endogenous siting "
            "reallocated IT load away from a state); clipping to 0 for construction job-years. "
            "States/years affected: %s",
            int(negative_mask.sum()),
            sorted(
                df.loc[negative_mask, ["st", "t"]].itertuples(index=False, name=None)
            ),
        )
        df.loc[negative_mask, "mw_increment"] = 0.0
    gaps = compute_year_gaps(modeled_years)
    df["gap_years"] = df["t"].map(gaps)
    if df["gap_years"].isna().any():
        missing = sorted(df.loc[df["gap_years"].isna(), "t"].unique())
        raise ValueError(
            f"datacenter_it_inv.csv contains year(s) not present in modeledyears.csv: {missing}"
        )
    df["is_first_observed_increment"] = df["t"] == min(modeled_years)
    return df


def compute_construction_job_years_from_intensity(
    it_inv: pd.DataFrame,
    modeled_years: list[int],
    direct_construction_job_years_per_mw_it: float,
    construction_duration_years: float = 2.0,
) -> pd.DataFrame:
    """Return lifecycle construction job-years for each modeled MW-IT increment."""
    df = _prepare_increment_frame(it_inv, modeled_years)
    df["direct_construction_job_years_per_mw_it"] = (
        direct_construction_job_years_per_mw_it
    )
    df["construction_duration_years"] = construction_duration_years
    df["direct_construction_job_years_total"] = (
        df["mw_increment"] * direct_construction_job_years_per_mw_it
    )
    df["dollar_per_mw_construction"] = float("nan")
    df["beta_local"] = float("nan")
    df["eta_constr"] = float("nan")
    df["capex_million"] = float("nan")
    df["data_quality_flag"] = False
    return df


def compute_construction_job_years(
    it_inv: pd.DataFrame,
    modeled_years: list[int],
    dollar_per_mw_construction: float | None,
    beta_local: float,
    eta_constr: float,
    construction_duration_years: float = 2.0,
) -> pd.DataFrame:
    """One row per (st, t) increment with the total job-years for that increment, using the
    CAPEX-fallback method (secondary/sensitivity-only; see module docstring)."""
    df = _prepare_increment_frame(it_inv, modeled_years)
    df["dollar_per_mw_construction"] = dollar_per_mw_construction
    df["beta_local"] = beta_local
    df["eta_constr"] = eta_constr
    df["direct_construction_job_years_per_mw_it"] = float("nan")
    df["construction_duration_years"] = construction_duration_years

    if dollar_per_mw_construction is None:
        df["capex_million"] = float("nan")
        df["direct_construction_job_years_total"] = float("nan")
        df["data_quality_flag"] = True
    else:
        df["capex_million"] = df["mw_increment"] * dollar_per_mw_construction / 1e6
        df["direct_construction_job_years_total"] = (
            df["capex_million"] * beta_local * eta_constr
        )
        df["data_quality_flag"] = False
    return df


def spread_construction_job_years(
    per_increment: pd.DataFrame, min_output_impact_year: int | None = None
) -> pd.DataFrame:
    """Allocate lifecycle job-years over the construction window before commissioning.

    ``gap_years`` is diagnostic only. For the production two-year duration, each modeled MW-IT
    batch receives one half of its lifecycle job-years in each of ``t - 2`` and ``t - 1``.
    """
    rows: list[dict] = []
    for rec in per_increment.to_dict("records"):
        total = rec["direct_construction_job_years_total"]
        duration = rec.get("construction_duration_years")
        # CAPEX job-years do not depend on duration, but still need a timing assumption.
        duration = 2.0 if pd.isna(duration) else float(duration)
        if duration <= 0:
            raise ValueError("construction_duration_years must be positive")
        deployment_year = int(rec["t"])
        interval_start = deployment_year - duration
        first_year = int(interval_start // 1)
        last_year = deployment_year - 1
        for impact_year in range(first_year, last_year + 1):
            overlap = max(
                0.0,
                min(float(impact_year + 1), float(deployment_year))
                - max(float(impact_year), interval_start),
            )
            if overlap <= 0:
                continue
            if (
                min_output_impact_year is not None
                and impact_year < min_output_impact_year
            ):
                continue
            row = dict(rec)
            row["deployment_year"] = deployment_year
            row["deployment_mw"] = rec["mw_increment"]
            row["construction_allocation_fraction"] = overlap / duration
            row["impact_year"] = impact_year
            row["direct_construction_job_years"] = (
                total * overlap / duration if pd.notna(total) else float("nan")
            )
            rows.append(row)
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["impact_year", "st"]).reset_index(drop=True)
