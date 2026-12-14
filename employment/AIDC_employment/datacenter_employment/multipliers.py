"""Direct -> indirect / induced / total job conversion helpers.

Provides two layers of multiplier helpers:

1. apply_multipliers() converts a direct Series to (indirect_plus_induced, total)
   using a total-to-direct ratio (scalar or per-row Series).

2. build_geo_*_series() builds per-row Series from GeoMultiplierTable for a given
   scenario, covering both the aggregate total-to-direct ratio and the separate
   indirect / induced split used in AIDC reporting.
"""

from __future__ import annotations

import pandas as pd

from .assumptions import AssumptionRegister, GeoMultiplierTable


def apply_multipliers(
    direct: pd.Series,
    m_tot_dir: float | pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Return (indirect_plus_induced, total) for a given direct series and total/direct ratio.

    *m_tot_dir* may be a scalar (uniform multiplier, original behaviour) or a pd.Series
    aligned with *direct* (state-specific multiplier from GeoMultiplierTable). In either
    case pandas broadcasting handles the element-wise multiplication correctly.
    """
    total = direct * m_tot_dir
    indirect_plus_induced = total - direct
    return indirect_plus_induced, total


def build_geo_multiplier_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    phase: str,
    scenario: str,
) -> pd.Series:
    """Build a per-row total-to-direct multiplier Series by looking up each region.

    Parameters
    ----------
    region_col:
        Series of state/province abbreviations.
    geo_table:
        GeoMultiplierTable loaded from JEDI state-level CSV.
    phase:
        ``"construction"`` or ``"operations"``.
    scenario:
        ``"low"``, ``"base"``, or ``"high"``.
    """
    if phase == "construction":
        return region_col.map(lambda r: geo_table.constr_scalar(r, scenario))
    if phase == "operations":
        return region_col.map(lambda r: geo_table.ops_scalar(r, scenario))
    raise ValueError(
        f"Unknown phase: {phase!r}. Expected 'construction' or 'operations'."
    )


# ---------------------------------------------------------------------------
# Indirect / induced split helpers
# ---------------------------------------------------------------------------


def build_geo_constr_indirect_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    scenario: str,
) -> pd.Series:
    """Per-row indirect-to-direct ratio for construction (JEDI point estimate)."""
    return region_col.map(lambda r: geo_table.constr_indirect_scalar(r, scenario))


def build_geo_constr_induced_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    scenario: str,
) -> pd.Series:
    """Per-row induced-to-direct ratio for construction (JEDI point estimate)."""
    return region_col.map(lambda r: geo_table.constr_induced_scalar(r, scenario))


def build_geo_ops_indirect_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    scenario: str,
) -> pd.Series:
    """Per-row weighted-average indirect-to-direct ratio for operations."""
    return region_col.map(lambda r: geo_table.ops_indirect_scalar(r, scenario))


def build_geo_ops_induced_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    scenario: str,
) -> pd.Series:
    """Per-row weighted-average induced-to-direct ratio for operations."""
    return region_col.map(lambda r: geo_table.ops_induced_scalar(r, scenario))


# ---------------------------------------------------------------------------
# Earnings per job and output per job series builders
# ---------------------------------------------------------------------------


def build_geo_constr_earnings_per_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Per-row earnings-per-job ratio for construction.

    effect: 'direct', 'indirect', or 'induced'.
    Returns NaN for regions where earnings multipliers are unavailable.
    """

    def _get(r: str) -> float:
        try:
            return geo_table.constr_earnings_per_job_scalar(r, effect, scenario)
        except KeyError:
            return float("nan")

    return region_col.map(_get)


def build_geo_ops_earnings_per_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Per-row weighted-average earnings-per-job ratio for operations.

    effect: 'direct', 'indirect', or 'induced'.
    Returns NaN for regions where earnings multipliers are unavailable.
    """

    def _get(r: str) -> float:
        try:
            return geo_table.ops_earnings_per_job_scalar(r, effect, scenario)
        except KeyError:
            return float("nan")

    return region_col.map(_get)


def build_geo_constr_output_per_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Per-row economic output-per-job ratio for construction.

    effect: 'direct', 'indirect', or 'induced'.
    Returns NaN for regions where output multipliers are unavailable.
    """

    def _get(r: str) -> float:
        try:
            return geo_table.constr_output_per_job_scalar(r, effect, scenario)
        except KeyError:
            return float("nan")

    return region_col.map(_get)


def build_geo_ops_output_per_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Per-row weighted-average economic output-per-job ratio for operations.

    effect: 'direct', 'indirect', or 'induced'.
    Returns NaN for regions where output multipliers are unavailable.
    """

    def _get(r: str) -> float:
        try:
            return geo_table.ops_output_per_job_scalar(r, effect, scenario)
        except KeyError:
            return float("nan")

    return region_col.map(_get)


def build_geo_constr_metric_per_direct_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    metric: str,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Return a monetary I-O effect per observed direct construction job."""

    def _get(region: str) -> float:
        try:
            return geo_table.constr_metric_per_direct_job_scalar(
                region, metric, effect, scenario
            )
        except KeyError:
            return float("nan")

    return region_col.map(_get)


def build_geo_ops_metric_per_direct_job_series(
    region_col: pd.Series,
    geo_table: GeoMultiplierTable,
    metric: str,
    effect: str,
    scenario: str,
) -> pd.Series:
    """Return a monetary I-O effect per observed direct operating job."""

    def _get(region: str) -> float:
        try:
            return geo_table.ops_metric_per_direct_job_scalar(
                region, metric, effect, scenario
            )
        except KeyError:
            return float("nan")

    return region_col.map(_get)
