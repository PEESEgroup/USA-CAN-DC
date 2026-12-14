import pandas as pd
import pytest

from ..construction_model import (
    compute_construction_job_years,
    compute_construction_job_years_from_intensity,
    compute_year_gaps,
    spread_construction_job_years,
)


def test_compute_year_gaps_irregular():
    modeled_years = [2010, 2016, 2022, 2024, 2026]
    gaps = compute_year_gaps(modeled_years)
    assert gaps[2010] == 1  # first modeled year, edge case
    assert gaps[2016] == 6
    assert gaps[2022] == 6
    assert gaps[2024] == 2
    assert gaps[2026] == 2


def test_compute_construction_job_years_matches_capex_fallback_formula():
    # Regression check against the DC report's own AWS Louisiana worked example:
    # CAPEX $12,000M x beta_local=0.30 x eta_constr=3.93 = 14,148 direct job-years.
    # Reconstructed here from an MW increment instead of disclosed CAPEX: pick
    # dollar_per_mw such that mw * dollar_per_mw / 1e6 == 12000.
    it_inv = pd.DataFrame({"st": ["VA"], "t": [2024], "Value": [1200.0]})
    dollar_per_mw = 10_000_000.0  # $10M/MW * 1200 MW = $12,000M
    result = compute_construction_job_years(
        it_inv,
        modeled_years=[2022, 2024],
        dollar_per_mw_construction=dollar_per_mw,
        beta_local=0.30,
        eta_constr=3.93,
    )
    assert result.loc[0, "capex_million"] == 12000.0
    assert abs(result.loc[0, "direct_construction_job_years_total"] - 14148.0) < 1e-6
    assert result.loc[0, "gap_years"] == 2
    assert not result.loc[0, "is_first_observed_increment"]
    assert not result.loc[0, "data_quality_flag"]


def test_compute_construction_job_years_missing_dollar_per_mw_flags_missing():
    it_inv = pd.DataFrame({"st": ["VA"], "t": [2024], "Value": [1200.0]})
    result = compute_construction_job_years(
        it_inv,
        modeled_years=[2022, 2024],
        dollar_per_mw_construction=None,
        beta_local=0.30,
        eta_constr=3.93,
    )
    assert result.loc[0, "data_quality_flag"]
    assert pd.isna(result.loc[0, "direct_construction_job_years_total"])


def test_spread_allocates_each_commissioning_batch_to_prior_two_years():
    it_inv = pd.DataFrame(
        {"st": ["AB", "AB"], "t": [2034, 2035], "Value": [100.0, 50.0]}
    )
    modeled_years = [2032, 2034, 2035]
    per_increment = compute_construction_job_years(
        it_inv,
        modeled_years,
        dollar_per_mw_construction=1_000_000.0,
        beta_local=0.3,
        eta_constr=3.9,
    )
    annual = spread_construction_job_years(per_increment)

    # The entire 100 MW batch is commissioned in 2034; duration only allocates its job-years.
    rows_2034 = annual.loc[annual["t"].eq(2034)]
    assert set(rows_2034["deployment_year"]) == {2034}
    assert set(rows_2034["deployment_mw"]) == {100.0}
    assert set(rows_2034["impact_year"]) == {2032, 2033}
    assert set(rows_2034["construction_allocation_fraction"]) == {0.5}
    total_2034 = per_increment.loc[
        per_increment["t"] == 2034, "direct_construction_job_years_total"
    ].iloc[0]
    assert (
        abs(
            annual.loc[annual["t"].eq(2034), "direct_construction_job_years"].sum()
            - total_2034
        )
        < 1e-9
    )

    # A two-year project deployed in 2035 has construction impacts in 2033 and 2034, not 2035.
    rows_2035 = annual[annual["t"].eq(2035)]
    assert set(rows_2035["impact_year"]) == {2033, 2034}
    total_2035 = per_increment.loc[
        per_increment["t"] == 2035, "direct_construction_job_years_total"
    ].iloc[0]
    assert abs(rows_2035["direct_construction_job_years"].sum() - total_2035) < 1e-9


def test_negative_increment_from_endogenous_resiting_is_clipped_to_zero():
    # Endogenous siting (Sw_DatacenterDeploymentType 1/2) can in principle reallocate IT load
    # away from a state between modeled years; this must not produce negative job-years.
    it_inv = pd.DataFrame({"st": ["AB"], "t": [2030], "Value": [-50.0]})
    result = compute_construction_job_years(
        it_inv,
        modeled_years=[2028, 2030],
        dollar_per_mw_construction=1_000_000.0,
        beta_local=0.3,
        eta_constr=3.9,
    )
    assert result.loc[0, "mw_increment"] == 0.0
    assert result.loc[0, "direct_construction_job_years_total"] == 0.0


@pytest.mark.parametrize(
    ("intensity", "expected"),
    [(0.962, 96.2), (1.374, 137.4), (1.786, 178.6)],
)
def test_lifecycle_intensity_for_100_mw_it(intensity: float, expected: float):
    it_inv = pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [100.0]})
    result = compute_construction_job_years_from_intensity(
        it_inv,
        modeled_years=[2022, 2024],
        direct_construction_job_years_per_mw_it=intensity,
        construction_duration_years=2.0,
    )
    assert result.loc[0, "direct_construction_job_years_total"] == pytest.approx(
        expected
    )
    assert result.loc[0, "gap_years"] == 2
    assert not result.loc[0, "data_quality_flag"]
    assert pd.isna(result.loc[0, "capex_million"])
    assert pd.isna(result.loc[0, "dollar_per_mw_construction"])
    annual = spread_construction_job_years(result)
    assert annual["impact_year"].tolist() == [2022, 2023]
    assert annual["direct_construction_job_years"].tolist() == pytest.approx(
        [expected / 2, expected / 2]
    )


def test_lifecycle_intensity_clips_negative_increment():
    it_inv = pd.DataFrame({"st": ["AB"], "t": [2030], "Value": [-50.0]})
    result = compute_construction_job_years_from_intensity(
        it_inv,
        modeled_years=[2028, 2030],
        direct_construction_job_years_per_mw_it=1.374,
        construction_duration_years=2.0,
    )
    assert result.loc[0, "mw_increment"] == 0.0
    assert result.loc[0, "direct_construction_job_years_total"] == 0.0


def test_lifecycle_job_years_are_invariant_to_solve_year_spacing():
    short_gap = compute_construction_job_years_from_intensity(
        pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [100.0]}),
        modeled_years=[2022, 2024],
        direct_construction_job_years_per_mw_it=1.374,
        construction_duration_years=2.0,
    )
    long_gap = compute_construction_job_years_from_intensity(
        pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [100.0]}),
        modeled_years=[2018, 2024],
        direct_construction_job_years_per_mw_it=1.374,
        construction_duration_years=2.0,
    )
    assert short_gap.loc[0, "gap_years"] == 2
    assert long_gap.loc[0, "gap_years"] == 6
    assert (
        short_gap.loc[0, "direct_construction_job_years_total"]
        == long_gap.loc[0, "direct_construction_job_years_total"]
        == pytest.approx(137.4)
    )


def test_spread_respects_min_output_impact_year():
    it_inv = pd.DataFrame({"st": ["AB"], "t": [2034], "Value": [100.0]})
    modeled_years = [2032, 2034]
    per_increment = compute_construction_job_years(
        it_inv,
        modeled_years,
        dollar_per_mw_construction=1_000_000.0,
        beta_local=0.3,
        eta_constr=3.9,
    )
    annual = spread_construction_job_years(per_increment, min_output_impact_year=2033)
    assert set(annual["impact_year"]) == {2033}
