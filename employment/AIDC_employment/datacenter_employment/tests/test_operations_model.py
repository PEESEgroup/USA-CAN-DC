import pandas as pd
import pytest

from ..operations_model import compute_operating_jobs, interpolate_mw_stock


def test_interpolate_mw_stock_fills_leading_zero_and_interpolates_gap():
    it_cap = pd.DataFrame(
        {
            "st": ["AL", "AL", "AL"],
            "t": [2022, 2024, 2026],
            "Value": [100.0, 300.0, 700.0],
        }
    )
    modeled_years = [2010, 2016, 2022, 2024, 2026]
    result = interpolate_mw_stock(it_cap, modeled_years)

    # Years before AL's first nonzero modeled year are filled as 0.
    assert result.loc[result["t"] == 2010, "mw_stock"].iloc[0] == 0.0
    assert result.loc[result["t"] == 2016, "mw_stock"].iloc[0] == 0.0

    # Modeled years keep their exact reported value and are not flagged interpolated.
    row_2024 = result[result["t"] == 2024]
    assert row_2024["mw_stock"].iloc[0] == 300.0
    assert not row_2024["is_interpolated"].iloc[0]

    # Calendar years between 2024 and 2026 are linearly interpolated and flagged.
    row_2025 = result[result["t"] == 2025]
    assert abs(row_2025["mw_stock"].iloc[0] - 500.0) < 1e-9
    assert row_2025["is_interpolated"].iloc[0]


def test_compute_operating_jobs_applies_coefficient():
    # Coefficient (0.24) is an arbitrary example value for testing the formula in isolation, not
    # tied to whatever production value config/assumptions.yml ships for direct_jobs_per_mw_operating.
    it_cap = pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [1000.0]})
    modeled_years = [2022, 2024]
    result = compute_operating_jobs(
        it_cap, modeled_years, direct_jobs_per_mw_operating=0.24
    )
    row = result[result["impact_year"] == 2024]
    assert abs(row["direct_operating_jobs"].iloc[0] - 1000.0 * 0.24) < 1e-9


@pytest.mark.parametrize(
    ("intensity", "expected"), [(0.206, 206.0), (0.275, 275.0), (0.344, 344.0)]
)
def test_paper_operating_intensities_for_1000_mw_it(intensity: float, expected: float):
    it_cap = pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [1000.0]})
    result = compute_operating_jobs(
        it_cap, [2024], direct_jobs_per_mw_operating=intensity
    )
    assert result.loc[0, "direct_operating_jobs"] == pytest.approx(expected)


def test_compute_operating_jobs_no_forward_extrapolation():
    it_cap = pd.DataFrame({"st": ["TX"], "t": [2024], "Value": [1000.0]})
    modeled_years = [2022, 2024]
    result = compute_operating_jobs(
        it_cap, modeled_years, direct_jobs_per_mw_operating=0.24
    )
    assert result["impact_year"].max() == 2024
