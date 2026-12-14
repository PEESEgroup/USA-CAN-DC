from __future__ import annotations

import pandas as pd
import pytest

from employment.monetary import normalize_aidc_money, usd_price_factor


def test_us_and_canada_normalize_from_2022_to_explicit_2024_usd_basis() -> None:
    frame = pd.DataFrame(
        {
            "country": ["USA", "CAN"],
            "total_output_usd": [100.0, 100.0],
        }
    )
    result = normalize_aidc_money(frame, ["total_output_usd"])

    us = result.iloc[0]
    canada = result.iloc[1]
    assert us["source_price_year"] == 2022
    assert us["price_adjustment_factor"] == pytest.approx(1.0711889999239161)
    assert us["total_output_usd"] == pytest.approx(107.11889999239161)
    assert "CPI" not in us["deflator_source"]
    assert canada["source_currency"] == "USD"
    assert canada["multiplier_source_currency"] == "CAD"
    assert canada["fx_source_currency_per_usd"] == 1.30
    assert canada["total_output_usd"] == pytest.approx(107.11889999239161)
    assert result["currency"].eq("USD").all()
    assert result["price_year"].eq(2024).all()
    assert result["monetary_basis_verified"].all()


@pytest.mark.parametrize(
    ("source_year", "expected"),
    [
        (2010, 1.4374715019351982),
        (2014, 1.3229214359062034),
        (2016, 1.3046395228572774),
        (2019, 1.2257927664142971),
        (2022, 1.0711889999239161),
        (2024, 1.0),
    ],
)
def test_usd_price_factor_uses_reeds_deflator_to_2024(
    source_year: int, expected: float
) -> None:
    factor, target_year = usd_price_factor(source_year)
    assert factor == pytest.approx(expected)
    assert target_year == 2024


def test_nv_operations_disclose_mixed_multiplier_vintages() -> None:
    frame = pd.DataFrame(
        {
            "st": ["NV", "TX"],
            "country": ["USA", "USA"],
            "total_output_usd": [100.0, 100.0],
        }
    )

    result = normalize_aidc_money(
        frame, ["total_output_usd"], multiplier_context="operations"
    )

    nevada = result.iloc[0]
    texas = result.iloc[1]
    assert pd.isna(nevada["multiplier_data_year"])
    assert nevada["multiplier_data_vintages"] == "2014;2016"
    assert "NV/TCPU fallback" in nevada["deflator_source"]
    assert bool(nevada["monetary_basis_verified"])
    assert texas["multiplier_data_year"] == 2014
    assert texas["multiplier_data_vintages"] == "2014"
