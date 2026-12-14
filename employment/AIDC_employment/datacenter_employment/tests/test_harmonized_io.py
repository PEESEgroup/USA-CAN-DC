import pandas as pd
import pytest

from ..harmonized_io import HarmonizedRegionalIO, RegionalResponse


def _response(region="AA", country="USA"):
    coefficients = {}
    for effect, scale in (("direct", 1.0), ("indirect", 0.5), ("induced", 0.25)):
        coefficients[(effect, "jobs")] = scale * 1e-6
        coefficients[(effect, "earnings_usd")] = scale * 0.2
        coefficients[(effect, "value_added_usd")] = scale * 0.4
    return RegionalResponse(region, country, "operations", coefficients, "test")


def test_type_i_and_type_ii_use_one_common_shock():
    demand = pd.DataFrame(
        [
            {
                "region": "AA",
                "country": "USA",
                "impact_year": 2030,
                "phase": "operations",
                "final_demand_2024_usd": 100.0,
            }
        ]
    )
    output = HarmonizedRegionalIO().apply(demand, {("AA", "operations"): _response()})
    total = output.loc[output.effect.eq("type_ii_total")].iloc[0]
    assert total.type_i_total_value_added_usd == pytest.approx(60.0)
    assert total.type_ii_total_value_added_usd == pytest.approx(70.0)
    assert total.value_added_usd == pytest.approx(total.type_ii_total_value_added_usd)


def test_country_adapter_mismatch_fails():
    demand = pd.DataFrame(
        [
            {
                "region": "AA",
                "country": "CAN",
                "impact_year": 2030,
                "phase": "operations",
                "final_demand_2024_usd": 1.0,
            }
        ]
    )
    with pytest.raises(ValueError, match="Country mismatch"):
        HarmonizedRegionalIO().apply(demand, {("AA", "operations"): _response()})
