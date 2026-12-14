import pandas as pd

from ..build_uncertainty_summary import build_uncertainty_summary


def _construction_row(scenario: str, value: float) -> dict:
    return {
        "impact_year": 2030,
        "st": "TX",
        "country": "USA",
        "scenario": scenario,
        "currency": "USD",
        "price_year": 2024,
        "direct_construction_job_years": value,
        "total_construction_job_years": value * 2,
    }


def _operations_row(scenario: str, value: float) -> dict:
    return {
        "impact_year": 2030,
        "st": "TX",
        "country": "USA",
        "scenario": scenario,
        "currency": "USD",
        "price_year": 2024,
        "direct_operating_jobs": value,
        "total_operating_jobs": value * 2,
    }


def test_build_uncertainty_summary_pivots_scenarios_to_wide_columns():
    construction = pd.DataFrame(
        [_construction_row("low", 10.0), _construction_row("base", 20.0), _construction_row("high", 30.0)]
    )
    operations = pd.DataFrame(
        [_operations_row("low", 1.0), _operations_row("base", 2.0), _operations_row("high", 3.0)]
    )

    summary = build_uncertainty_summary(construction, operations)

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["direct_construction_job_years_low"] == 10.0
    assert row["direct_construction_job_years_base"] == 20.0
    assert row["direct_construction_job_years_high"] == 30.0
    assert row["direct_operating_jobs_low"] == 1.0
    assert row["direct_operating_jobs_base"] == 2.0
    assert row["direct_operating_jobs_high"] == 3.0
    assert row["currency"] == "USD"
    assert row["price_year"] == 2024


def test_build_uncertainty_summary_handles_empty_operations():
    construction = pd.DataFrame(
        [_construction_row("low", 10.0), _construction_row("base", 20.0), _construction_row("high", 30.0)]
    )
    operations = pd.DataFrame(columns=["impact_year", "st", "country", "scenario"])

    summary = build_uncertainty_summary(construction, operations)

    assert len(summary) == 1
    assert "direct_construction_job_years_base" in summary.columns
