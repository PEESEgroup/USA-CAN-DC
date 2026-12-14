from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from employment.io import ModuleResults, detect_jedi_schema
from employment.standardize import (
    _jedi_agg_rows,
    merge_construction_impacts,
    merge_operating_impacts,
    write_outputs,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_detects_new_jedi_schema() -> None:
    construction = pd.DataFrame(
        {
            "construction_jobs_fte_direct": [1.0],
            "construction_jobs_fte_indirect": [2.0],
            "construction_jobs_fte_induced": [3.0],
            "construction_jobs_fte_total": [6.0],
        }
    )
    operations = pd.DataFrame(
        {
            "operating_jobs_fte_direct": [1.0],
            "operating_jobs_fte_indirect": [2.0],
            "operating_jobs_fte_induced": [3.0],
            "operating_jobs_fte_total": [6.0],
        }
    )
    assert detect_jedi_schema(construction, operations) == "full_breakdown"


def test_detects_legacy_jedi_schema() -> None:
    construction = pd.DataFrame({"construction_jobs_fte_total": [6.0]})
    operations = pd.DataFrame({"operating_jobs_fte_total": [6.0]})
    assert detect_jedi_schema(construction, operations) == "legacy_total_only"


def test_canadian_jedi_rows_keep_statcan_monetary_provenance() -> None:
    rows = pd.DataFrame(
        {
            "impact_year": [2030, 2030],
            "tech": ["utility pv", "utility pv"],
            "st": ["TX", "ON"],
            "country": ["USA", "CAN"],
            "price_year": [2022, 2022],
            "operating_jobs_fte_total": [1.0, 1.0],
            "operating_earnings_usd_total": [10.0, 10.0],
            "operating_output_usd_total": [20.0, 20.0],
            "operating_value_added_usd_total": [15.0, 15.0],
        }
    )

    result = _jedi_agg_rows("case", rows, "operating")
    usa = result[result["country"].eq("USA")].iloc[0]
    canada = result[result["country"].eq("CAN")].iloc[0]

    assert usa["multiplier_source_currency"] == "USD"
    assert usa["multiplier_data_year"] == 2019
    assert canada["source_currency"] == "USD"
    assert canada["multiplier_source_currency"] == "CAD"
    assert canada["multiplier_data_year"] == 2022
    assert canada["multiplier_data_vintages"] == "2022"
    assert canada["fx_source_currency_per_usd"] == 1.30
    assert canada["fx_application"] == "embedded_in_jobs_multiplier"
    assert "2022 USD to 2024 USD" in canada["deflator_source"]
    assert result["price_year"].eq(2024).all()
    assert usa["output_total_usd"] == pytest.approx(20.0 * 1.0711889999239161)
    assert canada["output_total_usd"] == pytest.approx(20.0 * 1.0711889999239161)
    assert bool(canada["monetary_basis_verified"])


def test_builds_merged_outputs_from_module_results() -> None:
    case_name = "test_case"
    aidc = ModuleResults(
        module="aidc",
        schema="aidc_direct_plus_indirect_induced",
        output_dir=REPO_ROOT,
        construction=pd.DataFrame(
            {
                "impact_year": [2030],
                "st": ["TX"],
                "country": ["USA"],
                "scenario": ["base"],
                "direct_construction_job_years": [10.0],
                "indirect_construction_job_years": [5.0],
                "induced_construction_job_years": [2.0],
                "total_construction_job_years": [17.0],
                "total_construction_earnings_usd": [1700.0],
                "total_construction_output_usd": [3400.0],
            }
        ),
        operations=pd.DataFrame(
            {
                "impact_year": [2030],
                "st": ["TX"],
                "country": ["USA"],
                "scenario": ["base"],
                "direct_operating_jobs": [4.0],
                "indirect_operating_jobs": [2.0],
                "induced_operating_jobs": [1.0],
                "total_operating_jobs": [7.0],
                "total_operating_earnings_usd": [700.0],
                "total_operating_output_usd": [1400.0],
            }
        ),
    )
    jedi = ModuleResults(
        module="jedi",
        schema="full_breakdown",
        output_dir=REPO_ROOT,
        construction=pd.DataFrame(
            {
                "impact_year": [2030],
                "tech": ["utility pv"],
                "st": ["TX"],
                "country": ["USA"],
                "construction_jobs_fte_direct": [8.0],
                "construction_jobs_fte_indirect": [4.0],
                "construction_jobs_fte_induced": [2.0],
                "construction_jobs_fte_total": [14.0],
                "construction_earnings_usd_total": [1400.0],
                "construction_output_usd_total": [2800.0],
                "construction_value_added_usd_total": [900.0],
            }
        ),
        operations=pd.DataFrame(
            {
                "impact_year": [2030],
                "tech": ["utility pv"],
                "st": ["TX"],
                "country": ["USA"],
                "operating_jobs_fte_direct": [3.0],
                "operating_jobs_fte_indirect": [1.5],
                "operating_jobs_fte_induced": [0.5],
                "operating_jobs_fte_total": [5.0],
                "operating_earnings_usd_total": [500.0],
                "operating_output_usd_total": [1000.0],
                "operating_value_added_usd_total": [300.0],
            }
        ),
    )

    construction = merge_construction_impacts(case_name, aidc, jedi)
    operating = merge_operating_impacts(case_name, aidc, jedi)

    assert not construction.empty
    assert not operating.empty
    assert set(construction["scenario"]) == {"low", "base", "high"}
    assert set(operating["scenario"]) == {"low", "base", "high"}
    assert not construction["scenario"].eq("jedi").any()
    assert (
        construction.loc[construction["tech"].eq("utility pv")]
        .groupby("scenario")["jobs_total"]
        .sum()
        .nunique()
        == 1
    )
    assert construction["jobs_total"].fillna(0).sum() > 0
    assert operating["jobs_total"].fillna(0).sum() > 0
    assert construction["case_name"].eq(case_name).all()
    assert operating["case_name"].eq(case_name).all()
    removed_columns = {
        "jobs_indirect_tcpu",
        "jobs_induced_tcpu",
        "jobs_indirect_professional_services",
        "jobs_induced_professional_services",
    }
    assert removed_columns.isdisjoint(operating.columns)


def test_write_outputs_creates_scenario_safe_files(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "scenario": ["low", "base", "high"],
            "jobs_total": [1.0, 2.0, 3.0],
        }
    )
    write_outputs(tmp_path, frame, frame)

    for scenario, expected in (("low", 1.0), ("base", 2.0), ("high", 3.0)):
        construction = pd.read_csv(
            tmp_path / f"construction_impacts_annual_{scenario}.csv"
        )
        operating = pd.read_csv(tmp_path / f"operating_impacts_annual_{scenario}.csv")
        assert construction["jobs_total"].sum() == expected
        assert operating["jobs_total"].sum() == expected
