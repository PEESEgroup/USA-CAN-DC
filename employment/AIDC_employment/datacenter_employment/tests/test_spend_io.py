from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ..campus_employment import (
    _add_construction_benchmark_warnings,
    _normalize_2024_usd,
    _write_public_audit_benchmarks,
    build_arg_parser,
)
from ..canada_inputs import SHARED_DATA, CanadaRegionalData
from ..spend_io import (
    DEFAULT_CAN_OPS_PROFILE_AUDIT_PATH,
    STANDARD_INDUSTRIES,
    ConstructionLocalization,
    IOSystem,
    SpendProfile,
    apply_construction_spend_io,
    apply_operations_spend_io,
)


@pytest.fixture(scope="module")
def io_system() -> IOSystem:
    return IOSystem.load()


@pytest.fixture(scope="module")
def profiles() -> SpendProfile:
    return SpendProfile.load()


@pytest.fixture(scope="module")
def canada_data() -> CanadaRegionalData:
    return CanadaRegionalData.load()


@pytest.fixture(scope="module")
def construction_localization() -> ConstructionLocalization:
    return ConstructionLocalization.load()


def test_extracted_multiplier_coverage_and_pce(io_system: IOSystem):
    standard = io_system.data[io_system.data["industry"].isin(STANDARD_INDUSTRIES)]
    us_regions = set(
        io_system.data.loc[
            io_system.data["source"].astype(str).str.contains("JEDI IMPLAN state I-O"),
            "region",
        ]
    )
    can_regions = set(
        standard.loc[standard["source"].astype(str).str.contains("StatCan"), "region"]
    )
    assert len(us_regions) == 51
    assert len(can_regions) == 10
    assert len(standard[standard["region"].isin(us_regions)]) == 51 * 14
    assert len(standard[standard["region"].isin(can_regions)]) == 10 * 14
    assert np.allclose(standard.groupby("region")["pce_share"].sum(), 1.0)


def test_canada_operating_profile_matches_statcan_audit_csv(profiles: SpendProfile):
    audit = pd.read_csv(DEFAULT_CAN_OPS_PROFILE_AUDIT_PATH).set_index("jedi_industry")
    rows = profiles.rows("CAN", "operations", "base")
    residual = rows[~rows["component"].isin(["direct_labor", "electricity"])].set_index(
        "jedi_industry"
    )
    assert np.allclose(
        residual["cost_share"].sort_index(),
        audit["cost_share_of_total_operating"].sort_index(),
    )
    assert residual["cost_share"].sum() == pytest.approx(0.45)


def test_price_year_conversion_and_margin_identity(io_system: IOSystem):
    demand = pd.DataFrame(
        {
            "component": ["building"],
            "producer_industry": ["construction"],
            "producer_demand_usd": [1_000_000.0],
        }
    )
    impact = io_system.apply("VA", demand).iloc[0]
    row = io_system.row("VA", "construction")
    assert impact.direct_jobs == pytest.approx(row.direct_mult / row.target_2022_factor)
    assert impact.direct_output_usd == pytest.approx(1_000_000.0)


def test_construction_anchor_classification_and_land_exclusion(
    io_system: IOSystem, profiles: SpendProfile
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030, 2030],
            "st": ["VA", "ON"],
            "country": ["USA", "CAN"],
            "scenario": ["base", "base"],
            "direct_construction_job_years": [100.0, 80.0],
        }
    )
    result, detail = apply_construction_spend_io(annual, io_system, profiles)
    assert result["direct_construction_job_years"].tolist() == [100.0, 80.0]
    assert np.allclose(result["direct_reconciliation_ratio"], 1.0)
    assert np.allclose(
        result["direct_construction_job_years"]
        + result["indirect_construction_job_years"]
        + result["induced_construction_job_years"],
        result["total_construction_job_years"],
    )
    excluded = detail[detail["component"].isin(["land", "other_capital"])]
    assert not excluded.empty
    assert excluded["producer_demand_usd"].eq(0).all()
    assert (detail["local_purchaser_spend_usd"] <= detail["purchaser_spend_usd"]).all()


def test_us_construction_main_result_uses_uniform_mn_conservative_rule(
    io_system: IOSystem,
    profiles: SpendProfile,
    construction_localization: ConstructionLocalization,
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030] * 4,
            "st": ["VA", "MN", "GA", "TX"],
            "country": ["USA"] * 4,
            "scenario": ["base"] * 4,
            "direct_construction_job_years": [1.0] * 4,
        }
    )
    result, detail = apply_construction_spend_io(
        annual,
        io_system,
        profiles,
        construction_localization=construction_localization,
    )
    assert np.allclose(
        detail["pre_localization_producer_demand_usd"],
        detail["producer_demand_usd"] + detail["excluded_leakage_usd"],
    )
    assert {
        "pre_localization_producer_demand_usd",
        "producer_retention_share",
        "excluded_leakage_usd",
        "localization_treatment",
        "localization_source",
    }.issubset(detail.columns)

    equipment = detail[
        detail["component"].isin(["computer_equipment", "cooling_and_electrical"])
    ]
    for region in ("VA", "MN", "GA", "TX"):
        selected = equipment[equipment["st"].eq(region)]
        assert (
            selected.loc[
                ~selected["producer_industry"].eq("tcpu"), "producer_demand_usd"
            ]
            .eq(0)
            .all()
        )
        assert (
            selected.loc[
                selected["producer_industry"].eq("tcpu"), "producer_demand_usd"
            ]
            .gt(0)
            .all()
        )
    assert (
        result["construction_spend_rule_id"].eq("us_uniform_mn_conservative_v1").all()
    )
    assert (
        result.set_index("st").loc["GA", "construction_audit_rule_id"]
        == "us_ga_equipment_excluded_audit_v1"
    )
    assert (
        result.set_index("st").loc["VA", "construction_audit_rule_id"]
        == "us_va_25pct_equipment_audit_v1"
    )
    assert (
        result["construction_io_calibration_status"].eq("uncalibrated_generic_io").all()
    )
    assert (
        result.set_index("st").loc["VA", "audit_modeled_direct_construction_job_years"]
        > 1
    )
    assert np.allclose(
        result["total_construction_job_years"],
        result["direct_construction_job_years"]
        + result["indirect_construction_job_years"]
        + result["induced_construction_job_years"],
    )


def test_exact_state_construction_benchmark_warnings(
    tmp_path,
    io_system: IOSystem,
    profiles: SpendProfile,
    construction_localization: ConstructionLocalization,
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030] * 3,
            "st": ["VA", "MN", "GA"],
            "country": ["USA"] * 3,
            "scenario": ["base"] * 3,
            "direct_construction_job_years": [1.0] * 3,
        }
    )
    result, _ = apply_construction_spend_io(
        annual,
        io_system,
        profiles,
        construction_localization=construction_localization,
    )
    result = _add_construction_benchmark_warnings(result)
    warning = result.set_index("st")["construction_benchmark_warning"]
    assert bool(warning.loc["MN"])
    assert not bool(warning.loc["GA"])
    assert not bool(warning.loc["VA"])

    _write_public_audit_benchmarks(result, pd.DataFrame(), tmp_path)
    report = pd.read_csv(tmp_path / "datacenter_public_audit_benchmarks.csv")
    base = report[report["scenario"].eq("base")].set_index("region")
    assert base.loc["MN", "audit_total_to_direct"] == pytest.approx(3575 / 2292)
    assert base.loc["GA", "audit_total_to_direct"] == pytest.approx(28350 / 15809)
    assert base.loc["VA", "audit_total_to_direct"] == pytest.approx(59047 / 35110)
    assert (base["result_rule_scope"] == "audit_only_same_scope").all()
    assert (base["main_result_rule_id"] == "us_uniform_mn_conservative_v1").all()
    assert base.loc["GA", "audit_rule_id"] == "us_ga_equipment_excluded_audit_v1"
    assert base.loc["VA", "audit_rule_id"] == "us_va_25pct_equipment_audit_v1"
    assert bool(base.loc["MN", "quality_warning"])
    assert not bool(base.loc["GA", "quality_warning"])
    assert not bool(base.loc["VA", "quality_warning"])


def test_operations_payroll_pce_and_electricity_exclusion(
    io_system: IOSystem, profiles: SpendProfile
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030, 2030],
            "st": ["VA", "ON"],
            "country": ["USA", "CAN"],
            "scenario": ["base", "base"],
            "direct_operating_jobs": [50.0, 40.0],
        }
    )
    load = pd.DataFrame({"st": ["VA", "ON"], "t": [2030, 2030], "Value": [100.0, 80.0]})
    result, detail, electricity = apply_operations_spend_io(
        annual, io_system, profiles, 0.726711915768642, load
    )
    assert set(detail["classification"]) == {"indirect", "payroll_induced"}
    assert result["electricity_excluded_from_total"].all()
    assert electricity["classification"].eq("excluded_from_campus_total").all()
    assert electricity["producer_demand_usd"].gt(0).all()
    assert np.allclose(
        result["direct_operating_jobs"]
        + result["indirect_operating_jobs"]
        + result["induced_operating_jobs"],
        result["total_operating_jobs"],
    )


def test_default_cli_method_is_public_bea_lq_io():
    args = build_arg_parser().parse_args([])
    assert args.indirect_method == "public_bea_lq_io"
    assert args.canada_spend_profile == "statcan_regional"
    assert args.construction_method == "lifecycle_intensity"


def test_removed_workers_per_mw_cli_has_migration_error(capsys):
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--construction-method", "workers_per_mw"])
    assert "use 'lifecycle_intensity'" in capsys.readouterr().err


def test_final_money_normalization_converts_every_spend_field_once():
    source = pd.DataFrame(
        {
            "country": ["CAN"],
            "total_spend_usd": [100.0],
            "local_final_demand_usd": [80.0],
            "producer_demand_usd": [70.0],
            "excluded_leakage_usd": [10.0],
            "electricity_spend_excluded_usd": [20.0],
            "electricity_price_2022_usd_per_mwh": [50.0],
        }
    )
    result = _normalize_2024_usd(source)
    factor = 1.0711889999239161
    for column, value in (
        ("total_spend_usd", 100.0),
        ("local_final_demand_usd", 80.0),
        ("producer_demand_usd", 70.0),
        ("excluded_leakage_usd", 10.0),
        ("electricity_spend_excluded_usd", 20.0),
        ("electricity_price_2024_usd_per_mwh", 50.0),
    ):
        assert result.loc[0, column] == pytest.approx(value * factor)
    assert "electricity_price_2022_usd_per_mwh" not in result
    assert result.loc[0, "currency"] == "USD"
    assert result.loc[0, "price_year"] == 2024
    with pytest.raises(ValueError, match="refusing double conversion"):
        _normalize_2024_usd(result)


def test_canada_regional_inputs_cover_ten_provinces_without_us_proxy(
    canada_data: CanadaRegionalData, io_system: IOSystem
):
    assert canada_data.profiles["region"].nunique() == 10
    assert set(canada_data.profiles["phase"]) == {"construction", "operations"}
    assert not canada_data.profiles["quality_flag"].str.contains("us_proxy").any()
    assert not canada_data.profiles["quality_flag"].eq("unresolved").any()
    assert set(io_system.margins["country"]) == {"USA"}
    sums = canada_data.margins.groupby(["region", "statcan_product"])[
        "factor_share"
    ].sum()
    assert np.allclose(sums, 1.0)


def test_canada_construction_uses_tangible_capex_scope(
    io_system: IOSystem,
    profiles: SpendProfile,
    canada_data: CanadaRegionalData,
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030],
            "st": ["ON"],
            "country": ["CAN"],
            "scenario": ["base"],
            "direct_construction_job_years": [80.0],
        }
    )
    result, detail = apply_construction_spend_io(
        annual, io_system, profiles, canada_data=canada_data
    )
    row = result.iloc[0]
    assert row.direct_construction_job_years == 80.0
    assert row.direct_reconciliation_ratio == pytest.approx(1.0)
    assert row.spend_scope == "canada_tangible_capex_ex_land_ip"
    assert row.spend_profile_id == "statcan_regional_v2"
    assert row.equipment_to_construction_ratio == pytest.approx(3.4)
    assert row.gross_land_capex_usd == pytest.approx(0.06 * row.gross_campus_capex_usd)
    assert row.gross_other_capex_usd == pytest.approx(0.06 * row.gross_campus_capex_usd)
    assert "land" not in set(detail["component"])
    assert (detail["local_purchaser_spend_usd"] <= detail["purchaser_spend_usd"]).all()


def test_canada_operations_use_dc_calibration_and_tariff_crosscheck(
    io_system: IOSystem,
    profiles: SpendProfile,
    canada_data: CanadaRegionalData,
):
    annual = pd.DataFrame(
        {
            "impact_year": [2030],
            "st": ["ON"],
            "country": ["CAN"],
            "scenario": ["base"],
            "direct_operating_jobs": [40.0],
        }
    )
    load = pd.DataFrame({"st": ["ON"], "t": [2030], "Value": [80.0]})
    result, detail, electricity = apply_operations_spend_io(
        annual,
        io_system,
        profiles,
        0.01,
        load,
        canada_data=canada_data,
    )
    row = result.iloc[0]
    price = canada_data.electricity_price("ON")
    assert row.direct_operating_jobs == 40.0
    assert row.spend_scale_method == "dc_output_calibrated_non_electric_composition"
    assert row.employee_wage_share == pytest.approx(
        canada_data.employee_wage_share("ON")
    )
    assert row.employee_wage_share != pytest.approx(0.726711915768642)
    assert row.direct_operating_output_usd == pytest.approx(
        row.direct_operating_employee_compensation_usd / 0.15
    )
    assert row.direct_operating_value_added_usd == pytest.approx(
        row.direct_operating_output_usd * (997 / 2710)
    )
    assert electricity.iloc[0].purchaser_spend_usd == pytest.approx(
        0.40 * row.direct_operating_output_usd
    )
    assert electricity.iloc[0].load_tariff_crosscheck_usd == pytest.approx(
        80.0 * 8760.0 * price
    )
    assert electricity["classification"].eq("excluded_from_campus_total").all()
    assert set(detail["classification"]) == {"indirect", "payroll_induced"}


def test_canada_large_power_currency_conversion(canada_data: CanadaRegionalData):
    prices = canada_data.electricity_prices.set_index("region")
    on = prices.loc["ON"]
    assert on.electricity_price_2022_usd_per_mwh == pytest.approx(
        on.electricity_price_2022_cad_per_mwh / on.cad_per_usd_2022
    )
    assert on.cad_per_usd_2022 == pytest.approx(1.3013)


def test_canada_wage_validation_is_complete_and_warning_only():
    validation = pd.read_csv(SHARED_DATA / "canada_wage_validation.csv")
    assert validation["region"].nunique() == 10
    assert validation["io_to_seph_ratio"].gt(0).all()
    outside = ~validation["io_to_seph_ratio"].between(0.75, 1.25)
    assert validation["warning"].eq(outside).all()
