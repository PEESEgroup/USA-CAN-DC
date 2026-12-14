import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
JEDI_POSTPROCESS_DIR = REPO_ROOT / "employment" / "JEDI_postprocess"
CANADA_DATA_DIR = JEDI_POSTPROCESS_DIR / "Canada_data"
CANADA_DATA_PATCH_DIR = JEDI_POSTPROCESS_DIR / "Canada_data_patch"
sys.path.insert(0, str(JEDI_POSTPROCESS_DIR))
sys.path.insert(0, str(CANADA_DATA_DIR))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


case_jedi = load_module(
    "case_construction_jedi", JEDI_POSTPROCESS_DIR / "case_construction_jedi.py"
)
merge_jedi = load_module(
    "merge_canada_into_jedi", CANADA_DATA_DIR / "merge_canada_into_jedi.py"
)
wage_patch = load_module(
    "compute_provincial_transmission_wages",
    CANADA_DATA_PATCH_DIR / "compute_provincial_transmission_wages.py",
)


def impact_breakdown(base: float) -> dict[str, list[float]]:
    return {
        "direct": [base, base + 1.0, base + 2.0, base + 3.0],
        "indirect": [base + 4.0, base + 5.0, base + 6.0, base + 7.0],
        "induced": [base + 8.0, base + 9.0, base + 10.0, base + 11.0],
        "total": [
            3.0 * base + 12.0,
            3.0 * base + 15.0,
            3.0 * base + 18.0,
            3.0 * base + 21.0,
        ],
    }


def test_canada_supported_techs_base_us_dir_only_allows_offshore():
    techs = case_jedi.canada_supported_techs(case_jedi.JEDI_DIR)
    assert techs == {"offshore wind"}


def test_spread_construction_impacts_keeps_full_range_by_default_and_handles_empty():
    # A three-year project online in 2026 is constructed in 2023-2025 regardless of solve gaps.
    raw = pd.DataFrame(
        [
            {
                "online_year": 2026,
                "workbook_year_is_proxy": False,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "proxy_region_used": "",
                "weather_proxy_used": "",
                "build_mw": 100.0,
                "build_years": 3,
                "construction_start_year": 2023,
                "construction_jobs_fte_total": 30.0,
                "construction_earnings_usd_total": 300.0,
                "construction_output_usd_total": 600.0,
                "construction_value_added_usd_total": 150.0,
                "construction_jobs_fte_direct": 12.0,
                "construction_jobs_fte_indirect": 9.0,
                "construction_jobs_fte_induced": 9.0,
            }
        ]
    )

    annual = case_jedi.spread_construction_impacts(raw, modeled_years=[2023, 2026])

    assert annual["impact_year"].tolist() == [2023, 2024, 2025]
    assert annual["construction_jobs_fte"].tolist() == [10.0, 10.0, 10.0]
    assert annual["construction_jobs_fte_direct"].tolist() == [4.0, 4.0, 4.0]
    assert annual["construction_jobs_fte_indirect"].tolist() == [3.0, 3.0, 3.0]
    assert annual["construction_jobs_fte_induced"].tolist() == [3.0, 3.0, 3.0]
    assert case_jedi.spread_construction_impacts(
        pd.DataFrame(), modeled_years=[2023, 2026]
    ).empty


def test_spread_construction_impacts_can_apply_min_output_year_filter():
    # A three-year project online in 2025 is constructed in 2022-2024.
    raw = pd.DataFrame(
        [
            {
                "online_year": 2025,
                "workbook_year_is_proxy": False,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "proxy_region_used": "",
                "weather_proxy_used": "",
                "build_mw": 100.0,
                "build_years": 3,
                "construction_start_year": 2022,
                "construction_jobs_fte_total": 30.0,
                "construction_earnings_usd_total": 300.0,
                "construction_output_usd_total": 600.0,
                "construction_value_added_usd_total": 150.0,
            }
        ]
    )

    annual = case_jedi.spread_construction_impacts(
        raw, modeled_years=[2022, 2025], min_output_impact_year=2024
    )

    assert annual["impact_year"].tolist() == [2024]
    assert annual["construction_jobs_fte"].tolist() == [10.0]


def test_spread_construction_impacts_uses_build_years_not_solve_gap():
    raw = pd.DataFrame(
        [
            {
                "online_year": 2028,
                "workbook_year_is_proxy": False,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "proxy_region_used": "",
                "weather_proxy_used": "",
                "build_mw": 100.0,
                "build_years": 2,
                "construction_start_year": 2026,
                "construction_jobs_fte_total": 30.0,
                "construction_earnings_usd_total": 300.0,
                "construction_output_usd_total": 600.0,
                "construction_value_added_usd_total": 150.0,
            }
        ]
    )

    annual = case_jedi.spread_construction_impacts(
        raw, modeled_years=[2020, 2025, 2028]
    )

    assert annual["impact_year"].tolist() == [2026, 2027]
    assert annual["construction_jobs_fte"].tolist() == [15.0, 15.0]


def test_write_lookup_supports_empty_template_list(tmp_path: Path):
    output_path = tmp_path / "canada_state_lookup.xlsx"

    merge_jedi.write_lookup([], output_path)

    written = pd.read_excel(output_path)
    assert written.empty
    assert written.columns.tolist() == [
        "State",
        "Abbr",
        "Caps",
        "Country",
        "JEDIName",
        "onwind_region_proxy",
        "onwind_default_state_proxy",
        "offwind_analysis_area_proxy",
        "offwind_project_area_proxy",
        "offwind_orbit_region_proxy",
        "offwind_weather_proxy",
        "proxy_notes",
    ]


def test_spread_operating_impacts_keeps_full_range_by_default():
    raw = pd.DataFrame(
        [
            {
                "online_year": 2023,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "build_mw": 100.0,
                "operating_jobs_fte_annual": 2.0,
                "operating_earnings_usd_annual": 20.0,
                "operating_output_usd_annual": 30.0,
                "operating_value_added_usd_annual": 40.0,
                "operating_jobs_fte_direct_annual": 0.5,
                "operating_jobs_fte_indirect_annual": 0.75,
                "operating_jobs_fte_induced_annual": 0.75,
            }
        ]
    )
    cap = pd.DataFrame(
        [
            {"i": "upv_1", "t": 2023, "Value": 100.0, "st": "NY", "country": "USA"},
            {"i": "upv_1", "t": 2027, "Value": 50.0, "st": "NY", "country": "USA"},
        ]
    )

    annual = case_jedi.spread_operating_impacts(
        raw, cap=cap, modeled_years=[2023, 2027]
    )

    assert annual["impact_year"].tolist() == [2023, 2024, 2025, 2026, 2027]
    assert annual["operating_jobs_fte_direct"].tolist() == [
        0.5,
        0.4375,
        0.375,
        0.3125,
        0.25,
    ]
    assert annual["operating_stock_mw"].tolist() == [100.0, 87.5, 75.0, 62.5, 50.0]


def test_spread_operating_impacts_can_apply_min_output_year_filter():
    raw = pd.DataFrame(
        [
            {
                "online_year": 2023,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "build_mw": 100.0,
                "operating_jobs_fte_annual": 2.0,
                "operating_earnings_usd_annual": 20.0,
                "operating_output_usd_annual": 30.0,
                "operating_value_added_usd_annual": 40.0,
            }
        ]
    )
    cap = pd.DataFrame(
        [
            {"i": "upv_1", "t": 2023, "Value": 100.0, "st": "NY", "country": "USA"},
            {"i": "upv_1", "t": 2027, "Value": 100.0, "st": "NY", "country": "USA"},
        ]
    )

    annual = case_jedi.spread_operating_impacts(
        raw, cap=cap, modeled_years=[2023, 2027], min_output_impact_year=2025
    )

    assert annual["impact_year"].tolist() == [2025, 2026, 2027]


def test_spread_operating_impacts_preserves_stock_when_intensity_is_missing():
    raw = pd.DataFrame(
        [
            {
                "online_year": 2023,
                "st": "NY",
                "country": "USA",
                "state_name": "New York",
                "tech": "utility pv",
                "build_mw": 100.0,
                "operating_jobs_fte_annual": 2.0,
            }
        ]
    )
    cap = pd.DataFrame(
        [
            {"i": "csp1", "t": 2023, "Value": 25.0, "st": "AZ", "country": "USA"},
            {"i": "csp1", "t": 2027, "Value": 20.0, "st": "AZ", "country": "USA"},
        ]
    )

    annual = case_jedi.spread_operating_impacts(
        raw, cap=cap, modeled_years=[2023, 2027]
    )

    assert annual["operating_stock_mw"].iloc[0] == 25.0
    assert annual["operating_intensity_source"].eq("missing").all()
    assert annual["operating_jobs_fte"].isna().all()


def test_spread_operating_impacts_uses_fixed_capacity_and_actual_generation():
    base = {
        "online_year": 2025,
        "st": "TX",
        "country": "USA",
        "state_name": "Texas",
        "tech": "ng-cc",
        "build_mw": 100.0,
        "capacity_factor": 0.5,
        "operating_response_id": "response_0",
    }
    raw = pd.DataFrame(
        [
            {
                **base,
                "operating_response_anchor": "actual",
                "operating_jobs_fte_annual": 20.0,
            },
            {
                **base,
                "operating_response_anchor": "cf0",
                "operating_jobs_fte_annual": 10.0,
            },
            {
                **base,
                "operating_response_anchor": "cf1",
                "operating_jobs_fte_annual": 30.0,
            },
        ]
    )
    cap = pd.DataFrame(
        [{"i": "gas-CC", "t": 2025, "Value": 100.0, "st": "TX", "country": "USA"}]
    )
    gen = pd.DataFrame(
        [{"i": "gas-CC", "t": 2025, "Value": 438_000.0, "st": "TX", "country": "USA"}]
    )

    annual = case_jedi.spread_operating_impacts(
        raw, cap=cap, gen=gen, modeled_years=[2025], min_output_impact_year=None
    )

    assert annual.loc[0, "operating_response_method"] == "jedi_cf0_cf1"
    assert annual.loc[0, "actual_capacity_factor"] == 0.5
    assert annual.loc[0, "operating_jobs_fte"] == pytest.approx(20.0)
    assert annual.loc[0, "operating_jobs_fte_fixed_per_mw"] == pytest.approx(0.1)


def test_spread_operating_impacts_uses_piecewise_response_when_jedi_is_nonlinear():
    base = {
        "online_year": 2025,
        "st": "TX",
        "country": "USA",
        "state_name": "Texas",
        "tech": "ng-cc",
        "build_mw": 100.0,
        "capacity_factor": 0.5,
        "operating_response_id": "response_0",
    }
    raw = pd.DataFrame(
        [
            {
                **base,
                "operating_response_anchor": "actual",
                "operating_jobs_fte_annual": 18.0,
            },
            {
                **base,
                "operating_response_anchor": "cf0",
                "operating_jobs_fte_annual": 10.0,
            },
            {
                **base,
                "operating_response_anchor": "cf1",
                "operating_jobs_fte_annual": 30.0,
            },
        ]
    )
    cap = pd.DataFrame(
        [{"i": "gas-CC", "t": 2025, "Value": 100.0, "st": "TX", "country": "USA"}]
    )
    gen = pd.DataFrame(
        [{"i": "gas-CC", "t": 2025, "Value": 219_000.0, "st": "TX", "country": "USA"}]
    )

    annual = case_jedi.spread_operating_impacts(
        raw, cap=cap, gen=gen, modeled_years=[2025], min_output_impact_year=None
    )

    assert annual.loc[0, "operating_response_method"] == "jedi_piecewise_cf"
    assert bool(annual.loc[0, "operating_response_nonlinear_flag"])
    assert annual.loc[0, "operating_jobs_fte"] == pytest.approx(14.0)


def test_pumped_storage_capacity_factor_uses_gross_discharge_not_net_generation():
    hierarchy = pd.DataFrame([{"r": "TX", "st": "TX", "country": "USA"}])
    cap = pd.DataFrame(
        [
            {
                "i": "pumped-hydro",
                "r": "TX",
                "t": 2025,
                "Value": 100.0,
                "st": "TX",
                "country": "USA",
            }
        ]
    )
    stor_inout = pd.DataFrame(
        [
            {
                "i": "pumped-hydro",
                "v": "init",
                "r": "TX",
                "t": 2025,
                "*": "IN",
                "Value": 500_000.0,
            },
            {
                "i": "pumped-hydro",
                "v": "init",
                "r": "TX",
                "t": 2025,
                "*": "out",
                "Value": 438_000.0,
            },
        ]
    )
    result = case_jedi.build_pumped_storage_capacity_factor_overrides(
        hierarchy, None, None, stor_inout=stor_inout, cap=cap
    )
    assert result.loc[0, "capacity_factor"] == pytest.approx(0.5)


def test_write_hydro_inputs_uses_supported_project_type_and_simple_mode():
    class FakeRange:
        def __init__(self, store, addr):
            self.store = store
            self.addr = addr

        @property
        def value(self):
            return self.store.get(self.addr)

        @value.setter
        def value(self, new_value):
            self.store[self.addr] = new_value

    class FakeSheet:
        def __init__(self):
            self.store = {}

        def range(self, addr):
            return FakeRange(self.store, addr)

    class FakeBook:
        def __init__(self):
            self.sheets = {"ProjectData": FakeSheet()}

    book = FakeBook()
    event = {
        "state_name": "California",
        "construction_start_year_workbook": 2028,
        "tech": "hydro",
        "nameplate_value": 100.0,
        "money_year": 2010,
        "const_period_months": 36,
        "capacity_factor": 0.4,
    }

    case_jedi.write_hydro_inputs(book, event)

    store = book.sheets["ProjectData"].store
    assert store["B22"] == "Simple"
    assert store["B18"] == "New Site"


def test_inject_onwind_defaultdata_region_lookup_extends_lookup_table():
    wb = Workbook()
    ws = wb.active
    ws.title = "DefaultData"
    ws["C244"] = "=VLOOKUP(C243,C248:D297,2,FALSE)"
    ws["B248"] = "Colorado"
    ws["C248"] = "=UPPER(B248)"
    ws["D248"] = "Interior"
    ws["B297"] = "Wyoming"
    ws["C297"] = "=UPPER(B297)"
    ws["D297"] = "Interior"

    templates = [
        {
            "province_name": "Alberta",
            "onwind_proxy": {
                "region_proxy": "Interior",
            },
        }
    ]

    merge_jedi.inject_onwind_defaultdata_region_lookup(wb, templates)

    assert ws["B298"].value == "Alberta"
    assert ws["C298"].value == "=UPPER(B298)"
    assert ws["D298"].value == "Interior"
    assert ws["C244"].value == "=VLOOKUP(C243,C248:D298,2,FALSE)"


def test_force_exact_hlookup_only_changes_targeted_three_argument_calls():
    formula = "=HLOOKUP(A1,'Multipliers'!$D$4:$BO$18,2)"
    assert merge_jedi._force_exact_hlookup(formula, ("'Multipliers'!",)) == (
        "=HLOOKUP(A1,'Multipliers'!$D$4:$BO$18,2,FALSE)"
    )
    exact = "=HLOOKUP(A1,'Multipliers'!$D$4:$BO$18,2,FALSE)"
    assert merge_jedi._force_exact_hlookup(exact, ("'Multipliers'!",)) == exact
    unrelated = "=HLOOKUP(A1,'Other'!$D$4:$BO$18,2)"
    assert merge_jedi._force_exact_hlookup(unrelated, ("'Multipliers'!",)) == unrelated


def test_canada_transmission_wage_patch_is_complete_and_canada_only():
    patch = pd.read_csv(CANADA_DATA_PATCH_DIR / "canada_transmission_wage_patch.csv")

    assert len(patch) == 30
    assert set(patch["province"]) == set(wage_patch.PROVINCES)
    assert set(patch["jedi_wage_role"]) == set(wage_patch.ROLES)
    assert not patch.duplicated(["province", "jedi_wage_role"]).any()
    assert patch["hourly_wage_cad_2022"].gt(0).all()
    assert patch["hourly_wage_usd_2022"].gt(0).all()
    # Both published columns are independently rounded to four decimals.
    assert (
        (patch["hourly_wage_cad_2022"] / 1.30 - patch["hourly_wage_usd_2022"])
        .abs()
        .max()
        <= 0.0001
    )
    assert set(patch["data_basis"]) <= {
        "statcan_province_exact_noc",
        "statcan_canada_noc_scaled_by_province_all_occupations",
    }


def test_all_canada_templates_contain_three_transmission_wage_roles():
    templates, _ = merge_jedi.load_template_bundle(CANADA_DATA_DIR)

    assert len(templates) == 10
    for template in templates:
        assert set(template["transmission_wages"]) == set(wage_patch.ROLES)
        index = template["provincial_wage_index"]
        assert 0.75 < float(index["province_index_to_canada"]) < 1.25
        assert str(index["source_table"]) == "Statistics Canada 14-10-0444-01"


def test_prepare_supported_builds_resolves_canada_onwind_state_caps_from_proxy():
    # The JEDI onshore wind workbook's labor/cost default table only recognizes US state
    # names. Writing a Canadian province's own state_caps (e.g. "QUEBEC") into the workbook
    # used to make Excel's approximate-match lookup silently fall back to an unrelated US
    # state instead of the calibrated proxy state in onwind_default_state_proxy. This test
    # locks in that state_caps is resolved from the proxy state for Canada onshore wind.
    state_lookup = case_jedi.load_state_lookup(case_jedi.CANADA_LOOKUP_PATH)

    coverage = pd.DataFrame(
        [
            {
                "st": "QC",
                "country": "Canada",
                "status": "supported",
                "Value": 100.0,
                "mapped_tech": "land-based wind",
                "t": 2030,
            },
            {
                "st": "PE",
                "country": "Canada",
                "status": "supported",
                "Value": 10.0,
                "mapped_tech": "land-based wind",
                "t": 2030,
            },
            {
                "st": "NY",
                "country": "USA",
                "status": "supported",
                "Value": 50.0,
                "mapped_tech": "land-based wind",
                "t": 2030,
            },
        ]
    )
    capacity_factors = pd.DataFrame(
        [
            {
                "st": "QC",
                "country": "Canada",
                "mapped_tech": "land-based wind",
                "t": 2030,
                "capacity_factor": 0.3,
            },
            {
                "st": "PE",
                "country": "Canada",
                "mapped_tech": "land-based wind",
                "t": 2030,
                "capacity_factor": 0.3,
            },
            {
                "st": "NY",
                "country": "USA",
                "mapped_tech": "land-based wind",
                "t": 2030,
                "capacity_factor": 0.3,
            },
        ]
    )
    build_years = pd.DataFrame(
        [{"i_x": "land-based wind", "t_online": 2030, "construction_time": 3}]
    )
    nameplates = pd.DataFrame(
        [
            {"state": "QC", "tech": "land-based wind", "nameplate_value": 100.0},
            {"state": "PE", "tech": "land-based wind", "nameplate_value": 100.0},
            {"state": "NY", "tech": "land-based wind", "nameplate_value": 100.0},
        ]
    )
    gas_share = pd.DataFrame(
        [{"st": st, "local_gas_pct": 0.0} for st in ("QC", "PE", "NY")]
    )
    coal_share = pd.DataFrame(
        [{"st": st, "local_coal_pct": 0.0} for st in ("QC", "PE", "NY")]
    )

    result = case_jedi.prepare_supported_builds(
        coverage,
        capacity_factors,
        build_years,
        nameplates,
        gas_share,
        coal_share,
        state_lookup,
    ).set_index("st")

    # PE and QC proxy to different US states (Maine and New York respectively) and must
    # resolve to different, exactly-matching state_caps values -- not collapse to the same
    # (previously both fell through to an unrelated Pennsylvania approximate match).
    assert result.loc["PE", "state_caps"] == "MAINE"
    assert result.loc["QC", "state_caps"] == "NEW YORK"
    assert result.loc["PE", "onwind_province_state_caps"] == "PRINCE EDWARD ISLAND"
    assert result.loc["QC", "onwind_province_state_caps"] == "QUEBEC"
    # US events are untouched: no proxy substitution, no original-province bookkeeping.
    assert result.loc["NY", "state_caps"] == "NEW YORK"
    assert result.loc["NY", "onwind_province_state_caps"] == ""


def test_build_capacity_factor_table_prefers_avg_cf_and_falls_back_to_cap_gen():
    hierarchy = pd.DataFrame(
        [
            {"r": "CA_N_CAISO", "st": "CA", "country": "USA"},
            {"r": "WA", "st": "WA", "country": "USA"},
        ]
    )
    cap_new = pd.DataFrame(
        [
            {"i": "Gas-CT", "v": "new1", "r": "CA_N_CAISO", "t": 2030, "Value": 100.0},
            {"i": "Gas-CT", "v": "new2", "r": "CA_N_CAISO", "t": 2030, "Value": 50.0},
            {"i": "Gas-CT", "v": "new2", "r": "WA", "t": 2030, "Value": 80.0},
        ]
    )
    avg_cf = pd.DataFrame(
        [
            {"i": "Gas-CT", "v": "new1", "r": "CA_N_CAISO", "t": 2030, "Value": 0.2},
            {"i": "Gas-CT", "v": "new2", "r": "CA_N_CAISO", "t": 2030, "Value": 0.8},
        ]
    )
    cap = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "CA_N_CAISO",
                "t": 2030,
                "Value": 150.0,
                "st": "CA",
                "country": "USA",
            },
            {
                "i": "Gas-CT",
                "r": "WA",
                "t": 2030,
                "Value": 80.0,
                "st": "WA",
                "country": "USA",
            },
        ]
    )
    gen = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "CA_N_CAISO",
                "t": 2030,
                "Value": 0.0,
                "st": "CA",
                "country": "USA",
            },
            {
                "i": "Gas-CT",
                "r": "WA",
                "t": 2030,
                "Value": 80.0 * 8760.0 * 0.5,
                "st": "WA",
                "country": "USA",
            },
        ]
    )

    result = case_jedi.build_capacity_factor_table(
        hierarchy, cap_new, cap, gen, avg_cf
    ).set_index(["st", "t"])

    # CA should use avg_cf.csv weighted by raw build MW: (100*0.2 + 50*0.8) / 150 = 0.4
    assert result.loc[("CA", 2030), "capacity_factor"] == 0.4
    # WA has no avg_cf row, so it should fall back to cap/gen-derived CF.
    assert result.loc[("WA", 2030), "capacity_factor"] == 0.5


def test_build_capacity_factor_table_prefers_ivrt_fallback_over_annual():
    hierarchy = pd.DataFrame([{"r": "WA", "st": "WA", "country": "USA"}])
    cap_new = pd.DataFrame(
        [{"i": "Gas-CT", "v": "new2", "r": "WA", "t": 2030, "Value": 80.0}]
    )
    cap = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "WA",
                "t": 2030,
                "Value": 80.0,
                "st": "WA",
                "country": "USA",
            }
        ]
    )
    gen = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "WA",
                "t": 2030,
                "Value": 80.0 * 8760.0 * 0.1,
                "st": "WA",
                "country": "USA",
            }
        ]
    )
    cap_ivrt = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "v": "new2",
                "r": "WA",
                "t": 2030,
                "Value": 80.0,
                "st": "WA",
                "country": "USA",
            }
        ]
    )
    gen_ivrt = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "v": "new2",
                "r": "WA",
                "t": 2030,
                "Value": 80.0 * 8760.0 * 0.6,
                "st": "WA",
                "country": "USA",
            }
        ]
    )

    result = case_jedi.build_capacity_factor_table(
        hierarchy,
        cap_new,
        cap,
        gen,
        None,
        cap_ivrt,
        gen_ivrt,
    ).set_index(["st", "t"])

    # The ivrt fallback should win over the annual cap/gen fallback.
    assert result.loc[("WA", 2030), "capacity_factor"] == 0.6


def test_build_capacity_factor_table_uses_gas_ct_region_year_ivrt_proxy_for_missing_new_vintage():
    hierarchy = pd.DataFrame([{"r": "IN", "st": "IN", "country": "USA"}])
    cap_new = pd.DataFrame(
        [{"i": "Gas-CT", "v": "new2", "r": "IN", "t": 2026, "Value": 100.0}]
    )
    cap = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "IN",
                "t": 2026,
                "Value": 150.0,
                "st": "IN",
                "country": "USA",
            }
        ]
    )
    gen = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "r": "IN",
                "t": 2026,
                "Value": 0.0,
                "st": "IN",
                "country": "USA",
            }
        ]
    )
    cap_ivrt = pd.DataFrame(
        [
            {
                "i": "Gas-CT",
                "v": "init-1",
                "r": "IN",
                "t": 2026,
                "Value": 50.0,
                "st": "IN",
                "country": "USA",
            },
            {
                "i": "Gas-CT",
                "v": "new2",
                "r": "IN",
                "t": 2026,
                "Value": 100.0,
                "st": "IN",
                "country": "USA",
            },
        ]
    )
    gen_ivrt = pd.DataFrame(
        [
            # Region-year Gas-CT generation exists, but none is assigned to the new2 vintage row.
            {
                "i": "Gas-CT",
                "v": "init-1",
                "r": "IN",
                "t": 2026,
                "Value": 150.0 * 8760.0 * 0.4,
                "st": "IN",
                "country": "USA",
            }
        ]
    )

    result = case_jedi.build_capacity_factor_table(
        hierarchy,
        cap_new,
        cap,
        gen,
        None,
        cap_ivrt,
        gen_ivrt,
    ).set_index(["st", "t"])

    # Direct new-vintage ivrt gen is missing, so use region-year Gas-CT ivrt CF:
    # (150 MW total region-year cap, all carrying 0.4 CF generation) => proxy CF 0.4
    assert result.loc[("IN", 2026), "capacity_factor"] == 0.4


def test_build_result_row_zeroes_small_onshore_operating_impacts():
    spec = case_jedi.supported_workbooks()["land-based wind"]
    event = {
        "tech": "land-based wind",
        "nameplate_value": 10.8,
        "project_scale_factor": 1.0,
    }

    row = case_jedi.build_result_row(
        spec,
        event,
        construction_breakdown=impact_breakdown(1.0),
        operating_breakdown=impact_breakdown(2.0),
    )

    assert row["construction_jobs_fte_total"] == 15.0
    assert row["construction_jobs_fte_direct"] == 1.0
    assert row["construction_jobs_fte_indirect"] == 5.0
    assert row["construction_jobs_fte_induced"] == 9.0
    assert row["operating_jobs_fte_annual"] == 0.0
    assert row["operating_jobs_fte_direct_annual"] == 0.0
    assert row["operating_jobs_fte_indirect_annual"] == 0.0
    assert row["operating_jobs_fte_induced_annual"] == 0.0
    assert row["operating_earnings_usd_annual"] == 0.0
    assert row["operating_output_usd_annual"] == 0.0
    assert row["operating_value_added_usd_annual"] == 0.0


def test_build_result_row_scales_full_breakdown_and_preserves_total_aliases():
    spec = case_jedi.supported_workbooks()["utility pv"]
    row = case_jedi.build_result_row(
        spec,
        {"tech": "utility pv", "project_scale_factor": 2.0},
        construction_breakdown=impact_breakdown(1.0),
        operating_breakdown=impact_breakdown(2.0),
    )

    assert row["construction_jobs_fte_direct"] == 2.0
    assert row["construction_jobs_fte_indirect"] == 10.0
    assert row["construction_jobs_fte_induced"] == 18.0
    assert row["construction_jobs_fte_total"] == 30.0
    assert row["operating_jobs_fte_direct_annual"] == 4.0
    assert row["operating_jobs_fte_indirect_annual"] == 12.0
    assert row["operating_jobs_fte_induced_annual"] == 20.0
    assert row["operating_jobs_fte_total_annual"] == 36.0
    assert row["operating_jobs_fte_annual"] == row["operating_jobs_fte_total_annual"]
