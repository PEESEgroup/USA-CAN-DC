"""Tests for GeoMultiplierTable lookup, point-estimate triplets,
and apply_multipliers Series broadcasting."""

import pandas as pd
import pytest

from ..assumptions import GeoMultiplierTable, _point_triplet
from ..multipliers import apply_multipliers, build_geo_multiplier_series


# ---------------------------------------------------------------------------
# GeoMultiplierTable unit tests (no XLSM or external CSV dependency)
# ---------------------------------------------------------------------------


def _make_geo_table() -> GeoMultiplierTable:
    """Build a minimal GeoMultiplierTable from synthetic test data."""
    data = pd.DataFrame(
        [
            # VA: all three industries present
            {
                "region": "VA",
                "industry": "construction",
                "total_to_direct": 1.69,
                "source": "test",
            },
            {
                "region": "VA",
                "industry": "tcpu",
                "total_to_direct": 3.00,
                "source": "test",
            },
            {
                "region": "VA",
                "industry": "professional_services",
                "total_to_direct": 2.80,
                "source": "test",
            },
            # MN: construction + ops industries all present
            {
                "region": "MN",
                "industry": "construction",
                "total_to_direct": 1.56,
                "source": "test",
            },
            {
                "region": "MN",
                "industry": "tcpu",
                "total_to_direct": 2.10,
                "source": "test",
            },
            {
                "region": "MN",
                "industry": "professional_services",
                "total_to_direct": 1.90,
                "source": "test",
            },
        ]
    )
    return GeoMultiplierTable(data)


def test_geo_table_construction_known_region():
    geo = _make_geo_table()
    triplet = geo.constr_triplet("VA")
    assert abs(triplet.base - 1.69) < 1e-9
    assert triplet.low == triplet.base
    assert triplet.high == triplet.base


def test_geo_table_construction_lookup_roundtrip():
    geo = _make_geo_table()
    assert abs(geo.constr_triplet("VA").base - 1.69) < 1e-6


def test_geo_table_operations_weighted_average():
    """Operations triplet base = mean(TCPU=3.0, ProfServices=2.8) = 2.9 for Virginia."""
    geo = _make_geo_table()
    triplet = geo.ops_triplet("VA")
    assert abs(triplet.base - 2.9) < 1e-9


def test_data_center_specific_rows_take_precedence_over_legacy_proxies():
    data = pd.DataFrame(
        [
            {
                "region": "TX",
                "industry": "construction",
                "direct_mult": 5.0,
                "indirect_mult": 2.0,
                "induced_mult": 1.0,
                "total_to_direct": 1.6,
                "source": "legacy",
                "multiplier_data_year": 2014,
            },
            {
                "region": "TX",
                "industry": "tcpu",
                "total_to_direct": 3.0,
                "source": "legacy",
                "multiplier_data_year": 2014,
            },
            {
                "region": "TX",
                "industry": "professional_services",
                "total_to_direct": 2.0,
                "source": "legacy",
                "multiplier_data_year": 2014,
            },
            {
                "region": "TX",
                "industry": "datacenter_construction",
                "direct_mult": 100.0,
                "indirect_mult": 30.0,
                "induced_mult": 40.0,
                "total_to_direct": 1.7,
                "source": "public audit",
                "multiplier_data_year": 2023,
            },
            {
                "region": "TX",
                "industry": "datacenter_operations",
                "direct_mult": 100.0,
                "indirect_mult": 80.0,
                "induced_mult": 90.0,
                "total_to_direct": 2.7,
                "source": "public audit",
                "multiplier_data_year": 2023,
            },
        ]
    )
    geo = GeoMultiplierTable(data)

    assert geo.constr_scalar("TX", "base") == pytest.approx(1.7)
    assert geo.ops_scalar("TX", "base") == pytest.approx(2.7)
    assert geo.constr_indirect_scalar("TX", "base") == pytest.approx(0.3)
    assert geo.ops_induced_scalar("TX", "base") == pytest.approx(0.9)
    assert geo.job_multiplier_industry("TX", "operations") == ("datacenter_operations")
    assert geo.job_multiplier_source("TX", "operations") == "public audit"
    assert geo.job_multiplier_data_year("TX", "operations") == "2023"


def test_default_public_multiplier_tables_contain_sector_matched_rows():
    geo = GeoMultiplierTable.load()

    assert geo.job_multiplier_industry("TX", "operations") == ("datacenter_operations")
    assert geo.ops_scalar("TX", "base") == pytest.approx(2.6854901961)
    assert geo.job_multiplier_industry("ON", "construction") == (
        "datacenter_construction"
    )
    assert geo.constr_scalar("ON", "base") == pytest.approx(1.9480446927)
    assert geo.ops_scalar("ON", "base") == pytest.approx(2.5313545151)
    assert geo.monetary_multiplier_industry("TX", "operations") == (
        "datacenter_operations"
    )
    assert geo.monetary_multiplier_industry("ON", "operations") == (
        "datacenter_operations"
    )


def test_geo_table_missing_region_raises():
    """Unknown region must raise KeyError rather than silently return a fallback."""
    geo = _make_geo_table()
    with pytest.raises(KeyError, match="ZZ"):
        geo.constr_triplet("ZZ")
    with pytest.raises(KeyError, match="ZZ"):
        geo.ops_triplet("ZZ")


def test_geo_table_scalar_interface():
    geo = _make_geo_table()
    assert abs(geo.constr_scalar("VA", "base") - 1.69) < 1e-9
    assert abs(geo.ops_scalar("VA", "base") - 2.9) < 1e-9


def test_apply_multipliers_series_broadcasting():
    """apply_multipliers must work with a Series m_tot_dir (state-specific geo use case)."""
    direct = pd.Series([10.0, 20.0, 30.0], index=[0, 1, 2])
    m_series = pd.Series([1.5, 2.0, 2.5], index=[0, 1, 2])
    indirect, total = apply_multipliers(direct, m_series)
    assert list(total) == [15.0, 40.0, 75.0]
    assert list(indirect) == [5.0, 20.0, 45.0]


def test_build_geo_multiplier_series_construction():
    geo = _make_geo_table()
    region_col = pd.Series(["VA", "MN"], index=[0, 1])
    m = build_geo_multiplier_series(region_col, geo, "construction", "base")
    assert abs(m.iloc[0] - 1.69) < 1e-9
    assert abs(m.iloc[1] - 1.56) < 1e-9


def test_build_geo_multiplier_series_missing_region_raises():
    geo = _make_geo_table()
    with pytest.raises(KeyError, match="ZZ"):
        build_geo_multiplier_series(
            pd.Series(["VA", "ZZ"]), geo, "construction", "base"
        )


def test_build_geo_multiplier_series_invalid_phase():
    geo = _make_geo_table()
    with pytest.raises(ValueError, match="Unknown phase"):
        build_geo_multiplier_series(pd.Series(["VA"]), geo, "invalid_phase", "base")


def test_point_triplet_collapses_to_base():
    """Geo multipliers now use the JEDI point estimate for low/base/high."""
    t = _point_triplet(1.05, "test")
    assert t.low == 1.05
    assert t.base == 1.05
    assert t.high == 1.05


def test_canada_provincial_wage_index_is_exposed_without_us_proxy():
    wage_data = pd.DataFrame(
        [
            {
                "province": "BC",
                "province_index_to_canada": 1.08,
                "source_table": "Statistics Canada 14-10-0444-01",
                "source_year": 2022,
            }
        ]
    )
    geo = GeoMultiplierTable(pd.DataFrame(), provincial_wage_data=wage_data)

    assert geo.provincial_wage_index("BC") == pytest.approx(1.08)
    assert geo.provincial_wage_source("BC") == ("Statistics Canada 14-10-0444-01, 2022")
    assert geo.provincial_wage_index("VA") is None
    assert geo.provincial_wage_source("VA") == ""


def test_ops_value_added_uses_one_direct_employment_weighted_demand_vector():
    data = pd.DataFrame(
        [
            {
                "region": "VA",
                "industry": "tcpu",
                "total_to_direct": 2.0,
                "direct_mult": 2.0,
                "indirect_value_added_mult": 0.4,
            },
            {
                "region": "VA",
                "industry": "professional_services",
                "total_to_direct": 2.0,
                "direct_mult": 4.0,
                "indirect_value_added_mult": 0.2,
            },
        ]
    )
    geo = GeoMultiplierTable(data)
    value = geo.ops_metric_per_direct_job_scalar(
        "VA", "value_added", "indirect", "base"
    )
    # The raw 2014 JEDI ratio is 125,000 USD/direct job and is first put on the
    # common 2022 AIDC calculation basis. The pipeline applies 2022->2024 once later.
    assert value == pytest.approx(125_000.0 * 1.1512656891351583)
