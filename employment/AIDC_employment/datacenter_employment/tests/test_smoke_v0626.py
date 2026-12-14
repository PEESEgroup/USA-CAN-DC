"""End-to-end smoke test against the real ReEDS-USCAN case explored for this pipeline.
Skipped automatically if the run directory isn't present (e.g. in a stripped-down checkout).
"""

from pathlib import Path

import pandas as pd
import pytest

from ..assumptions import AssumptionRegister, GeoMultiplierTable
from ..campus_employment import _run_construction, _run_operations
from ..construction_model import compute_construction_job_years
from ..io_loaders import load_datacenter_outputs

REPO_ROOT = Path(__file__).resolve().parents[4]
CASE_DIR = REPO_ROOT / "runs_save" / "v0626_G0-F0-S0"

pytestmark = pytest.mark.skipif(
    not (CASE_DIR / "outputs" / "datacenter_it_cap.csv").exists(),
    reason=f"ReEDS case outputs not found at {CASE_DIR}",
)


@pytest.fixture(scope="module")
def case_data():
    return load_datacenter_outputs(CASE_DIR)


@pytest.fixture(scope="module")
def assumptions():
    return AssumptionRegister.load()


@pytest.fixture(scope="module")
def geo_table():
    return GeoMultiplierTable.load()


def test_operations_output_nonnegative_and_monotonic(case_data, assumptions, geo_table):
    operations = _run_operations(case_data, assumptions, None, geo_table)
    assert not operations.empty
    assert (operations["direct_operating_jobs"].dropna() >= 0).all()

    base = operations[operations["scenario"] == "base"]
    for st, group in base.groupby("st"):
        sorted_group = group.sort_values("impact_year")
        # mw_stock is a cumulative, non-decreasing series with no retirement modeled.
        assert sorted_group["mw_stock"].is_monotonic_increasing


def test_construction_default_method_uses_lifecycle_intensity_and_does_not_flag_missing(
    case_data, assumptions, geo_table
):
    construction = _run_construction(case_data, assumptions, None, None, geo_table)
    assert not construction.empty
    assert not construction["data_quality_flag"].any()
    base = construction[construction["scenario"] == "base"]
    assert base["direct_construction_job_years"].notna().all()


def test_construction_capex_method_flags_missing_without_dollar_per_mw(
    case_data, assumptions, geo_table
):
    construction = _run_construction(
        case_data, assumptions, None, None, geo_table, construction_method="capex"
    )
    assert not construction.empty
    assert construction["data_quality_flag"].all()
    assert construction["direct_construction_job_years"].isna().all()


def test_construction_capex_method_reconstructs_mw_totals_when_dollar_per_mw_supplied(
    case_data, assumptions, geo_table
):
    construction = _run_construction(
        case_data,
        assumptions,
        10_000_000.0,
        None,
        geo_table,
        construction_method="capex",
    )
    base = construction[construction["scenario"] == "base"]
    assert base["direct_construction_job_years"].notna().all()

    # Verify no MW is lost/duplicated by the per-increment calculation itself (independent of the
    # calendar-year spreading, which intentionally repeats mw_increment across each spread year).
    per_increment = compute_construction_job_years(
        case_data.it_inv,
        case_data.modeled_years,
        10_000_000.0,
        beta_local=0.3,
        eta_constr=3.9,
    )
    raw_total_by_state = case_data.it_inv.groupby("st")["Value"].sum()
    reconstructed_total_by_state = per_increment.groupby("st")["mw_increment"].sum()
    pd.testing.assert_series_equal(
        raw_total_by_state.sort_index(),
        reconstructed_total_by_state.reindex(raw_total_by_state.index).sort_index(),
        check_names=False,
    )
