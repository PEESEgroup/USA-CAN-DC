"""Smoke test against an endogenous-siting case (Sw_DatacenterDeploymentType=2,
Sw_DatacenterEndogenousShare=1), confirming the pipeline reads outputs/datacenter_it_cap.csv /
datacenter_it_inv.csv correctly for endogenous siting too -- not just the exogenous-layout case
covered by test_smoke_v0626.py. Both case types are read from the same `outputs/` files (the
ReEDS GAMS solve writes CAP_DATACENTER.l(st,t) there regardless of siting mode); no special-casing
is required in io_loaders.py, which this test exists to confirm.
"""

from pathlib import Path

import pytest

from ..assumptions import AssumptionRegister, GeoMultiplierTable
from ..campus_employment import _run_construction, _run_operations
from ..io_loaders import load_datacenter_outputs

REPO_ROOT = Path(__file__).resolve().parents[4]
CASE_DIR = REPO_ROOT / "runs_save" / "v0626_G3-F25-S100C"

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


def test_operations_output_nonnegative(case_data, assumptions, geo_table):
    operations = _run_operations(case_data, assumptions, None, geo_table)
    assert not operations.empty
    assert (operations["direct_operating_jobs"].dropna() >= 0).all()


def test_construction_handles_endogenous_case_without_error(
    case_data, assumptions, geo_table
):
    construction = _run_construction(case_data, assumptions, None, None, geo_table)
    assert not construction.empty
    # No negative job-years even though endogenous siting could in principle reallocate capacity
    # away from a state (mw_increment < 0); see construction_model.py's clipping logic.
    assert (construction["direct_construction_job_years"].dropna() >= 0).all()


def test_construction_handles_endogenous_case_without_error_capex_method(
    case_data, assumptions, geo_table
):
    construction = _run_construction(
        case_data,
        assumptions,
        1_000_000.0,
        None,
        geo_table,
        construction_method="capex",
    )
    assert not construction.empty
    assert (construction["direct_construction_job_years"].dropna() >= 0).all()
