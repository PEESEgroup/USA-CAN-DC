from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from employment.data_pipeline import aces_asset_shares

from ..calibration import ECONOMIC_METHOD_VERSION, DataCenterCalibration
from ..public_bea_lq_io import (
    DEFAULT_NORMALIZED_DIR,
    ECONOMIC_METHOD,
    PublicBEALQIO,
    apply_public_bea_construction,
    apply_public_bea_operations,
)


@pytest.fixture(scope="module")
def model() -> PublicBEALQIO:
    return PublicBEALQIO.load(DEFAULT_NORMALIZED_DIR)


def test_normalized_public_model_is_detailed_and_2024_usd(model: PublicBEALQIO):
    assert len(model.industries) == 402
    assert model.national_a.shape == (402, 402)
    assert np.isfinite(model.national_a).all()
    assert (model.national_a >= 0).all()
    assert set(model.regional["currency"]) == {"USD"}
    assert set(model.regional["price_year"]) == {2024}
    assert set(model.regional["lps_basis"]) == {"faf", "wage_lq"}
    assert model.regional["mapping_status"].eq("resolved").all()


def test_dc_capex_calibration_and_tangible_asset_profile_exclude_software():
    calibration = DataCenterCalibration.from_assumptions()
    assert calibration.equipment_to_construction_ratio == pytest.approx(3.4)
    assert sum(
        [
            calibration.capex_share_land,
            calibration.capex_share_construction,
            calibration.capex_share_equipment,
            calibration.capex_share_other,
        ]
    ) == pytest.approx(1.0)
    shares = aces_asset_shares()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert "software" not in shares
    assert set(shares) == {
        "computer_and_office_equipment",
        "communications_equipment",
        "other_machinery_and_equipment",
        "transportation_equipment",
    }


def test_virginia_leontief_matrices_are_stable_and_type_ii_dominates(
    model: PublicBEALQIO,
):
    matrices = model.regional_matrices("VA")
    assert matrices.spectral_radius_type_i < 1.0
    assert matrices.spectral_radius_type_ii < 1.0
    assert np.all(matrices.type_ii >= matrices.type_i - 1e-10)


def test_construction_anchor_is_replaced_exactly_once(model: PublicBEALQIO):
    summary, detail = model.construction_impacts("VA", 137.4)
    assert summary["direct_construction_job_years"] == pytest.approx(137.4)
    assert detail.loc[detail["effect"].eq("direct"), "jobs"].sum() == pytest.approx(
        137.4
    )
    assert summary["direct_job_anchor_replaced_io_jobs"]
    assert summary["economic_method"] == ECONOMIC_METHOD
    assert summary["economic_method_version"] == ECONOMIC_METHOD_VERSION
    assert summary["equipment_to_construction_ratio"] == pytest.approx(3.4)
    assert summary["gross_land_capex_usd"] == pytest.approx(
        0.06 * summary["gross_campus_capex_usd"]
    )
    assert summary["gross_other_capex_usd"] == pytest.approx(
        0.06 * summary["gross_campus_capex_usd"]
    )
    assert summary["total_construction_job_years"] == pytest.approx(
        summary["direct_construction_job_years"]
        + summary["indirect_construction_job_years"]
        + summary["induced_construction_job_years"]
    )


def test_operating_anchor_and_household_channels_are_not_duplicated(
    model: PublicBEALQIO,
):
    summary, detail = model.operations_impacts("VA", 275.0)
    assert summary["direct_operating_jobs"] == pytest.approx(275.0)
    assert summary["electricity_excluded_from_total"]
    assert summary["economic_method"] == ECONOMIC_METHOD
    assert summary["economic_method_version"] == ECONOMIC_METHOD_VERSION
    assert summary["direct_operating_output_usd"] == pytest.approx(
        summary["direct_operating_employee_compensation_usd"] / 0.15
    )
    assert summary["direct_operating_value_added_usd"] == pytest.approx(
        summary["direct_operating_output_usd"] * (997 / 2710)
    )
    eta = summary["employee_compensation_to_consumption"]
    assert eta == pytest.approx(
        summary["wage_salary_share"]
        * summary["dpi_to_personal_income"]
        * summary["pce_to_dpi"]
    )
    assert set(detail["classification"]) == {
        "capacity_anchored_operating",
        "operating_vendor",
        "supply_chain_and_direct_payroll_household",
    }
    assert summary["total_operating_jobs"] == pytest.approx(
        summary["direct_operating_jobs"]
        + summary["indirect_operating_jobs"]
        + summary["induced_operating_jobs"]
    )


def test_qcew_518210_fallback_chain_is_recorded(model: PublicBEALQIO):
    operating = model.regional[model.regional["bea_industry"].astype(str).eq("518200")]
    assert len(operating) == 51
    assert operating["qcew_fallback_level"].isin({"518210", "5182", "518", "51"}).all()


def test_rowwise_scaling_covers_all_dc_calibration_money_fields(model: PublicBEALQIO):
    keys = {
        "impact_year": [2030],
        "st": ["VA"],
        "country": ["USA"],
        "scenario": ["base"],
    }
    construction, _ = apply_public_bea_construction(
        pd.DataFrame({**keys, "direct_construction_job_years": [0.0]}), model
    )
    operations, _, _ = apply_public_bea_operations(
        pd.DataFrame({**keys, "direct_operating_jobs": [0.0]}), model
    )
    assert construction.iloc[0].gross_campus_capex_usd == 0.0
    assert construction.iloc[0].gross_land_capex_usd == 0.0
    assert operations.iloc[0].direct_operating_employee_compensation_usd == 0.0
    assert operations.iloc[0].electricity_spend_excluded_usd == 0.0
