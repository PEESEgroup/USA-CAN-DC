from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal


REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESS_PATH = (
    REPO_ROOT
    / "result_plot"
    / "0-endowment-index"
    / "AIDC_region_endowment"
    / "AIDC_region_endowment_process.py"
)


def load_process_module():
    spec = importlib.util.spec_from_file_location("aidc_region_endowment_process", PROCESS_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def process():
    return load_process_module()


def test_capacity_weighted_quantile_uses_capacity_weights(process):
    value = process.capacity_weighted_quantile(
        pd.Series([10.0, 20.0, 30.0]),
        pd.Series([1.0, 8.0, 1.0]),
        0.50,
    )
    assert value == 20.0


def test_capacity_weighted_quantile_excludes_zero_weight_and_rejects_empty(process):
    assert process.capacity_weighted_quantile(
        pd.Series([1.0, 10.0]), pd.Series([0.0, 5.0]), 0.50
    ) == 10.0
    with pytest.raises(ValueError, match="positive remaining capacity"):
        process.capacity_weighted_quantile(
            pd.Series([1.0, float("nan")]), pd.Series([0.0, -2.0]), 0.50
        )


def test_p50_boundary_is_inclusive_and_remaining_capacity_is_nonnegative(process):
    resources = pd.DataFrame(
        {
            "prospective_lcoe_2035_2004usd_per_mwh": [10.0, 20.0, 20.0, 30.0],
            "remaining_mw_2024": [2.0, 3.0, 4.0, -1.0],
            "cf": [0.5, 0.5, 0.5, 0.5],
        }
    )
    classified, threshold = process.classify_low_cost_resources(resources)
    assert threshold == 20.0
    assert classified["remaining_mw_2024"].tolist() == [2.0, 3.0, 4.0, 0.0]
    assert classified["economic_remaining_mw"].tolist() == [2.0, 3.0, 4.0, 0.0]


def test_future_vre_and_hydro_build_rows_cannot_change_baseline_snapshot(process):
    site_base = pd.DataFrame(
        {
            "i": ["upv_1", "wind-ons_2", "upv_1"],
            "x": ["i1", "i2", "i1"],
            "t": [2024, 2024, 2035],
            "Value": [10.0, 20.0, 999.0],
        }
    )
    site_mutated = site_base.copy()
    site_mutated.loc[site_mutated["t"].gt(2024), "Value"] = 1.0e12
    assert_frame_equal(
        process.select_vre_baseline_capacity(site_base),
        process.select_vre_baseline_capacity(site_mutated),
        check_exact=True,
    )

    hydro_base = pd.DataFrame(
        {
            "i": ["hydUD", "hydUND", "hydUD"],
            "r": ["R1", "R2", "R1"],
            "t": [2024, 2024, 2035],
            "Value": [3.0, 4.0, 999.0],
        }
    )
    hydro_mutated = hydro_base.copy()
    hydro_mutated.loc[hydro_mutated["t"].gt(2024), "Value"] = 1.0e12
    assert_frame_equal(
        process.select_hydro_baseline_capacity(hydro_base),
        process.select_hydro_baseline_capacity(hydro_mutated),
        check_exact=True,
    )


def test_changing_2024_snapshot_changes_remaining_curve_and_p50(process):
    resources = pd.DataFrame(
        {
            "prospective_lcoe_2035_2004usd_per_mwh": [10.0, 20.0, 30.0],
            "remaining_mw_2024": [6.0, 4.0, 2.0],
            "cf": [0.4, 0.4, 0.4],
        }
    )
    changed = resources.copy()
    changed.loc[0, "remaining_mw_2024"] = 0.0
    original_classified, original_threshold = process.classify_low_cost_resources(resources)
    changed_classified, changed_threshold = process.classify_low_cost_resources(changed)
    assert original_threshold == 10.0
    assert changed_threshold == 20.0
    assert (
        original_classified["economic_remaining_mw"].sum()
        != changed_classified["economic_remaining_mw"].sum()
    )


def test_all_v0810_scenarios_have_identical_clean_endowment(process):
    cases = sorted(path for path in (REPO_ROOT / "runs_save").glob("v0810_*") if path.is_dir())
    if len(cases) != 13:
        pytest.skip("The complete 13-case v0810 invariance set is not available.")

    reference_audit = None
    reference_state = None
    reference_transgrp = None
    for case in cases:
        hierarchy = process.load_case_hierarchy(case)
        resources, audit, _ = process.build_clean_resource_points(case, hierarchy)
        state = process.aggregate_clean_coverage(resources, "st").sort_values("st").reset_index(drop=True)
        transgrp = (
            process.aggregate_clean_coverage(resources, "transgrp")
            .sort_values("transgrp")
            .reset_index(drop=True)
        )
        comparable_audit = {
            key: value
            for key, value in audit.items()
            if key != "clean_endowment_reference_case"
        }
        if reference_audit is None:
            reference_audit = comparable_audit
            reference_state = state
            reference_transgrp = transgrp
            continue
        assert comparable_audit == reference_audit
        assert_frame_equal(state, reference_state, check_exact=True)
        assert_frame_equal(transgrp, reference_transgrp, check_exact=True)
