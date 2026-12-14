import importlib.util
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def final_process_module():
    path = (
        Path(__file__).parents[1]
        / "result_plot"
        / "5-AIDC-siting"
        / "final_plot"
        / "AIDC_siting_final_process.py"
    )
    spec = importlib.util.spec_from_file_location("aidc_siting_final_process", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("system_cost", "expected_group"),
    [
        ("inv_converter_costs", "Transmission capex"),
        ("inv_h2_storage", "Others"),
        ("op_co2_transport_storage", "Others"),
        ("inv_investment_spurline_costs_rsc_technologies", "Spur-line"),
        ("op_spurline_fom", "Spur-line"),
        ("inv_investment_capacity_costs", "Generation capex"),
        ("op_fom_costs", "Generation O&M"),
        ("op_fuelcosts_objfn", "Fuel"),
        ("inv_transmission_interzone_ac_investment", "Transmission capex"),
        ("op_transmission_fom", "Transmission O&M"),
    ],
)
def test_cost_group_uses_standard_reeds_categories(
    final_process_module, system_cost, expected_group
):
    assert final_process_module.cost_group(system_cost) == expected_group


def test_unknown_cost_group_falls_back_to_others(final_process_module):
    assert final_process_module.cost_group("future_cost_category") == "Others"
