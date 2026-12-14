from pathlib import Path

import pandas as pd
import pytest

from input_processing import datacenter
from reeds import financials


SUPPLY_CURVE_2024_TO_2004 = 0.602782158
NUM_DATACENTER_SC_BINS = datacenter.NUM_DATACENTER_SC_BINS


def test_layout_cutoff_year_is_included_in_immovable_capacity_floor():
    incremental = pd.DataFrame(
        {
            "region": ["AA", "AA", "AA"],
            "year": [2027, 2028, 2029],
            "it_load_gw": [1.0, 2.0, 4.0],
        }
    )

    actual = datacenter._make_incremental_floor(
        incremental, states=["AA"], years=[2028, 2029], layout_year=2028
    )

    assert actual.set_index("t")["MW"].to_dict() == {2028: 3000.0, 2029: 3000.0}


def test_exogenous_supply_curve_requirement_excludes_growth_through_unmodeled_layout_year():
    cumulative = pd.DataFrame(
        {
            "st": ["AA", "AA"],
            "t": [2026, 2029],
            "MW": [100.0, 160.0],
        }
    )
    floor = pd.DataFrame({"st": ["AA", "AA"], "t": [2026, 2029], "MW": [140.0, 140.0]})
    ratios = pd.DataFrame({"*r": ["r1"], "st": ["AA"], "ratio": [1.0]})
    supply_curve = pd.DataFrame(
        {
            "r": ["r1", "r1"],
            "dcbin": ["dc1", "dc2"],
            "capacity_mw": [10.0, 100.0],
        }
    )

    actual = datacenter._make_exogenous_supply_curve_requirement(
        cumulative=cumulative,
        floor=floor,
        ratios=ratios,
        supply_curve=supply_curve,
        layout_year=2028,
        deployment_type=1,
        endogenous_share=0.5,
    )

    # Only half of the 20 MW added after 2028 is retained-exogenous. The 40 MW
    # between the 2026 model year and the 2028 cutoff is excluded.
    assert set(actual["*r"]) == {"r1"}
    assert actual.set_index("t")["MW"].to_dict() == {
        2026: pytest.approx(0.0),
        2029: pytest.approx(10.0),
    }


def test_exogenous_supply_curve_requirement_is_deterministic_and_cumulative():
    cumulative = pd.DataFrame(
        {
            "st": ["AA", "AA", "AA"],
            "t": [2026, 2029, 2032],
            "MW": [100.0, 160.0, 220.0],
        }
    )
    floor = pd.DataFrame(
        {
            "st": ["AA", "AA", "AA"],
            "t": [2026, 2029, 2032],
            "MW": [140.0, 140.0, 140.0],
        }
    )
    ratios = pd.DataFrame({"*r": ["r1"], "st": ["AA"], "ratio": [1.0]})
    supply_curve = pd.DataFrame(
        {
            "r": ["r1", "r1", "r1"],
            "dcbin": ["dc1", "dc2", "dc3"],
            "capacity_mw": [5.0, 20.0, 100.0],
        }
    )

    # The requirement is a region-level cumulative total, not assigned to any
    # bin: GAMS fills bins for it one model year at a time (see
    # d1_datacenter_sc_fill.gms), using each bin's capacity actually still
    # available after that region's realized endogenous investment in prior
    # years -- something this preprocessing step has no way to know.
    actual = datacenter._make_exogenous_supply_curve_requirement(
        cumulative=cumulative,
        floor=floor,
        ratios=ratios,
        supply_curve=supply_curve,
        layout_year=2028,
        deployment_type=2,
        endogenous_share=0.5,
    ).set_index("t")["MW"]

    assert actual.to_dict() == {
        2026: pytest.approx(0.0),
        2029: pytest.approx(10.0),
        2032: pytest.approx(40.0),
    }


def test_fully_endogenous_growth_has_no_exogenous_supply_curve_requirement():
    actual = datacenter._make_exogenous_supply_curve_requirement(
        cumulative=pd.DataFrame({"st": ["AA"], "t": [2029], "MW": [160.0]}),
        floor=pd.DataFrame({"st": ["AA"], "t": [2029], "MW": [140.0]}),
        ratios=pd.DataFrame({"*r": ["r1"], "st": ["AA"], "ratio": [1.0]}),
        supply_curve=pd.DataFrame(
            {"r": ["r1"], "dcbin": ["dc1"], "capacity_mw": [100.0]}
        ),
        layout_year=2028,
        deployment_type=1,
        endogenous_share=1.0,
    )

    assert actual.empty


def test_exogenous_supply_curve_requirement_rejects_insufficient_capacity():
    with pytest.raises(ValueError, match="exceeds total supply-curve capacity"):
        datacenter._make_exogenous_supply_curve_requirement(
            cumulative=pd.DataFrame({"st": ["AA"], "t": [2029], "MW": [200.0]}),
            floor=pd.DataFrame({"st": ["AA"], "t": [2029], "MW": [100.0]}),
            ratios=pd.DataFrame({"*r": ["r1"], "st": ["AA"], "ratio": [1.0]}),
            supply_curve=pd.DataFrame(
                {"r": ["r1"], "dcbin": ["dc1"], "capacity_mw": [40.0]}
            ),
            layout_year=2028,
            deployment_type=1,
            endogenous_share=0.5,
        )


def test_fixed_deployment_allocation_changes_only_after_layout_cutoff_year():
    country_increment = pd.DataFrame(
        {"scenario": ["mid"], "country": ["USA"], 2028: [1.0], 2029: [1.0]}
    )
    exog_allocation = pd.DataFrame(
        {
            "st": ["AA", "BB"],
            "country": ["USA", "USA"],
            2028: [0.75, 0.25],
            2029: [0.75, 0.25],
        }
    )
    fixed_allocation = pd.DataFrame(
        {"st": ["AA", "BB"], "country": ["USA", "USA"], "ratio": [0.2, 0.8]}
    )
    state_country = fixed_allocation.loc[:, ["st", "country"]]

    actual = datacenter._build_state_increments(
        country_increment=country_increment,
        exog_allocation=exog_allocation,
        fixed_allocation=fixed_allocation,
        state_country=state_country,
        country_years=[2028, 2029],
        layout_year=2028,
        deployment_type=0,
    ).pivot(index="region", columns="year", values="it_load_gw")

    assert actual.loc["AA", 2028] == pytest.approx(0.75)
    assert actual.loc["BB", 2028] == pytest.approx(0.25)
    assert actual.loc["AA", 2029] == pytest.approx(0.2)
    assert actual.loc["BB", 2029] == pytest.approx(0.8)


def test_train_infer_utilization_uses_fraction_inputs_and_endpoint_values(tmp_path):
    pd.DataFrame(
        {
            "year": [2022, 2035],
            "train_share": [0.4, 0.075],
            "infer_share": [0.6, 0.925],
            "train_util": [0.8, 0.8],
            "infer_util": [0.147, 0.233],
        }
    ).to_csv(tmp_path / "yearly_train_infer_util.csv", index=False)

    actual = datacenter._read_train_infer_utilization(tmp_path, [2020, 2022, 2050])
    actual = actual.pivot(index="*t", columns="workload_param", values="value")

    assert actual.loc[2020, "train_share"] == pytest.approx(0.4)
    assert actual.loc[2022, "infer_util"] == pytest.approx(0.147)
    assert actual.loc[2050, "infer_share"] == pytest.approx(0.925)


def test_train_infer_utilization_rejects_percent_inputs(tmp_path):
    pd.DataFrame(
        {
            "year": [2022],
            "train_share": [40],
            "infer_share": [60],
            "train_util": [80],
            "infer_util": [14.7],
        }
    ).to_csv(tmp_path / "yearly_train_infer_util.csv", index=False)

    with pytest.raises(ValueError, match="fractions"):
        datacenter._read_train_infer_utilization(tmp_path, [2022])


def test_inference_trace_requires_normalized_complete_week(tmp_path):
    trace = pd.DataFrame(
        [(kind, hour, 1.0) for kind in ["wd", "we"] for hour in range(24)],
        columns=["type", "h", "multiplier"],
    )
    trace.to_csv(tmp_path / "hourly_inference_trace.csv", index=False)
    actual = datacenter._read_inference_trace(tmp_path)
    assert len(actual) == 48

    trace.loc[0, "multiplier"] = 0.0
    trace.to_csv(tmp_path / "hourly_inference_trace.csv", index=False)
    with pytest.raises(ValueError, match="representative-week hourly mean is 1"):
        datacenter._read_inference_trace(tmp_path)


def test_production_inference_trace_has_unit_representative_week_mean():
    datacenter_dir = Path(__file__).parents[1] / "inputs" / "datacenter"

    trace = datacenter._read_inference_trace(datacenter_dir)
    weekly_total = (
        5 * trace.loc[trace["type"] == "wd", "multiplier"].sum()
        + 2 * trace.loc[trace["type"] == "we", "multiplier"].sum()
    )

    assert weekly_total / (7 * 24) == pytest.approx(1.0, abs=1e-9)


def test_inference_multiplier_uses_weekday_trace_and_ba_local_time(monkeypatch):
    trace = pd.DataFrame(
        [
            (kind, hour, hour + (100 if kind == "we" else 0))
            for kind in ["wd", "we"]
            for hour in range(24)
        ],
        columns=["type", "h", "multiplier"],
    )
    hmap = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 05:00:00+00:00"]),
            "h": ["h1"],
        }
    )
    monkeypatch.setattr(datacenter, "_read_case_hour_maps", lambda _: hmap)
    timezones = pd.DataFrame({"*r": ["east", "west"], "timezone": [-5, -8]})

    actual = datacenter._make_inference_multiplier("unused", timezones, trace)
    actual = actual.set_index("*r")["multiplier"]

    assert actual["east"] == 0
    assert actual["west"] == 21


def test_inference_multiplier_uses_weekday_trace_on_weekends(monkeypatch):
    trace = pd.DataFrame(
        [
            (kind, hour, hour + (100 if kind == "we" else 0))
            for kind in ["wd", "we"]
            for hour in range(24)
        ],
        columns=["type", "h", "multiplier"],
    )
    hmap = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-07 12:00:00+00:00"]),
            "h": ["h1"],
        }
    )
    monkeypatch.setattr(datacenter, "_read_case_hour_maps", lambda _: hmap)
    timezones = pd.DataFrame({"*r": ["r1"], "timezone": [0]})

    actual = datacenter._make_inference_multiplier("unused", timezones, trace)

    assert actual.loc[0, "multiplier"] == 12


def test_inference_multiplier_averages_all_hours_in_a_multihour_timeslice(
    monkeypatch,
):
    trace = pd.DataFrame(
        [(kind, hour, float(hour)) for kind in ["wd", "we"] for hour in range(24)],
        columns=["type", "h", "multiplier"],
    )
    hmap = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 00:00:00+00:00",
                    "2024-01-01 01:00:00+00:00",
                    "2024-01-01 02:00:00+00:00",
                ]
            ),
            "h": ["h3", "h3", "h3"],
        }
    )
    monkeypatch.setattr(datacenter, "_read_case_hour_maps", lambda _: hmap)
    timezones = pd.DataFrame({"*r": ["r1"], "timezone": [0]})

    actual = datacenter._make_inference_multiplier("unused", timezones, trace)

    assert actual.to_dict("records") == [
        {"*r": "r1", "h": "h3", "multiplier": pytest.approx(1.0)}
    ]


def test_region_timezone_uses_dominant_ba_weight(tmp_path):
    pd.DataFrame({"ba": ["b1", "b2"], "timezone": [-5, -6]}).to_csv(
        tmp_path / "ba_timezone.csv", index=False
    )
    pd.DataFrame({"ba": ["b1", "b2"], "st": ["AA", "AA"], "ratio": [0.8, 0.2]}).to_csv(
        tmp_path / "exog_ba_st_dc_ratio.csv", index=False
    )
    pd.DataFrame({"r": ["r1", "r1"], "ba": ["b1", "b2"]}).to_csv(
        tmp_path / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame({"r": ["r1"], "st": ["AA"], "country": ["USA"]})

    actual = datacenter._make_region_timezones(
        tmp_path, tmp_path, hierarchy, "r", ["AA"]
    )

    assert actual.to_dict("records") == [{"*r": "r1", "timezone": -5}]


def test_region_timezone_allows_unweighted_ba_group_with_one_timezone(tmp_path):
    pd.DataFrame({"ba": ["b1", "b2"], "timezone": [-5, -5]}).to_csv(
        tmp_path / "ba_timezone.csv", index=False
    )
    pd.DataFrame({"ba": ["b1", "b2"], "st": ["AA", "AA"], "ratio": [0.0, 0.0]}).to_csv(
        tmp_path / "exog_ba_st_dc_ratio.csv", index=False
    )
    pd.DataFrame({"r": ["r1", "r1"], "ba": ["b1", "b2"]}).to_csv(
        tmp_path / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame({"r": ["r1"], "st": ["AA"], "country": ["USA"]})

    actual = datacenter._make_region_timezones(
        tmp_path, tmp_path, hierarchy, "r", ["AA"]
    )

    assert actual.to_dict("records") == [{"*r": "r1", "timezone": -5}]


def test_zero_allocation_region_still_gets_timezone_and_inference_profile(
    tmp_path, monkeypatch
):
    pd.DataFrame({"ba": ["b1", "b2"], "timezone": [-6, -5]}).to_csv(
        tmp_path / "ba_timezone.csv", index=False
    )
    pd.DataFrame({"ba": ["b1", "b2"], "st": ["AA", "BB"], "ratio": [1.0, 0.0]}).to_csv(
        tmp_path / "exog_ba_st_dc_ratio.csv", index=False
    )
    pd.DataFrame({"r": ["r1", "r2"], "ba": ["b1", "b2"]}).to_csv(
        tmp_path / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame(
        {
            "r": ["r1", "r2"],
            "st": ["AA", "BB"],
            "country": ["USA", "USA"],
        }
    )
    hmap = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 06:00:00+00:00"]),
            "h": ["h1"],
        }
    )
    trace = pd.DataFrame(
        [(kind, hour, 1.0) for kind in ["wd", "we"] for hour in range(24)],
        columns=["type", "h", "multiplier"],
    )
    monkeypatch.setattr(datacenter, "_read_case_hour_maps", lambda _: hmap)

    timezones = datacenter._make_region_timezones(
        tmp_path, tmp_path, hierarchy, "r", ["AA", "BB"]
    )
    actual = datacenter._make_inference_multiplier(
        tmp_path, timezones, trace
    ).sort_values("*r")

    assert timezones.sort_values("*r").to_dict("records") == [
        {"*r": "r1", "timezone": -6},
        {"*r": "r2", "timezone": -5},
    ]
    assert actual["*r"].tolist() == ["r1", "r2"]
    assert actual["multiplier"].tolist() == pytest.approx([1.0, 1.0])


def test_pcm_keeps_datacenter_capacity_fixed_and_baseline_equations_active():
    repo = Path(__file__).parents[1]
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    unfix = (repo / "d2_unfix_op.gms").read_text(encoding="utf-8")
    varfix = (repo / "d2_varfix.gms").read_text(encoding="utf-8")

    train_equation = model.rsplit("eq_datacenter_base_train(r,h,t)", 1)[1].split(
        ";", 1
    )[0]
    infer_equation = model.rsplit("eq_datacenter_base_infer(r,h,t)", 1)[1].split(
        ";", 1
    )[0]

    assert "$(not Sw_PCM)" not in train_equation
    assert "$(not Sw_PCM)" not in infer_equation
    assert "CAP_DATACENTER.lo(r,t_unfix)" not in unfix
    assert "CAP_DATACENTER.up(r,t_unfix)" not in unfix
    assert "INV_DATACENTER.lo(r,t_unfix)" not in unfix
    assert "INV_DATACENTER.up(r,t_unfix)" not in unfix
    assert "INV_DATACENTER_SC.lo(r,datacenter_sc_bin,t_unfix)" not in unfix
    assert "INV_DATACENTER_SC.up(r,datacenter_sc_bin,t_unfix)" not in unfix
    assert "CAP_DATACENTER.fx(r,tfix)" in varfix
    assert "INV_DATACENTER.fx(r,tfix)" in varfix
    assert "INV_DATACENTER_SC.fx(r,datacenter_sc_bin,tfix)" in varfix


def test_task_specific_flexibility_switches_are_accepted():
    datacenter._validate_flex_switches(0.4, 3, 0, 0.4, 0.001)


def _write_supply_curve_fixture(root, curve):
    (root / "inputs" / "datacenter").mkdir(parents=True)
    pd.DataFrame({"ba": ["b1", "b2"]}).to_csv(
        root / "inputs" / "hierarchy.csv", index=False
    )
    curve.to_csv(
        root / "inputs" / "datacenter" / "ba_datacenter_supply_curve.csv", index=False
    )


def _write_supply_curve_deflator(inputs_case):
    pd.DataFrame(
        {"*Dollar.Year": [2004, 2024], "Deflator": [1.0, SUPPLY_CURVE_2024_TO_2004]}
    ).to_csv(inputs_case / "deflator.csv", index=False)


def test_region_supply_curve_sums_member_ba_capacities_by_bin(tmp_path):
    curve = pd.DataFrame(
        [
            (
                ba,
                bin_id,
                0.0 if bin_id == 1 else 100.0,
                (100.0 + 10.0 * bin_id) / SUPPLY_CURVE_2024_TO_2004,
            )
            for ba in ["b1", "b2"]
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ],
        columns=["ba", "bin", "capacity_mw", "capex_2024usd_per_mw"],
    )
    _write_supply_curve_fixture(tmp_path, curve)
    inputs_case = tmp_path / "case"
    inputs_case.mkdir()
    _write_supply_curve_deflator(inputs_case)
    pd.DataFrame({"r": ["agg", "agg"], "ba": ["b1", "b2"]}).to_csv(
        inputs_case / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame({"r": ["agg"], "st": ["AA"], "country": ["USA"]})

    actual = datacenter._make_region_supply_curve(tmp_path, inputs_case, hierarchy, "r")

    assert actual.columns.tolist() == [
        "r",
        "dcbin",
        "capacity_mw",
        "capex_2024usd_per_mw",
        "capex_2004usd_per_mw",
    ]
    assert actual["dcbin"].tolist() == [
        f"dc{i}" for i in range(1, NUM_DATACENTER_SC_BINS + 1)
    ]
    assert actual["capacity_mw"].tolist() == pytest.approx(
        [0.0] + [200.0] * (NUM_DATACENTER_SC_BINS - 1)
    )
    assert actual["capacity_mw"].sum() == pytest.approx(curve["capacity_mw"].sum())
    assert actual["capex_2024usd_per_mw"].tolist() == pytest.approx(
        [
            (100.0 + 10.0 * bin_id) / SUPPLY_CURVE_2024_TO_2004
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ]
    )
    assert (
        actual["capacity_mw"] * actual["capex_2004usd_per_mw"]
    ).sum() == pytest.approx(
        (
            curve["capacity_mw"]
            * curve["capex_2024usd_per_mw"]
            * SUPPLY_CURVE_2024_TO_2004
        ).sum()
    )
    assert actual["capex_2004usd_per_mw"].is_monotonic_increasing


def test_region_supply_curve_rejects_different_member_ba_costs_within_a_bin(tmp_path):
    curve = pd.DataFrame(
        [
            (ba, bin_id, 100.0, base_cost + bin_id)
            for ba, base_cost in [("b1", 100.0), ("b2", 200.0)]
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ],
        columns=["ba", "bin", "capacity_mw", "capex_2024usd_per_mw"],
    )
    _write_supply_curve_fixture(tmp_path, curve)
    inputs_case = tmp_path / "case"
    inputs_case.mkdir()
    _write_supply_curve_deflator(inputs_case)
    pd.DataFrame({"r": ["agg", "agg"], "ba": ["b1", "b2"]}).to_csv(
        inputs_case / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame({"r": ["agg"], "st": ["AA"], "country": ["USA"]})

    with pytest.raises(ValueError, match="share one CAPEX value per bin"):
        datacenter._make_region_supply_curve(tmp_path, inputs_case, hierarchy, "r")


def test_ba_supply_curve_rejects_missing_or_nonmonotonic_bins(tmp_path):
    curve = pd.DataFrame(
        [
            (ba, bin_id, 100.0, 100.0 + bin_id)
            for ba in ["b1", "b2"]
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ],
        columns=["ba", "bin", "capacity_mw", "capex_2024usd_per_mw"],
    )
    curve.loc[(curve["ba"] == "b1") & (curve["bin"] == 2), "capex_2024usd_per_mw"] = (
        100.0
    )
    _write_supply_curve_fixture(tmp_path, curve)

    with pytest.raises(ValueError, match="strictly increase"):
        datacenter._read_ba_supply_curve(tmp_path, tmp_path / "inputs" / "datacenter")


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        ("bin", 1, "exactly once"),
        ("capacity_mw", -1.0, "must be non-negative"),
        ("capex_2024usd_per_mw", -1.0, "must be non-negative"),
    ],
)
def test_ba_supply_curve_rejects_invalid_bin_capacity_and_capex(
    tmp_path, column, value, match
):
    curve = pd.DataFrame(
        [
            (ba, bin_id, 100.0, 100.0 + bin_id)
            for ba in ["b1", "b2"]
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ],
        columns=["ba", "bin", "capacity_mw", "capex_2024usd_per_mw"],
    )
    curve.loc[(curve["ba"] == "b1") & (curve["bin"] == 2), column] = value
    _write_supply_curve_fixture(tmp_path, curve)

    with pytest.raises(ValueError, match=match):
        datacenter._read_ba_supply_curve(tmp_path, tmp_path / "inputs" / "datacenter")


def test_region_supply_curve_keeps_sixty_bins_for_a_ba_case(tmp_path):
    curve = pd.DataFrame(
        [
            (ba, bin_id, float(bin_id), 100.0 + bin_id)
            for ba in ["b1", "b2"]
            for bin_id in range(1, NUM_DATACENTER_SC_BINS + 1)
        ],
        columns=["ba", "bin", "capacity_mw", "capex_2024usd_per_mw"],
    )
    _write_supply_curve_fixture(tmp_path, curve)
    inputs_case = tmp_path / "case"
    inputs_case.mkdir()
    _write_supply_curve_deflator(inputs_case)
    pd.DataFrame({"r": ["b1", "b2"], "ba": ["b1", "b2"]}).to_csv(
        inputs_case / "r_ba.csv", index=False
    )
    hierarchy = pd.DataFrame(
        {"r": ["b1", "b2"], "st": ["AA", "BB"], "country": ["USA", "USA"]}
    )

    actual = datacenter._make_region_supply_curve(tmp_path, inputs_case, hierarchy, "r")

    assert actual.groupby("r").size().to_dict() == {
        "b1": NUM_DATACENTER_SC_BINS,
        "b2": NUM_DATACENTER_SC_BINS,
    }
    assert actual.loc[actual["r"] == "b1", "capacity_mw"].tolist() == pytest.approx(
        list(range(1, NUM_DATACENTER_SC_BINS + 1))
    )


def test_datacenter_supply_curve_replaces_state_add_cost_inputs():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    objective = (repo / "c_supplyobjective.gms").read_text(encoding="utf-8")
    financials = (repo / "input_processing" / "calc_financial_inputs.py").read_text(
        encoding="utf-8"
    )

    assert "datacenter_add_cost" not in inputs
    assert f"/ dc1*dc{NUM_DATACENTER_SC_BINS + 1} /" in inputs
    assert "datacenter_add_cost" not in objective
    assert "INV_DATACENTER_SC(r,datacenter_sc_bin,t)" in model
    assert "datacenter_sc_exog_inv(r,datacenter_sc_bin,t)" in inputs
    assert "eq_datacenter_sc_limit" in model
    assert "or (Sw_DatacenterDeploymentType=0)" in model
    assert "or (not tmodel_new(t))" in model
    assert "or (yeart(t)<=Sw_DatacenterLayoutYear)" in model
    assert "or (not datacenter_sc_capacity(r,datacenter_sc_bin))] = 0" in model
    assert "INV_DATACENTER_SC_EXOG" not in model
    assert "datacenter_cap_cost_mult" in objective
    assert "dfdc['eval_period'] = 40" in financials
    assert "dfdc['construction_sch'] = '1'" in financials
    assert not (repo / "inputs" / "datacenter" / "st_datacenter_add_cost.csv").exists()


def test_datacenter_supply_curve_cost_is_in_system_cost_reporting():
    repo = Path(__file__).parents[1]
    report = (repo / "e_report.gms").read_text(encoding="utf-8")
    cost_map = pd.read_csv(
        repo / "postprocessing" / "bokehpivot" / "in" / "reeds2" / "cost_cat_map.csv"
    ).set_index("raw")

    assert 'systemcost_ba("inv_datacenter_siting",r,t)' in report
    assert "datacenter_cap_cost_mult(t)" in report
    assert "datacenter_sc_capex(r,datacenter_sc_bin)" in report
    assert "INV_DATACENTER_SC.l(r,datacenter_sc_bin,t)" in report

    inv_set = report.split("sys_costs_inv(sys_costs) /", 1)[1].split("/", 1)[0]
    assert "inv_datacenter_siting" in inv_set
    assert cost_map.loc["inv_datacenter_siting", "cost_type"] == "Capital"


def test_first_endogenous_year_uses_exogenous_previous_year_baseline():
    repo = Path(__file__).parents[1]
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    equation = model.rsplit("eq_datacenter_sc_inv(r,t)", 1)[1].split(";", 1)[0]

    assert "tprev(t,tt)$(yeart(tt)<=Sw_DatacenterLayoutYear)" in equation
    assert "datacenter_it_exog_r(r,tt)" in equation
    assert "tprev(t,tt)$(yeart(tt)>Sw_DatacenterLayoutYear)" in equation


def test_retained_exogenous_growth_occupies_supply_curve_as_fixed_input():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    objective = (repo / "c_supplyobjective.gms").read_text(encoding="utf-8")

    limit_equation = model.rsplit("eq_datacenter_sc_limit(r,datacenter_sc_bin,t)", 1)[
        1
    ].split(";", 1)[0]

    assert "datacenter_sc_exog_inv(r,datacenter_sc_bin,t)" in inputs
    assert "INV_DATACENTER_SC(r,datacenter_sc_bin,tt)" in limit_equation
    assert "datacenter_sc_exog_inv(r,datacenter_sc_bin,tt)" in limit_equation
    assert "datacenter_sc_exog_inv" not in objective


def test_exogenous_bins_are_filled_one_model_year_at_a_time_during_solve():
    """datacenter_sc_exog_inv must not be pre-assigned to bins before solving.

    Bins are filled dynamically, one model year at a time, in
    d1_datacenter_sc_fill.gms -- using each bin's capacity actually still
    available after the region's realized (solved) endogenous investment
    in prior years -- rather than by a one-time preprocessing pass in
    input_processing/datacenter.py that has no way to know what GAMS will
    later choose to invest endogenously in the same bins.
    """
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    solveoneyear = (repo / "d_solveoneyear.gms").read_text(encoding="utf-8")
    postsolve = (repo / "d2_post_solve_adjustments.gms").read_text(encoding="utf-8")
    fill = (repo / "d1_datacenter_sc_fill.gms").read_text(encoding="utf-8")

    # The exogenous requirement is loaded as a region-level (not bin-level)
    # cumulative total.
    assert "datacenter_sc_exog_req(r,t)" in inputs
    assert "datacenter_sc_exog_req.csv" in inputs
    assert "datacenter_sc_exog_inv.csv" not in inputs

    # The per-year fill runs before the solve, and accumulates realized
    # occupancy after it.
    assert "d1_datacenter_sc_fill.gms" in solveoneyear
    assert solveoneyear.index("d1_datacenter_sc_fill.gms") < solveoneyear.index(
        "solve ReEDSmodel minimizing z using lp"
    )
    assert "datacenter_sc_occupied_total" in fill
    assert "datacenter_sc_exog_req" in fill
    assert "datacenter_sc_occupied_total" in postsolve
    assert "INV_DATACENTER_SC.l" in postsolve


def test_datacenter_raw_2024_siting_cost_is_exported_without_financial_adjustment():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    report = (repo / "e_report.gms").read_text(encoding="utf-8")
    report_params = pd.read_csv(repo / "e_report_params.csv", comment="#")

    assert (
        'datacenter_sc_capex_2024(r,datacenter_sc_bin) = '
        'datacenter_sc_input(r,datacenter_sc_bin,"capex_2024usd_per_mw")'
    ) in inputs

    common_bin_allocation = report.split(
        "datacenter_sc_inv_out(r,datacenter_sc_bin,t)$[", 1
    )[1].split(";", 1)[0]
    regional_cost = report.split(
        "datacenter_siting_cost_2024_r(r,t)$", 1
    )[1].split(";", 1)[0]
    total_cost = report.rsplit("datacenter_siting_cost_2024(t)", 1)[1].split(
        ";", 1
    )[0]
    assert "Sw_DatacenterDeploymentType>0" in common_bin_allocation
    assert "yeart(t)>Sw_DatacenterLayoutYear" in common_bin_allocation
    assert "INV_DATACENTER_SC.l(r,datacenter_sc_bin,t)" in common_bin_allocation
    assert "datacenter_sc_exog_inv(r,datacenter_sc_bin,t)" in common_bin_allocation
    assert "datacenter_sc_capex_2024(r,datacenter_sc_bin)" in regional_cost
    assert "datacenter_sc_inv_out(r,datacenter_sc_bin,t)" in regional_cost
    assert "yeart(t)>Sw_DatacenterLayoutYear" in regional_cost
    assert "Sw_DatacenterDeploymentType>0" not in regional_cost
    assert "datacenter_cap_cost_mult" not in regional_cost
    assert "datacenter_sc_capex(r,datacenter_sc_bin)" not in regional_cost
    assert "datacenter_siting_cost_2024_r(r,t)" in total_cost

    output_params = set(report_params["param"])
    assert "datacenter_sc_inv_out(r,datacenter_sc_bin,t)" in output_params
    assert "datacenter_siting_cost_2024_r(r,t)" in output_params
    assert "datacenter_siting_cost_2024(t)" in output_params


def test_zero_capacity_supply_curve_bins_remain_bounded_and_costed():
    repo = Path(__file__).parents[1]
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    objective = (repo / "c_supplyobjective.gms").read_text(encoding="utf-8")
    limit_equation = model.rsplit("eq_datacenter_sc_limit(r,datacenter_sc_bin,t)", 1)[
        1
    ].split(";", 1)[0]
    objective_term = objective.rsplit("+ sum{(r,datacenter_sc_bin)$[", 1)[1].split(
        ";", 1
    )[0]

    assert "$datacenter_sc_capacity(r,datacenter_sc_bin)" not in limit_equation
    assert "$datacenter_sc_capacity(r,datacenter_sc_bin)" not in objective_term


def test_overflow_bin_is_uncapped_and_excluded_from_bin_limit():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    fx_statement = model.split("INV_DATACENTER_SC.fx(r,datacenter_sc_bin,t)$[", 1)[
        1
    ].split("] = 0", 1)[0]
    limit_equation = model.rsplit("eq_datacenter_sc_limit(r,datacenter_sc_bin,t)", 1)[
        1
    ].split(";", 1)[0]

    assert "datacenter_sc_bin_uncapped(datacenter_sc_bin)" in inputs
    assert "/ dc61 /" in inputs
    assert "not datacenter_sc_bin_uncapped(datacenter_sc_bin)" in limit_equation
    # The uncapped bin is not exempted from the ordinary capacity check in
    # .fx: instead, its capacity is itself zeroed out (below) for regions
    # with no priced-bin capacity, so one capacity check covers every bin.
    assert "datacenter_sc_bin_uncapped" not in fx_statement
    assert "not datacenter_sc_capacity(r,datacenter_sc_bin)" in fx_statement


def test_overflow_bin_capacity_is_zeroed_for_regions_with_no_priced_capacity():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")

    zeroing_statement = inputs.split(
        "datacenter_sc_capacity(r,datacenter_sc_bin)$[", 1
    )[1].split("] = 0 ;", 1)[0]

    assert "datacenter_sc_bin_uncapped(datacenter_sc_bin)" in zeroing_statement
    assert "not datacenter_sc_bin_uncapped(datacenter_sc_bin2)" in zeroing_statement
    assert "datacenter_sc_capacity(r,datacenter_sc_bin2)" in zeroing_statement


def _make_two_bin_curve_fixture():
    """A minimal dc59/dc60 curve with a different cost step per region."""
    return pd.DataFrame(
        {
            "r": ["p1", "p1", "p2", "p2"],
            "dcbin": ["dc59", "dc60", "dc59", "dc60"],
            "capacity_mw": [100.0, 100.0, 100.0, 100.0],
            "capex_2024usd_per_mw": [6937.5, 7312.5, 1000.0, 1300.0],
        }
    ).assign(
        capex_2004usd_per_mw=lambda df: df["capex_2024usd_per_mw"]
        * SUPPLY_CURVE_2024_TO_2004
    )


def test_supply_curve_overflow_bin_extrapolates_cost_from_last_two_bins(tmp_path):
    inputs_case = tmp_path
    _write_supply_curve_deflator(inputs_case)
    supply_curve = _make_two_bin_curve_fixture()

    actual = datacenter._append_supply_curve_overflow_bin(supply_curve, inputs_case)

    overflow = actual.loc[actual["dcbin"] == datacenter.DATACENTER_SC_OVERFLOW_BIN]
    assert datacenter.DATACENTER_SC_OVERFLOW_BIN == "dc61"
    assert sorted(overflow["r"]) == ["p1", "p2"]
    assert overflow["capacity_mw"].gt(0).all()

    # p1: dc59=6937.5, dc60=7312.5 -> step of 375 -> dc61=7687.5
    # p2: dc59=1000.0, dc60=1300.0 -> step of 300 -> dc61=1600.0
    expected = {"p1": 7687.5, "p2": 1600.0}
    actual_by_region = overflow.set_index("r")["capex_2024usd_per_mw"].to_dict()
    assert actual_by_region == pytest.approx(expected)
    for region, cost in expected.items():
        assert overflow.set_index("r").loc[
            region, "capex_2004usd_per_mw"
        ] == pytest.approx(cost * SUPPLY_CURVE_2024_TO_2004)

    # The overflow bin must remain more expensive than every priced bin so the
    # optimizer only uses it once the ascending-cost curve is exhausted.
    dc60 = supply_curve.set_index(["r", "dcbin"])["capex_2024usd_per_mw"]
    for region, cost in expected.items():
        assert cost > dc60.loc[(region, "dc60")]

    assert len(actual) == len(supply_curve) + overflow["r"].nunique()


def test_supply_curve_overflow_bin_requires_last_two_bins(tmp_path):
    inputs_case = tmp_path
    _write_supply_curve_deflator(inputs_case)
    supply_curve = _make_two_bin_curve_fixture()
    supply_curve = supply_curve.loc[
        ~((supply_curve["r"] == "p2") & (supply_curve["dcbin"] == "dc59"))
    ]

    with pytest.raises(ValueError, match="dc59 and dc60"):
        datacenter._append_supply_curve_overflow_bin(supply_curve, inputs_case)


def test_data_center_financial_multiplier_uses_40_year_crf_scaling():
    investment = pd.DataFrame(
        {
            "d_real": [1.05],
            "d_nom": [1.08],
            "interest_rate_nom": [1.08],
            "tax_rate": [0.21],
            "finance_diff_real": [0.0],
            "itc_frac_monetized": [0.0],
            "construction_sch": ["1"],
            "depreciation_sch": [15],
            "annual_degradation": [0.0],
            "eval_period": [40],
            "crf": [financials.calc_crf(1.05, 30)],
        }
    )
    construction = pd.DataFrame({"1": [1.0] + [0.0] * 10})
    depreciation = pd.DataFrame({"15": [1 / 15] * 15 + [0.0] * 6})

    calculated = financials.calc_financial_multipliers(
        investment, construction, depreciation, timetype="int"
    )
    calculated["crf_tech"] = financials.calc_crf(1.05, 40)
    multiplier = financials.calc_final_capital_cost_multiplier(calculated).iloc[0]
    expected = (
        calculated.loc[0, "finMult"]
        * calculated.loc[0, "financing_risk_mult"]
        * financials.calc_crf(1.05, 40)
        / financials.calc_crf(1.05, 30)
    )

    assert multiplier == pytest.approx(expected)


def test_production_supply_curve_covers_all_usacan_aggregate_hierarchy_bas():
    repo = Path(__file__).parents[1]
    hierarchy = pd.read_csv(repo / "inputs" / "hierarchy_usacan_aggreg.csv")
    curve = pd.read_csv(repo / "inputs" / "datacenter" / "ba_datacenter_supply_curve.csv")

    expected_bas = set(hierarchy["ba"].dropna().astype(str))
    assert len(expected_bas) == 154
    assert set(curve["ba"].astype(str)) == expected_bas
    assert curve.groupby("ba").size().eq(NUM_DATACENTER_SC_BINS).all()
    assert "capex_2024usd_per_mw" in curve.columns


def test_production_supply_curve_converts_2024_capex_to_reeds_2004_dollars():
    repo = Path(__file__).parents[1]
    curve = datacenter._read_ba_supply_curve(
        repo, repo / "inputs" / "datacenter"
    )
    converted = datacenter._convert_supply_curve_capex_to_2004(
        curve, repo / "inputs" / "financials"
    )

    source_capex = curve.loc[(curve["ba"] == "p1") & (curve["bin"] == 1)]
    converted_capex = converted.loc[
        (converted["ba"] == "p1") & (converted["bin"] == 1)
    ]
    assert converted_capex["capex_2004usd_per_mw"].iloc[0] == pytest.approx(
        source_capex["capex_2024usd_per_mw"].iloc[0] * SUPPLY_CURVE_2024_TO_2004
    )


def test_test_sitting_c_uses_only_continuous_datacenter_supply_curve_constructs():
    repo = Path(__file__).parents[1]
    cases = pd.read_csv(repo / "cases_usacan-test.csv")
    case_values = cases.set_index(cases.columns[0])["test_sitting_C"]
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    objective = (repo / "c_supplyobjective.gms").read_text(encoding="utf-8")
    solve_statements = [
        line.strip().lower()
        for path in repo.glob("d_solve*.gms")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip().lower().startswith("solve ")
    ]

    assert int(case_values["Sw_DatacenterDeploymentType"]) == 2
    assert float(case_values["Sw_DatacenterEndogenousShare"]) == 0.25
    assert int(case_values["Sw_DatacenterSpatialFlexScope"]) == 2
    assert "positive variables" in model
    assert "INV_DATACENTER_SC(r,datacenter_sc_bin,t)" in model
    assert "binary variables" not in model.lower()
    assert "integer variables" not in model.lower()
    assert "INV_DATACENTER_SC(r,datacenter_sc_bin,t)" in objective
    assert solve_statements
    assert all("using lp" in statement for statement in solve_statements)
