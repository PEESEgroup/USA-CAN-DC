import logging
from pathlib import Path

import pandas as pd
import pytest

from input_processing import datacenter


def _write_period(inputs_case, name, periods, duration, occurrences=1):
    directory = inputs_case / name
    directory.mkdir()
    mappings, starts, ends, links, weights = [], [], [], [], []
    for period, hours in periods.items():
        mappings.extend({"*h": hour, "season": period} for hour in hours)
        starts.append({"*season": period, "h": hours[0]})
        ends.append({"*season": period, "h": hours[-1]})
        links.extend(
            {"*h": hour, "h": hours[(index + 1) % len(hours)]}
            for index, hour in enumerate(hours)
        )
        weights.extend(
            {"*h": hour, "numhours": duration * occurrences} for hour in hours
        )
    pd.DataFrame(mappings).to_csv(directory / "h_szn.csv", index=False)
    pd.DataFrame(starts).to_csv(directory / "h_szn_start.csv", index=False)
    pd.DataFrame(ends).to_csv(directory / "h_szn_end.csv", index=False)
    pd.DataFrame(links).to_csv(directory / "nexth.csv", index=False)
    pd.DataFrame(weights).to_csv(directory / "numhours.csv", index=False)
    pd.DataFrame({"*h": [hour for hours in periods.values() for hour in hours]}).to_csv(
        directory / "set_h.csv", index=False
    )


def _daily_inputs(monkeypatch, tmp_path, duration, periods, delay=3, occurrences=1):
    hours = [hour for period_hours in periods.values() for hour in period_hours]
    pd.DataFrame(hours).to_csv(tmp_path / "set_allh.csv", index=False, header=False)
    _write_period(tmp_path, "rep", periods, duration, occurrences)
    monkeypatch.setattr(
        datacenter,
        "_read_timeslice_hours",
        lambda inputs_case, sw, all_hours: pd.Series(duration, index=all_hours),
    )
    return datacenter._make_train_daily_inputs(
        tmp_path,
        {"Sw_DatacenterTrainMaxDelayHours": delay},
        ["r1", "r2"],
    )


@pytest.mark.parametrize("duration", [1, 2, 3, 4, 6, 8, 12, 24])
def test_train_days_follow_real_chunk_duration(monkeypatch, tmp_path, duration):
    hours = [f"h{index:03d}" for index in range(24 // duration)]
    inputs = _daily_inputs(
        monkeypatch, tmp_path, duration, {"p1": hours}, occurrences=7
    )

    assert inputs["days"]["day"].nunique() == 1
    assert inputs["day_hours"]["h"].tolist() == hours
    assert inputs["weights"].loc[0, "weight"] == pytest.approx(7)
    assert inputs["shares"].groupby(["*r", "day"])["share"].sum().eq(1).all()


def test_representative_train_days_split_multi_day_period_and_cycle_independently(
    monkeypatch, tmp_path
):
    hours = [f"h{index:03d}" for index in range(16)]
    inputs = _daily_inputs(monkeypatch, tmp_path, 3, {"week_fragment": hours}, delay=4)

    days = inputs["days"]["day"].tolist()
    assert len(days) == 2
    first_day_hours = inputs["day_hours"].loc[
        inputs["day_hours"]["day"] == days[0], "h"
    ]
    assert len(first_day_hours) == 8
    assert not (
        (inputs["route_source"]["h"] == "h007")
        & (inputs["route_destination"]["h"] == "h008")
    ).any()


def test_train_days_keep_representative_and_stress_chunk_durations(
    monkeypatch, tmp_path
):
    rep_hours = [f"r{index}" for index in range(8)]
    stress_hours = [f"s{index}" for index in range(4)]
    pd.DataFrame(rep_hours + stress_hours).to_csv(
        tmp_path / "set_allh.csv", index=False, header=False
    )
    _write_period(tmp_path, "rep", {"p1": rep_hours}, 3, occurrences=5)
    _write_period(tmp_path, "stress2030i0", {"p2": stress_hours}, 6, occurrences=1)
    monkeypatch.setattr(
        datacenter,
        "_read_timeslice_hours",
        lambda inputs_case, sw, all_hours: pd.Series(
            {hour: 3 for hour in rep_hours} | {hour: 6 for hour in stress_hours}
        ),
    )

    inputs = datacenter._make_train_daily_inputs(
        tmp_path, {"Sw_DatacenterTrainMaxDelayHours": 3}, ["r1"]
    )
    weight = inputs["weights"].set_index("day")["weight"]
    assert sorted(weight.tolist()) == [1, 5]
    assert inputs["day_hours"].groupby("day").size().tolist() == [8, 4]


def test_dynamic_stress_refresh_uses_only_latest_cumulative_iteration(
    monkeypatch, tmp_path
):
    rep_hours = [f"r{index}" for index in range(8)]
    original_stress = [f"s{index}" for index in range(8)]
    added_stress = [f"n{index}" for index in range(8)]
    all_hours = rep_hours + original_stress + added_stress
    pd.DataFrame(all_hours).to_csv(tmp_path / "set_allh.csv", index=False, header=False)
    _write_period(tmp_path, "rep", {"rep_period": rep_hours}, 3, occurrences=5)
    _write_period(
        tmp_path,
        "stress2030i0",
        {"original": original_stress},
        3,
    )
    _write_period(
        tmp_path,
        "stress2030i1",
        {"original": original_stress, "added": added_stress},
        3,
    )
    _write_period(
        tmp_path,
        "stress2032i0",
        {"same_actual_day": original_stress},
        3,
    )
    monkeypatch.setattr(
        datacenter,
        "_read_timeslice_hours",
        lambda inputs_case, sw, hours: pd.Series(3, index=all_hours),
    )

    inputs = datacenter._make_train_daily_inputs(
        tmp_path, {"Sw_DatacenterTrainMaxDelayHours": 3}, ["r1"]
    )

    days = inputs["days"]["day"]
    assert not days.str.contains("stress2030i0").any()
    assert days.str.contains("stress2030i1").sum() == 2
    assert not days.str.contains("stress2032i0").any()
    stress_hours = inputs["day_hours"].loc[
        inputs["day_hours"]["day"].str.contains("stress2030i1"), "h"
    ]
    assert sorted(stress_hours) == sorted(original_stress + added_stress)
    assert stress_hours.value_counts().eq(1).all()


def test_duplicate_stress_day_with_different_weight_keeps_first(
    monkeypatch, tmp_path, caplog
):
    hours = [f"s{index}" for index in range(8)]
    pd.DataFrame(hours).to_csv(tmp_path / "set_allh.csv", index=False, header=False)
    _write_period(tmp_path, "stress2010i0", {"shared": hours}, 3, occurrences=2)
    _write_period(tmp_path, "stress2024i0", {"shared": hours}, 3, occurrences=1)
    monkeypatch.setattr(
        datacenter,
        "_read_timeslice_hours",
        lambda inputs_case, sw, all_hours: pd.Series(3, index=all_hours),
    )

    with caplog.at_level(logging.INFO, logger="input_processing.datacenter"):
        inputs = datacenter._make_train_daily_inputs(
            tmp_path, {"Sw_DatacenterTrainMaxDelayHours": 3}, ["r1"]
        )

    assert inputs["days"]["day"].tolist() == ["dc_stress2010i0_shared_001"]
    assert inputs["weights"]["weight"].tolist() == [pytest.approx(2)]
    assert inputs["day_hours"]["h"].tolist() == hours
    assert (
        "Skipping duplicate data-center training day stress2024i0/shared" in caplog.text
    )


def test_representative_day_routes_wrap_only_within_max_delay(monkeypatch, tmp_path):
    hours = [f"h{index:03d}" for index in range(8)]
    inputs = _daily_inputs(monkeypatch, tmp_path, 3, {"p1": hours}, delay=3)
    routes = inputs["route_source"].merge(
        inputs["route_destination"], on="route", suffixes=("_source", "_destination")
    )
    wrap_route = routes.loc[
        (routes["h_source"] == "h007") & (routes["h_destination"] == "h000"),
        "route",
    ].iloc[0]

    assert wrap_route in set(inputs["route_rep_wrap"]["route"])
    assert inputs["route_delay"].set_index("route").loc[
        wrap_route, "delay_hours"
    ] == pytest.approx(3)
    assert not (
        (routes["h_source"] == "h006") & (routes["h_destination"] == "h000")
    ).any()


def test_stress_period_routes_cross_days_and_wrap_whole_period(monkeypatch, tmp_path):
    hours = [f"s{index:02d}" for index in range(16)]
    pd.DataFrame(hours).to_csv(tmp_path / "set_allh.csv", index=False, header=False)
    _write_period(tmp_path, "stress2030i0", {"stress_window": hours}, 3)
    monkeypatch.setattr(
        datacenter,
        "_read_timeslice_hours",
        lambda inputs_case, sw, all_hours: pd.Series(3, index=all_hours),
    )

    inputs = datacenter._make_train_daily_inputs(
        tmp_path, {"Sw_DatacenterTrainMaxDelayHours": 3}, ["r1"]
    )
    routes = inputs["route_source"].merge(
        inputs["route_destination"], on="route", suffixes=("_source", "_destination")
    )
    cross_day = routes.loc[
        (routes["h_source"] == "s07") & (routes["h_destination"] == "s08"),
        "route",
    ].iloc[0]
    period_wrap = routes.loc[
        (routes["h_source"] == "s15") & (routes["h_destination"] == "s00"),
        "route",
    ].iloc[0]

    assert cross_day in set(inputs["route_stress_cross_day"]["route"])
    assert period_wrap in set(inputs["route_stress_cross_day"]["route"])
    assert period_wrap in set(inputs["route_stress_wrap"]["route"])


def test_zero_delay_routes_are_identity_only(monkeypatch, tmp_path):
    hours = [f"h{index:03d}" for index in range(8)]
    inputs = _daily_inputs(monkeypatch, tmp_path, 3, {"p1": hours}, delay=0)
    routes = inputs["route_source"].merge(
        inputs["route_destination"], on="route", suffixes=("_source", "_destination")
    )
    assert (routes["h_source"] == routes["h_destination"]).all()


def test_daily_inputs_reject_incomplete_day(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="integer number of 24-hour days"):
        _daily_inputs(
            monkeypatch, tmp_path, 3, {"p1": [f"h{index}" for index in range(7)]}
        )


@pytest.mark.parametrize("deployment_type", [0, 1, 2, 0.0, "2"])
def test_deployment_type_is_validated(deployment_type):
    assert datacenter._validate_deployment_type(deployment_type) == int(deployment_type)


@pytest.mark.parametrize("deployment_type", [-1, 1.5, 3, "invalid"])
def test_invalid_deployment_type_raises(deployment_type):
    with pytest.raises((TypeError, ValueError), match="Sw_DatacenterDeploymentType"):
        datacenter._validate_deployment_type(deployment_type)


@pytest.mark.parametrize("scope", [0, 1, 2])
def test_flex_switch_boundaries_are_valid(scope):
    datacenter._validate_flex_switches(0.0, 0.0, scope, 1.0, 0.0)


@pytest.mark.parametrize(
    "values,match",
    [
        ((-0.01, 3, 0, 0.4, 0.001), "TrainTemporal"),
        ((0.4, 3, 3, 0.4, 0.001), "SpatialFlexScope"),
        ((0.4, 0.5, 0, 0.4, 0.001), "TrainMaxDelay"),
        ((0.4, 24, 0, 0.4, 0.001), "TrainMaxDelay"),
        ((0.4, 3, 0, 1.01, 0.001), "SpatialFlexShare"),
        ((0.4, 3, 0, 0.4, -0.001), "MovePenalty"),
    ],
)
def test_invalid_flex_switches_raise(values, match):
    with pytest.raises(ValueError, match=match):
        datacenter._validate_flex_switches(*values)


def test_spatial_routes_respect_scope_and_convert_anchor_distance(
    monkeypatch, tmp_path
):
    distance = pd.DataFrame(
        [[0.0, 10.0, 20.0], [10.0, 0.0, 30.0], [20.0, 30.0, 0.0]],
        index=["ba1", "ba2", "ba3"],
        columns=["ba1", "ba2", "ba3"],
    )
    monkeypatch.setattr(datacenter, "_read_ba_distance", lambda _: distance)
    pd.DataFrame({"aggreg": ["agg"], "rb": ["ba2"]}).to_csv(
        tmp_path / "aggreg2anchorreg.csv", index=False
    )
    hierarchy = pd.DataFrame(
        {"r": ["ba1", "agg", "ba3"], "country": ["USA", "USA", "CAN"]}
    )
    routes, distances = datacenter._make_spatial_flex_inputs(
        "unused", tmp_path, hierarchy, "r", scope=1
    )

    assert ("ba1", "agg") in set(routes.itertuples(index=False, name=None))
    assert ("ba1", "ba3") not in set(routes.itertuples(index=False, name=None))
    assert distances.set_index(["*r", "rr"]).loc[("ba1", "agg"), "km"] == pytest.approx(
        16.09344
    )


def test_spatial_scope_two_allows_cross_country(monkeypatch, tmp_path):
    distance = pd.DataFrame(
        [[0.0, 25.0], [25.0, 0.0]], index=["a", "b"], columns=["a", "b"]
    )
    monkeypatch.setattr(datacenter, "_read_ba_distance", lambda _: distance)
    hierarchy = pd.DataFrame({"r": ["a", "b"], "country": ["USA", "CAN"]})

    routes, _ = datacenter._make_spatial_flex_inputs(
        "unused", tmp_path, hierarchy, "r", scope=2
    )

    assert ("a", "b") in set(routes.itertuples(index=False, name=None))


def test_spatial_scope_zero_keeps_only_local_routes(monkeypatch, tmp_path):
    distance = pd.DataFrame(
        [[0.0, 25.0], [25.0, 0.0]], index=["a", "b"], columns=["a", "b"]
    )
    monkeypatch.setattr(datacenter, "_read_ba_distance", lambda _: distance)
    hierarchy = pd.DataFrame({"r": ["a", "b"], "country": ["USA", "CAN"]})

    routes, _ = datacenter._make_spatial_flex_inputs(
        "unused", tmp_path, hierarchy, "r", scope=0
    )

    assert set(routes.itertuples(index=False, name=None)) == {("a", "a"), ("b", "b")}


def test_no_build_disables_cross_country_total_siting_equation():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")

    assert "Sw_DatacenterDeploymentType must be 0, 1, or 2." in inputs
    total_siting = model.rsplit("eq_datacenter_total_siting(t)", 1)[1].split("..", 1)[0]
    assert "not Sw_DatacenterNoBuild" in total_siting


def test_gams_uses_daily_spatial_training_and_rigid_inference():
    repo = Path(__file__).parents[1]
    inputs = (repo / "b_inputs.gms").read_text(encoding="utf-8")
    model = (repo / "c_supplymodel.gms").read_text(encoding="utf-8")
    objective = (repo / "c_supplyobjective.gms").read_text(encoding="utf-8")
    temporal = (repo / "d1_temporal_params.gms").read_text(encoding="utf-8")
    unfix = (repo / "d2_unfix_op.gms").read_text(encoding="utf-8")
    varfix = (repo / "d2_varfix.gms").read_text(encoding="utf-8")
    stress_periods = (repo / "ReEDS_Augur" / "stress_periods.py").read_text(
        encoding="utf-8"
    )
    processor = (repo / "input_processing" / "datacenter.py").read_text(
        encoding="utf-8"
    )

    assert "DATACENTER_INFER_FLOW" not in model
    assert "DATACENTER_TRAIN_FLOW" not in model
    assert "eq_datacenter_infer_rigid" in model
    assert "set datacenter_train_day(*)" in inputs
    assert "DATACENTER_TRAIN_SPATIAL(r,datacenter_train_day,rr,t)" in model
    assert "DATACENTER_TRAIN_FLEX_FLOW" in model
    assert "eq_datacenter_train_flex_source" in model
    assert "eq_datacenter_train_flex_destination" in model
    assert "DATACENTER_TRAIN_FLEX_FLOW.lo" in unfix
    assert "DATACENTER_TRAIN_FLEX_FLOW.fx" in varfix
    assert "eq_datacenter_train_no_advance" not in model
    assert "eq_datacenter_train_max_delay" not in model
    assert "datacenter_train_day_weight(datacenter_train_day)" in objective
    report_params = (repo / "e_report_params.csv").read_text(encoding="utf-8")
    report = (repo / "e_report.gms").read_text(encoding="utf-8")
    assert (
        "datacenter_train_spatial_annual(r,datacenter_train_day,rr,t)" in report_params
    )
    assert "DATACENTER_TRAIN_SPATIAL.l(r,datacenter_train_day,rr,t)" in report
    assert "datacenter_train_temporal_shift_h(r,allh,t)" in report_params
    assert "datacenter_train_rep_wrap_energy_r(r,t)" in report_params
    assert "datacenter_train_stress_wrap_energy_r(r,t)" in report_params
    assert (
        "DATACENTER_TRAIN.l(r,allh,t) - DATACENTER_TRAIN_REFERENCE.l(r,allh,t)"
        in report
    )
    assert (
        "Sw_DatacenterTrainTemporalFlexShare"
        not in report.split("datacenter_train_temporal_shift_h(r,allh,t)", 1)[1].split(
            "datacenter_train_flexible_energy_r", 1
        )[0]
    )
    assert "datacenter_train_day_prefix" not in model
    assert "datacenter_train_route_source" in temporal
    assert "$include inputs_case%ds%datacenter_infer_multiplier.csv" in temporal
    assert "$include inputs_case%ds%datacenter_train_day_h.csv" in temporal
    assert 'rename(columns={"day": "*day"})' in processor
    assert "datacenter_processing.refresh_flex_timeseries_inputs" in stress_periods
