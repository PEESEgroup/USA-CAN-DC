"""Non-solving tests for the EWSI C0-C8 inputs (frozen demand, routes, siting,
border transmission and case configuration). None of these tests calls GAMS
solve, runbatch.py or PRAS."""

import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from input_processing import datacenter as dc
from input_processing import datacenter_ewsi as ewsi

REEDS = Path(__file__).resolve().parents[1]
DC_DIR = REEDS / "inputs" / "datacenter"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Constants and committed static inputs
# ---------------------------------------------------------------------------
def test_rho_constants_match_gams():
    text = (REEDS / "b_inputs.gms").read_text()
    idle = float(re.search(r"datacenter_rho_idle[^/]*/\s*([0-9.]+)\s*/", text).group(1))
    rmax = float(re.search(r"datacenter_rho_max[^/]*/\s*([0-9.]+)\s*/", text).group(1))
    assert (idle, rmax) == (ewsi.RHO_IDLE, ewsi.RHO_MAX)


def test_service_mix_is_complete_and_flagged_as_placeholder():
    mix = ewsi.read_service_mix(str(DC_DIR), list(range(2022, 2051)))
    assert np.allclose(mix["interactive_share"] + mix["batch_share"], 1.0)
    assert mix["status"].str.contains("PLACEHOLDER").all()


def test_service_mix_rejects_bad_shares(tmp_path):
    pd.DataFrame({"year": [2030], "interactive_share": [0.6], "batch_share": [0.5],
                  "status": ["x"], "source": ["y"]}).to_csv(
        tmp_path / ewsi.SERVICE_MIX_FILE, index=False)
    with pytest.raises(ValueError, match="must equal 1"):
        ewsi.read_service_mix(str(tmp_path))


def test_workload_conversion_is_definitional_identity():
    conv = ewsi.read_workload_conversion(str(DC_DIR), list(range(2022, 2051)))
    assert list(conv.columns) == ewsi.SERVICES
    assert np.allclose(conv.to_numpy(), 1.0)


def test_committed_eligibility_mask_pins_interactive_and_domestic_batch():
    mask = ewsi.read_route_eligibility(str(DC_DIR))
    allowed = mask.loc[mask["allowed"] == 1]
    assert set(allowed["service"]) == {"infer_batch"}
    assert (allowed["origin_country"] != allowed["destination_country"]).all()


def _interactive_mask(tmp_path, threshold):
    mask = pd.read_csv(DC_DIR / ewsi.ROUTE_ELIGIBILITY_FILE)
    row = (mask["service"] == "infer_interactive") & (mask["origin_country"] == "USA") & (
        mask["destination_country"] == "CAN")
    mask.loc[row, "allowed"] = 1
    mask.loc[row, "sla_threshold_ms"] = threshold
    mask.to_csv(tmp_path / ewsi.ROUTE_ELIGIBILITY_FILE, index=False)
    return row


def test_remote_interactive_without_latency_evidence_is_rejected(tmp_path):
    _interactive_mask(tmp_path, np.nan)
    with pytest.raises(ValueError, match="SLA network-RTT"):
        ewsi.read_route_eligibility(str(tmp_path))
    row = _interactive_mask(tmp_path, 40.0)
    assert ewsi.read_route_eligibility(str(tmp_path)).loc[row, "allowed"].iloc[0] == 1


def test_latency_model_formula_and_committed_values():
    rtt = ewsi.read_latency_model(str(DC_DIR))
    # 10 ms overhead + 2 * 1000 km * 1.5 * 4.9 us/km = 24.7 ms
    assert rtt(1000.0) == pytest.approx(24.7)
    assert rtt(0.0) == pytest.approx(10.0)
    model = pd.read_csv(DC_DIR / ewsi.LATENCY_MODEL_FILE).set_index("parameter")
    assert model.loc["fiber_us_per_km_one_way", "status"] == "PHYSICAL"
    assert model.loc["route_circuity", "status"].startswith("ASSUMPTION")


def test_interactive_links_are_screened_by_computed_rtt(tmp_path):
    _interactive_mask(tmp_path, 40.0)
    mask = ewsi.read_route_eligibility(str(tmp_path))
    country = {"us1": "USA", "ca_near": "CAN", "ca_far": "CAN"}
    km = {("us1", "ca_near"): 500.0, ("us1", "ca_far"): 2500.0}
    routes = ewsi.make_inference_routes(
        mask, country, lambda o, d: km.get((o, d), 9999.0), ["ca_near", "ca_far"], 0,
        origins=["us1"], rtt_ms=ewsi.read_latency_model(str(DC_DIR)))
    interactive = routes.loc[routes["service"] == "infer_interactive"]
    assert set(interactive["rr"]) == {"ca_near"}          # 2500 km -> 46.75 ms > 40 ms
    assert (interactive["rtt_ms"] <= 40.0).all()
    assert set(routes.loc[routes["service"] == "infer_batch", "rr"]) == {"ca_near", "ca_far"}
    with pytest.raises(ValueError, match="latency model"):
        ewsi.make_inference_routes(mask, country, lambda o, d: 1.0, ["ca_near"], 0,
                                   origins=["us1"])


# ---------------------------------------------------------------------------
# Frozen reference-service demand
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reference():
    return ewsi.read_reference_service_demand(str(DC_DIR))


def test_reference_demand_schema_and_coverage(reference):
    assert set(reference["scenario"]) == {"low", "mid", "high"}
    assert set(reference["service"]) == set(ewsi.SERVICES)
    assert set(reference["layout_year"]) == {2028}
    assert (reference["source_id"] == ewsi.REFERENCE_SOURCE_ID).all()
    assert not reference.duplicated(["scenario", "ba", "t", "service"]).any()
    assert (reference[["k_ref_mw", "work_mw_avg", "it_mw_avg"]] >= 0).all().all()
    # Zero-capacity years are omitted (= zero demand); once a BA has reference
    # capacity, every later year through the horizon must be present.
    span = reference.groupby(["scenario", "ba", "service"])["t"].agg(["min", "max", "nunique"])
    assert (span["max"] == ewsi.REFERENCE_LAST_YEAR).all()
    assert (span["nunique"] == span["max"] - span["min"] + 1).all()
    assert (reference["k_ref_mw"] > 0).all()
    assert not reference["unit_work"].str.contains("token", case=False).any()


def test_committed_reference_demand_is_reproducible(tmp_path):
    rebuilt = ewsi.build_reference_service_demand_ba(str(REEDS)).round(9)
    path = tmp_path / "ref.csv"
    rebuilt.to_csv(path, index=False, lineterminator="\n")
    assert _sha(path) == _sha(DC_DIR / ewsi.REFERENCE_DEMAND_FILE)


def test_reference_capacity_matches_country_increments(reference):
    inc = pd.read_csv(DC_DIR / "country_annual_it_cap_increment.csv")
    inc = inc.loc[inc["scenario"] == "mid"].set_index("country").drop(columns="scenario")
    cumulative = inc.T.astype(float).cumsum() * 1000.0
    mid = reference.loc[(reference["scenario"] == "mid") & (reference["service"] == "train")]
    totals = mid.groupby(["t", "country"])["k_ref_mw"].sum().unstack()
    for year in range(2022, 2036):
        for country in ["USA", "CAN"]:
            assert totals.loc[year, country] == pytest.approx(
                cumulative.loc[str(year), country], rel=1e-7)


def test_reference_demand_formula_matches_legacy_baseline(reference):
    util = pd.read_csv(DC_DIR / "yearly_train_infer_util.csv").set_index("year")
    mix = ewsi.read_service_mix(str(DC_DIR))
    row = reference.loc[(reference["scenario"] == "mid") & (reference["t"] == 2030)
                        & (reference["ba"] == "p1")].set_index("service")
    k = row.loc["train", "k_ref_mw"]
    active = ewsi.RHO_MAX - ewsi.RHO_IDLE
    u = util.loc[2030]
    assert row.loc["train", "it_mw_avg"] == pytest.approx(
        active * k * u["train_share"] * u["train_util"], rel=1e-8)
    infer = row.loc["infer_interactive", "it_mw_avg"] + row.loc["infer_batch", "it_mw_avg"]
    assert infer == pytest.approx(active * k * u["infer_share"] * u["infer_util"], rel=1e-8)
    assert row.loc["infer_batch", "it_mw_avg"] == pytest.approx(
        infer * mix.loc[2030, "batch_share"], rel=1e-8)


def test_reference_path_equals_legacy_fixed_deployment_path():
    hierarchy = pd.read_csv(REEDS / "inputs" / "hierarchy_usacan_aggreg.csv")
    state_country = hierarchy[["st", "country"]].drop_duplicates()
    states = sorted(state_country["st"])
    years = list(range(2022, 2036))
    ref = ewsi.build_reference_it_path_state(str(DC_DIR), "mid", 2028, states,
                                             state_country, years)
    inc, cols = dc._read_country_increments(str(DC_DIR), "mid")
    legacy_inc = dc._build_state_increments(
        inc, dc._read_exogenous_allocation(str(DC_DIR), states, 2035),
        dc._read_fixed_allocation(str(DC_DIR), states), state_country,
        sorted(int(c) for c in cols), 2028, deployment_type=0)
    legacy_inc["year"] = legacy_inc["year"].astype(int)
    legacy = dc._make_cumulative_it(legacy_inc, states, years)
    pd.testing.assert_frame_equal(ref.reset_index(drop=True), legacy.reset_index(drop=True))


def test_reference_rejects_mismatched_layout_year(reference):
    r_ba = pd.DataFrame({"r": ["p1"], "ba": ["p1"]})
    with pytest.raises(ValueError, match="layout year"):
        ewsi.aggregate_reference_to_regions(reference, "mid", 2027, r_ba, ["p1"], [2030],
                                            allow_unmapped=True)


# ---------------------------------------------------------------------------
# Synthetic two-region case: frozen demand under relocated K
# ---------------------------------------------------------------------------
def _write_two_region_fixture(root):
    dc_dir = root / "inputs" / "datacenter"
    dc_dir.mkdir(parents=True)
    for name in [ewsi.SERVICE_MIX_FILE, ewsi.WORKLOAD_CONVERSION_FILE,
                 ewsi.ROUTE_ELIGIBILITY_FILE, "inference_route_eligibility_v3.csv",
                 ewsi.LATENCY_MODEL_FILE,
                 "yearly_train_infer_util.csv", "hourly_inference_trace.csv"]:
        shutil.copy(DC_DIR / name, dc_dir / name)
    rows = []
    for t in range(2022, 2051):
        for ba, st, country, k in [("us1", "NY", "USA", 100.0), ("ca1", "QC", "CAN", 40.0)]:
            for service, share in [("train", 0.2), ("infer_interactive", 0.15),
                                   ("infer_batch", 0.05)]:
                rows.append({"scenario": "mid", "ba": ba, "st": st, "country": country,
                             "t": t, "service": service, "k_ref_mw": k,
                             "work_mw_avg": k * share, "it_mw_avg": k * share,
                             "layout_year": 2028, "unit_work": "MWh-work per hour",
                             "source_id": ewsi.REFERENCE_SOURCE_ID})
    pd.DataFrame(rows).to_csv(dc_dir / ewsi.REFERENCE_DEMAND_FILE, index=False)
    inputs_case = root / "inputs_case"
    inputs_case.mkdir()
    (inputs_case / "set_allh.csv").write_text("h1\nh2\nh3\n")
    pd.DataFrame({"r": ["us1", "ca1"], "ba": ["us1", "ca1"]}).to_csv(
        inputs_case / "r_ba.csv", index=False)
    return inputs_case


def _run_case(root, inputs_case, sw, supply_mw):
    hierarchy = pd.DataFrame({"r": ["us1", "ca1"], "st": ["NY", "QC"],
                              "country": ["USA", "CAN"]})
    supply = pd.DataFrame({"r": ["us1", "ca1"], "dcbin": ["dc1", "dc1"],
                           "capacity_mw": supply_mw})
    out = ewsi.write_case_inputs(
        reeds_path=str(root), inputs_case=str(inputs_case), sw=sw,
        ewsi=ewsi.read_ewsi_switches(sw), hierarchy=hierarchy, region_col="r",
        scenario="mid", layout_year=2028, years=[2026, 2030, 2034],
        supply_curve=supply, region_timezones=None,
        distance_km=lambda o, d: 0.0 if o == d else 500.0,
        train_routes=pd.DataFrame({"r": ["us1", "us1", "ca1", "ca1"],
                                   "rr": ["us1", "ca1", "us1", "ca1"]}),
        n_train_days=2,
    )
    return out


def test_frozen_demand_is_byte_identical_when_capacity_and_switches_change(tmp_path):
    inputs_case = _write_two_region_fixture(tmp_path)
    base = {"Sw_DatacenterDemandMode": 1, "Sw_DatacenterDeploymentType": 0,
            "Sw_DatacenterSpatialFlexShare": 0.25, "Sw_DatacenterTrainTemporalFlexShare": 0.25}
    _run_case(tmp_path, inputs_case, base, [1e5, 1e5])
    first = _sha(inputs_case / ewsi.CASE_DEMAND_FILE)
    manifest_1 = pd.read_csv(inputs_case / ewsi.CASE_MANIFEST_FILE)
    # Hypothetical relocation: all new supply now sits in Canada, siting and
    # routing are enabled, transmission expansion toggled.
    moved = dict(base, Sw_DatacenterDeploymentType=2, Sw_DatacenterInferCrossBorderAllowed=1,
                 Sw_DatacenterInferSpatialFlexShare=0.25,
                 Sw_DatacenterTrainCrossBorderAllowed=0,
                 Sw_CrossBorderTransmissionExpansion=0)
    _run_case(tmp_path, inputs_case, moved, [0.0, 1e6])
    assert _sha(inputs_case / ewsi.CASE_DEMAND_FILE) == first
    manifest_2 = pd.read_csv(inputs_case / ewsi.CASE_MANIFEST_FILE)
    demand_rows = manifest_1["role"] == "demand_defining"
    assert manifest_1.loc[demand_rows, "sha256"].tolist() == manifest_2.loc[
        demand_rows, "sha256"].tolist()


def test_two_region_routes_are_sparse_cross_border_batch_only(tmp_path):
    inputs_case = _write_two_region_fixture(tmp_path)
    sw = {"Sw_DatacenterDemandMode": 1, "Sw_DatacenterInferMaxRoutesPerOrigin": 1}
    out = _run_case(tmp_path, inputs_case, sw, [1e5, 1e5])
    routes = out["routes"]
    assert set(routes["service"]) == {"infer_batch"}
    assert set(zip(routes["r"], routes["rr"])) == {("us1", "ca1"), ("ca1", "us1")}
    assert (routes["cross_border"] == 1).all()
    audit = out["audit"].set_index("item")
    assert audit.loc["infer_batch_routes", "variables_per_solve_year"] == 2 * 3
    assert audit.loc["unmodeled_reference_ba", "count"] == 0


def test_routes_reach_destinations_without_demand_and_keep_nearest():
    mask = ewsi.read_route_eligibility(str(DC_DIR))
    country = {"us1": "USA", "us2": "USA", "ca1": "CAN", "ca2": "CAN"}
    km = {("us1", "ca1"): 900.0, ("us1", "ca2"): 300.0, ("ca1", "us1"): 900.0,
          ("ca1", "us2"): 200.0}
    routes = ewsi.make_inference_routes(
        mask, country, lambda o, d: km.get((o, d), 5000.0),
        candidate_destinations=["us1", "us2", "ca1", "ca2"], max_routes_per_origin=1,
        origins=["us1", "ca1"])
    assert set(zip(routes["r"], routes["rr"])) == {("us1", "ca2"), ("ca1", "us2")}
    full = ewsi.make_inference_routes(
        mask, country, lambda o, d: 1.0, ["us1", "us2", "ca1", "ca2"], 0, origins=["us1"])
    assert set(full["rr"]) == {"ca1", "ca2"}          # never a domestic remote route
    with pytest.raises(ValueError, match="country mapping"):
        ewsi.make_inference_routes(mask, country, lambda o, d: 1.0, ["xx"], 0, origins=["us1"])


def test_nearest_n_keeps_links_to_regions_with_reference_servers():
    mask = ewsi.read_route_eligibility(str(DC_DIR))
    country = {"us1": "USA", "ca_empty1": "CAN", "ca_empty2": "CAN", "ca_live": "CAN"}
    km = {("us1", "ca_empty1"): 100.0, ("us1", "ca_empty2"): 200.0, ("us1", "ca_live"): 900.0}
    routes = ewsi.make_inference_routes(
        mask, country, lambda o, d: km[(o, d)], ["ca_empty1", "ca_empty2", "ca_live"], 1,
        origins=["us1"], priority_destinations={"ca_live"})
    # nearest overall (siting-only) + nearest with reference servers (always live)
    assert set(routes["rr"]) == {"ca_empty1", "ca_live"}


def test_legacy_mode_writes_only_empty_placeholders(tmp_path):
    inputs_case = _write_two_region_fixture(tmp_path)
    assert _run_case(tmp_path, inputs_case, {}, [1e5, 1e5]) is None
    for name in [ewsi.CASE_DEMAND_FILE, ewsi.CASE_IT_REF_FILE, ewsi.CASE_INFER_DISTANCE_FILE]:
        assert len(pd.read_csv(inputs_case / name)) == 0
    assert (inputs_case / ewsi.CASE_INFER_ROUTE_FILE).read_text().strip() == ""


def test_switch_defaults_reproduce_legacy_behavior():
    defaults = ewsi.read_ewsi_switches({})
    assert defaults["demand_mode"] == 0
    assert defaults["train_cross_border"] == 1
    assert defaults["infer_cross_border"] == 0
    assert defaults["infer_share"] == 0.0
    assert defaults["backstop_mode"] == 0
    assert defaults["transmission_border_expansion"] == 1
    cases = pd.read_csv(REEDS / "cases.csv", index_col=0)
    expected = {"Sw_DatacenterDemandMode": "0", "Sw_DatacenterTrainCrossBorderAllowed": "1",
                "Sw_DatacenterInferCrossBorderAllowed": "0",
                "Sw_DatacenterSitingBackstopMode": "0",
                "Sw_CrossBorderTransmissionExpansion": "1", "Sw_EWSIRunGate": "0"}
    for key, value in expected.items():
        assert str(cases.loc[key, "Default Value"]) == value


# ---------------------------------------------------------------------------
# Two-region arithmetic mirroring the GAMS equations
# ---------------------------------------------------------------------------
def test_two_region_conservation_capacity_and_energy_arithmetic():
    active = ewsi.RHO_MAX - ewsi.RHO_IDLE
    hours = np.array([3.0, 3.0])          # two 3-hour timeslices
    day_weight = 10.0                      # occurrences per year
    mult = {"o": np.array([0.8, 1.2]), "d": np.array([1.0, 1.0])}
    interactive = {"o": 20.0, "d": 5.0}    # annual-average MW-work
    batch = {"o": 10.0, "d": 2.0}
    share = 0.25
    # Origin demand by timeslice (origin-local trace)
    D = {r: (interactive[r] + batch[r]) * mult[r] for r in mult}
    B = {r: batch[r] * mult[r] for r in mult}
    # A feasible export from o to d within both the batch subset and the cap
    route = np.minimum(B["o"], share * D["o"]) * 0.9
    executed = {"o": D["o"] - route, "d": D["d"] + route}
    # Conservation in each timeslice, no temporal shifting of inference
    assert np.allclose(executed["o"] + executed["d"], D["o"] + D["d"])
    assert np.allclose(route, np.minimum(route, B["o"]))
    assert (route <= share * D["o"] + 1e-12).all()
    # Destination server capacity with idle power from installed K
    K = {"o": 60.0, "d": 30.0}
    train_exec = {"o": 5.0, "d": 3.0}
    for r in K:
        assert (train_exec[r] + executed[r] <= active * K[r] + 1e-9).all()
    # Facility load = PUE * (idle*K + active work); exported work leaves o
    pue = {"o": 1.3, "d": 1.15}
    load = {r: pue[r] * (ewsi.RHO_IDLE * K[r] + train_exec[r] + executed[r]) for r in K}
    assert load["o"][1] < pue["o"] * (ewsi.RHO_IDLE * K["o"] + train_exec["o"] + D["o"][1])
    # Idle electricity follows K even when all exportable work leaves
    assert (load["o"] >= pue["o"] * ewsi.RHO_IDLE * K["o"]).all()
    # MW -> MWh: timeslice duration times representative-day weight, once
    annual_route_mwh = float((route * hours).sum() * day_weight)
    assert annual_route_mwh == pytest.approx(float(route.sum()) * 3.0 * 10.0)


# ---------------------------------------------------------------------------
# Finite supply preflight
# ---------------------------------------------------------------------------
def _preflight(supply, floor_mw=10.0, k_2030=50.0):
    k_ref = pd.DataFrame({"*r": ["a", "a", "b", "b"], "t": [2028, 2030, 2028, 2030],
                          "MW": [floor_mw, k_2030, 5.0, 5.0]})
    demand = pd.DataFrame({"*r": ["a"] * 3, "t": [2030] * 3,
                           "service": ewsi.SERVICES, "MW": [5.0, 6.0, 2.0]})
    sc = pd.DataFrame({"r": ["a", "b", "a"], "dcbin": ["dc1", "dc1", dc.DATACENTER_SC_OVERFLOW_BIN],
                       "capacity_mw": supply + [1e7]})
    return ewsi.finite_supply_preflight(
        k_ref, demand, sc, {"a": "USA", "b": "CAN"}, 2028,
        floor=pd.Series({"a": floor_mw, "b": 5.0}), infer_peak_multiplier=1.5,
        train_spatial_share=0.25, train_temporal_share=0.25, infer_cross_share=0.25,
        infer_cross_border=1, train_cross_border=1)


def test_preflight_ignores_disabled_overflow_bin_and_flags_shortfalls():
    ok = _preflight([100.0, 100.0])
    assert ok["ok"].all()
    short = _preflight([20.0, 100.0]).set_index(["check", "scope"])
    assert not short.loc[("country_additions", "USA"), "ok"]
    assert short.loc[("continental_additions", "USA+CAN"), "ok"]


def test_preflight_local_pinned_screen():
    result = _preflight([0.0, 1000.0], floor_mw=0.0, k_2030=0.0)
    local = result.loc[result["check"] == "local_pinned"].iloc[0]
    pinned = 1.5 * (6.0 + 0.75 * 2.0) + 0.75 * 0.75 * 5.0
    assert local["required_mw"] == pytest.approx(pinned / (ewsi.RHO_MAX - ewsi.RHO_IDLE))
    assert not local["ok"]


def test_committed_supply_curve_preflight_at_aggreg_level(reference):
    """Static preflight of the real inputs for the C0-C8 spatial setup."""
    hierarchy = pd.read_csv(REEDS / "inputs" / "hierarchy_usacan_aggreg.csv", dtype={"ba": str})
    r_ba = hierarchy[["aggreg", "ba"]].rename(columns={"aggreg": "r"})
    regions = sorted(r_ba["r"].unique())
    years = [2030, 2032, 2034, 2035]
    demand, k_ref = ewsi.aggregate_reference_to_regions(reference, "mid", 2028, r_ba, regions, years)
    _, floor = ewsi.aggregate_reference_to_regions(reference, "mid", 2028, r_ba, regions, [2028])
    curve = pd.read_csv(DC_DIR / "ba_datacenter_supply_curve.csv", dtype={"ba": str})
    curve = curve.merge(r_ba, on="ba").groupby("r", as_index=False)["capacity_mw"].sum()
    curve["dcbin"] = "dc1"
    region_country = hierarchy.drop_duplicates("aggreg").set_index("aggreg")["country"].to_dict()
    trace = dc._read_inference_trace(str(DC_DIR))
    result = ewsi.finite_supply_preflight(
        k_ref, demand, curve, region_country, 2028, floor.set_index("*r")["MW"],
        float(trace.loc[trace["type"] == "wd", "multiplier"].max()), 0.25, 0.25, 0.25, 1, 1)
    assert set(result["check"]) == {"country_additions", "continental_additions", "local_pinned"}
    # Totals are reported, not forced: the readiness report lists any failures.
    assert np.isfinite(result["required_mw"]).all()


# ---------------------------------------------------------------------------
# E0/E1 border-only transmission difference
# ---------------------------------------------------------------------------
def test_border_candidate_sets_e0_vs_e1_on_committed_inputs():
    hierarchy = pd.read_csv(REEDS / "inputs" / "hierarchy_usacan_aggreg.csv")
    country = hierarchy.set_index("ba")["country"].to_dict()
    tdir = REEDS / "inputs" / "transmission"
    fut = pd.concat([
        pd.read_csv(tdir / "transmission_capacity_future_ba_baseline.csv", comment="#"),
        pd.read_csv(tdir / "transmission_capacity_future_ba_border_expansion.csv", comment="#"),
    ], ignore_index=True)
    e0 = ewsi.border_candidate_sets(fut, country, border_expansion=0)
    e1 = ewsi.border_candidate_sets(fut, country, border_expansion=1)
    pd.testing.assert_frame_equal(e0["domestic_candidates"], e1["domestic_candidates"])
    pd.testing.assert_frame_equal(e0["border_committed"], e1["border_committed"])
    assert len(e0["border_candidates"]) == 0
    assert len(e1["border_candidates"]) == 15
    assert set(e0["border_committed"]["notes"]) == {"MATL", "MMTP/GNTL", "CHPE", "NECEC"}


def test_gams_e0_rule_precedes_committed_project_restore():
    text = (REEDS / "b_inputs.gms").read_text()
    e0 = text.index("(not Sw_CrossBorderTransmissionExpansion)")
    restrict = text.index("$endif.transrestrict")
    restore = text.index("routes_inv(r,rr,trtype,t)$[notvsc(trtype)$invtran_exog(r,rr,trtype,t)] = yes")
    assert restrict < e0 < restore
    block = text[e0 - 200:e0 + 300]
    assert "r_country" in block and "routes(" not in block.split("= no")[0].split("routes_inv")[-1]


# ---------------------------------------------------------------------------
# Static GAMS formulation checks
# ---------------------------------------------------------------------------
def _equation(text, name):
    start = text.index(f"\n{name}(")
    end = text.index(";\n", start)
    return text[start:end]


def test_frozen_mode_base_demand_does_not_use_optimized_capacity():
    text = (REEDS / "c_supplymodel.gms").read_text()
    for name in ["eq_datacenter_base_train", "eq_datacenter_base_infer"]:
        eq = _equation(text, name)
        legacy, frozen = eq.split("$(Sw_DatacenterDemandMode = 0)")[0], eq.split(
            "$(Sw_DatacenterDemandMode = 0)")[1]
        assert "CAP_DATACENTER" in legacy
        assert "CAP_DATACENTER" not in frozen
        assert "datacenter_demand_annual" in frozen
    rigid = _equation(text, "eq_datacenter_infer_rigid")
    assert "(Sw_DatacenterDemandMode = 0)" in rigid
    exec_eq = _equation(text, "eq_datacenter_infer_exec")
    assert "DATACENTER_INFER_ROUTE(r,rr,h,t)" in exec_eq
    assert "DATACENTER_INFER_ROUTE(rr,r,h,t)" in exec_eq
    cap = _equation(text, "eq_datacenter_infer_cross_share")
    assert "datacenter_cross_border(r,rr)" in cap and "=g=" in cap


def test_optional_formulations_are_switch_gated():
    text = (REEDS / "c_supplymodel.gms").read_text()
    util = _equation(text, "eq_datacenter_min_util")
    assert "$Sw_DatacenterMinUtilShare" in util and "(Sw_DatacenterDemandMode = 1)" in util
    assert "CAP_DATACENTER(r,t)" in util.split("=g=")[1]
    assert "(Sw_DatacenterInferCapBasis = 0)" in _equation(text, "eq_datacenter_infer_cross_share")
    annual = _equation(text, "eq_datacenter_infer_cross_share_annual")
    assert "(Sw_DatacenterInferCapBasis = 1)" in annual and annual.count("hours(h)") == 3
    exec_eq = _equation(text, "eq_datacenter_infer_exec")
    assert "DATACENTER_INFER_ROUTE_INT(r,rr,h,t)" in exec_eq
    assert "DATACENTER_INFER_ROUTE_INT(rr,r,h,t)" in exec_eq
    assert '"infer_interactive",t)' in _equation(text, "eq_datacenter_infer_int_limit")


def test_transmission_switch_only_changes_border_investment_routes():
    """Task 4: Sw_CrossBorderTransmissionExpansion must touch nothing but routes_inv."""
    uses = []
    for path in REEDS.glob("*.gms"):
        for i, line in enumerate(path.read_text().splitlines()):
            if "Sw_CrossBorderTransmissionExpansion" in line and not line.lstrip().startswith("*"):
                uses.append((path.name, i, line.strip()))
    executable = [u for u in uses if "abort$" not in u[2] and "%Sw_Cross" not in u[2]
                  and not u[2].startswith('"Sw_CrossBorder')]
    assert executable == [("b_inputs.gms", executable[0][1],
                           "$[(not Sw_CrossBorderTransmissionExpansion)")]
    python_uses = [p.name for p in (REEDS / "input_processing").glob("*.py")
                   if "transmission_border_expansion" in p.read_text()
                   or "Sw_CrossBorderTransmissionExpansion" in p.read_text()]
    assert python_uses == ["datacenter_ewsi.py"]
    src = (REEDS / "input_processing" / "datacenter_ewsi.py").read_text()
    assert src.count('ewsi["transmission_border_expansion"]') == 0   # read, never used


def test_gams_launch_stamp_guard_and_backstop_controls():
    text = (REEDS / "b_inputs.gms").read_text()
    assert "ewsi_run_approved.txt $abort" in text
    assert "Sw_DatacenterSitingBackstopMode = 1)] = 0" in text
    fill = (REEDS / "d1_datacenter_sc_fill.gms").read_text()
    assert "Sw_DatacenterSitingBackstopMode = 1" in fill and "abort$" in fill


# ---------------------------------------------------------------------------
# Phase 3 case configuration (seven cases C0-C6) - T08
# ---------------------------------------------------------------------------
V3_FILE = REEDS / "cases_usacan_ewsi_v3.csv"
REV2_ARCHIVE = REEDS / "current_work_package" / "archive" / "rev2" / "cases_usacan_ewsi_rev2_C0-C8.csv"
TABLE_V3 = {  # E, inference cross-border W, deployment type S
    "C0": (0, 0, 0), "C1": (1, 0, 0), "C2": (0, 1, 0), "C3": (1, 1, 0),
    "C4": (1, 1, 1), "C5": (1, 1, 2), "C6": (0, 1, 2),
}
VARYING_V3 = {"Sw_CrossBorderTransmissionExpansion", "Sw_DatacenterInferCrossBorderAllowed",
              "Sw_DatacenterDeploymentType"}


@pytest.fixture(scope="module")
def ewsi_cases():
    return pd.read_csv(V3_FILE, index_col=0, dtype=str)


def _cols(frame, prefix="EWSI3_"):
    return [c for c in frame.columns if c.startswith(prefix)]


def test_t08_exactly_seven_live_cases_matching_the_table(ewsi_cases):
    cases = _cols(ewsi_cases)
    assert [c for c in ewsi_cases.columns if c not in ["Description", "Choices", "Default Value"]] == cases
    assert [c.split("_")[1] for c in cases] == [f"C{i}" for i in range(7)]
    for case in cases:
        e, w, s = TABLE_V3[case.split("_")[1]]
        col = ewsi_cases[case]
        assert int(col["Sw_CrossBorderTransmissionExpansion"]) == e
        assert int(col["Sw_DatacenterInferCrossBorderAllowed"]) == w
        assert int(col["Sw_DatacenterDeploymentType"]) == s
        for key, value in {"Sw_EWSIRunGate": "1", "Sw_DatacenterDemandMode": "1",
                           "Sw_DatacenterSitingBackstopMode": "1", "ignore": "0"}.items():
            assert col[key] == value
    assert not (REEDS / "cases_usacan_ewsi.csv").exists()          # rev2 not selectable


def test_t08_common_controls_identical_and_only_ewsi_switches_vary(ewsi_cases):
    common = ewsi_cases.loc[~ewsi_cases.index.isin(VARYING_V3), _cols(ewsi_cases)].fillna("")
    assert (common.nunique(axis=1) == 1).all(), common.loc[common.nunique(axis=1) > 1]
    col = ewsi_cases[_cols(ewsi_cases)[0]]
    expected = {
        "Sw_DatacenterTrainLocalOnly": "1", "Sw_DatacenterSpatialFlexShare": "0",
        "Sw_DatacenterSpatialFlexScope": "0", "Sw_DatacenterTrainCrossBorderAllowed": "0",
        "Sw_DatacenterTrainTemporalFlexShare": "0.25", "Sw_DatacenterTrainMaxDelayHours": "3",
        "Sw_DatacenterInferRoutingMode": "1", "Sw_DatacenterInferSpatialFlexShare": "0.25",
        "Sw_DatacenterInferCrossBorderShare": "0.25",
        "Sw_DatacenterInferRoutingEligibility": "inference_route_eligibility_v3.csv",
        "Sw_DatacenterScenario": "mid", "transhurdlecountryscen": "low",
        "GSw_PRMTRADE_level": "whole_pool", "GSw_OpResTradeLevel": "canus_pool",
    }
    for key, value in expected.items():
        assert col[key] == value, key


def test_t08_e0_e1_pairs_differ_only_in_border_expansion(ewsi_cases):
    def col(case_id):
        return ewsi_cases[[c for c in _cols(ewsi_cases) if c.split("_")[1] == case_id][0]].fillna("")
    for e1, e0 in [("C1", "C0"), ("C3", "C2"), ("C5", "C6")]:
        a, b = col(e1), col(e0)
        assert list(a.index[a != b]) == ["Sw_CrossBorderTransmissionExpansion"]
    a, b = col("C3"), col("C1")                     # W pair
    assert list(a.index[a != b]) == ["Sw_DatacenterInferCrossBorderAllowed"]


def test_t08_manifests_regenerate_and_rev2_archive_is_recoverable(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_cases", REEDS / "script" / "ewsi" / "build_cases_usacan_ewsi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    legacy = {p: _sha(p) for p in REEDS.glob("cases_usacan*.csv") if "ewsi" not in p.name}
    for build, target in [(module.build_v3, V3_FILE), (module.build, REV2_ARCHIVE)]:
        path = tmp_path / target.name
        build(str(REEDS)).to_csv(path, lineterminator="\n")
        assert _sha(path) == _sha(target)
    assert legacy == {p: _sha(p) for p in legacy}
    rev2 = pd.read_csv(REV2_ARCHIVE, index_col=0, dtype=str)
    assert len(_cols(rev2, "EWSI_")) == 9


def test_t08_new_switches_exist_in_default_cases_file(ewsi_cases):
    defaults = pd.read_csv(REEDS / "cases.csv", index_col=0)
    assert [s for s in ewsi_cases.index if s not in defaults.index] == []
    for key, value in {"Sw_DatacenterTrainLocalOnly": "0", "Sw_DatacenterInferRoutingMode": "0",
                       "Sw_DatacenterMinUtilBasis": "0"}.items():
        assert str(defaults.loc[key, "Default Value"]) == value


def test_t08_domestic_batch_routing_common_and_w_removes_only_foreign_links():
    mask = ewsi.read_route_eligibility(str(DC_DIR), "inference_route_eligibility_v3.csv")
    allowed = mask.loc[mask["allowed"] == 1]
    assert set(allowed["service"]) == {"infer_batch"}             # interactive remote OFF
    assert {("USA", "USA"), ("CAN", "CAN"), ("USA", "CAN"), ("CAN", "USA")} == set(
        zip(allowed["origin_country"], allowed["destination_country"]))
    text = (REEDS / "b_inputs.gms").read_text()
    block = text[text.index("set datacenter_infer_link_day("):text.index("set datacenter_infer_origin(r)")]
    assert "$[datacenter_cross_border(r,rr)\n    $(not Sw_DatacenterInferCrossBorderAllowed)] = no" in block


def test_t08_frozen_demand_identical_across_v3_switches(tmp_path):
    inputs_case = _write_two_region_fixture(tmp_path)
    shas = set()
    for e, w, s in TABLE_V3.values():
        sw = {"Sw_DatacenterDemandMode": 1, "Sw_DatacenterTrainLocalOnly": 1,
              "Sw_DatacenterTrainCrossBorderAllowed": 0, "Sw_DatacenterInferRoutingMode": 1,
              "Sw_DatacenterInferCrossBorderAllowed": w, "Sw_CrossBorderTransmissionExpansion": e,
              "Sw_DatacenterDeploymentType": s,
              "Sw_DatacenterInferRoutingEligibility": "inference_route_eligibility_v3.csv"}
        out = _run_case(tmp_path, inputs_case, sw, [1e5, 1e5] if s == 0 else [0.0, 1e6])
        shas.add(_sha(inputs_case / ewsi.CASE_DEMAND_FILE))
        assert len(out["audit"].query("item == 'train_spatial_routes'")) == 1
        assert int(out["audit"].set_index("item").loc["train_spatial_routes", "count"]) == 0
    assert len(shas) == 1


# ---------------------------------------------------------------------------
# T01 training local only
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [{"Sw_DatacenterSpatialFlexShare": 0.25},
                                 {"Sw_DatacenterSpatialFlexScope": 1},
                                 {"Sw_DatacenterTrainCrossBorderAllowed": 1}])
def test_t01_local_training_rejects_any_spatial_setting(bad):
    sw = {"Sw_DatacenterDemandMode": 1, "Sw_DatacenterTrainLocalOnly": 1,
          "Sw_DatacenterTrainCrossBorderAllowed": 0, **bad}
    with pytest.raises(ValueError, match="rejects any training spatial setting"):
        ewsi.read_ewsi_switches(sw)
    text = (REEDS / "b_inputs.gms").read_text()
    assert "Sw_DatacenterTrainLocalOnly=1 rejects any training spatial setting" in text


def test_t01_gams_training_spatial_paths_disabled_in_local_mode():
    b = (REEDS / "b_inputs.gms").read_text()
    assert "datacenter_spatial_route(r,rr)$Sw_DatacenterTrainLocalOnly = no ;" in b
    c = (REEDS / "c_supplymodel.gms").read_text()
    for name in ["eq_datacenter_train_spatial_conservation", "eq_datacenter_train_spatial_share",
                 "eq_datacenter_train_reference"]:
        assert "(not Sw_DatacenterTrainLocalOnly)" in _equation(c, name)
    local = _equation(c, "eq_datacenter_train_reference_local")
    assert "DATACENTER_TRAIN_REFERENCE(r,h,t) =e= DATACENTER_BASE_TRAIN(r,h,t)" in local
    # Training objective cost sums only over (now empty) training routes
    o = (REEDS / "c_supplyobjective.gms").read_text()
    seg = o[o.index("* --- penalty for daily training workload moved"):o.index("* --- penalty for batch inference")]
    assert "datacenter_spatial_route(r,rr)" in seg


def test_t01_local_temporal_deferral_is_direct_and_within_three_hours(monkeypatch, tmp_path):
    """Reuses the legacy route builder: every training route is one direct hop."""
    import test_datacenter_flex as flex

    daily = flex._daily_inputs(monkeypatch, tmp_path, duration=3,
                               periods={"p1": [f"h{i:03d}" for i in range(8)]}, delay=3)
    delays = daily["route_delay"]["delay_hours"]
    assert (delays <= 3 + 1e-9).all()
    sources = daily["route_source"].groupby("route").size()
    assert (sources == 1).all()                      # one source per route => no chaining


# ---------------------------------------------------------------------------
# T02-T06 day-ahead inference arithmetic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("block", [1, 2, 3, 4, 6, 8, 12, 24])
def test_t02_day_partition_for_every_allowed_block_length(block):
    n = 24 // block
    hours = [f"d{d}h{i}" for d in range(3) for i in range(n)]
    day_hours = pd.DataFrame({"day": [h.split("h")[0] for h in hours], "h": hours})
    duration = pd.Series(float(block), index=hours)
    assert ewsi.validate_day_partition(day_hours, duration, hours)
    with pytest.raises(ValueError, match="more than one"):
        ewsi.validate_day_partition(pd.concat([day_hours, day_hours.iloc[[0]].assign(day="x")]),
                                    duration, hours)
    with pytest.raises(ValueError, match="not covered"):
        ewsi.validate_day_partition(day_hours.iloc[1:], duration, hours)


def test_t02_mixed_rep_and_stress_blocks_and_bad_day_length():
    hours = [f"r{i}" for i in range(8)] + [f"s{i}" for i in range(6)]
    day_hours = pd.DataFrame({"day": ["rep"] * 8 + ["stress"] * 6, "h": hours})
    duration = pd.Series([3.0] * 8 + [4.0] * 6, index=hours)
    assert ewsi.validate_day_partition(day_hours, duration, hours)
    with pytest.raises(ValueError, match="24 h"):
        ewsi.validate_day_partition(day_hours, duration.replace(4.0, 3.0), hours)


def test_t02_stress_refresh_keeps_only_latest_iteration():
    import test_datacenter_flex as flex

    assert hasattr(flex, "test_dynamic_stress_refresh_uses_only_latest_cumulative_iteration")


def _two_region_day(spiky=False):
    hours = [f"h{i}" for i in range(8)]
    day_hours = pd.DataFrame({"day": "d1", "h": hours})
    duration = pd.Series(3.0, index=hours)
    mult_o = [0.5, 0.5, 1.0, 2.0, 2.0, 1.0, 0.5, 0.5] if spiky else [1.0] * 8
    mult = pd.DataFrame({"r": ["o"] * 8 + ["d"] * 8, "h": hours * 2,
                         "multiplier": mult_o + [1.0, 0, 0, 0, 0, 0, 0, 7.0]})
    annual = pd.DataFrame({"r": ["o", "d"], "service": "infer_batch", "t": 2030, "MW": [10.0, 0.0]})
    return annual, mult, day_hours, duration


def test_t03_phi_sums_to_one_follows_origin_clock_and_zero_work_has_no_route():
    annual, mult, day_hours, duration = _two_region_day(spiky=True)
    work, phi = ewsi.daily_inference_profile(annual, mult, day_hours, duration)
    assert set(work["r"]) == {"o"}                         # E=0 at d: no outgoing route
    assert set(phi["r"]) == {"o"}
    assert phi.groupby(["r", "day"])["phi"].sum().to_numpy() == pytest.approx([1.0])
    assert (phi["phi"] >= 0).all()
    o_phi = phi.set_index("h")["phi"]
    assert o_phi["h3"] == pytest.approx(4 * o_phi["h0"])  # origin's own profile, not d's


def test_t04_flat_fixture_exports_2mw_per_block_and_keeps_8mw_local():
    annual, mult, day_hours, duration = _two_region_day()
    work, phi = ewsi.daily_inference_profile(annual, mult, day_hours, duration)
    assert work["E"].iloc[0] == pytest.approx(240.0)       # 10 MW * 8 blocks * 3 h
    moved = ewsi.day_ahead_execution(48.0, phi, duration)
    assert moved["MW"].to_numpy() == pytest.approx([2.0] * 8)
    local = 10.0 - moved["MW"]
    assert local.to_numpy() == pytest.approx([8.0] * 8)


def test_t04_spiky_origin_profile_stays_spiky_at_destination():
    annual, mult, day_hours, duration = _two_region_day(spiky=True)
    work, phi = ewsi.daily_inference_profile(annual, mult, day_hours, duration)
    moved = ewsi.day_ahead_execution(48.0, phi, duration).set_index("h")["MW"]
    assert moved["h3"] == pytest.approx(4 * moved["h0"])   # not flattened
    assert (moved * 3.0).sum() == pytest.approx(48.0)      # exactly the daily allocation
    D = 10.0 * mult.loc[mult["r"] == "o"].set_index("h")["multiplier"]
    assert ((D - moved) >= -1e-12).all()                   # local execution never negative


def test_t05_budgets_class_total_cross_and_w0():
    E = {"infer_batch": 60.0, "infer_interactive": 180.0}
    total = sum(E.values())
    share, cross = 0.25, 0.25
    domestic, foreign = 30.0, 30.0
    assert domestic + foreign <= E["infer_batch"] + 1e-12          # class budget
    assert domestic + foreign <= share * total + 1e-12             # one common budget
    assert foreign <= cross * total + 1e-12                        # border subset
    assert not (domestic + foreign + 1.0 <= share * total)         # no hidden 50 % mobility
    c = (REEDS / "c_supplymodel.gms").read_text()
    total_eq = _equation(c, "eq_datacenter_infer_day_total")
    assert "Sw_DatacenterInferSpatialFlexShare" in total_eq and "datacenter_cross_border" not in total_eq
    assert "Sw_DatacenterInferCrossBorderShare" in _equation(c, "eq_datacenter_infer_day_cross")
    assert "datacenter_infer_day_work(r,datacenter_service" in _equation(c, "eq_datacenter_infer_day_class")
    exec_eq = _equation(c, "eq_datacenter_infer_exec")
    assert exec_eq.count("datacenter_infer_day_shape(") == 2       # export at origin, import at destination


def test_t06_day_weight_annualisation_and_no_double_weighting():
    w, X, c0 = 5.0, 48.0, 3.5
    assert w * X == pytest.approx(240.0)                           # MWh-work/yr
    assert w * X * c0 == pytest.approx(840.0)                      # routing cost/yr
    annual, mult, day_hours, duration = _two_region_day(spiky=True)
    _, phi = ewsi.daily_inference_profile(annual, mult, day_hours, duration)
    moved = ewsi.day_ahead_execution(X, phi, duration)
    hours = w * duration                                           # ReEDS hours(h) = w * Delta_h
    assert (moved["MW"] * moved["h"].map(hours)).sum() == pytest.approx(w * X)
    o = (REEDS / "c_supplyobjective.gms").read_text()
    seg = o[o.index("* --- Phase 3 day-ahead inference routes"):o.index("* --- same cost for interactive")]
    assert "datacenter_train_day_weight(datacenter_train_day)" in seg and "hours(h) *" not in seg


# ---------------------------------------------------------------------------
# T07 size audit, T09 capacity, T10 theta
# ---------------------------------------------------------------------------
READINESS = REEDS / "current_work_package" / "readiness"


def test_t07_size_audit_reports_rep_and_stress_variables_equations_nonzeros():
    audit = pd.read_csv(READINESS / "phase3_size_audit.csv")
    assert set(audit["block"]) == {"representative", "stress"}
    assert set(audit["graph"]) == {"v3_full_eligible", "v3_two_tier_N5"}
    for col in ["day_ahead_variables", "day_ahead_equations", "day_ahead_nonzeros",
                "per_timeslice_variables", "per_timeslice_nonzeros"]:
        assert (audit[col] > 0).all(), col
    ratio_vars = audit["day_ahead_variables"] / audit["per_timeslice_variables"]
    ratio_nz = audit["day_ahead_nonzeros"] / audit["per_timeslice_nonzeros"]
    assert ratio_vars.round(6).eq(0.125).all()                    # one X instead of eight
    assert (ratio_nz > 0.4).all()                                  # nonzeros do NOT fall 8x


def test_t09_capacity_accounting_and_reference_layout_fits_bins():
    theta = pd.read_csv(READINESS / "theta_study.csv")
    assert theta["reference_layout_fits_regional_bins"].all()
    c = (REEDS / "c_supplymodel.gms").read_text()
    cap = _equation(c, "eq_datacenter_workload_cap")
    assert "DATACENTER_TRAIN(r,h,t) + DATACENTER_INFER(r,h,t)" in cap
    assert "CAP_DATACENTER(r,t)" in cap
    for name in ["eq_datacenter_state_floor", "eq_datacenter_country_siting", "eq_datacenter_total_siting"]:
        assert f"\n{name}(" in c


def test_t10_theta_is_relative_to_reference_utilisation_and_leaves_w_free():
    theta = pd.read_csv(READINESS / "theta_study.csv")
    assert (theta["ratio_after_max_export"] >= 0.7).all()
    assert (theta["relocatable_k_mw_basis1"] > theta["relocatable_k_mw_basis0"]).all()
    # Unit/denominator: theta multiplies the REFERENCE utilisation, not 1.0
    active, K, ref_util, theta_v = ewsi.RHO_MAX - ewsi.RHO_IDLE, 100.0, 0.31, 0.7
    required = theta_v * active * K * ref_util
    assert required == pytest.approx(0.7 * 0.65 * 100 * 0.31)
    assert required < 0.7 * active * K                               # not 70 % of the active range
    c = (REEDS / "c_supplymodel.gms").read_text()
    eq = _equation(c, "eq_datacenter_min_util")
    assert "$Sw_DatacenterMinUtilShare" in eq                        # theta = 0 => not generated
    assert "(Sw_DatacenterMinUtilBasis = 0)" in eq


def test_t11_report_params_csv_parses_with_six_columns():
    params = pd.read_csv(REEDS / "e_report_params.csv", comment="#", index_col="param")
    dc_rows = params.loc[params.index.str.startswith("datacenter")]
    assert dc_rows[["reeds2x", "output_rename", "input"]].isnull().all().all()
    for name in ["datacenter_infer_route_day_annual", "datacenter_disconnected_cap_r",
                 "datacenter_unmodeled_physics"]:
        assert any(i.startswith(name + "(") for i in params.index)
