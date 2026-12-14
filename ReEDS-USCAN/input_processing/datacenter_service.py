"""
EWSI (electricity / workload / siting interaction) data-center inputs.

This module builds the inputs that separate exogenous AI *service demand* from
the endogenous location of AI servers:

- A frozen, capacity-derived reference-service proxy ``D[o,k,t]`` by origin
  region, service class and year. It is derived ONLY from the exogenous
  reference IT-capacity path (fixed allocation after the layout year), the
  annual workload shares/utilisations and the interactive/batch mix. It never
  reads optimized capacity (``CAP_DATACENTER``) and does not depend on any
  siting, routing or transmission switch.
- Sparse, directed inference routes from an auditable country-level
  eligibility mask.
- A finite-supply preflight for endogenous siting with the uncapped backstop
  bin disabled.
- File checksums so C0-C8 can prove identical demand inputs.

Units: work is expressed as MWh-work, defined (workload_conversion.csv) as the
active IT energy needed at the reference-path server performance. The
reference demand file therefore stores annual-average MW-work (MWh-work per
hour). It is NOT a measured token ledger and must not be labelled as tokens.
"""

import argparse
import hashlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from input_processing import datacenter as dc  # noqa: E402


# Must match datacenter_rho_idle / datacenter_rho_max in b_inputs.gms
# (tests/test_ewsi_inputs.py checks this).
RHO_IDLE = 0.23
RHO_MAX = 0.88

SERVICES = ["train", "infer_interactive", "infer_batch"]
INFERENCE_SERVICES = ["infer_interactive", "infer_batch"]
COUNTRIES = {"USA", "CAN"}

REFERENCE_DEMAND_FILE = "service_origin_demand_reference.csv"
SERVICE_MIX_FILE = "inference_service_mix.csv"
ROUTE_ELIGIBILITY_FILE = "inference_route_eligibility.csv"
WORKLOAD_CONVERSION_FILE = "workload_conversion.csv"
LATENCY_MODEL_FILE = "inference_latency_model.csv"
REFERENCE_SOURCE_ID = "capacity_derived_reference_service_proxy_v1"
REFERENCE_FIRST_YEAR = 2022
REFERENCE_LAST_YEAR = 2050

# Files written to inputs_case by write_case_inputs(); GAMS reads all of them
# (empty with a header in legacy mode).
CASE_DEMAND_FILE = "datacenter_service_demand.csv"
CASE_IT_REF_FILE = "datacenter_it_ref.csv"
CASE_INFER_ROUTE_FILE = "datacenter_infer_route.csv"
CASE_INFER_DISTANCE_FILE = "datacenter_infer_move_distance.csv"
CASE_ROUTE_AUDIT_FILE = "datacenter_ewsi_route_audit.csv"
CASE_PREFLIGHT_FILE = "datacenter_ewsi_supply_preflight.csv"
CASE_MANIFEST_FILE = "datacenter_ewsi_manifest.csv"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Switches
# ---------------------------------------------------------------------------
def _int_switch(sw, name, default, allowed):
    raw = sw.get(name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be one of {sorted(allowed)}.") from err
    if not value.is_integer() or int(value) not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}.")
    return int(value)


def _share_switch(sw, name, default):
    value = float(sw.get(name, default))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def read_ewsi_switches(sw):
    """Return validated EWSI switches with legacy-preserving defaults."""
    out = {
        "demand_mode": _int_switch(sw, "Sw_DatacenterDemandMode", 0, {0, 1}),
        "train_cross_border": _int_switch(
            sw, "Sw_DatacenterTrainCrossBorderAllowed", 1, {0, 1}
        ),
        "infer_cross_border": _int_switch(
            sw, "Sw_DatacenterInferCrossBorderAllowed", 0, {0, 1}
        ),
        "infer_share": _share_switch(sw, "Sw_DatacenterInferSpatialFlexShare", 0.0),
        "infer_max_routes": _int_switch(
            sw, "Sw_DatacenterInferMaxRoutesPerOrigin", 0, set(range(0, 1000))
        ),
        "backstop_mode": _int_switch(sw, "Sw_DatacenterSitingBackstopMode", 0, {0, 1}),
        "transmission_border_expansion": _int_switch(
            sw, "Sw_CrossBorderTransmissionExpansion", 1, {0, 1}
        ),
        "run_gate": _int_switch(sw, "Sw_RunApprovalGate", 0, {0, 1}),
        "eligibility": str(sw.get("Sw_DatacenterInferRoutingEligibility", "default")),
    }
    out["infer_cap_basis"] = _int_switch(sw, "Sw_DatacenterInferCapBasis", 0, {0, 1})
    out["min_util_share"] = _share_switch(sw, "Sw_DatacenterMinUtilShare", 0.0)
    out["min_util_basis"] = _int_switch(sw, "Sw_DatacenterMinUtilBasis", 0, {0, 1})
    out["train_local_only"] = _int_switch(sw, "Sw_DatacenterTrainLocalOnly", 0, {0, 1})
    out["infer_routing_mode"] = _int_switch(sw, "Sw_DatacenterInferRoutingMode", 0, {0, 1})
    out["infer_cross_share"] = _share_switch(sw, "Sw_DatacenterInferCrossBorderShare", 0.25)
    if out["train_local_only"]:
        spatial_share = float(sw.get("Sw_DatacenterSpatialFlexShare", 0.0))
        spatial_scope = float(sw.get("Sw_DatacenterSpatialFlexScope", 0))
        if spatial_share > 0.0 or spatial_scope != 0 or out["train_cross_border"]:
            raise ValueError(
                "Sw_DatacenterTrainLocalOnly=1 rejects any training spatial setting: "
                "Sw_DatacenterSpatialFlexShare must be 0, Sw_DatacenterSpatialFlexScope 0 "
                "and Sw_DatacenterTrainCrossBorderAllowed 0."
            )
    if out["infer_routing_mode"] and not out["demand_mode"]:
        raise ValueError("Day-ahead inference routing requires Sw_DatacenterDemandMode=1.")
    out["demand_origin"] = _int_switch(sw, "Sw_DatacenterDemandOrigin", 0, {0, 1})
    if out["demand_origin"] and not (out["demand_mode"] and out["infer_routing_mode"] and out["train_local_only"]):
        raise ValueError("Sw_DatacenterDemandOrigin=1 requires Sw_DatacenterDemandMode=1, "
                         "Sw_DatacenterInferRoutingMode=1 and Sw_DatacenterTrainLocalOnly=1.")
    for name, key in [("Sw_DatacenterInferMovePenalty", "infer_move_penalty"),
                      ("Sw_DatacenterInferRouteCostPerMWh", "infer_route_cost_per_mwh")]:
        value = float(sw.get(name, 0.0))
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative.")
        out[key] = value
    return out


# ---------------------------------------------------------------------------
# Static input readers and validators
# ---------------------------------------------------------------------------
def read_service_mix(datacenter_dir, years=None):
    """Read interactive/batch shares of inference demand by year."""
    path = os.path.join(datacenter_dir, SERVICE_MIX_FILE)
    mix = pd.read_csv(path)
    required = {"year", "interactive_share", "batch_share", "status", "source"}
    missing = required - set(mix.columns)
    if missing:
        raise ValueError(f"{SERVICE_MIX_FILE} is missing columns: {sorted(missing)}")
    mix = mix.copy()
    mix["year"] = pd.to_numeric(mix["year"], errors="raise").astype(int)
    if mix["year"].duplicated().any():
        raise ValueError(f"{SERVICE_MIX_FILE} contains duplicate years.")
    for col in ["interactive_share", "batch_share"]:
        mix[col] = pd.to_numeric(mix[col], errors="raise")
        if ((mix[col] < 0.0) | (mix[col] > 1.0)).any():
            raise ValueError(f"{SERVICE_MIX_FILE} {col} must be in [0, 1].")
    if not np.allclose(mix["interactive_share"] + mix["batch_share"], 1.0, atol=1e-9):
        raise ValueError(
            f"{SERVICE_MIX_FILE} interactive_share + batch_share must equal 1."
        )
    if mix["status"].isnull().any() or mix["source"].isnull().any():
        raise ValueError(f"{SERVICE_MIX_FILE} must state status and source per row.")
    mix = mix.set_index("year").sort_index()
    if years is not None:
        target = sorted(set(mix.index).union(years))
        mix = mix.reindex(target).ffill().bfill().reindex(years)
    return mix


def read_workload_conversion(datacenter_dir, years=None):
    """Read the MWh-work to IT-MWh conversion by year and service."""
    path = os.path.join(datacenter_dir, WORKLOAD_CONVERSION_FILE)
    conv = pd.read_csv(path)
    required = {"year", "service", "it_mwh_per_mwh_work", "status", "provenance"}
    missing = required - set(conv.columns)
    if missing:
        raise ValueError(
            f"{WORKLOAD_CONVERSION_FILE} is missing columns: {sorted(missing)}"
        )
    conv = conv.copy()
    conv["year"] = pd.to_numeric(conv["year"], errors="raise").astype(int)
    conv["it_mwh_per_mwh_work"] = pd.to_numeric(
        conv["it_mwh_per_mwh_work"], errors="raise"
    )
    if set(conv["service"]) != set(SERVICES):
        raise ValueError(
            f"{WORKLOAD_CONVERSION_FILE} must define exactly the services {SERVICES}."
        )
    if conv.duplicated(["year", "service"]).any():
        raise ValueError(f"{WORKLOAD_CONVERSION_FILE} has duplicate year/service rows.")
    if not np.all(np.isfinite(conv["it_mwh_per_mwh_work"])) or (
        conv["it_mwh_per_mwh_work"] <= 0.0
    ).any():
        raise ValueError(
            f"{WORKLOAD_CONVERSION_FILE} coefficients must be finite and positive."
        )
    wide = conv.pivot(index="year", columns="service", values="it_mwh_per_mwh_work")
    wide = wide.reindex(columns=SERVICES).sort_index()
    if years is not None:
        target = sorted(set(wide.index).union(years))
        wide = wide.reindex(target).ffill().bfill().reindex(years)
    if wide.isnull().any().any():
        raise ValueError(f"{WORKLOAD_CONVERSION_FILE} leaves a year/service undefined.")
    return wide


def read_route_eligibility(datacenter_dir, filename=ROUTE_ELIGIBILITY_FILE):
    """Read and validate the country-level remote-execution eligibility mask.

    Rows define REMOTE execution (origin region != destination region) only;
    self-route execution is always allowed and is not listed. Remote
    interactive inference requires a documented latency proxy below an SLA
    threshold, otherwise it is rejected.
    """
    path = os.path.join(datacenter_dir, filename)
    mask = pd.read_csv(path)
    required = {
        "service",
        "origin_country",
        "destination_country",
        "allowed",
        "latency_proxy_ms",
        "sla_threshold_ms",
        "status",
        "provenance",
    }
    missing = required - set(mask.columns)
    if missing:
        raise ValueError(f"{filename} is missing columns: {sorted(missing)}")
    mask = mask.copy()
    bad_service = set(mask["service"]) - set(INFERENCE_SERVICES)
    if bad_service:
        raise ValueError(f"{filename} has unknown services: {sorted(bad_service)}")
    for col in ["origin_country", "destination_country"]:
        bad = set(mask[col]) - COUNTRIES
        if bad:
            raise ValueError(f"{filename} has unknown countries in {col}: {sorted(bad)}")
    key = ["service", "origin_country", "destination_country"]
    if mask.duplicated(key).any():
        raise ValueError(f"{filename} has duplicate service/country-pair rows.")
    expected = pd.MultiIndex.from_product(
        [INFERENCE_SERVICES, sorted(COUNTRIES), sorted(COUNTRIES)], names=key
    )
    if set(mask.set_index(key).index) != set(expected):
        raise ValueError(
            f"{filename} must define every inference service and directed country pair."
        )
    mask["allowed"] = pd.to_numeric(mask["allowed"], errors="raise").astype(int)
    if not mask["allowed"].isin([0, 1]).all():
        raise ValueError(f"{filename} allowed must be 0 or 1.")
    for col in ["latency_proxy_ms", "sla_threshold_ms"]:
        mask[col] = pd.to_numeric(mask[col], errors="coerce")
    # Remote interactive inference needs an explicit network-RTT budget; the
    # link-level RTT itself is computed from distance (inference_latency_model.csv)
    # and screened in make_inference_routes. A country-level latency_proxy_ms,
    # if given, must also lie within the budget.
    interactive = mask.loc[
        (mask["service"] == "infer_interactive") & (mask["allowed"] == 1)
    ]
    unsupported = interactive.loc[
        interactive["sla_threshold_ms"].isnull()
        | (interactive["latency_proxy_ms"] > interactive["sla_threshold_ms"])
    ]
    if not unsupported.empty:
        raise ValueError(
            "Remote interactive inference requires a documented SLA network-RTT "
            "threshold (sla_threshold_ms) and any latency proxy within it; rejected "
            f"rows: {unsupported[key].to_dict('records')}"
        )
    if mask["provenance"].isnull().any() or mask["status"].isnull().any():
        raise ValueError(f"{filename} must state status and provenance for every row.")
    return mask


def read_latency_model(datacenter_dir):
    """Return rtt_ms(km): auditable round-trip network latency from distance.

    rtt = fixed_overhead_ms + 2 * km * route_circuity * fiber_us_per_km / 1000
    """
    path = os.path.join(datacenter_dir, LATENCY_MODEL_FILE)
    model = pd.read_csv(path)
    required = {"parameter", "value", "unit", "status", "provenance"}
    if required - set(model.columns):
        raise ValueError(f"{LATENCY_MODEL_FILE} is missing columns: {sorted(required - set(model.columns))}")
    values = model.set_index("parameter")["value"].astype(float)
    needed = ["fiber_us_per_km_one_way", "route_circuity", "fixed_overhead_ms"]
    if set(needed) - set(values.index):
        raise ValueError(f"{LATENCY_MODEL_FILE} must define {needed}.")
    if (values[needed] < 0).any() or values["route_circuity"] < 1.0:
        raise ValueError(f"{LATENCY_MODEL_FILE} values must be >= 0 and circuity >= 1.")
    fiber, circuity, overhead = (float(values[n]) for n in needed)

    def rtt_ms(km):
        return overhead + 2.0 * float(km) * circuity * fiber / 1000.0

    return rtt_ms


# ---------------------------------------------------------------------------
# Frozen reference-service demand
# ---------------------------------------------------------------------------
def _canonical_hierarchy(reeds_path):
    path = os.path.join(reeds_path, "inputs", "hierarchy_usacan_aggreg.csv")
    hierarchy = pd.read_csv(path, dtype={"ba": str})
    return hierarchy


def build_reference_it_path_state(datacenter_dir, scenario, layout_year, states,
                                  state_country, years):
    """Cumulative exogenous reference IT nameplate MW by state/province.

    Always uses the fixed (deployment type 0) allocation after the layout year,
    independent of the case's siting switches.
    """
    country_increment, year_cols = dc._read_country_increments(datacenter_dir, scenario)
    country_years = sorted(int(year) for year in year_cols)
    exog_allocation = dc._read_exogenous_allocation(
        datacenter_dir, states, max(max(years), max(country_years))
    )
    fixed_allocation = dc._read_fixed_allocation(datacenter_dir, states)
    incremental = dc._build_state_increments(
        country_increment=country_increment,
        exog_allocation=exog_allocation,
        fixed_allocation=fixed_allocation,
        state_country=state_country,
        country_years=country_years,
        layout_year=layout_year,
        deployment_type=0,
    )
    incremental["year"] = incremental["year"].astype(int)
    return dc._make_cumulative_it(incremental, states, years)


def compute_service_demand(k_ref, utilization, mix, conversion):
    """Convert a reference IT path into service work and IT-equivalent MW.

    ``k_ref`` has columns [<region>, t, k_ref_mw]. Returns long rows per
    region/year/service with work_mw_avg and it_mw_avg (annual-average active
    IT MW at the origin, before PUE). The formula mirrors the legacy
    eq_datacenter_base_train / eq_datacenter_base_infer with CAP_DATACENTER
    replaced by the exogenous reference path.
    """
    active = RHO_MAX - RHO_IDLE
    rows = []
    for t, group in k_ref.groupby("t"):
        u = utilization.loc[t]
        b = float(mix.loc[t, "batch_share"])
        base = active * group["k_ref_mw"]
        work = {
            "train": base * u["train_share"] * u["train_util"],
            "infer_interactive": base * u["infer_share"] * u["infer_util"] * (1.0 - b),
            "infer_batch": base * u["infer_share"] * u["infer_util"] * b,
        }
        for service in SERVICES:
            frame = group.drop(columns=["k_ref_mw"]).copy()
            frame["k_ref_mw"] = group["k_ref_mw"].to_numpy()
            frame["service"] = service
            # Reference work is defined at the reference-path performance, so
            # the stored work equals IT energy / conversion coefficient.
            coef = float(conversion.loc[t, service])
            frame["it_mw_avg"] = work[service].to_numpy()
            frame["work_mw_avg"] = frame["it_mw_avg"] / coef
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _utilization_wide(datacenter_dir, years):
    util = dc._read_train_infer_utilization(datacenter_dir, years)
    return util.pivot(index="*t", columns="workload_param", values="value")


def build_reference_service_demand_ba(reeds_path, scenarios=("low", "mid", "high"),
                                      layout_year=2028):
    """Build the committed BA-level reference-service demand table."""
    datacenter_dir = os.path.join(reeds_path, "inputs", "datacenter")
    hierarchy = _canonical_hierarchy(reeds_path)
    state_country = hierarchy[["st", "country"]].drop_duplicates()
    states = sorted(state_country["st"].unique())
    years = list(range(REFERENCE_FIRST_YEAR, REFERENCE_LAST_YEAR + 1))
    utilization = _utilization_wide(datacenter_dir, years)
    mix = read_service_mix(datacenter_dir, years)
    conversion = read_workload_conversion(datacenter_dir, years)
    ratios = pd.read_csv(
        os.path.join(datacenter_dir, "exog_ba_st_dc_ratio.csv"), dtype={"ba": str}
    )
    ratios = ratios.loc[ratios["st"].isin(states) & (ratios["ratio"] > 0)]
    ba_country = hierarchy.set_index("ba")["country"]
    frames = []
    for scenario in scenarios:
        state_path = build_reference_it_path_state(
            datacenter_dir, scenario, layout_year, states, state_country, years
        )
        ba_path = state_path.merge(ratios, on="st", how="inner")
        ba_path["k_ref_mw"] = ba_path["MW"] * ba_path["ratio"]
        ba_path = ba_path.loc[:, ["ba", "st", "t", "k_ref_mw"]]
        demand = compute_service_demand(ba_path, utilization, mix, conversion)
        demand.insert(0, "scenario", scenario)
        frames.append(demand)
    out = pd.concat(frames, ignore_index=True)
    out["country"] = out["ba"].map(ba_country)
    if out["country"].isnull().any():
        raise ValueError("Every reference-demand BA must map to a country.")
    out = out.loc[out["k_ref_mw"] > 0].copy()
    out["layout_year"] = layout_year
    out["unit_work"] = "MWh-work per hour (annual average)"
    out["source_id"] = REFERENCE_SOURCE_ID
    columns = [
        "scenario", "ba", "st", "country", "t", "service", "k_ref_mw",
        "work_mw_avg", "it_mw_avg", "layout_year", "unit_work", "source_id",
    ]
    out = out.loc[:, columns].sort_values(["scenario", "ba", "t", "service"])
    return out.reset_index(drop=True)


def write_reference_service_demand(reeds_path):
    out = build_reference_service_demand_ba(reeds_path)
    path = os.path.join(reeds_path, "inputs", "datacenter", REFERENCE_DEMAND_FILE)
    out.round(9).to_csv(path, index=False, lineterminator="\n")
    return path


def read_reference_service_demand(datacenter_dir):
    path = os.path.join(datacenter_dir, REFERENCE_DEMAND_FILE)
    ref = pd.read_csv(path, dtype={"ba": str})
    required = {
        "scenario", "ba", "st", "country", "t", "service", "k_ref_mw",
        "work_mw_avg", "it_mw_avg", "layout_year", "unit_work", "source_id",
    }
    missing = required - set(ref.columns)
    if missing:
        raise ValueError(f"{REFERENCE_DEMAND_FILE} is missing columns: {sorted(missing)}")
    key = ["scenario", "ba", "t", "service"]
    if ref.duplicated(key).any():
        raise ValueError(f"{REFERENCE_DEMAND_FILE} has duplicate keys.")
    for col in ["k_ref_mw", "work_mw_avg", "it_mw_avg"]:
        if not np.all(np.isfinite(ref[col])) or (ref[col] < 0).any():
            raise ValueError(f"{REFERENCE_DEMAND_FILE} {col} must be finite and >= 0.")
    if set(ref["service"]) != set(SERVICES):
        raise ValueError(f"{REFERENCE_DEMAND_FILE} must contain services {SERVICES}.")
    return ref


def aggregate_reference_to_regions(ref, scenario, layout_year, r_ba, regions, years,
                                   allow_unmapped=False):
    """Select a scenario and aggregate BA reference demand to model regions.

    BAs outside the modeled spatial domain raise unless ``allow_unmapped``; the
    caller is then responsible for recording them (see write_case_inputs).
    """
    if scenario not in set(ref["scenario"]):
        raise ValueError(f"Reference demand has no scenario {scenario}.")
    ref = ref.loc[ref["scenario"] == scenario].copy()
    if set(ref["layout_year"]) != {layout_year}:
        raise ValueError(
            "Frozen reference demand was built for layout year "
            f"{sorted(set(ref['layout_year']))}, but the case uses {layout_year}."
        )
    max_year = int(ref["t"].max())
    if max(years) > max_year:
        raise ValueError(
            f"Frozen reference demand ends in {max_year}; modeled years reach {max(years)}."
        )
    mapped = ref.merge(r_ba, on="ba", how="inner")
    unmapped = sorted(set(ref["ba"]) - set(r_ba["ba"]))
    if unmapped and not allow_unmapped:
        raise ValueError(f"Reference-demand BAs are absent from the case: {unmapped}")
    mapped = mapped.loc[mapped["r"].isin(regions) & mapped["t"].isin(years)]
    demand = (
        mapped.groupby(["r", "service", "t"], as_index=False)["it_mw_avg"].sum()
        .rename(columns={"r": "*r", "it_mw_avg": "MW"})
        .sort_values(["*r", "service", "t"])
    )
    k_ref = (
        mapped.loc[mapped["service"] == "train"]
        .groupby(["r", "t"], as_index=False)["k_ref_mw"].sum()
        .rename(columns={"r": "*r", "k_ref_mw": "MW"})
        .sort_values(["*r", "t"])
    )
    return demand.reset_index(drop=True), k_ref.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sparse inference routes
# ---------------------------------------------------------------------------
def make_inference_routes(mask, region_country, distance_km, candidate_destinations,
                          max_routes_per_origin=0, origins=None, rtt_ms=None,
                          priority_destinations=None):
    """Return sparse directed remote batch/interactive inference routes.

    ``region_country`` maps every region (origins and destinations) -> country;
    ``origins`` limits the origin regions (default: all regions with a
    country). ``distance_km`` is a callable (origin, destination) -> km. A
    route (o, d) exists when o != d, the mask
    allows the service between the two countries, and d can host servers. When
    ``max_routes_per_origin`` = N > 0, each origin/service keeps the N nearest
    allowed destinations in ``priority_destinations`` (regions with reference
    servers) plus the N nearest allowed destinations overall (ties broken by
    region name). Links whose computed RTT exceeds the mask's
    ``sla_threshold_ms`` are dropped first. Routing availability is never
    inferred from power-grid connectivity.
    """
    if max_routes_per_origin < 0:
        raise ValueError("max_routes_per_origin must be non-negative.")
    allowed = mask.loc[mask["allowed"] == 1]
    if allowed["sla_threshold_ms"].notnull().any() and rtt_ms is None:
        raise ValueError("A latency-screened route needs an rtt_ms(km) latency model.")
    origins = sorted(region_country if origins is None else origins)
    missing = sorted(set(origins).union(candidate_destinations) - set(region_country))
    if missing:
        raise ValueError(f"Regions without a country mapping: {missing}")
    rows = []
    for service, service_mask in allowed.groupby("service"):
        budget = {
            (o, d): thr for o, d, thr in service_mask[
                ["origin_country", "destination_country", "sla_threshold_ms"]
            ].itertuples(index=False, name=None)
        }
        for origin in origins:
            origin_country = region_country[origin]
            options = []
            for destination in sorted(candidate_destinations):
                if destination == origin:
                    continue
                key = (origin_country, region_country[destination])
                if key not in budget:
                    continue
                km = float(distance_km(origin, destination))
                latency = rtt_ms(km) if rtt_ms is not None else np.nan
                # Links whose computed network RTT exceeds the SLA budget are
                # never created (e.g. remote interactive inference too far away).
                if pd.notnull(budget[key]) and latency > budget[key]:
                    continue
                options.append((km, destination, latency))
            options.sort()
            if max_routes_per_origin:
                # Per destination country, keep the N nearest destinations that
                # already host reference servers (usable in every case,
                # including fixed siting) plus the N nearest overall (usable
                # only once servers are sited there). Truncating per country
                # keeps nearby domestic links from crowding out the
                # international ones. The link set is identical in all cases.
                kept = set()
                for dest_country in sorted({region_country[o[1]] for o in options}):
                    group = [o for o in options if region_country[o[1]] == dest_country]
                    live = [o for o in group if priority_destinations is None
                            or o[1] in priority_destinations][:max_routes_per_origin]
                    kept |= set(live) | set(group[:max_routes_per_origin])
                options = sorted(kept)
            for km, destination, latency in options:
                rows.append({
                    "service": service,
                    "r": origin,
                    "rr": destination,
                    "km": km,
                    "rtt_ms": latency,
                    "cross_border": int(origin_country != region_country[destination]),
                })
    columns = ["service", "r", "rr", "km", "rtt_ms", "cross_border"]
    return pd.DataFrame(rows, columns=columns)


def validate_day_partition(day_hours, duration, hours):
    """Check that model days partition ``hours`` exactly once into 24 h days.

    ``day_hours`` has columns [day, h]; ``duration`` maps h -> real hours per
    timeslice (Delta_h). Raises ValueError on any gap, overlap or day whose
    durations do not sum to 24 h.
    """
    counts = day_hours.groupby("h")["day"].nunique()
    duplicated = sorted(counts.index[counts > 1])
    if duplicated:
        raise ValueError(f"Timeslices mapped to more than one model day: {duplicated[:10]}")
    missing = sorted(set(hours) - set(day_hours["h"]))
    if missing:
        raise ValueError(f"Timeslices not covered by any model day: {missing[:10]}")
    span = day_hours.assign(dh=day_hours["h"].map(duration)).groupby("day")["dh"].sum()
    bad = span[~np.isclose(span, 24.0)]
    if not bad.empty:
        raise ValueError(f"Model days whose timeslices do not sum to 24 h: {bad.to_dict()}")
    return True


def daily_inference_profile(annual, multiplier, day_hours, duration):
    """Daily origin work E and request profile phi for day-ahead routing.

    ``annual``: rows [r, service, t, MW] (annual-average MW-work);
    ``multiplier``: rows [r, h, multiplier] on the ORIGIN's local clock mapped
    to the common model timeslices; ``day_hours``: [day, h]; ``duration``:
    h -> Delta_h real hours. Returns (E, phi) with
      E[r,service,day,t] = sum_{h in day} Delta_h * annual * multiplier   [MWh-work/day]
      phi[r,day,h]       = Delta_h * multiplier / sum_{h' in day} Delta_h' * multiplier
    phi sums to 1 over each day with positive work; days with E = 0 get no
    phi rows (no outgoing route). The GAMS twin is in d1_temporal_params.gms.
    """
    prof = day_hours.merge(multiplier, on="h", how="inner")
    prof["dh"] = prof["h"].map(duration)
    prof["weighted"] = prof["dh"] * prof["multiplier"]
    per_day = prof.groupby(["r", "day"], as_index=False)["weighted"].sum().rename(
        columns={"weighted": "day_integral"})
    prof = prof.merge(per_day, on=["r", "day"])
    prof = prof.loc[prof["day_integral"] > 0].copy()
    prof["phi"] = prof["weighted"] / prof["day_integral"]
    work = annual.merge(per_day, on="r", how="inner")
    work["E"] = work["MW"] * work["day_integral"]
    work = work.loc[work["E"] > 0, ["r", "service", "day", "t", "E"]]
    phi = prof.loc[prof["r"].isin(set(work["r"])), ["r", "day", "h", "phi"]]
    return work.reset_index(drop=True), phi.reset_index(drop=True)


def day_ahead_execution(X, phi, duration):
    """MW-work executed in each timeslice by a daily allocation X [MWh-work/day]."""
    out = phi.copy()
    out["MW"] = X * out["phi"] / out["h"].map(duration)
    return out


def route_audit(routes, n_timeslices, n_years, train_routes=None, n_train_days=0):
    """Count routes and the implied number of h-indexed routing variables."""
    records = []
    for service, group in routes.groupby("service"):
        records.append({
            "item": f"{service}_routes",
            "count": len(group),
            "cross_border": int(group["cross_border"].sum()),
            "variables_per_solve_year": len(group) * n_timeslices,
            "variables_all_years": len(group) * n_timeslices * n_years,
        })
    if routes.empty:
        records.append({"item": "inference_routes", "count": 0, "cross_border": 0,
                        "variables_per_solve_year": 0, "variables_all_years": 0})
    if train_routes is not None:
        records.append({
            "item": "train_spatial_routes",
            "count": len(train_routes),
            "cross_border": int(train_routes.get("cross_border", pd.Series(dtype=int)).sum()),
            "variables_per_solve_year": len(train_routes) * n_train_days,
            "variables_all_years": len(train_routes) * n_train_days * n_years,
        })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Finite-supply preflight
# ---------------------------------------------------------------------------
def finite_supply_preflight(k_ref, demand, supply_curve, region_country, layout_year,
                            floor, infer_peak_multiplier, train_spatial_share,
                            train_temporal_share, infer_cross_share,
                            infer_cross_border, train_cross_border):
    """Screen siting cases for finite supply-curve shortfalls.

    Returns a frame of checks with columns [check, scope, t, required_mw,
    available_mw, ok]. Checks:

    - country_additions: post-layout reference additions per country must fit
      that country's finite (dc1-dc60) supply (S-domestic).
    - continental_additions: total additions must fit total finite supply
      (S-cross-border).
    - local_pinned: a NECESSARY-condition screen. Work that cannot leave the
      origin (interactive inference, non-routable batch inference and the
      training share that must stay local and on schedule) needs local
      active capacity; any requirement above the protected layout-year stock
      must fit the origin's finite supply.
    """
    finite = supply_curve.loc[supply_curve["dcbin"] != dc.DATACENTER_SC_OVERFLOW_BIN]
    cap_r = finite.groupby("r")["capacity_mw"].sum()
    kref = k_ref.rename(columns={"*r": "r"}).pivot(index="r", columns="t", values="MW")
    kref = kref.fillna(0.0)
    years = sorted(kref.columns)
    post_years = [t for t in years if t > layout_year]
    # floor: protected reference stock committed through the layout year
    floor = floor.reindex(kref.index).fillna(0.0)
    records = []
    country_of = pd.Series(region_country)
    for t in post_years:
        additions = (kref[t] - floor).clip(lower=0.0)
        for country in sorted(COUNTRIES):
            members = country_of.index[country_of == country]
            req = float(additions.reindex(members).fillna(0).sum())
            avail = float(cap_r.reindex(members).fillna(0).sum())
            records.append({"check": "country_additions", "scope": country, "t": t,
                            "required_mw": req, "available_mw": avail,
                            "ok": req <= avail + 1e-6})
        req = float(additions.sum())
        avail = float(cap_r.sum())
        records.append({"check": "continental_additions", "scope": "USA+CAN", "t": t,
                        "required_mw": req, "available_mw": avail,
                        "ok": req <= avail + 1e-6})
    d = demand.rename(columns={"*r": "r"}).pivot_table(
        index=["r", "t"], columns="service", values="MW", aggfunc="sum"
    ).reindex(columns=SERVICES).fillna(0.0)
    active = RHO_MAX - RHO_IDLE
    batch_local = 1.0 - (infer_cross_share if infer_cross_border else 0.0)
    train_local = (1.0 - train_spatial_share) * (1.0 - train_temporal_share)
    for (r, t), row in d.iterrows():
        if t <= layout_year:
            continue
        pinned = (
            infer_peak_multiplier * (row["infer_interactive"] + batch_local * row["infer_batch"])
            + train_local * row["train"]
        )
        k_needed = pinned / active
        req_new = max(0.0, k_needed - float(floor.get(r, 0.0)))
        avail = float(cap_r.get(r, 0.0))
        records.append({"check": "local_pinned", "scope": r, "t": t,
                        "required_mw": req_new, "available_mw": avail,
                        "ok": req_new <= avail + 1e-6})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Transmission: border-only candidate sets (mirrors b_inputs.gms)
# ---------------------------------------------------------------------------
def border_candidate_sets(trancap_fut, region_country, border_expansion):
    """Split future transmission candidates into domestic/border sets.

    Mirrors the E0/E1 rule in b_inputs.gms: with border_expansion=0 every
    endogenous (``possible``) cross-country candidate is removed while
    committed (``certain``) projects and existing capacity stay legal.
    Domestic candidates are never changed.
    """
    fut = trancap_fut.copy()
    fut["status"] = fut["status"].str.lower()
    fut["c_r"] = fut["r"].map(region_country)
    fut["c_rr"] = fut["rr"].map(region_country)
    fut = fut.dropna(subset=["c_r", "c_rr"])
    fut["cross_border"] = fut["c_r"] != fut["c_rr"]
    domestic = fut.loc[~fut["cross_border"] & (fut["status"] == "possible")]
    border_certain = fut.loc[fut["cross_border"] & (fut["status"] == "certain")]
    border_possible = fut.loc[fut["cross_border"] & (fut["status"] == "possible")]
    if not border_expansion:
        border_possible = border_possible.iloc[0:0]
    return {
        "domestic_candidates": domestic,
        "border_committed": border_certain,
        "border_candidates": border_possible,
    }


# ---------------------------------------------------------------------------
# Case-level writer (called from datacenter.main)
# ---------------------------------------------------------------------------
def _empty_case_outputs(inputs_case):
    pd.DataFrame(columns=["*r", "service", "t", "MW"]).to_csv(
        os.path.join(inputs_case, CASE_DEMAND_FILE), index=False)
    pd.DataFrame(columns=["*r", "t", "MW"]).to_csv(
        os.path.join(inputs_case, CASE_IT_REF_FILE), index=False)
    pd.DataFrame(columns=["service", "r", "rr"]).to_csv(
        os.path.join(inputs_case, CASE_INFER_ROUTE_FILE), index=False, header=False)
    pd.DataFrame(columns=["*r", "rr", "km"]).to_csv(
        os.path.join(inputs_case, CASE_INFER_DISTANCE_FILE), index=False)
    _write_empty_train_pool(inputs_case)


CASE_TRAIN_POOL_FILE = "datacenter_train_pool.csv"


def _write_empty_train_pool(inputs_case):
    """EWSI4 training-pool input; header only unless Sw_DatacenterDemandOrigin=1."""
    pd.DataFrame(columns=["*country", "t", "MW"]).to_csv(
        os.path.join(inputs_case, CASE_TRAIN_POOL_FILE), index=False)


def write_case_inputs(reeds_path, inputs_case, sw, ewsi, hierarchy, region_col,
                      scenario, layout_year, years, supply_curve, region_timezones,
                      distance_km, train_routes, n_train_days):
    """Write frozen-demand/routing inputs (or empty placeholders in legacy mode)."""
    if not ewsi["demand_mode"]:
        _empty_case_outputs(inputs_case)
        return None

    datacenter_dir = os.path.join(reeds_path, "inputs", "datacenter")
    regions = sorted(hierarchy[region_col].astype(str).unique())
    r_ba_path = os.path.join(inputs_case, "r_ba.csv")
    if os.path.exists(r_ba_path):
        r_ba = pd.read_csv(r_ba_path, dtype=str).loc[:, ["r", "ba"]]
    else:
        r_ba = pd.DataFrame({"r": regions, "ba": regions})
    ref = read_reference_service_demand(datacenter_dir)
    unmodeled = sorted(set(ref["ba"]) - set(r_ba["ba"].astype(str)))
    if unmodeled:
        print(
            "EWSI: reference demand for BAs outside the modeled domain is excluded "
            f"(recorded in {CASE_ROUTE_AUDIT_FILE}): {unmodeled}"
        )
    demand, k_ref = aggregate_reference_to_regions(
        ref, scenario, layout_year, r_ba, regions, years, allow_unmapped=True
    )
    if ewsi.get("demand_origin"):
        # EWSI4: socioeconomic inference origins (with the single PI-approved
        # 2022 CAN interactive legacy initialisation) and country training pools;
        # the v3 reference path above is kept only for k_ref / priority routes.
        import datacenter_origin
        demand, train_pool = datacenter_origin.write_origin_case_inputs(
            reeds_path, inputs_case, ref, r_ba, regions, scenario, years)
    else:
        _write_empty_train_pool(inputs_case)
    demand.round(9).to_csv(os.path.join(inputs_case, CASE_DEMAND_FILE), index=False)
    k_ref.round(6).to_csv(os.path.join(inputs_case, CASE_IT_REF_FILE), index=False)

    region_country = (
        hierarchy[[region_col, "country"]].drop_duplicates()
        .set_index(region_col)["country"].astype(str).to_dict()
    )
    finite = supply_curve.loc[supply_curve["dcbin"] != dc.DATACENTER_SC_OVERFLOW_BIN]
    has_supply = set(finite.loc[finite["capacity_mw"] > 0, "r"].astype(str))
    has_ref = set(k_ref["*r"])
    candidates = sorted((has_supply | has_ref) & set(regions))
    eligibility_file = (ROUTE_ELIGIBILITY_FILE if ewsi["eligibility"] in ("", "default")
                        else ewsi["eligibility"])
    mask = read_route_eligibility(datacenter_dir, eligibility_file)
    routes = make_inference_routes(
        mask, region_country, distance_km, candidates, ewsi["infer_max_routes"],
        origins=sorted(set(demand["*r"])), rtt_ms=read_latency_model(datacenter_dir),
        priority_destinations=set(k_ref.loc[k_ref["MW"] > 0, "*r"]),
    )
    routes[["service", "r", "rr"]].to_csv(
        os.path.join(inputs_case, CASE_INFER_ROUTE_FILE), index=False, header=False)
    routes.drop_duplicates(["r", "rr"]).rename(columns={"r": "*r"})[
        ["*r", "rr", "km"]
    ].round(6).to_csv(os.path.join(inputs_case, CASE_INFER_DISTANCE_FILE), index=False)

    n_timeslices = len(dc._read_allh(inputs_case))
    train = train_routes.copy()
    train["cross_border"] = [
        int(region_country.get(o) != region_country.get(d))
        for o, d in zip(train["r"], train["rr"])
    ]
    if not ewsi["train_cross_border"]:
        train = train.loc[train["cross_border"] == 0]
    if ewsi["train_local_only"]:
        train = train.iloc[0:0]          # Phase 3: no training spatial routes at all
    audit = route_audit(routes, n_timeslices, len(years), train, n_train_days)
    if ewsi["infer_routing_mode"] == 1:
        # One daily allocation per link, day and class; each enters the
        # executed-inference balance of every timeslice of its day at both ends.
        slices_per_day = n_timeslices / max(n_train_days, 1)
        audit = pd.concat([audit, pd.DataFrame([{
            "item": f"{service}_day_ahead_variables", "count": len(group),
            "cross_border": int(group["cross_border"].sum()),
            "variables_per_solve_year": len(group) * n_train_days,
            "variables_all_years": len(group) * n_train_days * len(years),
        } for service, group in routes.groupby("service")] + [{
            "item": "day_ahead_exec_nonzeros_estimate",
            "count": int(len(routes) * n_train_days * 2 * slices_per_day),
            "cross_border": 0, "variables_per_solve_year": 0, "variables_all_years": 0,
        }])], ignore_index=True)
    audit = pd.concat([audit, pd.DataFrame([{
        "item": "unmodeled_reference_ba", "count": len(unmodeled), "cross_border": 0,
        "variables_per_solve_year": 0, "variables_all_years": 0,
    }])], ignore_index=True)
    audit.to_csv(os.path.join(inputs_case, CASE_ROUTE_AUDIT_FILE), index=False)

    trace = dc._read_inference_trace(datacenter_dir)
    peak = float(trace.loc[trace["type"] == "wd", "multiplier"].max())
    _, k_floor = aggregate_reference_to_regions(
        ref, scenario, layout_year, r_ba, regions, [layout_year], allow_unmapped=True
    )
    preflight = finite_supply_preflight(
        k_ref=k_ref, demand=demand, supply_curve=supply_curve,
        region_country=region_country, layout_year=layout_year,
        floor=k_floor.set_index("*r")["MW"],
        infer_peak_multiplier=peak,
        train_spatial_share=float(sw.get("Sw_DatacenterSpatialFlexShare", 0.0)),
        train_temporal_share=float(sw.get("Sw_DatacenterTrainTemporalFlexShare", 0.0)),
        infer_cross_share=ewsi["infer_share"],
        infer_cross_border=int(ewsi["infer_cross_border"] or ewsi["infer_routing_mode"] == 1),
        train_cross_border=ewsi["train_cross_border"],
    )
    preflight.to_csv(os.path.join(inputs_case, CASE_PREFLIGHT_FILE), index=False)
    deployment_type = int(float(sw.get("Sw_DatacenterDeploymentType", 0)))
    if deployment_type > 0 and ewsi["backstop_mode"] == 1:
        relevant = {1: ["country_additions", "local_pinned"],
                    2: ["continental_additions", "local_pinned"]}[deployment_type]
        if ewsi.get("demand_origin"):
            # EWSI4 interactive/batch demand is delivered over SLA-screened domestic
            # routes, so 'local_pinned' (all interactive executed at its origin) is
            # recorded but not enforced; delivery feasibility is audited separately.
            relevant = [c for c in relevant if c != "local_pinned"]
        failed = preflight.loc[preflight["check"].isin(relevant) & ~preflight["ok"]]
        if not failed.empty:
            raise ValueError(
                "EWSI finite data-center supply preflight failed; the uncapped dc61 "
                "backstop is disabled, so these shortfalls would make siting "
                f"infeasible (PI decision required):\n{failed.to_string(index=False)}"
            )

    write_manifest(reeds_path, inputs_case, scenario, eligibility_file,
                   demand_origin=bool(ewsi.get("demand_origin")))
    return {"demand": demand, "k_ref": k_ref, "routes": routes, "audit": audit,
            "preflight": preflight}


def write_manifest(reeds_path, inputs_case, scenario, eligibility_file=ROUTE_ELIGIBILITY_FILE,
                   demand_origin=False):
    """Record checksums of every file that defines frozen service demand.

    The demand_defining rows must be identical across C0-C8; routing rows may
    legitimately differ only in derived audit outputs.
    """
    datacenter_dir = os.path.join(reeds_path, "inputs", "datacenter")
    rows = []
    for role, path in [
        ("demand_defining", os.path.join(datacenter_dir, REFERENCE_DEMAND_FILE)),
        ("demand_defining", os.path.join(datacenter_dir, SERVICE_MIX_FILE)),
        ("demand_defining", os.path.join(datacenter_dir, WORKLOAD_CONVERSION_FILE)),
        ("demand_defining", os.path.join(datacenter_dir, "yearly_train_infer_util.csv")),
        ("demand_defining", os.path.join(datacenter_dir, "hourly_inference_trace.csv")),
        ("demand_defining", os.path.join(inputs_case, CASE_DEMAND_FILE)),
        ("routing", os.path.join(datacenter_dir, eligibility_file)),
        ("routing", os.path.join(datacenter_dir, LATENCY_MODEL_FILE)),
        ("routing", os.path.join(inputs_case, CASE_INFER_ROUTE_FILE)),
        ("routing", os.path.join(inputs_case, CASE_INFER_DISTANCE_FILE)),
    ] + ([("demand_defining", os.path.join(datacenter_dir, f)) for f in (
        "country_annual_service_demand.csv", "demand_origin_weights_usacan_v1.csv")]
         + [("demand_defining", os.path.join(inputs_case, CASE_TRAIN_POOL_FILE)),
            ("demand_defining", os.path.join(inputs_case, "datacenter_infer_multiplier.csv"))]
         if demand_origin else []):
        rows.append({
            "role": role,
            "file": os.path.relpath(path, reeds_path) if path.startswith(reeds_path)
            else os.path.basename(path),
            "sha256": sha256_file(path),
            "scenario": scenario,
        })
    pd.DataFrame(rows).to_csv(os.path.join(inputs_case, CASE_MANIFEST_FILE), index=False)


if __name__ == "__main__" and not hasattr(sys, "ps1"):
    parser = argparse.ArgumentParser(description="EWSI data-center reference inputs")
    parser.add_argument("reeds_path", help="ReEDS directory")
    parser.add_argument("--write-reference", action="store_true",
                        help="Rebuild inputs/datacenter/" + REFERENCE_DEMAND_FILE)
    args = parser.parse_args()
    if args.write_reference:
        print(write_reference_service_demand(args.reeds_path))
