"""EWSI4 demand-origin decoupling: input builders (new module; v3 code paths are not modified).

Stage E1 content (no GAMS dependence):
  * week-aware origin-local inference request profile with explicit annual renormalisation
    (replaces the v3 weekday-only mapping, whose hour-weighted annual mean is 1.159403, for EWSI4 only);
  * origin time zones from origin geography (not from data-center allocation ratios).
"""

import os

import numpy as np
import pandas as pd

WEEKEND_DAYS = {5, 6}                 # Saturday, Sunday (pandas dayofweek)
ANNUAL_HOURS = 8760.0


def read_hour_map(inputs_case, temporal="rep"):
    """Every actual hour of the clustered weather year -> its representative timeslice h (timestamps in UTC)."""
    hmap = pd.read_csv(os.path.join(inputs_case, temporal, "hmap_myr.csv"))
    ts = pd.to_datetime(hmap["*timestamp"], errors="raise", utc=True)
    return pd.DataFrame({"timestamp": ts, "h": hmap["h"].astype(str)})


def read_numhours(inputs_case, temporal="rep"):
    nh = pd.read_csv(os.path.join(inputs_case, temporal, "numhours.csv"))
    nh.columns = ["h", "hours"]
    nh["h"] = nh["h"].astype(str)
    return nh.set_index("h")["hours"].astype(float)


def origin_region_timezones(reeds_path, inputs_case, county_proxies=None):
    """One fixed UTC offset per region from origin geography.

    US: offset of the BA holding the largest ACS population in the region (county->BA file).
    Canada: offset of the region's anchor BA. No data-center allocation ratio is used.
    """
    tz = pd.read_csv(os.path.join(reeds_path, "inputs", "datacenter", "ba_timezone.csv"), dtype={"ba": str})
    tz = tz.set_index("ba")["timezone"].astype(int)
    anchor = pd.read_csv(os.path.join(inputs_case, "aggreg2anchorreg.csv"), dtype=str).set_index("aggreg")["rb"]
    hier = pd.read_csv(os.path.join(inputs_case, "hierarchy.csv")).rename(columns={"*r": "r"})
    out = {}
    if county_proxies is None:
        county_proxies = pd.read_csv(os.path.join(reeds_path, "inputs", "datacenter", "ewsi4_origin", "us_county_proxies.csv"),
                                     dtype={"fips": str, "ba": str})
    us = county_proxies[county_proxies["country"] == "USA"].groupby(["region", "ba"])["pop"].sum().reset_index()
    for region, g in us.groupby("region"):
        out[region] = int(tz[g.sort_values(["pop", "ba"], ascending=[False, True]).iloc[0]["ba"]])
    for region in hier.loc[hier["country"] == "CAN", "r"]:
        if (region in anchor.index) and (anchor[region] in tz.index):
            out[region] = int(tz[anchor[region]])
    ## Offshore wind zones (GSw_OffshoreZones=1, e.g. oNY, oNL) have no population, anchor or data centers; they
    ## take the most common offset of the land regions in their state/province
    st = hier.drop_duplicates("r").set_index("r")["st"].astype(str)
    land = pd.Series(out)
    st_tz = land.groupby(land.index.map(st)).agg(lambda s: s.mode().iloc[0])
    for region in hier["r"]:
        if (region not in out) and str(region).startswith("o") and (st.get(region) in st_tz.index):
            out[region] = int(st_tz[st[region]])
    missing = sorted(set(hier["r"]) - set(out))
    if missing:
        raise ValueError(f"No origin time zone for regions {missing}")
    return pd.DataFrame({"*r": list(out), "timezone": list(out.values())})


def week_aware_multiplier(hmap, region_timezones, trace, numhours):
    """Origin-local request profile per timeslice with exact annual conservation.

    For each region and actual hour: local = UTC + offset; the trace curve is 'we' on local Saturday/Sunday and
    'wd' otherwise. A timeslice's value is the mean over the actual hours it represents. The region profile is then
    divided by its hour-weighted annual mean, so sum_h numhours(h) * m(r,h) = 8760 exactly. Returns
    (multiplier frame [*r, h, multiplier], factors frame [*r, timezone, raw_annual_mean, renorm_factor, ...]).
    """
    lookup = trace.set_index(["type", "h"])["multiplier"]
    counts = hmap.groupby("h").size()
    nh = numhours.reindex(counts.index)
    if nh.isna().any() or not np.allclose(nh.to_numpy(), counts.to_numpy()):
        raise ValueError("numhours(h) must equal the number of actual hours mapped to h")
    frames, facts = [], []
    for region, offset in region_timezones[["*r", "timezone"]].itertuples(index=False, name=None):
        local = hmap["timestamp"] + pd.to_timedelta(int(offset), unit="h")
        kind = np.where(local.dt.dayofweek.isin(WEEKEND_DAYS), "we", "wd")
        vals = lookup.reindex(pd.MultiIndex.from_arrays([kind, local.dt.hour])).to_numpy()
        m = pd.DataFrame({"h": hmap["h"], "v": vals}).groupby("h")["v"].mean()
        raw_mean = float((m * numhours.reindex(m.index)).sum() / numhours.reindex(m.index).sum())
        frames.append(pd.DataFrame({"*r": region, "h": m.index, "multiplier": (m / raw_mean).to_numpy()}))
        facts.append({"*r": region, "timezone": int(offset), "raw_annual_mean": raw_mean, "renorm_factor": 1.0 / raw_mean,
                      "local_weekend_hours": int((kind == "we").sum()), "local_weekday_hours": int((kind == "wd").sum())})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(facts)


INFERENCE_CLASSES = ("infer_interactive", "infer_batch")
LEGACY_EXCEPTION_ID = "2022_CAN_INTERACTIVE_LEGACY_ORIGIN_INITIALIZATION"
LEGACY_EXCEPTION = {"country": "CAN", "year": 2022, "service": "infer_interactive"}   # PI decision 2026-10-29


def legacy_region_shares(reference_ba, r_ba, scenario, layout_year=2028):
    """v3 capacity-located origin shares by country/region/class/year (only used for the PI-approved exception)."""
    ref = reference_ba[(reference_ba["scenario"] == scenario) & (reference_ba["layout_year"] == layout_year)]
    ref = ref.merge(r_ba, on="ba", how="inner")
    g = ref.groupby(["country", "r", "service", "t"], as_index=False)["it_mw_avg"].sum()
    g["share"] = g["it_mw_avg"] / g.groupby(["country", "service", "t"])["it_mw_avg"].transform("sum")
    return g.rename(columns={"r": "region", "t": "year"})[["country", "region", "service", "year", "share"]]


def build_origin_demand(country_ledger, weights, scenario, years, legacy_shares=None, method="base"):
    """EWSI4 inference origin demand D_origin(c,o,k,t) = w(c,o,k) * D_country(c,k,t) [active IT MW, annual average].

    Socioeconomic weights apply to every inference class and year, except the single explicit
    2022_CAN_INTERACTIVE_LEGACY_ORIGIN_INITIALIZATION (country CAN, year 2022, class infer_interactive), which uses the v3
    capacity-located shares renormalised to the same country total. Training is not an origin quantity (country pools).
    Fails closed on any missing or NOT_READY weight. Returns long rows with an origin_rule column."""
    w = weights[(weights["method"] == method) & weights["service"].isin(INFERENCE_CLASSES)]
    if (w["status"] != "READY").any() or w["weight"].isna().any():
        raise ValueError("origin weights must be READY and finite for every region")
    led = country_ledger[(country_ledger["scenario"] == scenario) & country_ledger["year"].isin(years)
                         & country_ledger["service"].isin(INFERENCE_CLASSES)]
    rows = led.merge(w[["country", "region", "service", "weight"]], on=["country", "service"], how="inner")
    rows["MW"] = rows["weight"] * rows["it_mw_avg"]
    rows["origin_rule"] = "socioeconomic_weight"
    ex = LEGACY_EXCEPTION
    if ex["year"] in set(years):
        if legacy_shares is None:
            raise ValueError(f"{LEGACY_EXCEPTION_ID} requires the v3 legacy shares")
        mask = (rows["country"] == ex["country"]) & (rows["year"] == ex["year"]) & (rows["service"] == ex["service"])
        total = float(led[(led["country"] == ex["country"]) & (led["year"] == ex["year"])
                          & (led["service"] == ex["service"])]["it_mw_avg"].sum())
        sh = legacy_shares[(legacy_shares["country"] == ex["country"]) & (legacy_shares["year"] == ex["year"])
                           & (legacy_shares["service"] == ex["service"])].set_index("region")["share"]
        if total > 0 and abs(sh.sum() - 1.0) > 1e-9:
            raise ValueError(f"{LEGACY_EXCEPTION_ID}: legacy shares do not sum to 1")
        rows.loc[mask, "MW"] = rows.loc[mask, "region"].map(sh).fillna(0.0).to_numpy() * total
        rows.loc[mask, "origin_rule"] = LEGACY_EXCEPTION_ID
    return rows[["country", "region", "service", "year", "MW", "origin_rule"]].sort_values(
        ["country", "service", "year", "region"]).reset_index(drop=True)


def write_origin_case_inputs(reeds_path, inputs_case, reference_ba, r_ba, regions, scenario, years):
    """Write the EWSI4 case demand inputs; returns (region inference demand frame, training pool frame).

    datacenter_service_demand.csv rows: inference classes only, by origin region (*r, service, t, MW);
    datacenter_train_pool.csv rows: (*country, t, MW). Both reconcile exactly with the country ledger."""
    dc_dir = os.path.join(reeds_path, "inputs", "datacenter")
    ledger = pd.read_csv(os.path.join(dc_dir, "country_annual_service_demand.csv"))
    weights = pd.read_csv(os.path.join(dc_dir, "demand_origin_weights_usacan_v1.csv"))
    legacy = legacy_region_shares(reference_ba, r_ba.rename(columns={"r": "r", "ba": "ba"}), scenario)
    od = build_origin_demand(ledger, weights, scenario, list(years), legacy_shares=legacy)
    od = od[od["region"].isin(regions) & (od["MW"] > 0)]
    missing = sorted(set(weights.loc[weights["status"] == "READY", "region"]) - set(regions))
    if missing:
        raise ValueError(f"EWSI4 origin regions absent from the case hierarchy: {missing}")
    demand = od.rename(columns={"region": "*r", "year": "t"})[["*r", "service", "t", "MW"]]
    led = ledger[(ledger["scenario"] == scenario) & (ledger["service"] == "train") & ledger["year"].isin(list(years))]
    pool = led[led["it_mw_avg"] > 0].rename(columns={"country": "*country", "year": "t", "it_mw_avg": "MW"})[["*country", "t", "MW"]]
    pool.round(9).to_csv(os.path.join(inputs_case, "datacenter_train_pool.csv"), index=False)
    od.round(9).to_csv(os.path.join(inputs_case, "datacenter_ewsi4_origin_ledger.csv"), index=False)
    # conservation (fail-closed): origin sums equal the ledger for every country/class/year
    tot = od.groupby(["country", "service", "year"])["MW"].sum()
    ref = ledger[(ledger["scenario"] == scenario) & ledger["year"].isin(list(years))
                 & ledger["service"].isin(INFERENCE_CLASSES) & (ledger["it_mw_avg"] > 0)].set_index(["country", "service", "year"])["it_mw_avg"]
    gap = (tot.reindex(ref.index).fillna(0.0) - ref).abs() / ref
    if (gap > 1e-9).any():
        raise ValueError(f"EWSI4 origin demand does not reconcile with the country ledger: {gap[gap > 1e-9].to_dict()}")
    return demand.sort_values(["*r", "service", "t"]).reset_index(drop=True), pool


def case_week_aware_multiplier(reeds_path, inputs_case, trace, all_hours_map):
    """Week-aware origin-local multiplier for every modeled timeslice (representative and stress).

    ``all_hours_map`` is datacenter._read_case_hour_maps(inputs_case) (actual hour -> h for every temporal
    directory). Values are averaged over the actual hours behind each h; the per-region renormalisation factor is
    computed on the representative hours only (they carry the annual weights) and applied to every timeslice,
    so annual representative-hour conservation is exact and stress hours keep the same scale."""
    tz = origin_region_timezones(reeds_path, inputs_case)
    rep_map = read_hour_map(inputs_case)
    nh = read_numhours(inputs_case)
    _, fac = week_aware_multiplier(rep_map, tz, trace, nh)
    lookup = trace.set_index(["type", "h"])["multiplier"]
    hmap = all_hours_map.copy()
    hmap["timestamp"] = pd.to_datetime(hmap["timestamp"], utc=True)
    out = []
    for region, offset in tz[["*r", "timezone"]].itertuples(index=False, name=None):
        local = hmap["timestamp"] + pd.to_timedelta(int(offset), unit="h")
        kind = np.where(local.dt.dayofweek.isin(WEEKEND_DAYS), "we", "wd")
        vals = lookup.reindex(pd.MultiIndex.from_arrays([kind, local.dt.hour])).to_numpy()
        m = pd.DataFrame({"h": hmap["h"].astype(str), "v": vals}).groupby("h")["v"].mean()
        factor = float(fac.loc[fac["*r"] == region, "renorm_factor"].iloc[0])
        out.append(pd.DataFrame({"*r": region, "h": m.index, "multiplier": (m * factor).to_numpy()}))
    return pd.concat(out, ignore_index=True), fac


def annual_conservation(multiplier, numhours):
    """sum_h numhours(h) * m(r,h) / 8760 per region (must be 1)."""
    x = multiplier.merge(numhours.rename("hours"), left_on="h", right_index=True)
    return x.groupby("*r").apply(lambda g: float((g["multiplier"] * g["hours"]).sum() / ANNUAL_HOURS))
