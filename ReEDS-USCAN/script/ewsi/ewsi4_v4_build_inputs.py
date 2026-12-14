"""Reproducibly build the EWSI4 V4 preset-data tables in inputs/capacity_exogenous/ewsi4_v4/.

    python script/ewsi/ewsi4_v4_build_inputs.py            # (re)write the tables
    python script/ewsi/ewsi4_v4_build_inputs.py --check    # verify the committed tables byte-for-byte

Decisions: current_work_package/ewsi4_v4/V4_PRESET_DATA_REVIEW.md (sections E and F); every number below is listed
with its source in current_work_package/ewsi4_v4/README.md. Inputs read: the unit database, the source supply curve
and policy files, and the V3 C0 run (runs/E4V3_EWSI4V3_C0_E0_W0_Sfix) for the region map of supply-curve points
and the Quebec load path. Nothing here changes V1-V3: every table is read only when GSw_CapExogDir=ewsi4_v4.
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
OUT = REEDS / "inputs" / "capacity_exogenous" / "ewsi4_v4"
V3 = REEDS / "inputs" / "capacity_exogenous" / "ewsi4_v3"
RUN = REEDS / "runs" / "E4V3_EWSI4V3_C0_E0_W0_Sfix"
UNITDB = REEDS / "inputs" / "capacity_exogenous" / "ReEDS_generator_database_final_EIA-NEMS.csv"
CODERS = REEDS / "script" / "unit_data" / "can_unit_data" / "can_generators.csv"

# ----------------------------------------------------------------------------------------------- chosen values
# (sources in current_work_package/ewsi4_v4/README.md, section "V4 预设数据修正：取值与来源")
CAD_TO_USD_2024 = round(1 / 1.3698, 6)   # Bank of Canada 2024 annual average 1.3698 CAD per USD
DEFLATOR_2024_TO_2004 = 0.602782   # inputs_case/deflator.csv, Dollar.Year 2024
CAD_INFLATION = 0.02               # nominal CAD prices deflated to 2024 at 2%/yr (Bank of Canada target)
# federal benchmark / Alberta TIER headline price, CAD nominal per t (2026-05-15 Canada-Alberta agreement)
BENCHMARK = {2024: 80, 2025: 95, 2026: 95, 2027: 100, 2028: 100, 2029: 100, 2030: 115, 2031: 118, 2032: 121,
             2033: 124, 2034: 127, 2035: 130, 2036: 132, 2037: 134, 2038: 136, 2039: 138, 2040: 140}
QC_PRICE_2026 = 45.11              # CAD per t, joint auction of 2026-08-19 (current vintage settlement)
QC_GROWTH = 0.05                   # real growth of the Quebec price, = annual increase of the auction floor
STD_GAS = 0.37                     # t CO2/MWh, OBPS gaseous fuels (SOR/2019-266 Sch. 1); N.S. Reg. 24/2024 existing gas
# Alberta TIER electricity high-performance benchmark: base 0.37, tightened by 2% of 0.37 a year from 2023 to 2026
# (TIER compliance workshop 2024: 0.3552 in 2024, 0.3404 in 2026), then by 1.0% of 0.37 a year in 2027-2040
# (2026-05-15 Canada-Alberta Implementation Agreement, section 1.3.2: "1.0% for Electricity" in 2027-2030 and
# 2031-2040; the agreement gives no base, so the 1% is applied to the same 0.37 base as the earlier 2%):
# 0.3256 in 2030, 0.3071 in 2035, 0.2886 in 2040, held after 2040.
AB_STD = {t: round(0.37 * (1 - 0.02 * min(t - 2022, 4) - 0.01 * max(t - 2026, 0)), 4) for t in range(2024, 2041)}
# solid fuels (SOR/2019-266 Schedule 1, item 38(a), t/GWh: 538 in 2024, 510, 482, 454, 426, 398, 370 from 2030)
STD_COAL = {2024: 0.538, 2025: 0.510, 2026: 0.482, 2027: 0.454, 2028: 0.426, 2029: 0.398}
PROVINCES_OBPS = ["AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE"]   # benchmark price, output-based
DC_SHARE = 0.333                   # DC load <= 1/3 of local non-DC load, i.e. <= 25% of total (Virginia today)
DC_BUILD_MW_PER_YR = 1000          # IT MW per region per year (assumption, see README)
DC_LOAD_PER_IT = 0.46              # V3 C0 2035: 53,313 MW average DC load / 115,500 MW IT capacity
CAN_WIND_MW_PER_YR = 2000          # endogenous onshore wind, all of Canada (record year 2014: 1,871 MW)
AB_CHP_MINGEN = 0.48               # AESO 2025: behind-the-fence load ~2.9 GW / cogeneration 6.1 GW
HQ_2026_TWH, HQ_2041_TWH = 182.2, 240.1   # Hydro-Quebec 2027-2041 supply plan, regular sales
# RGGI 2025 Updated Model Rule (in effect 2027), eleven states (Virginia resumed participation in July 2026):
# RGGI Program Review page, "Figure 2: Summary of Eleven-state RGGI Regional Allowance Cap Updates" (checked
# 2026-11-14). Short tons; prices nominal USD per short ton. year: (cap, minimum reserve price, CCR tier 1 trigger,
# CCR tier 2 trigger). Each CCR tier holds 15,180,546 allowances a year, in addition to the cap. The ECR is removed
# from 2027 (replaced by the higher minimum reserve price).
RGGI_11 = {2027: (90215808, 9.00, 19.50, 29.25), 2028: (78938832, 9.63, 20.87, 31.30),
           2029: (67661856, 10.30, 22.33, 33.49), 2030: (56384880, 11.02, 23.89, 35.83),
           2031: (45482056, 11.79, 25.56, 38.34), 2032: (34579233, 12.62, 27.35, 41.02),
           2033: (23676410, 13.50, 29.26, 43.89), 2034: (20561317, 14.45, 31.31, 46.96),
           2035: (17446225, 15.46, 33.50, 50.25), 2036: (14331134, 16.54, 35.85, 53.77),
           2037: (11216041, 17.70, 38.36, 57.53)}
RGGI_CCR_TIER = 15180546
RGGI_ADD_STATES = {"VA": 2027}     # added to the model's ten RGGI states from 2027 (first year of the 11-state rule)
USD_INFLATION = 0.02               # nominal USD deflated to 2024 at 2%/yr (Federal Reserve target)
SHORT_TO_METRIC = 0.90718474
NS_UNBUNDLED = 0.000001            # effectively 0; a row summing to 0 would switch the limit off (b_inputs.gms)
# EIA utility-scale additions, MW AC (Today in Energy 64586, 67205): only years where the unit database is higher
# are scaled down (factor capped at 1). EIA totals include the PV and battery parts of hybrids, so each group
# covers the stand-alone tech and the hybrid part (pvb_pv -> upv, pvb_battery -> battery_li with GSw_PVB=0).
US_ADDITIONS = {("pv", 2024): 30800, ("pv", 2025): 27200, ("pv", 2026): 43400,
                ("battery", 2024): 10400, ("battery", 2025): 15000, ("battery", 2026): 24000}   # 2024: TIE 64705 (10.4 GW)
US_ADDITION_GROUPS = {"pv": ["upv", "pvb_pv"], "battery": ["battery_li", "pvb_battery"]}
YEARS = list(range(2010, 2051))


def csv_bytes(df, **kw):
    buf = io.StringIO()
    df.to_csv(buf, lineterminator="\n", **kw)
    return buf.getvalue().encode("utf-8")


def read_unitdb():
    return pd.read_csv(UNITDB, dtype={"FIPS": str}, comment="#", low_memory=False)


# ---------------------------------------------------------------------------------------------- A2 US coal
def us_coal_startyear():
    u = read_unitdb()
    us = pd.to_numeric(u.FIPS.astype(str).str.lstrip("p"), errors="coerce") < 90000
    sel = (us & u.tech.isin(["coaloldscr", "coalolduns"]) & (u.StartYear >= 2010)
           & (u.TRFURB > 0) & (u.TRFURB < u.StartYear) & u["Unique ID"].notna())
    t = u.loc[sel, ["Unique ID", "tech", "T_PNM", "summer_power_capacity_MW", "StartYear", "TRFURB", "TSCBYR",
                    "RetireYear", "RetireYearGiven"]].copy()
    t = t.rename(columns={"StartYear": "start_year_old", "T_PNM": "plant"})
    t["start_year_new"] = t.TRFURB.astype(int)
    t["Unique ID"] = t["Unique ID"].astype(int)
    t = t[["Unique ID", "tech", "plant", "summer_power_capacity_MW", "start_year_old", "start_year_new", "TSCBYR",
           "RetireYear", "RetireYearGiven"]].sort_values("Unique ID")
    return csv_bytes(t, index=False)


# ---------------------------------------------------------------------------------------------- B5 Canadian thermal
def can_overrides_nameplate():
    o = pd.read_csv(V3 / "unitdata_can_overrides.csv")
    src = pd.read_csv(CODERS, low_memory=False, encoding="latin1")
    thermal = {"gas-cc", "gas-ct", "o-g-s", "coal-new", "coal-igcc"}
    rows = []
    for k, row in o.iterrows():
        u = int(row["Unique ID"])
        tech = row.tech_v3 if isinstance(row.tech_v3, str) and row.tech_v3 else row.tech
        if tech not in thermal and row.tech not in thermal:
            continue
        if not np.isclose(row.v2_mw, row.v1_mw):     # V3 already set this unit's capacity (e.g. Genesee CC)
            continue
        inst = pd.to_numeric(src.at[u - 90000, "unit_installed_capacity"], errors="coerce")
        eff = pd.to_numeric(src.at[u - 90000, "unit_effective_capacity"], errors="coerce")
        if not (eff > 0 and np.isclose(eff, row.v1_mw, atol=0.05)):
            raise ValueError(f"Unique ID {u}: CODERS effective {eff} != v1_mw {row.v1_mw}")
        if inst > eff:
            o.at[k, "v2_mw"] = round(float(inst), 2)
            rule = "B5cap"
            o.at[k, "rule"] = f"{row.rule};{rule}" if isinstance(row.rule, str) and row.rule else rule
            ev = f"V4 B5: CODERS installed {inst:g} MW (effective {eff:g} is a derate; ReEDS applies outage rates)"
            o.at[k, "evidence"] = f"{row.evidence} | {ev}" if isinstance(row.evidence, str) and row.evidence else ev
            rows.append(u)
    return csv_bytes(o, index=False), rows


# ---------------------------------------------------------------------------------------------- A7 US PV/storage
def us_capacity_scale():
    """EIA counts the PV and battery parts of PV+battery hybrids in its solar and battery additions, and with
    GSw_PVB=0 writecapdat.py turns pvb_pv into upv and pvb_battery into battery_li. So the comparison with EIA uses
    the group totals, and every tech of a group is scaled by the same factor."""
    if US_ADDITIONS is None:
        raise ValueError("US_ADDITIONS not set")
    u = read_unitdb()
    us = pd.to_numeric(u.FIPS.astype(str).str.lstrip("p"), errors="coerce") < 90000
    rows = []
    for (group, year), target in sorted(US_ADDITIONS.items()):
        techs = US_ADDITION_GROUPS[group]
        mw = {t: u.loc[us & (u.tech == t) & (u.StartYear == year), "summer_power_capacity_MW"].sum() for t in techs}
        factor = round(min(1.0, target / sum(mw.values())), 6)
        for t in techs:
            if mw[t] > 0:
                rows.append({"tech": t, "start_year": year, "mw_before": round(mw[t], 2),
                             "group": group, "group_mw_before": round(sum(mw.values()), 2), "eia_mw": target,
                             "factor": factor})
    return csv_bytes(pd.DataFrame(rows), index=False)


# ---------------------------------------------------------------------------------------------- policy files
def state_cap_no_de():
    df = pd.read_csv(REEDS / "inputs" / "emission_constraints" / "state_cap.csv")
    return csv_bytes(df[df.iloc[:, 0] != "DE"], index=False)


def unbundled_ns(name):
    df = pd.read_csv(REEDS / "inputs" / "state_policies" / name)
    assert "NS" not in set(df.st)
    row = {"st": "NS", **{c: NS_UNBUNDLED for c in df.columns if c != "st"}}
    return csv_bytes(pd.concat([df, pd.DataFrame([row])], ignore_index=True), index=False)


def rggi_reserve():
    """gams_tables/v4_rggi.csv: per year from 2027, the allowance supply of the eleven-state RGGI market in metric tons
    and 2004$ per metric ton: cap (sold at the minimum reserve price, floor) and two CCR tiers (qty, trigger price)."""
    conv = 1 / SHORT_TO_METRIC * DEFLATOR_2024_TO_2004
    rows = []
    for t, (cap, floor, p1, p2) in sorted(RGGI_11.items()):
        real = 1 / (1 + USD_INFLATION) ** (t - 2024)
        rows.append({"t": t, "cap": round(cap * SHORT_TO_METRIC), "floor": round(floor * real * conv, 4),
                     "ccr1_qty": round(RGGI_CCR_TIER * SHORT_TO_METRIC), "ccr1_price": round(p1 * real * conv, 4),
                     "ccr2_qty": round(RGGI_CCR_TIER * SHORT_TO_METRIC), "ccr2_price": round(p2 * real * conv, 4)})
    return csv_bytes(pd.DataFrame(rows), index=False)


def rggi_add_states():
    return csv_bytes(pd.DataFrame([{"*st": k, "start": v} for k, v in RGGI_ADD_STATES.items()]), index=False)


def offshore_req_zero():
    df = pd.read_csv(REEDS / "inputs" / "state_policies" / "offshore_req_default.csv")
    df[[c for c in df.columns if c != "st"]] = 0
    return csv_bytes(df, index=False)


def prescribed_wind_ofs():
    df = pd.read_csv(REEDS / "inputs" / "capacity_exogenous" / "prescribed_builds_wind-ofs_radial_reference_ba.csv")
    drop = {("p125", 2026), ("p111", 2026)}      # US Wind (DE/MD) not under construction; Icebreaker cancelled
    df = df[[(r, y) not in drop for r, y in zip(df.region, df.year)]]
    ## Sunrise Wind (924 MW): the source file has it in p131 (Massachusetts, ISO-NE) in 2026, but it connects at the
    ## Holbrook PSEG Long Island substation (New York, NYISO; sunrisewindny.com) and expects full commercial operation
    ## in the second half of 2027 (sunrisewindny.com/about-sunrise-wind, checked 2026-11-14)
    sunrise = (df.region == "p131") & (df.year == 2026) & np.isclose(df.capacity, 924.0)
    if sunrise.sum() != 1:
        raise ValueError("Sunrise Wind row (p131, 2026, 924 MW) not found")
    df = df[~sunrise]
    add = pd.DataFrame([{"region": "p124", "year": 2027, "capacity": 2587.0},    # Coastal Virginia Offshore Wind
                        {"region": "p128", "year": 2024, "capacity": 132.0},     # South Fork (in service 2024)
                        {"region": "p128", "year": 2027, "capacity": 924.0}])    # Sunrise Wind (see above)
    ## one row per (region, year): Sunrise Wind joins Empire Wind 1 in p128 in 2027
    out = pd.concat([df, add]).groupby(["region", "year"], as_index=False).capacity.sum()
    return csv_bytes(out[["region", "year", "capacity"]].sort_values(["year", "region"]), index=False)


def years_until_endogenous():
    df = pd.read_csv(REEDS / "inputs" / "plant_characteristics" / "years_until_endogenous.csv")
    sel = df.tech.str.startswith("wind-ofs")
    assert sel.sum() == 1
    df.loc[sel, "years_from_now"] = 2030 - 2024      # this_year = 2024 (inputs/scalars.csv)
    return csv_bytes(df, index=False)


def supplycurve_wind_ons():
    src = pd.read_csv(REEDS / "inputs" / "supply_curve" / "supplycurve_wind-ons-reference.csv")
    run = pd.read_csv(RUN / "inputs_case" / "supplycurve_wind-ons.csv", usecols=["sc_point_gid", "class", "region"])
    hier = pd.read_csv(RUN / "inputs_case" / "hierarchy.csv").set_index("*r").country
    country = run.drop_duplicates("sc_point_gid").set_index("sc_point_gid").region.map(hier)
    src["country"] = src.sc_point_gid.map(country)
    us_median = src[src.country == "USA"].groupby("class").capital_adder_per_mw.median()
    can = src.country == "CAN"
    if (src.loc[can, "capital_adder_per_mw"] != 0).any():
        raise ValueError("Canadian supply curve points already carry capital adders")
    src.loc[can, "capital_adder_per_mw"] = src.loc[can, "class"].map(us_median).round(2)
    if src.loc[can, "capital_adder_per_mw"].isna().any():
        raise ValueError("a Canadian class has no US median")
    return csv_bytes(src.drop(columns="country"), index=False), us_median


# ---------------------------------------------------------------------------------------------- GAMS tables
def co2_price_can():
    if QC_PRICE_2026 is None:
        raise ValueError("QC_PRICE_2026 not set")
    conv = CAD_TO_USD_2024 * DEFLATOR_2024_TO_2004
    rows = []
    for t in YEARS:
        for st in PROVINCES_OBPS + ["QC", "SK"]:
            if st == "SK" or t < 2024:
                continue                              # Saskatchewan paused (2025-04-01); historical years unpriced
            if st == "QC":
                nominal = QC_PRICE_2026 * (1 + QC_GROWTH) ** (t - 2026) * (1 + CAD_INFLATION) ** (t - 2026)
                std_gas = std_coal = 0.0              # cap-and-trade: no free allocation for electricity
            else:
                nominal = BENCHMARK[min(t, 2040)]
                std_gas, std_coal = STD_GAS, STD_COAL.get(t, STD_GAS)
                if st == "AB":
                    std_gas = std_coal = AB_STD[min(max(t, 2024), 2040)]
            real = nominal / (1 + CAD_INFLATION) ** (t - 2024)
            rows.append({"st": st, "t": t, "price": round(real * conv, 4), "std_gas": std_gas, "std_coal": std_coal})
    ## Read by a GAMS `table` statement: the header line must not start with '*', which GAMS treats as a comment
    ## (the first data row would then be taken as the column header and compilation fails).
    return csv_bytes(pd.DataFrame(rows), index=False)


def ab_cogen_mw():
    """Alberta gas-ct capacity in the V4 unit overrides (all CODERS NG_CG), split into units online before the model
    start year 2010 (ReEDS init vintages) and later units (new vintages)."""
    o = pd.read_csv(io.BytesIO(can_overrides_nameplate()[0]))
    src = pd.read_csv(CODERS, low_memory=False, encoding="latin1")
    o["tech_final"] = o.tech_v3.where(o.tech_v3.notna() & (o.tech_v3 != ""), o.tech)
    u = o[(o["drop"] == 0) & (o.tech_final == "gas-ct") & (o.province == "AB")].copy()
    u["gen_type"] = [src.at[int(i) - 90000, "gen_type"] for i in u["Unique ID"]]
    if set(u.gen_type) != {"NG_CG"}:
        raise ValueError(f"Alberta gas-ct is not all cogeneration: {sorted(set(u.gen_type))}")
    sy = pd.Series([src.at[int(i) - 90000, "start_year"] for i in u["Unique ID"]], index=u.index)
    sy = sy + u.start_year_shift.fillna(0)
    return float(u.loc[sy < 2010, "v2_mw"].sum()), float(u.loc[sy >= 2010, "v2_mw"].sum())


def mingen_chp():
    """eq_v4_mingen_chp covers init vintages only (new vintages also hold endogenous gas-ct builds). The fraction is
    raised so that the floor equals AB_CHP_MINGEN times the whole Alberta cogeneration fleet:
    AB_CHP_MINGEN * (init + post-2010) / init."""
    init, post = ab_cogen_mw()
    frac = round(AB_CHP_MINGEN * (init + post) / init, 4)
    return csv_bytes(pd.DataFrame([{"*r": "AB", "fraction": frac}]), index=False)


def build_limits():
    if CAN_WIND_MW_PER_YR is None:
        raise ValueError("CAN_WIND_MW_PER_YR not set")
    return csv_bytes(pd.DataFrame([{"*key": "can_wind", "value": CAN_WIND_MW_PER_YR}]), index=False)


def datacenter_limits():
    if DC_SHARE is None or DC_BUILD_MW_PER_YR is None:
        raise ValueError("data center limits not set")
    return csv_bytes(pd.DataFrame([{"*key": "share", "value": DC_SHARE},
                                   {"*key": "build_mw_per_yr", "value": DC_BUILD_MW_PER_YR},
                                   {"*key": "load_per_it", "value": DC_LOAD_PER_IT}]), index=False)


# ---------------------------------------------------------------------------------------------- B6 Quebec load
def quebec_load_scale():
    lc = pd.read_csv(RUN / "outputs" / "load_cat.csv")
    st = pd.read_csv(RUN / "inputs_case" / "hierarchy.csv").set_index("*r").st
    q = lc[lc.r.map(st) == "QC"]
    end_use = q[q.loadtype == "end_use"].groupby("t").Value.sum() / 1e6
    dc = q[q.loadtype == "datacenter"].groupby("t").Value.sum() / 1e6
    years = [t for t in end_use.index if t >= 2026]
    slope = (HQ_2041_TWH - HQ_2026_TWH) / (2041 - 2026)
    rows = []
    for t in range(2026, 2042):
        e = np.interp(t, years, end_use.loc[years].values)
        d = np.interp(t, years, dc.reindex(years).fillna(0).values)
        target = end_use[2026] + slope * (t - 2026) - (d - dc.get(2026, 0.0))
        rows.append({"st": "QC", "year": t, "multiplier": round(target / e, 6), "model_end_use_twh": round(e, 3),
                     "target_end_use_twh": round(target, 3)})
    return csv_bytes(pd.DataFrame(rows), index=False)


def build():
    out = {
        "unitdata_us_coal_startyear.csv": us_coal_startyear(),
        "unitdata_can_overrides.csv": can_overrides_nameplate()[0],
        "unitdata_us_capacity_scale.csv": us_capacity_scale(),
        "load_growth_scale.csv": quebec_load_scale(),
        "replace/state_cap.csv": state_cap_no_de(),
        "replace/unbundled_limit_ces.csv": unbundled_ns("unbundled_limit_ces.csv"),
        "replace/unbundled_limit_rps.csv": unbundled_ns("unbundled_limit_rps.csv"),
        "replace/offshore_req.csv": offshore_req_zero(),
        "replace/prescribed_builds_wind-ofs.csv": prescribed_wind_ofs(),
        "replace/years_until_endogenous.csv": years_until_endogenous(),
        "replace/supplycurve_wind-ons.csv": supplycurve_wind_ons()[0],
        "gams_tables/v4_co2_price_can.csv": co2_price_can(),
        "gams_tables/v4_mingen_chp.csv": mingen_chp(),
        "gams_tables/v4_build_limits.csv": build_limits(),
        "gams_tables/v4_datacenter_limits.csv": datacenter_limits(),
        "gams_tables/v4_rggi.csv": rggi_reserve(),
        "gams_tables/v4_rggi_add_states.csv": rggi_add_states(),
    }
    return out


def main():
    # Historical since 2026-12-05: the V4 corrections are now written into the source files this builder reads
    # (and the V3 tables it starts from are removed), so it can only be run on a checkout of commit eab531c.
    if not (REEDS / "inputs" / "capacity_exogenous" / "ewsi4_v3").is_dir():
        sys.exit("ewsi4_v4_build_inputs.py derives the V4 tables from the uncorrected sources; run it on a "
                 "checkout of eab531c (git worktree add <dir> eab531c). The V4 data are final; see "
                 "inputs/capacity_exogenous/ewsi4_v4/applied/README.md.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = build()
    bad = []
    for name, data in out.items():
        path = OUT / name
        if a.check:
            if not path.exists() or path.read_bytes() != data:
                bad.append(name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if a.check:
        print("OK" if not bad else "MISMATCH: " + ", ".join(bad))
        sys.exit(1 if bad else 0)
    print(f"wrote {len(out)} files to {OUT}")


if __name__ == "__main__":
    main()
