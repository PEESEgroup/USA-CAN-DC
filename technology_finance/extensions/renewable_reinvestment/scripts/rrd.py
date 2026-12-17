"""Data layer: one solved ReEDS case and year -> the arrays of the anchored incremental redispatch model.

Everything is read from the original run folders (runs/<case>/outputs and inputs_case); nothing is written back.
Money is converted from ReEDS 2004$ to 2024$ with the run's own deflator (rtf.to24). Units: MW, MWh, metric t.
"""

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R.parents[1] / "scripts"))
from rtf import h as ZONE_ST, runs, to24  # noqa: E402  (zone -> state/province map, run folders, deflator)

DATA, AUD, FIG, CACHE = R / "data", R / "checks", R / "figures", R / "cache"
K24 = to24(2004)  # 2004$ -> 2024$
FOSSIL = re.compile(r"^(coal|Coal|gas-CC|Gas-CC|Gas-CT|o-g-s)")
RE_TECH = {"upv": "upv", "wind-ons": "wind-ons"}
FUEL_GROUP = {"coal": "coal", "gas": "gas"}


def base_tech(i):
    """'gas-CC_r_fsa' -> 'Gas-CC', 'CoalOldScr_o_fsa' -> 'CoalOldScr', 'Gas-CC-CCS_mod_r_fsu' -> 'Gas-CC-CCS_mod'."""
    b = re.sub(r"_[a-z]_[a-z]+$", "", i)
    return {"gas-CC": "Gas-CC", "o-g-s": "o-g-s"}.get(b, b)


def tech_group(i):
    b = base_tech(i)
    if b.lower().startswith("coal"):
        return "coal"
    if b.startswith("Gas-CC-CCS"):
        return "gas-CC-CCS"
    if b == "Gas-CC":
        return "gas-CC"
    if b == "Gas-CT":
        return "gas-CT"
    return "o-g-s"


def state_of(r):
    return ZONE_ST.st[r] if hasattr(ZONE_ST, "st") else ZONE_ST[r]


def _read(case, name, inp=False, year=None, **kw):
    p = runs[case] / ("inputs_case" if inp else "outputs") / name
    d = pd.read_csv(p, low_memory=False, **kw)
    d.columns = [c.lstrip("*") for c in d.columns]
    if year is not None and "t" in d.columns:
        d = d[d.t == year]
    return d


_STAMP = {}


def run_stamp(case):
    """Content hash of every file of the ReEDS run that the redispatch may read, plus the external dependencies
    (C3 deflator, zone hierarchy and pair definitions of common.py): identical on any machine for identical content
    and changed by any edit. Computed once per process."""
    if case in _STAMP:
        return _STAMP[case]
    import hashlib
    h_ = hashlib.sha256()
    files = []
    for sub in ("outputs", "inputs_case", "inputs_case/rep"):
        d = runs[case] / sub
        if d.exists():
            files += [(f"{sub}/{f.name}", f) for f in sorted(d.iterdir()) if f.is_file()]
    files.append(("C3/deflator.csv", runs["C3"] / "inputs_case/deflator.csv"))
    import rtf as rtf_
    files.append(("common.py", Path(rtf_.rr.__file__)))
    files.append(("hierarchy.csv", rtf_.rr.HIER))
    for name, f in files:
        h_.update(name.encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h_.update(chunk)
    _STAMP[case] = h_.hexdigest()
    return _STAMP[case]


def load(case, year, refresh=False):
    """Assemble (and cache) the anchored-redispatch data of one case and model year."""
    import hashlib
    h_ = hashlib.sha256(Path(__file__).read_bytes())  # cache invalidated when this code or the ReEDS run changes
    h_.update(run_stamp(case).encode())  #
    ver = h_.hexdigest()[:10]
    cf = CACHE / f"{case}_{year}_{ver}.pkl"
    if cf.exists() and not refresh:
        return pickle.loads(cf.read_bytes())
    hrs = _read(case, "hours.csv").set_index("allh").Value
    H = list(hrs.index)
    hidx = {h: j for j, h in enumerate(H)}
    gh = _read(case, "gen_h.csv", year=year)
    zones = sorted(gh.r.unique())
    # --- fossil groups (tech, zone): baseline hourly generation, cost, emission rates -------------------------
    fos = gh[gh.i.str.match(FOSSIL)].copy()
    fos = fos[fos.Value > 1e-6]
    keys = sorted(set(zip(fos.i, fos.r)))
    fidx = {k: j for j, k in enumerate(keys)}
    G0 = np.zeros((len(keys), len(H)))
    for i, r, h, v in zip(fos.i, fos.r, fos.allh, fos.Value):
        G0[fidx[(i, r)], hidx[h]] += v
    gi = _read(case, "gen_ivrt.csv", year=year)
    hr = _read(case, "heat_rate.csv", year=year)
    vom = _read(case, "cost_vom.csv", year=year)
    fp = _read(case, "fuel_price.csv", year=year).set_index(["i", "r"]).Value
    em = _read(case, "emit_irt.csv", year=year)
    em = em[em.etype == "process"].pivot_table(index=["i", "r"], columns="eall", values="Value", aggfunc="sum")
    ga = _read(case, "gen_ann.csv", year=year).set_index(["i", "r"]).Value
    try:  # vintage process CO2 rates (t/MWh) as ReEDS uses them for the Canadian charge
        er_ = _read(case, "emit_rate.csv", year=year)
        er_ = er_[(er_.etype == "process") & (er_.eall == "CO2")].groupby(["i", "v", "r"]).Value.mean()
    except FileNotFoundError:
        er_ = pd.Series(dtype=float)
    x = gi.merge(hr, on=["i", "v", "r", "t"], how="left", suffixes=("", "_hr")).merge(
        vom, on=["i", "v", "r", "t"], how="left", suffixes=("", "_vom"))
    x = x[x.Value > 0]
    wavg = x.groupby(["i", "r"]).apply(lambda d: pd.Series({
        "hr": np.average(d.Value_hr.fillna(d.Value_hr.mean()), weights=d.Value),
        "vom": np.average(d.Value_vom.fillna(0), weights=d.Value)}), include_groups=False)
    # carbon prices that ReEDS charged in this year (2004$/t): RGGI (incl. VA from its start year), CA, Canada OBPS
    rg = set(_read(case, "rggi_states.csv", inp=True).iloc[:, 0])
    try:
        va = _read(case, "v4_rggi_add_states.csv", inp=True)
        rg |= set(va.loc[va.start <= year, "st"])
    except FileNotFoundError:
        pass
    rp = _read(case, "rggi_price.csv", year=year)
    rggi = float(rp.Value.iloc[0]) if len(rp) else 0.0
    ca = _read(case, "state_cap_and_trade_price.csv", year=year).set_index("st").Value
    try:
        can = _read(case, "v4_co2_price_can.csv", inp=True, year=year).set_index("st")
    except FileNotFoundError:
        can = pd.DataFrame(columns=["price", "std_gas", "std_coal"])
    rows = []
    for (i, r) in keys:
        st = state_of(r)
        g = float(ga.get((i, r), np.nan))
        e = em.loc[(i, r)] if (i, r) in em.index else pd.Series(dtype=float)
        rate = {p: float(e.get(p, 0.0)) / g if g and g > 0 else 0.0 for p in ("CO2", "SO2", "NOX")}
        w = wavg.loc[(i, r)] if (i, r) in wavg.index else pd.Series({"hr": np.nan, "vom": 0.0})
        b = base_tech(i)
        fuel = float(fp.get((b, r), np.nan))
        c_fuel = fuel * w.hr
        c_co2 = 0.0
        if st in rg:
            c_co2 += rggi * rate["CO2"]
        if st in ca.index:
            c_co2 += float(ca[st]) * rate["CO2"]
        c_can = 0.0  # ReEDS already put the Canadian charge into cost_vom (b_inputs.gms v4_co2_vom, floored at 0)
        if st in can.index:  # per vintage before averaging, as ReEDS: the vintage rate scales with
            std = float(can.loc[st, "std_coal" if tech_group(i) == "coal" else "std_gas"])  # its heat rate
            pr = float(can.loc[st, "price"])
            xv = x[(x.i == i) & (x.r == r)]
            if len(xv) and pd.notna(w.hr) and w.hr > 0:
                rv_hr = rate["CO2"] * xv.Value_hr.fillna(w.hr).values / w.hr  # fallback: heat-rate scaling
                rv = np.array([float(er_.get((i, v_, r), np.nan)) for v_ in xv.v])
                rv = np.where(np.isfinite(rv), rv, rv_hr)
                c_can = float(np.average(pr * np.maximum(0.0, rv - std), weights=xv.Value.values))
            else:
                c_can = pr * max(0.0, rate["CO2"] - std)
        vom_phys = w.vom - c_can  # physical VOM; the carbon charge is counted once, in co2_cost
        rows.append(dict(i=i, r=r, st=st, group=tech_group(i), hr=w.hr, fuel_price=fuel,
                         mc=(c_fuel + vom_phys + c_co2 + c_can) * K24, mc_fuel_vom=(c_fuel + vom_phys) * K24,
                         co2_cost=(c_co2 + c_can) * K24,
                         rate_CO2=rate["CO2"], rate_SO2=rate["SO2"], rate_NOX=rate["NOX"], gen_ann=g))
    F = pd.DataFrame(rows)
    # EWSI4 V4 Alberta-type cogeneration rule: existing gas-ct runs at >= v4_mingen_chp * available capacity
    try:
        chp = set(_read(case, "v4_mingen_chp.csv", inp=True).r)
    except FileNotFoundError:
        chp = set()
    F["chp_locked"] = [(g == "gas-CT" and r in chp) for g, r in zip(F.group, F.r)]
    # --- directional transmission: capacity, baseline flow, loss ----------------------------------------------
    cap = _read(case, "tran_cap_energy.csv", year=year)
    flo = _read(case, "tran_flow_all_rep.csv", year=year)
    loss = _read(case, "tranloss.csv", inp=True).set_index(["r", "rr", "trtype"]).loss
    lines = sorted(set(zip(cap.r, cap.rr, cap.trtype)))
    lidx = {k: j for j, k in enumerate(lines)}
    CAPL = np.array([0.0] * len(lines))
    for r, rr, tt, v in zip(cap.r, cap.rr, cap.trtype, cap.Value):
        CAPL[lidx[(r, rr, tt)]] += v
    F0 = np.zeros((len(lines), len(H)))
    for r, rr, h, tt, v in zip(flo.r, flo.rr, flo.allh, flo.trtype, flo.Value):
        if (r, rr, tt) in lidx:
            F0[lidx[(r, rr, tt)], hidx[h]] += v
    LOSS = np.array([float(loss.get(k, loss.get((k[1], k[0], k[2]), 0.0))) for k in lines])
    # --- new wind/solar candidates: remaining supply-curve capacity of the case in this year ------------------
    rsc = _read(case, "rsc_combined.csv", inp=True)
    rsc = rsc[rsc.i.str.match(r"^(upv|wind-ons)_\d+$")]
    rc = rsc.pivot_table(index=["i", "r", "rscbin"], columns="sc_cat", values="value", aggfunc="sum")
    # eq_rsc_INVlim in the supply curve's own units (UPV: MW DC): cumulative INV_RSC (= cap_new_bin_out x ilr, which
    # ReEDS reports in AC) plus the exogenous capacity at its first-year (2010) level
    ilr = float(pd.read_csv(runs[case] / "inputs_case" / "scalars.csv", header=None, index_col=0)[1]["ilr_utility"])
    built = _read(case, "cap_new_bin_out.csv")
    built = built[(built.t <= year) & built.i.str.match(r"^(upv|wind-ons)_\d+$")]
    built["dc"] = built.Value * np.where(built.i.str.startswith("upv"), ilr, 1.0)
    built = built.groupby(["i", "r", "rscbin"]).dc.sum()
    rc["built"] = built.reindex(rc.index).fillna(0.0)
    ex = []
    for fn in ("exog_upv_rsc.csv", "exog_wind_ons_rsc.csv"):
        e = _read(case, fn, inp=True)
        e = e[e.year == e.year.min()].rename(columns={"tech": "i", "region": "r"})
        ex.append(e.groupby(["i", "r", "rscbin"]).MW.sum())
    rc["exog"] = pd.concat(ex).groupby(level=[0, 1, 2]).sum().reindex(rc.index).fillna(0.0)
    rc["rem"] = (rc["cap"] - rc["built"] - rc["exog"]).clip(lower=0)
    # site cost: ReEDS divides the UPV supply-curve cost by ilr (b_inputs.gms) -> USD per MW DC
    isupv = rc.index.get_level_values(0).str.startswith("upv")
    rc.loc[isupv, "cost"] = rc.loc[isupv, "cost"] / ilr
    # m_cf of a new build: cf_rsc x cf_adj_t of the investment vintage (ivt: new2 for 2028-2035) x avail (= 1 for
    # wind and UPV, which have no outage rates)
    cvre = _read(case, "rep/cf_vre.csv", inp=True)
    cvre = cvre[cvre.i.str.match(r"^(upv|wind-ons)_\d+$")]
    adj = _read(case, "cf_adj_t.csv")
    adj = adj[(adj.v == "new2") & (adj.t == year)].set_index("i").Value
    CF = {(i, r): np.zeros(len(H)) for i, r in set(zip(cvre.i, cvre.r))}
    for i, r, h, v in zip(cvre.i, cvre.r, cvre.h, cvre.cf):
        CF[(i, r)][hidx[h]] = v
    CFADJ = {k: float(adj.get(k[0], 1.0)) for k in CF}
    for k in CF:
        CF[k] = np.clip(CF[k] * CFADJ[k], 0, 1)
    cc = _read(case, "cost_cap.csv").set_index(["i", "t"]).Value
    fm = _read(case, "cost_cap_fin_mult_noITC.csv").set_index(["i", "r", "t"]).Value
    fmi = _read(case, "cost_cap_fin_mult.csv").set_index(["i", "r", "t"]).Value
    crf = _read(case, "crf.csv", inp=True).set_index("t").crf
    # fossil capacity of each group (all vintages), forced-outage availability, post-2027 additions (R-Avoid)
    cv = _read(case, "cap_ivrt.csv", year=year).groupby(["i", "r"]).Value.sum()
    F["cap_MW"] = [float(cv.get(k, 0.0)) for k in keys]
    cn = _read(case, "cap_new_ivrt.csv")
    cn = cn[(cn.t > 2027) & (cn.t <= year)].groupby(["i", "r"]).Value.sum()
    F["new_post2027_MW"] = [float(cn.get(k, 0.0)) for k in keys]
    # capacity-share approximation: share of the group's capacity commissioned after 2027 (model vintage labels new1/
    # new2 also cover earlier builds and there is no vintage-resolved dispatch here)
    F["post2027_cap_share"] = np.where(F.cap_MW > 0, F.new_post2027_MW / F.cap_MW.where(F.cap_MW > 0, 1), 0.0)
    # ReEDS avail(i,r,h) = round((1 - outage_forced_h(i,r,h)) * (1 - outage_scheduled_h(i,h)), 3), by zone
    fo = _read(case, "rep/outage_forced_h.csv", inp=True).set_index(["i", "r", "h"]).outage_rate
    so = _read(case, "rep/outage_scheduled_h.csv", inp=True).pivot_table(index="i", columns="h", values="outage_rate",
                                                                            aggfunc="first").reindex(columns=H)
    fo = fo.unstack("h").reindex(columns=H)
    AV = np.ones((len(keys), len(H)))
    for j, (i, r) in enumerate(keys):
        b_ = base_tech(i).lower()
        f_ = fo.loc[(b_, r)].fillna(0.0).values if (b_, r) in fo.index else np.zeros(len(H))
        s_ = so.loc[b_].fillna(0.0).values if b_ in so.index else np.zeros(len(H))
        AV[j] = np.round((1 - f_) * (1 - s_), 3)
    # winter rating (seas_cap_frac_delta): vintage ratio wintercap/cap from hintage_data (new vintages: the technology's
    # wintercap-weighted mean of the existing ones), applied with the winter-quarter weight of each slice's season
    hd = _read(case, "hintage_data.csv", inp=True)
    hd = hd[hd.yr == hd.yr.min()].rename(columns={"TECH": "i", "bin": "v"})
    hd["i"] = hd.i.str.lower()  # GAMS names are case-insensitive
    hd = hd[hd.cap > 0]
    hd["ratio"] = hd.wintercap / hd.cap
    rat_init = hd.set_index(["i", "v", "r"]).ratio
    rat_new = hd.groupby("i").apply(lambda g: np.average(g.ratio, weights=g.wintercap) if g.wintercap.sum() > 0
                                    else 1.0, include_groups=False)
    hs = _read(case, "rep/h_szn.csv", inp=True)
    hs.columns = ["h", "szn"]
    qw = _read(case, "rep/frac_h_quarter_weights.csv", inp=True)
    qw = qw[qw.quarter == "wint"].set_index("h").weight
    hs["w"] = hs.h.map(qw).fillna(0.0)
    szw = hs.groupby("szn").w.mean()
    WW = hs.set_index("h").szn.map(szw).reindex(H).fillna(0.0).values
    civ = _read(case, "cap_ivrt.csv", year=year)
    CAPW = np.zeros((len(keys), len(H)))
    for (i, r), g in civ[civ.set_index(["i", "r"]).index.isin(keys)].groupby(["i", "r"]):
        j = fidx[(i, r)]
        for v, c in zip(g.v, g.Value):
            il = i.lower()
            rt = float(rat_init.get((il, v, r), rat_new.get(il, 1.0)) if str(v).startswith("init") else rat_new.get(il, 1.0))
            # ReEDS: winter delta rounded to 3 decimals, season-weighted, then rounded again (d1_temporal_params.gms)
            CAPW[j] += c * (1 + np.round(round(rt - 1, 3) * WW, 3))
    for j in range(len(keys)):
        if CAPW[j].max() <= 0:
            CAPW[j] = F.cap_MW[j]
    AVCAP = CAPW * AV  # available MW of each group and slice (ReEDS eq_capacity_limit without geothermal terms)
    # ReEDS rounds avail to 3 decimals after the product: the ReEDS generation exceeds this reconstruction by at most
    # 0.11% in a few slices (< 0.001% of fossil energy); the limit is floored at the ReEDS generation
    over = float(((G0 - AVCAP).clip(min=0) @ hrs.values.astype(float)).sum())
    AVCAP = np.maximum(AVCAP, G0)
    out = dict(case=case, year=year, AV=AV, AVCAP=AVCAP, avcap_rounding_MWh=over, ilr=ilr, CFADJ=CFADJ, H=H, w=hrs.values.astype(float), zones=zones, F=F, G0=G0, lines=lines,
               CAPL=CAPL, F0=F0, LOSS=LOSS, rsc=rc.reset_index(), CF=CF, cost_cap=cc, fin=fm, fin_itc=fmi,
               crf=crf, gh_total=gh.groupby(["r", "allh"]).Value.sum())
    CACHE.mkdir(exist_ok=True)
    cf.write_bytes(pickle.dumps(out))
    return out
