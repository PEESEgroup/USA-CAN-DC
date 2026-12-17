"""C5 2035 pilot of additional wind and solar, then the capacity-deferral (R-Avoid) test.

Site: Kansas (KS), the state with the largest SO2 increase of C5 against C3 (funding_base.csv), and its cheapest
remaining wind and PV bins. Increments 100 MW to 5,000 MW. For each: energy available/used/curtailed, fossil output
displaced by group and vintage, tonnes removed in KS and elsewhere, fuel+VOM and carbon-cost savings, gross cost
(ReEDS financing, no tax credit) and the net resource cost (gross minus fuel+VOM saving; carbon payments are
transfers and are excluded), USD/t. Redispatch modes: least-cost (central), health-directed, least-cost with the
ReEDS minimum loading within a day. Sensitivities at 1,000 MW: CF -10%, fuel price +-20%.
R-Avoid: firm capacity of the added wind/solar = ReEDS 2035 capacity credit of the new vintage x MW, by season,
in the same zone; deferrable = min(post-2027 fossil additions of the zone, firm capacity in the tighter season).
Energy test: the zone's gas groups with post-2027 additions are capped at (capacity - deferred) x availability in
every slice, other fossil output may rise to its available capacity; feasibility, extra emissions and the avoided
annualised capital and fixed cost of the deferred gas capacity are reported. This is a capacity-credit proxy, not a
PRAS reliability assessment.
"""

import numpy as np
import pandas as pd

import rrd
import redispatch as rd
from candidates import catalogue, CCR_EPA
from rrd import K24, _read

CASE, YEAR, SITE = "C5", 2035, "KS"
SIZES = [100, 250, 500, 1000, 2000, 3000, 5000]


def site_mix(bins, tech, r, mw):
    g = bins[(bins.tech == tech) & (bins.r == r)].sort_values("lcoe_usd_MWh")
    cum = g.rem_MW.cumsum() - g.rem_MW
    take = (np.minimum(cum + g.rem_MW, mw) - cum).clip(lower=0)
    sel, ww = g[take > 0], take[take > 0]
    X = {}
    for i_, v in zip(sel.i, ww):
        X[(i_, r)] = X.get((i_, r), 0.0) + float(v)
    cost = {c: float(np.average(sel[c], weights=ww)) for c in ("ann_usd_MW_yr", "ann_epa_usd_MW_yr", "capex_usd_MW",
                                                                "lcoe_usd_MWh", "cf")}
    return X, cost


def row(o, x, mw, cost, extra):
    det = x["det"]
    ks = det[det.st == SITE]
    gross = cost["ann_usd_MW_yr"] * mw
    net = gross - o["fuel_vom_saving_usd"]
    r = dict(MW=mw, **extra, avail_MWh=o["avail_MWh"], used_MWh=o["used_MWh"], curtailed_MWh=o["curtailed_MWh"],
             curtail_share=o["curtailed_MWh"] / o["avail_MWh"], fossil_reduced_MWh=o["fossil_reduced_MWh"],
             loss_change_MWh=o["loss_change_MWh"],
             coal_MWh=o["coal_reduced_MWh"], gasCC_MWh=o["gas-CC_reduced_MWh"], gasCT_MWh=o["gas-CT_reduced_MWh"],
             ogs_MWh=o["o-g-s_reduced_MWh"], post2027_capshare_MWh=o["post2027_capshare_reduced_MWh"],
             SO2_t=o["SO2_reduced_t"], NOX_t=o["NOX_reduced_t"], CO2_t=o["CO2_reduced_t"],
             SO2_KS_t=float(ks.SO2_reduced_t.sum()), NOX_KS_t=float(ks.NOX_reduced_t.sum()),
             coal_KS_MWh=float(ks[ks.group == "coal"].reduced_MWh.sum()),
             fuel_vom_saving_usd=o["fuel_vom_saving_usd"], carbon_cost_saving_usd=o["carbon_cost_saving_usd"],
             gross_usd_yr=gross, gross_epa_usd_yr=cost["ann_epa_usd_MW_yr"] * mw, net_resource_usd_yr=net,
             capex_usd=cost["capex_usd_MW"] * mw, lcoe_usd_MWh=cost["lcoe_usd_MWh"])
    r["gross_usd_per_t_SO2"] = gross / r["SO2_t"] if r["SO2_t"] > 0 else np.nan
    r["gross_usd_per_t_CO2"] = gross / r["CO2_t"] if r["CO2_t"] > 0 else np.nan
    r["net_usd_per_t_CO2"] = net / r["CO2_t"] if r["CO2_t"] > 0 else np.nan
    r["coal_share_of_displaced"] = r["coal_MWh"] / r["fossil_reduced_MWh"] if r["fossil_reduced_MWh"] else np.nan
    return r


def ravoid(a, bins, tech, mw, X, SITE=SITE):
    """Deferral of post-2027 gas capacity of one family (Gas-CC or Gas-CT, each priced as itself) by the firm capacity
    of the added wind/solar. Matched pair of solves with identical constraints: (0) the added capacity with no
    deferral, (1) the same with the deferred MW removed from the zone's groups of that family (their output capped at
    the reduced available capacity, which also bounds any increase); other fossil output may rise at its marginal
    cost plus a penalty. The deferral effect is (1) - (0)."""
    cc = _read(CASE, "cc_all_out.csv", year=YEAR)
    cc = cc[cc.v == "new2"].groupby(["i", "r", "ccseason"]).Value.mean()
    firm = {s: sum(float(cc.get((i, r, s), 0.0)) * v for (i, r), v in X.items()) for s in ("hot", "cold")}
    F = a["F"]
    gas = _read(CASE, "cost_cap.csv").set_index(["i", "t"]).Value
    fin = _read(CASE, "cost_cap_fin_mult_noITC.csv").set_index(["i", "r", "t"]).Value
    crf = float(_read(CASE, "crf.csv", inp=True).set_index("t").crf.get(YEAR))  # 2035 operation: 2035 costs
    o0, _ = rd.solve(a, X, allow_up=True)  # matched control: same formulation, nothing deferred
    res = []
    for fam, it in (("gas-CC", "Gas-CC"), ("gas-CT", "Gas-CT")):
        zone = F[(F.r == SITE) & (F.group == fam)]
        new = float(zone.new_post2027_MW.sum())
        defer = min(new, min(firm.values()))
        out = dict(zone=SITE, tech=tech, MW=mw, family=it, firm_hot_MW=firm["hot"], firm_cold_MW=firm["cold"],
                   new_post2027_MW=new, deferrable_MW=defer)
        if defer <= 1e-6:
            out.update(feasible=np.nan, note="no post-2027 additions of this family or no firm capacity")
            res.append(out)
            continue
        cs = np.ones(len(F))
        dmin = np.zeros_like(a["G0"])
        for j in zone.index:  # deferred MW shared over the family's groups in proportion to their post-2027 additions
            sh = F.new_post2027_MW[j] / new
            cs[j] = max(F.cap_MW[j] - defer * sh, 0.0) / F.cap_MW[j]
            dmin[j] = np.clip(a["G0"][j] - a["AVCAP"][j] * cs[j], 0, None)
        o, x = rd.solve(a, X, dmin=dmin, allow_up=True, capscale=cs)
        capex = float(gas.get((it, YEAR), np.nan)) * K24 * float(fin.get((it, SITE, YEAR), 1.0))
        fom = {"Gas-CC": 27.6, "Gas-CT": 22.9}[it] * 1000 * rd_to24()  # ATB 2024 moderate, 2022$/kW-yr (approx.)
        ok = o["status"] == 0 and o0["status"] == 0
        out.update(feasible=o["status"] == 0, avoided_capex_usd=capex * defer, avoided_ann_usd_yr=(capex * crf + fom) * defer,
                   CO2_change_t=(o0["CO2_reduced_t"] - o["CO2_reduced_t"]) if ok else np.nan,
                   SO2_change_t=(o0["SO2_reduced_t"] - o["SO2_reduced_t"]) if ok else np.nan,
                   NOX_change_t=(o0["NOX_reduced_t"] - o["NOX_reduced_t"]) if ok else np.nan,
                   opcost_change_usd=((o0["fuel_vom_saving_usd"] + o0["carbon_cost_saving_usd"])
                                      - (o["fuel_vom_saving_usd"] + o["carbon_cost_saving_usd"])) if ok else np.nan)
        out["net_saving_usd_yr"] = out["avoided_ann_usd_yr"] - out["opcost_change_usd"] if ok else np.nan
        res.append(out)
    return res


def rd_to24():
    from rrd import to24
    return to24(2022)


def main():
    d = rrd.load(CASE, YEAR, refresh=True)
    bins, _ = catalogue(CASE, year_cost=YEAR)  # costs of plants commissioned in the pilot year
    md = pd.read_csv(rrd.R.parents[1] / "data/marginal_damages.csv")
    md = md[md.case == CASE].set_index(["st", "pollutant"]).ACS
    anchors = {}
    for mode, ml in (("econ", False), ("health", False), ("econ", True)):
        anchors[(mode, ml)], dev = rd.anchor(d, mode=mode, md=md, minload=ml)
        pd.DataFrame([dev]).to_csv(rrd.DATA / f"pilot_anchor_{mode}{'_minload' if ml else ''}.csv", index=False)
    rows, rav = [], []
    for tech in ("wind-ons", "upv"):
        for mw in SIZES:
            X, cost = site_mix(bins, tech, SITE, mw)
            for (mode, ml), a in anchors.items():
                o, x = rd.solve(a, X, mode=mode, md=md, minload=ml)
                assert o["status"] == 0, o
                rows.append(row(o, x, mw, cost, dict(tech=tech, mode=mode, minload=ml, sens="central")))
            if mw == 1000:
                a = anchors[("econ", False)]
                for sens, kw in (("cf-10%", dict(cf_scale=0.9)), ("fuel-20%", dict(fuel_scale=0.8)),
                                 ("fuel+20%", dict(fuel_scale=1.2))):
                    o, x = rd.solve(a, X, **kw)
                    rows.append(row(o, x, mw, cost, dict(tech=tech, mode="econ", minload=False, sens=sens)))
            if mw in (1000, 3000, 5000):
                rav += ravoid(anchors[("econ", False)], bins, tech, mw, X)
    # R-Avoid in the zones with the largest post-2027 gas additions (the deferral candidates), 1 and 3 GW of the
    # zone's cheapest wind, then PV
    a0 = anchors[("econ", False)]
    F = a0["F"]
    z = F[F.group.isin(["gas-CC", "gas-CT"])].groupby("r").new_post2027_MW.sum().sort_values(ascending=False)
    for zone in z.index[:6]:
        for tech in ("wind-ons", "upv"):
            if not ((bins.tech == tech) & (bins.r == zone)).any():
                continue
            for mw in (1000, 3000):
                Xz, _ = site_mix(bins, tech, zone, mw)
                rav += ravoid(a0, bins, tech, mw, Xz, SITE=zone)
    P = pd.DataFrame(rows)
    P.to_csv(rrd.DATA / "pilot_C5_2035_KS.csv", index=False, float_format="%.6g")
    pd.DataFrame(rav).to_csv(rrd.DATA / "pilot_ravoid_C5_2035_KS.csv", index=False, float_format="%.6g")
    print(P[(P.sens == "central") & (P["mode"] == "econ") & ~P.minload][
        ["tech", "MW", "curtail_share", "coal_share_of_displaced", "SO2_t", "SO2_KS_t", "CO2_t", "gross_usd_per_t_SO2",
         "gross_usd_per_t_CO2", "net_usd_per_t_CO2"]].round(3).to_string())
    print(pd.DataFrame(rav).round(1).to_string())


if __name__ == "__main__":
    main()
