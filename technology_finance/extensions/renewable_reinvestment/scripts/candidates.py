"""Catalogue of additional onshore wind and utility PV that can be added to a solved case.

For every zone and technology, the remaining supply-curve capacity of the case is taken bin by bin (ReEDS
rsc_combined capacity of each resource class x cost bin, minus everything ReEDS built there up to the last model
year, 2035, so the added capacity never uses resource that ReEDS itself develops by 2035). Bins are ranked by
levelised cost and the cheapest bins fill two tiers per zone and technology: T1 the first 1,000 MW, T2 the next
2,000 MW (only where the remaining resource is large enough).

Units: MW in the supply curve's own units (UPV: MW DC, as ReEDS invests; the site cost is divided by the inverter
loading ratio as in b_inputs.gms). Remaining resource: supply-curve capacity minus cumulative ReEDS investment (DC)
minus exogenous capacity at its first-year level (eq_rsc_INVlim), see rrd.py.
Cost (2024$), for each commissioning year 2030, 2032, 2034, 2035: overnight capital cost of the technology in that
year (ReEDS cost_cap) times the ReEDS financing multiplier WITHOUT tax credits (cost_cap_fin_mult_noITC; the fund
pays the gross cost; credits are a separate sensitivity), plus the bin's site cost (ReEDS rsc 'cost': spur line,
reinforcement, site adder) with the ReEDS resource financing multiplier of 1, annualised with the ReEDS capital
recovery factor of that year, plus fixed O&M (ATB 2024 moderate; UPV per kW AC divided by the inverter loading
ratio). The overnight cost (no financing adjustment) is
the physical investment used in the cash-flow ledger. Capacity factors: the case's representative-period profiles
times cf_adj_t of the new vintage (rrd.py), as ReEDS m_cf.
"""

import numpy as np
import pandas as pd

import rrd
from rrd import K24, _read

ORDER_YEAR, ONLINE_YEAR = 2027, 2030
YEARS_TAU = [2030, 2032, 2034, 2035]
TIERS = [(0.0, 1000.0), (1000.0, 3000.0)]
FOM_BY_YEAR = {  # USD/kW-yr (2022$), ATB 2024 moderate (inputs/plant_characteristics upv_/ons-wind_ATB_2024_moderate)
    "upv": {2030: 17.99068147, 2032: 16.79855113, 2034: 15.61253278, 2035: 15.02167633},
    "wind-ons": {2030: 29.26377, 2032: 28.86275, 2034: 28.46173, 2035: 28.26122}}
FOM_2022 = {k: v[2030] for k, v in FOM_BY_YEAR.items()}
CCR_EPA = 0.143


def fom24(year=ONLINE_YEAR):
    """Fixed O&M in 2024 USD per MW-yr of candidate capacity. ATB 2024 gives UPV fixed O&M per kW AC; candidates are
    in MW DC (as ReEDS invests), so UPV is divided by the inverter loading ratio, as plantcostprep.py does for ReEDS."""
    from rrd import to24, runs
    ilr = float(pd.read_csv(runs["C5"] / "inputs_case" / "scalars.csv", header=None, index_col=0)[1]["ilr_utility"])
    return {k: v[year] * 1000 * to24(2022) / (ilr if k == "upv" else 1.0) for k, v in FOM_BY_YEAR.items()}  # USD/MW-yr


def catalogue(case="C5", year_cost=ONLINE_YEAR, last_year=2035):
    d = rrd.load(case, last_year)
    rsc = d["rsc"].copy()
    rsc["tech"] = rsc.i.str.rsplit("_", n=1).str[0]
    cc, fin, fin_itc, crf = d["cost_cap"], d["fin"], d["fin_itc"], d["crf"]
    w = d["w"]
    fom = fom24()
    rows = []
    for (i, r), g in rsc[rsc.rem > 1.0].groupby(["i", "r"]):
        if (i, r) not in d["CF"]:
            continue
        tech = g.tech.iloc[0]
        cfa = d["CFADJ"].get((i, r), 1.0)
        energy = float(d["CF"][(i, r)] @ w)  # MWh per MW-yr (CF already includes cf_adj_t)
        if energy <= 0:
            continue
        f = float(fin.get((i, r, year_cost), np.nan))
        fi = float(fin_itc.get((i, r, year_cost), np.nan))
        if np.isnan(f):
            continue
        base = float(cc.get((i, year_cost), np.nan))
        for _, b in g.iterrows():
            capex = (base * f + b["cost"]) * K24  # USD/MW incl. financing (site cost multiplier 1), no tax credit
            capex_itc = (base * fi + b["cost"]) * K24
            ann = capex * float(crf.get(year_cost, crf.iloc[-1])) + fom[tech]
            rec = dict(i=i, r=r, tech=tech, rscbin=b.rscbin, rem_MW=b.rem, cf=energy / 8760, cf_adj=cfa,
                       overnight_usd_MW=(base + b["cost"]) * K24, site_usd_MW=b["cost"] * K24,
                       capex_usd_MW=capex, capex_itc_usd_MW=capex_itc, fin_mult=f, fin_mult_itc=fi,
                       crf=float(crf.get(year_cost)), fom_usd_MW_yr=fom[tech], ann_usd_MW_yr=ann,
                       ann_epa_usd_MW_yr=(base + b["cost"]) * K24 * CCR_EPA + fom[tech],
                       lcoe_usd_MWh=ann / energy)
            for t in YEARS_TAU:  # commissioning-year costs and financing
                bt = float(cc.get((i, t), base))
                ft = float(fin.get((i, r, t), f))
                fit = float(fin_itc.get((i, r, t), fi))
                ct = float(crf.get(t, crf.iloc[-1]))
                rec[f"overnight_{t}"] = (bt + b["cost"]) * K24
                rec[f"capex_{t}"] = (bt * ft + b["cost"]) * K24
                rec[f"capex_itc_{t}"] = (bt * fit + b["cost"]) * K24
                rec[f"crf_{t}"] = ct
                rec[f"fom_{t}"] = fom24(t)[tech]
                rec[f"ann_{t}"] = rec[f"capex_{t}"] * ct + rec[f"fom_{t}"]  # commissioning-year annual cost
            rows.append(rec)
    bins = pd.DataFrame(rows)
    # tiers: cheapest bins (any class) of each zone x technology
    tiers = []
    for (tech, r), g in bins.sort_values("lcoe_usd_MWh").groupby(["tech", "r"]):
        cum = g.rem_MW.cumsum() - g.rem_MW
        for t_, (lo, hi) in enumerate(TIERS, 1):
            take = (np.minimum(cum + g.rem_MW, hi) - np.maximum(cum, lo)).clip(lower=0)
            if take.sum() < hi - lo - 1e-6:
                continue
            sel = g[take > 0]
            ww = take[take > 0]
            row = dict(cand=f"{tech}|{r}|T{t_}", tech=tech, r=r, st=rrd.state_of(r), tier=t_, MW=hi - lo,
                       classes=";".join(sorted(set(sel.i))), bins=";".join(sel.rscbin))
            for c in ("cf", "crf", "overnight_usd_MW", "site_usd_MW", "capex_usd_MW", "capex_itc_usd_MW", "fom_usd_MW_yr",
                      "ann_usd_MW_yr", "ann_epa_usd_MW_yr", "lcoe_usd_MWh") + tuple(
                    f"{a}_{t}" for t in YEARS_TAU for a in ("overnight", "capex", "capex_itc", "crf", "fom", "ann")):
                row[c] = float(np.average(sel[c], weights=ww))
            # profile: capacity-weighted mix of the classes used
            row["mix"] = {i_: float(ww[sel.i == i_].sum() / ww.sum()) for i_ in set(sel.i)}
            tiers.append(row)
    return bins, pd.DataFrame(tiers)


if __name__ == "__main__":
    b, t = catalogue()
    rrd.DATA.mkdir(exist_ok=True)
    t.drop(columns="mix").to_csv(rrd.DATA / "re_candidates.csv", index=False, float_format="%.6g")
    t[["cand", "mix"]].assign(mix=t.mix.map(lambda m: ";".join(f"{k}:{v:.4f}" for k, v in m.items()))).to_csv(
        rrd.DATA / "re_candidate_mix.csv", index=False)
    print(len(b), "bins;", len(t), "tiers")
    print(t.groupby(["tech", "tier"]).lcoe_usd_MWh.describe())
