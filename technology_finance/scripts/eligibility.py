"""Eligibility of every identified unit for each technology, with the reason, and the retrofit cost curves.

eligibility.csv: unit x technology, eligible (bool) and the rule that decides it (EPA IPM 2023 Ch. 5/6 rules).
retrofit_cost_curve.csv: for each case, pollutant and option set, every unit-option's 2035 annual cost (capital charge
14.3%, recovered over the remaining life where the unit retires within 15 years, as in the allocation, + FOM + VOM +
CO2 transport/storage + replacement energy) per tonne abated in 2035 for commissioning in 2035, sorted (marginal
abatement cost curve), with a flag for units in regions whose emissions rise in the comparison C5-C3 and C5-C4.
Size limits apply to the physical boiler (all inventory records of the same ORIS and boiler), as in options.py.
"""

import numpy as np
import pandas as pd

from model import CCR_EPA, FB, RETIRE, life_charge
from rtf import DATA, hi, save

units = pd.read_csv(DATA / "units.csv", dtype={"key": str})
O = pd.read_csv(DATA / "options.csv", dtype={"key": str})
Y = pd.read_csv(DATA / "option_year.csv", dtype={"key": str})
COAL = {"BIT", "SUB", "LIG", "RC", "WC", "SGC", "PC"}
has = set(zip(O.key, O.opt))
EIA = pd.read_csv(DATA / "eia_controls.csv", dtype={"key": str}).set_index("key")


def scrubbed(u, dsi):
    """Existing SO2 control: EIA-860 2023 Schedule 6 where the unit is linked (as options.py), else NEMS/eGRID."""
    if u.key in EIA.index and bool(EIA.eia_linked[u.key]):
        e = EIA.loc[u.key]
        return bool(e.eia_wet or e.eia_dry or e.eia_dsi), "EIA-860 2023"
    return (u.scrubber != "N" or dsi), "NEMS/eGRID"
_bl = EIA.boilers.where(EIA.eia_linked.astype(bool))
units["pg"] = [f"{int(o)}|{_bl.get(k) if pd.notna(_bl.get(k)) else 'u' + str(i)}" if pd.notna(o) else f"key{k}"
               for k, o, i in zip(units.key, units.oris, units.uid)]
PGMW = units[units.k != "gas-cc"].groupby("pg").MW.sum()
rows = []
for _, u in units.iterrows():
    coal = u.k != "gas-cc"
    conv = str(u.tier).startswith("A") and isinstance(u.fuel, str) and u.fuel not in COAL
    dsi = isinstance(u.eg_so2ctl, str) and "DSI" in u.eg_so2ctl
    scr_, src = scrubbed(u, dsi)
    e0 = float(EIA.eta0[u.key]) if (u.key in EIA.index and pd.notna(EIA.eta0[u.key])) else None
    wet = u.key in EIA.index and bool(EIA.eia_wet[u.key])
    for tech in ["Wet FGD", "Spray-dryer FGD", "Dry sorbent injection", "Wet FGD upgrade", "Wet FGD replacement", "SCR",
                 "SNCR", "SCR (gas)",
                 "CO2 capture (coal)", "CO2 capture (NGCC)"]:
        ok = (u.key, tech) in has
        if tech == "SCR (gas)":
            if coal:
                why = "not a gas unit"
            elif ok:
                why = "gas unit without SCR (eGRID 2023), measured NOx > 0.02 lb/MMBtu"
            elif u.MW < 25:
                why = "< 25 MW"
            elif isinstance(u.eg_noxctl, str) and "SCR" in u.eg_noxctl:
                why = "SCR installed (eGRID 2023)"
            else:
                why = "measured NOx <= 0.02 lb/MMBtu (SCR lower bound) or no eGRID rate"
        elif tech == "CO2 capture (NGCC)":
            why = "NGCC plant >= 100 MW (Table 6-2 range)" if ok else ("not NGCC" if coal else "plant < 100 MW")
        elif not coal:
            why = "not a coal unit"
        elif conv:
            why = f"burns {u.fuel} in eGRID 2023 (converted from coal)"
        elif PGMW.get(u.pg, u.MW) < 25:
            why = "< 25 MW boiler (IPM size limit)"
        elif tech in ("Wet FGD", "Spray-dryer FGD", "Dry sorbent injection"):
            if scr_:
                why = f"already has a scrubber or DSI ({src})"
            elif tech == "Spray-dryer FGD" and not ok:
                why = "inlet SO2 > 3 lb/MMBtu (SDA limit)"
            elif tech == "Dry sorbent injection" and not ok:
                why = ("no existing baghouse (an ESP unit needs a new fabric filter, cost not in RCA)" if u.pm != "BGH"
                       else "inlet SO2 > 2.0 lb/MMBtu (IPM DSI limit)")
            else:
                why = "unscrubbed coal unit"
        elif tech == "Wet FGD upgrade":
            if ok:
                why = "existing wet FGD, measured removal 80-98% (T1: upgrade to 98%)"
            elif not scr_:
                why = "unscrubbed: new FGD instead"
            elif not wet:
                why = "dry FGD or DSI: no public upgrade evidence"
            elif e0 is not None and e0 >= 0.98:
                why = "existing control already removes >= 98% (EIA-923 8C)"
            else:
                why = "measured removal < 80% (degraded absorber: upgrade evidence does not apply)"
        elif tech == "Wet FGD replacement":
            if ok:
                why = "scrubbed unit (extended set: new wet FGD replaces it; gain above measured EIA removal)"
            elif scr_:
                why = "existing control already removes >= 98% (EIA-923 8C)"
            else:
                why = "unscrubbed: new FGD instead"
        elif tech == "SCR":
            why = "no SCR (NEMS T_POST < 2)" if ok else "SCR installed"
        elif tech == "SNCR":
            why = "no post-combustion NOx control" if ok else "SCR or SNCR installed"
        else:
            why = "coal boiler >= 300 MW (Table 6-2 range)" if ok else "coal boiler < 300 MW"
        rows.append(dict(key=u.key, pg=u.pg, plant=u.plant, st=u.st, k=u.k, MW=u.MW, scrubber=u.scrubber,
                         nox_post=u.nox_post,
                         tier=u.tier, tech=tech, eligible=ok, reason=why))
E = pd.DataFrame(rows)
save(E, "eligibility")
print(E[E.k != "gas-cc"].groupby(["tech", "eligible"]).MW.agg(["size", "sum"]).round(0))

# ---- cost curves (2035, full operation)
y = Y[Y.t == 2035].copy()
chg = y.key.map(lambda k: life_charge(CCR_EPA, int(RETIRE[k]) - 2035) if k in RETIRE.index else CCR_EPA)
y["annual_usd"] = chg * y.cap_annual_tpc + y.fom + y.vom + y.ts + y.repl
pos = {}
for pr in ["C5", "C4", "Xdefault"]:
    f = FB[FB.pair == pr]
    for p in ["SO2", "NOX"]:
        v = (f[p] * f.w).groupby(f.st).sum()
        pos[(pr, p)] = set(v[v > 0].index)
cur, allo = [], []
for case in ["C5", "C4"]:
    for p in ["SO2", "NOX", "CO2"]:
        z = y[(y.case == case) & (y.fam == p) & (y[p] > 0)].copy()
        z["usd_per_t"] = z.annual_usd / z[p]
        z = z.sort_values("usd_per_t")
        for pr in ["C5", "C4", "Xdefault"]:
            if hi[pr] == case and p != "CO2":
                z["rising_region_" + pr] = z.st.isin(pos[(pr, p)])
        allo.append(z.assign(pollutant=p).rename(columns={p: "abated_t"}))  # every eligible option (Fig. 6b)
        z = z.loc[z.groupby("key").usd_per_t.idxmin()] if p != "CO2" else z  # cheapest option per unit
        z = z.sort_values("usd_per_t")
        z["cum_t"] = z[p].cumsum()
        z["pollutant"] = p
        for pr in ["C5", "C4", "Xdefault"]:
            if hi[pr] == case and p != "CO2":
                z["rising_region_" + pr] = z.st.isin(pos[(pr, p)])
        cur.append(z[["case", "pollutant", "key", "pg", "opt", "st", "country", "cap_MW", "G", p, "annual_usd", "usd_per_t",
                      "cum_t"] + [c for c in z.columns if c.startswith("rising_region")]].rename(columns={p: "abated_t"}))
C = pd.concat(cur)
save(C, "retrofit_cost_curve")
CA = pd.concat(allo)
save(CA[["case", "pollutant", "key", "pg", "opt", "st", "country", "cap_MW", "abated_t", "annual_usd", "usd_per_t"]
        + [c for c in CA.columns if c.startswith("rising_region")]], "retrofit_cost_options")
print(C.groupby(["case", "pollutant", "opt"]).agg(n=("key", "size"), t=("abated_t", "sum"),
                                                  med=("usd_per_t", "median")).round(0))
# project-level observations: boiler groups (NGCC capture: plants, by ORIS), cost per tonne as summed
# annual cost over summed abatement; the record-level medians above weight multi-record boilers more than once
ORI = pd.read_csv(DATA / "units.csv", dtype={"key": str}).set_index("key").oris
G_ = CA.assign(proj=np.where(CA.opt == "CO2 capture (NGCC)", "ORIS" + CA.key.map(ORI).astype(str), CA.pg.astype(str)))
G_ = G_.groupby(["case", "pollutant", "opt", "proj"] + [c for c in CA.columns if c.startswith("rising_region")],
                dropna=False)[["cap_MW", "abated_t", "annual_usd"]].sum().reset_index()
G_ = G_[G_.abated_t > 0]
G_["usd_per_t"] = G_.annual_usd / G_.abated_t
save(G_, "retrofit_cost_projects")
