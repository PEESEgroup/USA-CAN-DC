"""Unit-resolved fleet: match ReEDS existing units to eGRID 2023 measurements and attribute each case's modelled
coal and NGCC generation and emissions (by zone, technology class and solve year) to identified units.

Outputs
  data/units.csv        one row per identified unit: controls (NEMS unitdata fields derived from EIA-860, cross-checked
                        with eGRID), observed 2023 rates, coal rank, match tier
  data/unit_year.csv    case x unit x year: surviving capacity, generation, attributed SO2/NOx/CO2 (uniform model rate
                        and eGRID-weighted), plus unidentified residual rows per zone/class
  data/fleet_check.csv  attributed + residual equals the model totals (zone x class x year x case)
"""

from eialink import boilers
from rtf import CASES, SRC, h, np, pd, raw, save, years

CLASSES = ["coaloldscr", "coalolduns", "coal-new", "gas-cc"]
RANK = {"BIT": "Bituminous", "SUB": "PRB", "LIG": "Lignite", "RC": "Bituminous", "WC": "Bituminous",
        "SGC": "Bituminous", "PC": "Bituminous"}

# ---------------------------------------------------------------- identified units (existing fleet, NEMS unitdata)
u = raw("C3", "unitdata", True)
u["k"] = u.tech.str.lower()
u = u[u.k.isin(CLASSES) & ~u.status.astype(str).str.contains("Retired")].copy()
rb = raw("C3", "r_ba", True).set_index("ba").r
u["r"] = u.reeds_ba.map(rb)
u = u[u.r.notna() & (u.RetireYear > 2029)].copy()
u["st"] = u.r.map(h.st)
u["oris"] = u.T_PID.astype("Int64")
u["uid"] = u.T_UID.astype(str).str.strip()
u["MW"] = u.summer_power_capacity_MW
u["scrubber"] = u.TSCBT.astype(str).str.strip().replace({"nan": "N"})  # W wet, D dry, N none (NEMS/EIA-860)
u["nox_post"] = u.T_POST.fillna(0).astype(int)  # 0 none, 1 SNCR, >=2 SCR (verified on known plants)
u["pm"] = u.TPART.astype(str).str.strip().map({"E": "ESP", "B": "BGH"}).fillna("none")
u["key"] = u.index.astype(str)

# ---------------------------------------------------------------- eGRID 2023 unit file (measured emissions, controls)
eg = pd.read_excel(SRC / "egrid2023_data_rev2.xlsx", sheet_name="UNT23", header=1)
eg["uid"] = eg.UNITID.astype(str).str.strip()
eg = eg[eg.HTIAN.fillna(0) > 0].copy()
for p, c in [("so2", "SO2AN"), ("nox", "NOXAN"), ("co2", "CO2AN")]:
    eg[p] = eg[c].fillna(0) * 2000 / eg.HTIAN  # lb/MMBtu (short tons in eGRID)
eg["is_coal"] = eg.FUELU1.isin(list(RANK))
unit_eg = eg.drop_duplicates(["ORISPL", "uid"]).set_index(["ORISPL", "uid"]).sort_index()
plant_eg = eg[eg.is_coal].groupby("ORISPL").apply(
    lambda g: pd.Series({p: np.average(g[p], weights=g.HTIAN) for p in ["so2", "nox", "co2"]}
                        | {"FUELU1": g.FUELU1.mode().iat[0], "SO2CTLDV": g.SO2CTLDV.dropna().astype(str).str.cat(sep=";"),
                           "NOXCTLDV": g.NOXCTLDV.dropna().astype(str).str.cat(sep=";")}), include_groups=False)
rows = []
for i, x in u.iterrows():
    k = (x.oris, x.uid)
    bl, how = boilers(x.oris, x.uid)
    via = [(x.oris, b_) for b_ in bl if (x.oris, b_) in unit_eg.index] if how and how != "boiler id" else []
    if k in unit_eg.index:
        e = unit_eg.loc[[k]].iloc[0]
        tier = "A: unit matched to eGRID"
    elif via:  # NEMS id is the EIA generator id: heat-input-weighted eGRID rates of its boilers
        g = unit_eg.loc[via]
        w = g.HTIAN.clip(lower=1e-9)
        e = pd.Series({p: np.average(g[p], weights=w) for p in ["so2", "nox", "co2"]}
                      | {"FUELU1": g.FUELU1.mode().iat[0], "SO2CTLDV": g.SO2CTLDV.dropna().astype(str).str.cat(sep=";"),
                         "NOXCTLDV": g.NOXCTLDV.dropna().astype(str).str.cat(sep=";")})
        tier = "A: unit matched to eGRID via EIA-860 boiler-generator link"
    elif x.k != "gas-cc" and x.oris in plant_eg.index:
        e = plant_eg.loc[x.oris]
        tier = "B: plant-level eGRID rates"
    else:
        e, tier = None, "C: class rate (no eGRID match)"
    rows.append(dict(key=x.key, tier=tier, eg_so2=None if e is None else e.so2, eg_nox=None if e is None else e.nox,
                     eg_co2=None if e is None else e.co2, fuel=None if e is None else e.FUELU1,
                     eg_so2ctl=None if e is None else e.SO2CTLDV, eg_noxctl=None if e is None else e.NOXCTLDV))
m = pd.DataFrame(rows).set_index("key")
u = u.join(m, on="key")
u["rank"] = u.fuel.map(RANK).fillna(u.TSTATE.map(lambda s: "PRB" if s in {"WY", "MT", "SD"} else
                                                 ("Lignite" if s in {"ND"} else "Bituminous")))
# gas units: CO2 weight by heat rate only
u.loc[u.k == "gas-cc", "rank"] = "Gas"
# cross-check: eGRID control text vs NEMS scrubber flag (coal units with a unit-level match)
cc = u[(u.k != "gas-cc") & u.tier.str.startswith("A")].copy()
# eGRID SO2 device codes: WL/WLS wet lime(stone), DL dry lime, FBL fluidized-bed limestone, DSI sorbent injection
cc["eg_scrubbed"] = cc.eg_so2ctl.fillna("").str.contains(r"\bWLS?\b|\bDL\b|\bFBL\b|\bDSI\b", regex=True)
cc["nems_scrubbed"] = cc.scrubber.isin(["W", "D"])
cc["eg_scr"] = cc.eg_noxctl.fillna("").str.contains(r"\bSCR\b", regex=True)
agree = pd.DataFrame({
    "check": ["scrubber flag NEMS vs eGRID", "SCR flag NEMS (T_POST>=2) vs eGRID"],
    "units": [len(cc), len(cc)],
    "agree": [(cc.eg_scrubbed == cc.nems_scrubbed).sum(), (cc.eg_scr == (cc.nox_post >= 2)).sum()],
    "MW_agree_share": [cc.MW[cc.eg_scrubbed == cc.nems_scrubbed].sum() / cc.MW.sum(),
                       cc.MW[cc.eg_scr == (cc.nox_post >= 2)].sum() / cc.MW.sum()]})
save(agree, "control_crosscheck")
keep = ["key", "k", "r", "st", "T_PNM", "TSTATE", "oris", "uid", "MW", "StartYear", "RetireYear", "HeatRate",
        "scrubber", "nox_post", "pm", "rank", "fuel", "tier", "eg_so2", "eg_nox", "eg_co2", "eg_so2ctl", "eg_noxctl",
        "TSCBCST", "TSCR_O", "TSNCR_O", "T_DSIOV", "T_CCSROV", "T_CCSHR"]
save(u[keep].rename(columns={"T_PNM": "plant", "TSTATE": "state", "TSCBCST": "nems_fgd_usd_kw",
                             "TSCR_O": "nems_scr_usd_kw", "TSNCR_O": "nems_sncr_usd_kw", "T_DSIOV": "nems_dsi_usd_kw",
                             "T_CCSROV": "nems_ccs_usd_kw", "T_CCSHR": "nems_ccs_heatrate"}), "units")

# ---------------------------------------------------------------- attribute modelled totals to units
def cls(i):
    return i.str.split("_").str[0].str.lower()


out, chk = [], []
for c in CASES:
    g = raw(c, "gen_ivrt").query("t in @years")
    g["k"] = cls(g.i)
    g = g[g.k.isin(CLASSES)].groupby(["r", "k", "t"]).Value.sum()
    cap = raw(c, "cap_ivrt").query("t in @years")
    cap["k"] = cls(cap.i)
    cap = cap[cap.k.isin(CLASSES)].groupby(["r", "k", "t"]).Value.sum()
    e = raw(c, "emit_irt").query("etype == 'process' and t in @years and eall in ['SO2', 'NOX', 'CO2']")
    e["k"] = cls(e.i)
    e = e[e.k.isin(CLASSES)].pivot_table(index=["r", "k", "t"], columns="eall", values="Value", aggfunc="sum")
    tot = pd.concat([g.rename("G"), cap.rename("C"), e], axis=1).fillna(0)
    for (r, k, t), z in tot.iterrows():
        al = u[(u.r == r) & (u.k == k) & (u.StartYear <= t) & (u.RetireYear > t)]
        smw = al.MW.sum()
        s = min(1.0, z.C / smw) if smw > 0 else 0.0
        capu = al.MW * s
        Gu = z.G * capu / z.C if z.C > 0 else capu * 0
        ident = Gu.sum() / z.G if z.G > 0 else 0.0
        hi_ = Gu * al.HeatRate / 1e3  # MMBtu
        res = {}
        for p, col in [("SO2", "eg_so2"), ("NOX", "eg_nox"), ("CO2", "eg_co2")]:
            Eid = z.get(p, 0.0) * ident
            uni = Eid * Gu / Gu.sum() if Gu.sum() > 0 else Gu * 0
            if k == "gas-cc" or p == "CO2":
                wgt = hi_
            else:  # observed relative intensity; units without a match take the zone-class median observed rate
                rate = al[col].astype(float)
                rate = rate.fillna(rate.median() if rate.notna().any() else 1.0).clip(lower=1e-3)
                wgt = hi_ * rate
            egw = Eid * wgt / wgt.sum() if wgt.sum() > 0 else uni
            res[p] = (uni, egw, z.get(p, 0.0) - Eid)
        df = pd.DataFrame({"case": c, "r": r, "k": k, "t": t, "key": al.key, "surv": s, "cap": capu, "G": Gu,
                           "HI": hi_})
        for p, (uni, egw, _) in res.items():
            df[p + "_uni"], df[p + "_eg"] = uni.values, egw.values
        out.append(df)
        resid = {"case": c, "r": r, "k": k, "t": t, "key": "unidentified", "surv": np.nan,
                 "cap": max(z.C - capu.sum(), 0), "G": z.G - Gu.sum(), "HI": np.nan}
        for p, (_, _, rr_) in res.items():
            resid[p + "_uni"] = resid[p + "_eg"] = rr_
        out.append(pd.DataFrame([resid]))
        chk.append(dict(case=c, r=r, k=k, t=t, G=z.G, C=z.C, **{p: z.get(p, 0.0) for p in ["SO2", "NOX", "CO2"]}))
uy = pd.concat(out, ignore_index=True)
uy["st"] = uy.r.map(h.st)
uy["country"] = uy.r.map(h.country)
save(uy, "unit_year")
ch = pd.DataFrame(chk).set_index(["case", "r", "k", "t"])
s = uy.groupby(["case", "r", "k", "t"])[["G", "SO2_uni", "SO2_eg", "NOX_uni", "NOX_eg", "CO2_uni", "CO2_eg"]].sum()
dev = pd.DataFrame({"G": s.G - ch.G, "SO2_uni": s.SO2_uni - ch.SO2, "SO2_eg": s.SO2_eg - ch.SO2,
                    "NOX_eg": s.NOX_eg - ch.NOX, "CO2_eg": s.CO2_eg - ch.CO2}).abs().max()
print("max abs closure error", dev.to_dict())
assert (dev < 1e-3).all()
save(ch.reset_index(), "fleet_totals")
idf = uy[uy.key != "unidentified"].groupby(["case", "t", "k"])[["G", "SO2_eg"]].sum() / \
    uy.groupby(["case", "t", "k"])[["G", "SO2_eg"]].sum()
print(idf.xs("C5").round(3))
print(u.tier.value_counts(), agree)
