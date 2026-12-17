"""EIA-860 (2023) Schedule 6 and EIA-923 (2023) Schedule 8C: installed controls and measured SO2 removal of each unit.

Links each identified unit (ORIS plant code + eGRID unit id = EIA boiler id) to its SO2, NOx and particulate controls
through the EIA-860 boiler associations (6_1), reads control type, status and in-service year (6_1 'Emissions Control
Equipment'), the FGD design removal efficiency, bypass and share of flue gas treated (6_2 'FGD'), and the SO2 removal
efficiency at the annual operating factor, the tested removal at 100% load, hours in service, sorbent and electricity
use (923 8C). Writes data/eia_controls.csv (one row per unit) and data/eia_crosscheck.csv (EIA vs NEMS vs eGRID).

The archives (sources/eia8602023.zip, sources/f923_2023.zip; URLs in sources/urls.txt) are read
directly from the zip files.
"""
import io
import zipfile

import numpy as np
import pandas as pd

from eialink import boilers
from rtf import DATA, SRC, save

WET = {"SP", "TR", "VE", "JB", "PA", "MA"}
DRY = {"SD", "CD"}
BAG = {"BP", "BR", "BS"}
ESP = {"EK", "EW", "EH", "EC"}
LIVE = {"OP", "SB", "OS"}  # operating, standby, out of service (temporarily)


def xl(zipname, member, sheet, header):
    with zipfile.ZipFile(SRC / zipname) as z:
        return pd.read_excel(io.BytesIO(z.read(member)), sheet_name=sheet, header=header)


def sid(s):
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


Z860, Z923 = "eia8602023.zip", "f923_2023.zip"
assoc = {k: xl(Z860, "6_1_EnviroAssoc_Y2023.xlsx", s, 1) for k, s in
         [("so2", "Boiler SO2"), ("nox", "Boiler NOx"), ("pm", "Boiler Particulate Matter")]}
eq = xl(Z860, "6_1_EnviroAssoc_Y2023.xlsx", "Emissions Control Equipment", 1)
fgd = xl(Z860, "6_2_EnviroEquip_Y2023.xlsx", "FGD", 1)
c8 = xl(Z923, "EIA923_Schedule_8_Annual_Envir_Infor_2023_Final.xlsx", "8C Air Emissions Control Info", 4)
c8.columns = [" ".join(str(c).split()) for c in c8.columns]

eq["plant"] = eq["Plant Code"].astype("Int64")
idcol = {"so2": "SO2 Control ID", "nox": "NOx Control ID", "pm": "Particulate Matter Control ID"}
for k, a in assoc.items():
    a["plant"] = a["Plant Code"].astype("Int64")
    a["boiler"] = sid(a["Boiler ID"])
    col = [c for c in a.columns if "Control" in c and "ID" in c][0]
    a["cid"] = sid(a[col])
    e = eq[eq[idcol[k]].astype(str).str.strip().ne("")].copy()
    e["cid"] = sid(e[idcol[k]])
    e = e[["plant", "cid", "Equipment Type", "Status", "Inservice Year"]].drop_duplicates(["plant", "cid", "Equipment Type"])
    assoc[k] = a[["plant", "boiler", "cid"]].merge(e, on=["plant", "cid"], how="left")

fgd["plant"] = fgd["Plant Code"].astype("Int64")
fgd["cid"] = sid(fgd["SO2 Control ID"])
fgd = fgd.rename(columns={"Removal Efficiency of Sulfur": "design_eff", "Flue Gas Bypass FGD?": "bypass",
                          "Flue Gas Entering FGD (Percent of Total)": "gas_share"})
for c in ["design_eff", "gas_share"]:
    fgd[c] = pd.to_numeric(fgd[c], errors="coerce")
fgd = fgd[["plant", "cid", "design_eff", "bypass", "gas_share"]].drop_duplicates(["plant", "cid"])

c8["plant"] = c8["Plant ID"].astype("Int64")
num = {"SO2 Removal Efficiency Rate at Annual Operating Factor": "actual_eff",
       "SO2 Tested Efficiency Removal at 100% Load": "tested_eff", "Hours in Service": "fgd_hours",
       "FGD Sorbent Quantity (thousand tons)": "sorbent_kt", "FGD Electricity Consumption (Megawatthours)": "fgd_MWh",
       "NOX Emission Rate Entire Year (lbs/MMBtu)": "nox_rate_923"}
for c, n in num.items():
    c8[n] = pd.to_numeric(c8[c], errors="coerce")
for n in ["actual_eff", "tested_eff"]:
    c8.loc[c8[n] > 1.0, n] /= 100  # some respondents report percent
s8 = c8[c8["SO2 Control ID"].astype(str).str.strip().ne("")].copy()
s8["cid"] = sid(s8["SO2 Control ID"])
s8 = s8.groupby(["plant", "cid"])[["actual_eff", "tested_eff", "fgd_hours", "sorbent_kt", "fgd_MWh"]].max().reset_index()

units = pd.read_csv(DATA / "units.csv", dtype={"key": str, "uid": str})
units["oris"] = units.oris.astype("Int64")
coal = units[units.k != "gas-cc"]
rows = []
for _, u in coal.iterrows():
    bl, how = boilers(u.oris, u.uid)
    r = dict(key=u.key, oris=u.oris, uid=u.uid, boilers=";".join(bl), link=how)
    a = assoc["so2"][(assoc["so2"].plant == u.oris) & (assoc["so2"].boiler.isin(bl))]
    a = a[a.Status.isin(LIVE)]
    types = set(a["Equipment Type"].dropna())
    r["eia_linked"] = bool(bl)
    r["eia_wet"], r["eia_dry"], r["eia_dsi"] = bool(types & WET), bool(types & DRY), "DSI" in types
    r["eia_so2_types"] = ";".join(sorted(types))
    sc = a[a["Equipment Type"].isin(WET | DRY)]
    if not len(sc):  # DSI-only units: measured removal of the DSI system
        sc = a[a["Equipment Type"].eq("DSI")]
    if len(sc):
        r["fgd_inservice"] = pd.to_numeric(sc["Inservice Year"], errors="coerce").min()
        f = fgd.merge(sc[["plant", "cid"]], on=["plant", "cid"])
        if len(f):
            r["design_eff"] = f.design_eff.mean()
            r["bypass"] = "Y" if (f.bypass.astype(str).str.upper() == "Y").any() else "N"
            r["gas_share"] = f.gas_share.min()
        s = s8.merge(sc[["plant", "cid"]], on=["plant", "cid"])
        if len(s):
            for c in ["actual_eff", "tested_eff"]:
                v = s[c][(s[c] > 0) & (s[c] <= 1)]
                r[c] = v.mean() if len(v) else np.nan
            r["fgd_hours"] = s.fgd_hours.max()
            r["sorbent_kt"], r["fgd_MWh"] = s.sorbent_kt.sum(), s.fgd_MWh.sum()
    n = assoc["nox"][(assoc["nox"].plant == u.oris) & (assoc["nox"].boiler.isin(bl))]
    n = n[n.Status.isin(LIVE)]
    nt = set(n["Equipment Type"].dropna())
    r["eia_scr"], r["eia_sncr"] = bool({"SR", "SR-2"} & nt), "SN" in nt
    p = assoc["pm"][(assoc["pm"].plant == u.oris) & (assoc["pm"].boiler.isin(bl))]
    pt = set(p[p.Status.isin(LIVE)]["Equipment Type"].dropna())
    r["eia_pm"] = "BGH" if pt & BAG else ("ESP" if pt & ESP else ("none" if pt or r["eia_linked"] else None))
    rows.append(r)
E = pd.DataFrame(rows)
# measured removal used for the scrubber-replacement option: annual operating factor, else tested, else design
E["eta0"] = E.actual_eff.fillna(E.tested_eff).fillna(E.design_eff)
E["eta0_source"] = np.select([E.actual_eff.notna(), E.tested_eff.notna(), E.design_eff.notna()],
                             ["EIA-923 8C annual operating factor", "EIA-923 8C tested at 100% load",
                              "EIA-860 6_2 design"], None)
save(E, "eia_controls")

# cross-check of control flags among EIA-860 (2023), NEMS unitdata (ReEDS) and eGRID 2023, linked coal units
X = E[E.eia_linked].merge(units[["key", "MW", "scrubber", "nox_post", "pm", "eg_so2ctl", "eg_noxctl", "tier", "fuel"]],
                          on="key")
X["eia_scrub"] = X.eia_wet | X.eia_dry | X.eia_dsi
X["nems_scrub"] = X.scrubber != "N"
X["eg_scrub"] = X.eg_so2ctl.fillna("").str.contains(r"\bWLS?\b|\bDL\b|\bFBL\b|\bDSI\b", regex=True)
X["eg_scr"] = X.eg_noxctl.fillna("").str.contains(r"\bSCR\b", regex=True)
X["nems_scr"] = X.nox_post >= 2
X["nems_sncr"] = X.nox_post == 1
out = []
for name, a, b in [("scrubber or DSI: EIA-860 vs NEMS", "eia_scrub", "nems_scrub"),
                   ("scrubber or DSI: EIA-860 vs eGRID", "eia_scrub", "eg_scrub"),
                   ("SCR: EIA-860 vs NEMS", "eia_scr", "nems_scr"), ("SCR: EIA-860 vs eGRID", "eia_scr", "eg_scr"),
                   ("SNCR: EIA-860 vs NEMS", "eia_sncr", "nems_sncr"),
                   ("baghouse: EIA-860 vs NEMS", "eia_bgh", "nems_bgh")]:
    if a == "eia_bgh":
        X["eia_bgh"], X["nems_bgh"] = X.eia_pm.eq("BGH"), X.pm.eq("BGH")
    ag = X[a] == X[b]
    out.append(dict(check=name, units=len(X), agree=int(ag.sum()), MW_agree_share=X.MW[ag].sum() / X.MW.sum()))
save(pd.DataFrame(out), "eia_crosscheck")
print(pd.DataFrame(out).to_string(index=False))
print("linked coal units", int(E.eia_linked.sum()), "of", len(E), "; scrubbed with eta0:",
      int((E.eia_wet | E.eia_dry).sum()), int(E.eta0.notna().sum()))
grp = np.where(E.eia_wet, "wet", np.where(E.eia_dry, "dry", np.where(E.eia_dsi, "DSI", "none")))
print(E.groupby(grp).eta0.describe().round(3))
print(E.groupby(grp).eta0_source.value_counts())
