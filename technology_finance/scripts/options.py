"""Technology options for each identified unit (and the Canadian NGCC pool), with engineering costs and
year-by-year abatement in every case.

For unit u, option a and solve year t (x = 1, i.e. the whole unit):
  abatement A[p] in tonnes per year, computed on the case's attributed stack emissions (model accounting) with the
  source removal rate and outlet floor (Tables 5-2, 5-4) applied to the residual rate, never below zero;
  annual cost = CRF * TPC + FOM * MW + VOM * MWh + T&S * captured t + replacement energy for any capacity penalty.
CO2 capture: 90% of unit CO2 with constant fuel input; net output falls by the capacity penalty and is replaced at the
case's average NGCC emission rate (central), zero (low) or the unit's own rate (high). Net avoided CO2 = capture -
replacement emissions. CO2 capture on an unscrubbed unit requires a wet FGD and on a unit without SCR an SCR
(Chapter 6, section 6.1.2); those costs and their SO2/NOx co-benefits are carried in the bundle.

Outputs: data/technology_catalog.csv, data/options.csv (unit x option constants), data/option_year.csv (case x unit x
option x year abatement and cost), data/ts_costs.csv (CO2 transport and storage by plant).
"""

import rca
from rtf import CASES, SRC, h, np, pd, save, to24, years, DATA

LB = rca.LB_PER_T
UPG_USD_KW_2011, UPG_ETA_MIN = 70.0, 0.80  # T1 wet-FGD upgrade: Mill Creek 98% scope (2011$), applicability
REPL_PRICE = 60.0  # USD/MWh replacement energy, the RCA default auxiliary-power cost (Notes!A6); taken as 2024 USD
ORDER_YEAR = 2027  # SO2/NOx retrofits ordered in 2027 operate from ORDER_YEAR + EPA lead time (2-3 yr -> 2030)
DSI_REMOVAL = 50.0  # IPM 2023 Table 5-15: DSI + fabric filter, 50% SO2 removal, coals <= 2.0 lb SO2/MMBtu
COAL_FUELS = {"BIT", "SUB", "LIG", "RC", "WC", "SGC", "PC"}
FEED_2030 = ["Four Corners", "Gerald Gentleman", "Dry Fork", "Milton R Young", "Brame", "Dallman", "Prairie State"]
CCS_STORAGE_PROV = {"AB", "SK"}  # Western Canada Sedimentary Basin; other provinces: no CCS (no assessed storage)

units = pd.read_csv(DATA / "units.csv", dtype={"key": str})
# EIA-860/923 2023 (eia.py): installed controls where the unit is linked, and measured SO2 removal eta0 of its scrubber
EIA = pd.read_csv(DATA / "eia_controls.csv", dtype={"key": str}).set_index("key")
ETA_MED = {"W": EIA.eta0[EIA.eia_wet].median(), "D": EIA.eta0[EIA.eia_dry & ~EIA.eia_wet].median(),
           "DSI": 0.5}  # type medians where a scrubbed unit is not linked (DSI: IPM Table 5-15)
ETA_NEW = 0.98  # new wet FGD (IPM Table 5-2)
uy = pd.read_csv(DATA / "unit_year.csv", dtype={"key": str})

# ---------------------------------------------------------------- CO2 transport and storage (EPA Tables 6-4, 6-5)
stor = pd.read_excel(SRC / "table-6-4-co2-storage-cost-curves-in-epa-2023-reference-case.xlsx", header=3).iloc[:, 1:]
stor.columns = ["reg", "step", "cost", "bound", "cap"]
stor["reg"] = stor.reg.ffill()
# positive-cost steps with capacity: excludes enhanced-oil-recovery revenue steps (negative cost), so stored CO2 is
# not credited with oil revenue and the bound is conservative
sc = stor[(stor.cap > 0) & (stor.cost > 0)].groupby("reg").cost.min()
tr = pd.read_excel(SRC / "table-6-5-co2-transportation-matrix-in-epa-2023-reference-case.xlsx", header=3).iloc[:, 1:]
tr.columns = ["prod", "reg", "cost"]
tr["prod"] = tr["prod"].ffill()
tr = tr[tr.reg.isin(sc.index)]
tr["total"] = tr.cost + tr.reg.map(sc)
best = tr.loc[tr.groupby("prod").total.idxmin()].set_index("prod")
ts = units[["key", "oris", "st"]].copy()
ts["prod"] = "ORIS_" + ts.oris.astype("Int64").astype(str)
ts["ts_usd22_t"] = ts["prod"].map(best.total)
ts["storage_region"] = ts["prod"].map(best.reg)
ts["ts_source"] = np.where(ts.ts_usd22_t.notna(), "EPA plant-specific (ORIS) transport + storage step", None)
st_med = ts.groupby("st").ts_usd22_t.median()
nat = float(best.total.median())
miss = ts.ts_usd22_t.isna()
ts.loc[miss, "ts_source"] = np.where(ts.st[miss].map(st_med).notna(), "state median of EPA plant values",
                                     "US median of EPA plant values")
ts.loc[miss, "ts_usd22_t"] = ts.st[miss].map(st_med).fillna(nat)
save(ts, "ts_costs")
TS = ts.set_index("key").ts_usd22_t * to24(2022)  # EPA Tables 6-4/6-5: 2022 USD per metric ton (Ch. 6 text)
TS_CAN = nat * to24(2022)


# ---------------------------------------------------------------- per-unit option constants
def flags(x):
    if x.key in EIA.index and EIA.eia_linked[x.key]:  # EIA-860 2023 Schedule 6
        e = EIA.loc[x.key]
        x = x.copy()
        so2 = not (e.eia_wet or e.eia_dry or e.eia_dsi)
        return so2, not e.eia_scr, not (e.eia_scr or e.eia_sncr)
    dsi_exist = isinstance(x.eg_so2ctl, str) and "DSI" in x.eg_so2ctl
    return x.scrubber == "N" and not dsi_exist, x.nox_post < 2, x.nox_post == 0


def eta0(x):
    """Measured SO2 removal of the unit's existing scrubber or DSI (EIA-923 8C, else EIA-860 design, else type median)."""
    if x.key in EIA.index and pd.notna(EIA.eta0[x.key]):
        return float(EIA.eta0[x.key]), str(EIA.eta0_source[x.key])
    t = "W" if x.scrubber == "W" else ("D" if x.scrubber == "D" else "DSI")
    return float(ETA_MED[t]), "median of EIA-measured units of the same type"


opts = []
coal = units[units.k != "gas-cc"].copy()
# Physical boiler: the ReEDS inventory splits some boilers into several records (ownership or
# regional shares). Engineering costs and size thresholds are evaluated for the whole boiler (ORIS + EIA-860 boiler
# id; ORIS + unit id where not linked) and shared by capacity; the allocation gives all records of a boiler one decision.
_bl = EIA.boilers.where(EIA.eia_linked.astype(bool))
coal["pg"] = [f"{int(o)}|{_bl.get(k) if pd.notna(_bl.get(k)) else 'u' + str(u)}" if pd.notna(o) else f"key{k}"
              for k, o, u in zip(coal.key, coal.oris, coal.uid)]
PGMW = coal.groupby("pg").MW.sum()
base = uy[(uy.key != "unidentified") & (uy.t == 2030)].groupby("key")[["SO2_eg", "HI", "NOX_eg"]].mean()
for _, x in coal.iterrows():
    A, HR, rank = float(PGMW[x.pg]), x.HeatRate, x["rank"]  # engineering size: the physical boiler
    share = x.MW / A  # this record's share of the boiler's capital
    if A < 25:
        continue
    i0 = len(opts)
    if str(x.tier).startswith("A") and x.fuel not in COAL_FUELS:  # converted to gas/oil by 2023 (eGRID primary fuel)
        continue
    so2_ok, scr_ok, sncr_ok = flags(x)
    pm = EIA.eia_pm[x.key] if (x.key in EIA.index and isinstance(EIA.eia_pm[x.key], str)) else x.pm
    # inlet SO2 for sizing reagent: measured 2023 rate for unscrubbed units, else attributed model rate
    b = base.loc[x.key] if x.key in base.index else None
    model_rate = (b.SO2_eg * LB / b.HI) if (b is not None and b.HI > 0) else 0.3
    D = x.eg_so2 if (so2_ok and pd.notna(x.eg_so2) and x.eg_so2 > 0.05) else max(model_rate, 0.05)
    nox_rate = (b.NOX_eg * LB / b.HI) if (b is not None and b.HI > 0) else 0.2
    Dn = x.eg_nox if pd.notna(x.eg_nox) and x.eg_nox > 0.02 else max(nox_rate, 0.05)
    if so2_ok:
        opts.append(dict(key=x.key, opt="Wet FGD", fam="SO2", **rca.wfgd(A, HR, D, rank), yr=rca.DOLLAR_YEAR["wfgd"]))
        if D <= 3:
            opts.append(dict(key=x.key, opt="Spray-dryer FGD", fam="SO2", **rca.sda(A, HR, D, rank),
                             yr=rca.DOLLAR_YEAR["sda"]))
        # IPM 2023 (Table 5-15, section 5.5.3): DSI at 50% removal with a fabric filter, coals <= 2.0 lb/MMBtu; units
        # with an ESP would need a new fabric filter (Toxecon) whose cost is not in the RCA, so only units that already
        # have a baghouse are offered DSI (conservative).
        if pm == "BGH" and D <= 2.0:
            opts.append(dict(key=x.key, opt="Dry sorbent injection", fam="SO2",
                             **rca.dsi(A, HR, D, rank, "BGH", H=DSI_REMOVAL), yr=rca.DOLLAR_YEAR["dsi"]))
    if not so2_ok:
        # Extended set: replace an existing scrubber or DSI by a new wet FGD at the full RCA new-scrubber cost (an upper
        # bound for an upgrade). EPA's IPM 2023 has no upgrade option, so this is a labelled technology scenario,
        # reported apart from the strict IPM set. The gain is the extra removal over the measured removal eta0 of the
        # existing control (EIA-923 8C): a share (0.98 - eta0) / (1 - eta0) of the stack emissions, down to the 0.06
        # floor; not offered where eta0 >= 0.98. Sized at the inlet implied by the measured 2023 eGRID rate and eta0.
        e0, e0src = eta0(x)
        if e0 < ETA_NEW:
            inlet = x.eg_so2 / (1 - e0) if pd.notna(x.eg_so2) and x.eg_so2 > 0 else 3.0
            inlet = float(min(max(inlet, 0.5), 8.0))
            f = rca.wfgd(A, HR, inlet, rank)
            f["removal"] = (ETA_NEW - e0) / (1 - e0)
            opts.append(dict(key=x.key, opt="Wet FGD replacement", fam="SO2", **f, yr=rca.DOLLAR_YEAR["wfgd"],
                             ext=True, eta0=e0, eta0_source=e0src, inlet=inlet))
            # T1 (engineering-evidence tier, sources/upgrade_evidence.csv): upgrade of an EXISTING WET
            # scrubber (trays/perforated plates, spray headers and nozzles, added recycle pump, bypass closure) to
            # 98%. Evidence: measured post-upgrade removal 96-99.3% (Trimble County 1, Culley 2-3, B&W tray cases);
            # cost from the only unit-level estimate for a 98% scope, Mill Creek 1-3 (KY PSC 2011-00161, Case 3:
            # 62-78 USD/kW, 2011$; central 70, range 33 for a 96% scope to 138.59 applied by Texas, sensitivity via
            # Scenario.upg_mult). Only wet FGD with measured eta0 in [0.80, 0.98): no public evidence for upgrading dry
            # scrubbers or DSI, and badly degraded absorbers can cost more than a new scrubber (Mill Creek 4).
            # Incremental O&M: reagent, waste, power and water for the extra tonnes (RCA wet-FGD variable cost x the
            # extra share of inlet SO2 removed), maintenance 1.5% of the upgrade capital per year.
            if x.key in EIA.index and bool(EIA.eia_wet[x.key]) and UPG_ETA_MIN <= e0 < ETA_NEW:
                g = rca.wfgd(A, HR, inlet, rank)
                capkw = UPG_USD_KW_2011 * to24(2011) / to24(rca.DOLLAR_YEAR["wfgd"])
                opts.append(dict(key=x.key, opt="Wet FGD upgrade", fam="SO2", tpc=capkw * 1000 * A,
                                 fom=0.015 * capkw, vom=g["vom"] * (ETA_NEW - e0) / ETA_NEW, aux=g["aux"] * (ETA_NEW - e0),
                                 removal=(ETA_NEW - e0) / (1 - e0), floor=0.06, lead=2, life=15,
                                 yr=rca.DOLLAR_YEAR["wfgd"], ext=False, upg=True, eta0=e0, eta0_source=e0src,
                                 inlet=inlet))
    if scr_ok:
        opts.append(dict(key=x.key, opt="SCR", fam="NOX", **rca.scr(A, HR, Dn, D, rank), yr=rca.DOLLAR_YEAR["scr"]))
    if sncr_ok:
        opts.append(dict(key=x.key, opt="SNCR", fam="NOX", **rca.sncr(A, HR, Dn, D, rank), yr=rca.DOLLAR_YEAR["sncr"]))
    if A >= 300:
        c = rca.ccs("coal", A, HR)
        add_tpc, add_fom, add_vom = 0.0, 0.0, 0.0
        pre = []
        # prerequisite controls keep their standalone engineering limits (removal, outlet floor) and auxiliary power,
        # which lies outside EPA's capture capacity penalty (that covers the capture plant only)
        pre_par = dict(pre_so2_rm=0.0, pre_so2_fl=0.06, pre_nox_rm=0.0, pre_nox_fl=0.05, pre_aux=0.0)
        # amine capture needs a high-efficiency scrubber upstream (<10 ppm SO2): units with DSI only get a wet FGD too
        dsi_only = (bool(EIA.eia_dsi[x.key]) and not (EIA.eia_wet[x.key] or EIA.eia_dry[x.key])) \
            if (x.key in EIA.index and EIA.eia_linked[x.key]) else \
            (x.scrubber == "N" and isinstance(x.eg_so2ctl, str) and "DSI" in x.eg_so2ctl)
        need_fgd = so2_ok or dsi_only
        if need_fgd:  # DSI units: sized at the pre-DSI inlet implied by the measured removal
            f = rca.wfgd(A, HR, D if so2_ok else float(min(max(D / (1 - eta0(x)[0]), 0.5), 8.0)), rank)
            add_tpc += f["tpc"] * to24(2024) / to24(2022)
            add_fom += f["fom"] * to24(2024) / to24(2022)
            add_vom += f["vom"] * to24(2024) / to24(2022)
            pre.append("Wet FGD")
            pre_par.update(pre_so2_rm=f["removal"], pre_so2_fl=f["floor"], pre_aux=pre_par["pre_aux"] + f["aux"])
        if scr_ok:
            f = rca.scr(A, HR, Dn, D, rank)
            add_tpc += f["tpc"] * to24(2021) / to24(2022)
            add_fom += f["fom"] * to24(2021) / to24(2022)
            add_vom += f["vom"] * to24(2021) / to24(2022)
            pre.append("SCR")
            pre_par.update(pre_nox_rm=f["removal"], pre_nox_fl=f["floor"], pre_aux=pre_par["pre_aux"] + f["aux"])
        feed = any(n.lower() in str(x.plant).lower() for n in FEED_2030)
        opts.append(dict(key=x.key, opt="CO2 capture (coal)", fam="CO2", tpc=c["tpc"] + add_tpc,
                         fom=c["fom_kw"] * (1 - c["cap_pen"]) + add_fom, vom=c["vom"], vom_pre=add_vom,
                         cap_pen=c["cap_pen"], capture=0.9, removal=0.9, aux=0.0, floor=0.0, lead=c["lead"],
                         life=c["life"], yr=2022, pre="+".join(pre), first=2030 if feed else 2035,
                         so2_co=need_fgd, nox_co=scr_ok, **pre_par))
    for o_ in opts[i0:]:  # capital of the boiler-size project shared by the record's capacity
        o_["tpc"] = o_["tpc"] * share
        o_["pg"] = x.pg
        o_["pg_MW"] = A
# Gas-fired SCR: NGCC/CT components without an SCR in eGRID 2023 whose measured NOx rate exceeds the 0.02
# lb/MMBtu lower bound of the EPA gas-fired SCR methodology; components >= 25 MW; abatement on the attributed model rate
for _, x in units[units.k == "gas-cc"].iterrows():
    ctl = str(x.eg_noxctl) if isinstance(x.eg_noxctl, str) else ""
    if x.MW < 25 or "SCR" in ctl or not (pd.notna(x.eg_nox) and x.eg_nox > 0.02):
        continue
    opts.append(dict(key=x.key, opt="SCR (gas)", fam="NOX", **rca.gas_scr(x.MW, x.HeatRate if x.HeatRate > 0 else 7000,
                                                                           x.eg_nox), yr=rca.DOLLAR_YEAR["gscr"]))
# NGCC components (CTs and steam turbine) are separate rows; size the capture plant on the whole plant (ORIS)
pmw = units[units.k == "gas-cc"].groupby("oris").MW.sum()
phr = units[units.k == "gas-cc"].groupby("oris").apply(lambda g: np.average(g.HeatRate, weights=g.MW),
                                                        include_groups=False)
gasu = units[(units.k == "gas-cc") & units.oris.map(pmw).ge(100)]
for _, x in gasu.iterrows():
    c = rca.ccs("ngcc", pmw[x.oris], phr[x.oris])
    opts.append(dict(key=x.key, opt="CO2 capture (NGCC)", fam="CO2", tpc=c["tpc"] / pmw[x.oris] * x.MW,
                     fom=c["fom_kw"] * (1 - c["cap_pen"]),
                     vom=c["vom"], vom_pre=0.0, cap_pen=c["cap_pen"], capture=0.9, removal=0.9, aux=0.0, floor=0.0,
                     lead=c["lead"], life=c["life"], yr=2022, pre="", first=2035, so2_co=False, nox_co=False))
# Canadian NGCC pool (Tier C): representative 500 MW unit at the model's NGCC heat rate, only AB and SK
hr_can = 1e3 * 0.373 / 0.0531  # Btu/kWh implied by the model NGCC CO2 rate (t/MWh) and gas emission factor (t/MMBtu)
c = rca.ccs("ngcc", 500, hr_can)
for prov in sorted(CCS_STORAGE_PROV):
    opts.append(dict(key="CAN_" + prov, opt="CO2 capture (NGCC)", fam="CO2", tpc=c["tpc"] / 500,  # per MW
                     fom=c["fom_kw"] * (1 - c["cap_pen"]), vom=c["vom"], vom_pre=0.0, cap_pen=c["cap_pen"],
                     capture=0.9, removal=0.9, aux=0.0, floor=0.0, lead=c["lead"], life=c["life"], yr=2022, pre="",
                     first=2035, so2_co=False, nox_co=False))
O = pd.DataFrame(opts)
O["pg"] = O.pg.fillna("key" + O.key)
O["first"] = O["first"].fillna(2030).astype(int)
# SO2/NOx options: first operating year from the order year and the EPA lead time; CO2 capture keeps IPM availability
nc = O.fam != "CO2"
O.loc[nc, "first"] = np.maximum(O.loc[nc, "first"], ORDER_YEAR + O.loc[nc, "lead"].astype(int))
O["ext"] = O["ext"].eq(True)
O["tpc24"] = O.tpc * O.yr.map(to24)
O["fom24"] = O.fom * O.yr.map(to24)
O["vom24"] = (O.vom + O.vom_pre.fillna(0)) * O.yr.map(to24)
O["ts24"] = np.where(O.fam == "CO2", O.key.map(TS).fillna(TS_CAN), 0.0)
mw = units.set_index("key").MW
O["MW"] = O.key.map(mw).fillna(1.0)  # Canadian pool: costs per MW, scaled by capacity in option_year
save(O, "options")

# ---------------------------------------------------------------- per case-year abatement and cost (x = 1)
ngcc_rate = {}
for c_ in CASES:
    z = uy[(uy.case == c_) & (uy.k == "gas-cc")].groupby("t")[["CO2_eg", "G"]].sum()
    ngcc_rate[c_] = (z.CO2_eg / z.G).to_dict()
U = uy[uy.key != "unidentified"].set_index(["case", "key", "t"])
can = uy[(uy.key == "unidentified") & (uy.k == "gas-cc") & uy.st.isin(CCS_STORAGE_PROV)]
can = can.groupby(["case", "st", "t"])[["cap", "G", "CO2_eg", "SO2_eg", "NOX_eg", "CO2_uni", "SO2_uni", "NOX_uni", "HI"]].sum(min_count=1)
rows = []
for _, o in O.iterrows():
    for c_ in CASES:
        for t in years:
            if o.key.startswith("CAN_"):
                k = (c_, o.key[4:], t)
                if k not in can.index:
                    continue
                z = can.loc[k]
                cap_mw = z.cap
            else:
                k = (c_, o.key, t)
                if k not in U.index:
                    continue
                z = U.loc[k]
                cap_mw = o.MW
            if z.G <= 0 and z.cap <= 0:
                continue
            HI = max(z.HI if pd.notna(z.HI) else z.G * hr_can / 1e3, 1e-9)
            r = {}
            for sfx in ["eg", "uni"]:
                q = "" if sfx == "eg" else "_uni"
                so2, nox, co2 = z["SO2_" + sfx], z["NOX_" + sfx], z["CO2_" + sfx]
                if o.fam == "SO2":
                    d = so2 * LB / HI
                    r["SO2" + q] = so2 * max(0.0, min(o.removal, 1 - o.floor / d)) if d > 0 else 0.0
                    if o.opt == "Wet FGD upgrade":  # 96% performance variant with the same outlet floor
                        rm96 = max(0.96 - o.eta0, 0.0) / (1 - o.eta0)
                        r["SO2_96" + q] = so2 * max(0.0, min(rm96, 1 - o.floor / d)) if d > 0 else 0.0
                elif o.fam == "NOX":
                    d = nox * LB / HI
                    r["NOX" + q] = nox * max(0.0, min(o.removal, 1 - o.floor / d)) if d > 0 else 0.0
                else:
                    cap_t = 0.9 * co2
                    lost = o.cap_pen * z.G
                    er = ngcc_rate[c_].get(t, 0.37)
                    paux = (o.pre_aux if pd.notna(o.get("pre_aux")) else 0.0) / 100 * z.G  # prerequisite FGD/SCR power
                    r["CO2" + q] = cap_t - lost * er - paux * er
                    if sfx == "eg":
                        r["CO2_low"] = cap_t
                        r["CO2_high"] = cap_t - (lost + paux) * (co2 / z.G if z.G > 0 else 0)
                        r["pre_aux_MWh"] = paux
                        r["captured"] = cap_t
                        r["lost_MWh"] = lost
                    # amine capture requires <10 ppm SO2 upstream: the bundled or existing FGD takes SO2 to the floor
                    d = so2 * LB / HI
                    r["SO2" + q] = so2 * (max(0.0, min(o.pre_so2_rm, 1 - o.pre_so2_fl / d))
                                          if (o.so2_co and d > 0) else 0.0)
                    dn = nox * LB / HI
                    r["NOX" + q] = nox * (max(0.0, min(o.pre_nox_rm, 1 - o.pre_nox_fl / dn))
                                          if (o.nox_co and dn > 0) else 0.0)
            scale = cap_mw if o.key.startswith("CAN_") else 1.0
            ann = dict(cap_annual_tpc=o.tpc24 * scale, fom=o.fom24 * 1000 * cap_mw, vom=o.vom24 * z.G * (
                1 - (o.cap_pen if o.fam == "CO2" else 0)), ts=o.ts24 * r.get("captured", 0.0),
                repl=REPL_PRICE * (r.get("lost_MWh", 0.0)))
            # replacement energy for auxiliary power of SO2/NOx controls is already priced inside RCA VOM (VOMP)
            aux = o.aux / 100 * z.G if o.fam != "CO2" else 0.0
            if o.fam != "CO2":  # auxiliary power of SO2/NOx controls replaced at the case's NGCC rate:
                er = ngcc_rate[c_].get(t, 0.37)  # negative CO2 abatement, counted where CO2 shares the budget
                r.update(CO2=-aux * er, CO2_uni=-aux * er, CO2_low=0.0,
                         CO2_high=-aux * (z.CO2_eg / z.G if z.G > 0 else er))
            rows.append(dict(case=c_, key=o.key, opt=o.opt, fam=o.fam, t=t, G=z.G, cap_MW=cap_mw, **r, **ann,
                             aux_MWh=aux))
Y = pd.DataFrame(rows)
for col in ["SO2", "NOX", "CO2", "SO2_uni", "NOX_uni", "CO2_uni", "CO2_low", "CO2_high", "captured", "lost_MWh", "pre_aux_MWh",
            "SO2_96", "SO2_96_uni"]:
    Y[col] = Y[col].fillna(0.0) if col in Y else 0.0
loc = units.set_index("key")[["st", "r"]]
Y["st"] = Y.key.map(loc.st).fillna(Y.key.str[4:])
Y["country"] = Y.st.map(st_c := h.groupby("st").country.first())
Y["pg"] = Y.key.map(O.groupby("key").pg.first())
save(Y, "option_year")

# ---------------------------------------------------------------- catalogue (one row per technology)
cat = O.groupby(["opt", "fam"]).agg(n_units=("key", "nunique"), n_boilers=("pg", "nunique"), MW=("MW", "sum"),
                                    tpc_usd24_kw_median=("tpc24", lambda s: float(np.median(s / O.loc[s.index, "MW"]
                                                                                         / 1000))),
                                    fom_usd24_kwyr_median=("fom24", "median"), vom_usd24_mwh_median=("vom24", "median"),
                                    removal=("removal", "first"), floor_lb_mmbtu=("floor", "first"),
                                    lead_yr=("lead", "first"), life_yr=("life", "first"),
                                    dollar_year=("yr", "first")).reset_index()
src = {"Wet FGD": "EPA RCA 5.20.24 'Wet FGD' (S&L Att. 5-1, 2024$); removal/floor Table 5-2",
       "Spray-dryer FGD": "EPA RCA 'SDA FGD' (S&L Att. 5-2, 2024$); Table 5-2 (coals <=3 lb SO2/MMBtu)",
       "Dry sorbent injection": "EPA RCA 'DSI' (S&L Att. 5-7, 2021$), milled trona with existing baghouse; 50% removal and coals <=2.0 lb/MMBtu (IPM Table 5-15); floor assumed = wet FGD floor",
       "Wet FGD replacement": "EPA RCA 'Wet FGD' full new-scrubber cost at the inlet rate implied by the unit's measured 2023 rate and eta0 (0.5-8 lb/MMBtu); floor Table 5-2; T2 exploratory set (not an IPM option)",
       "Wet FGD upgrade": "Upgrade of an existing wet FGD (trays, spray headers, wall rings, pumps) to 98%: 70 USD/kW (2011$; range 33-138.59) from Mill Creek 1-3 (KY PSC 2011-00161), Trimble 1, Culley 2-3, B&W tray retrofits, Texas FIP RTC (sources/upgrade_evidence.csv); O&M of the extra tonnes from RCA wet FGD; T1 set (not an IPM option)",
       "SCR (gas)": "EPA IPM 2023 oil/gas-fired SCR methodology (S&L 2023, 2021$); 90% removal, outlet floor 0.02 lb/MMBtu; gas CC units >=25 MW without SCR",
       "SCR": "EPA RCA 'SCR_coal' (S&L Att. 5-3, 2021$); outlet 0.05 lb/MMBtu Table 5-4",
       "SNCR": "EPA RCA 'SNCR_coal' (S&L Att. 5-5, 2021$); removal by size and floor Table 5-4",
       "CO2 capture (coal)": "EPA 2023 Ref. Case Ch. 6 Table 6-2 (S&L Att. 6-1, 2022$), learning footnote 58; plus wet FGD/SCR if absent (6.1.2); T&S Tables 6-4/6-5",
       "CO2 capture (NGCC)": "EPA 2023 Ref. Case Ch. 6 Table 6-2 (2022$), footnote 58; T&S Tables 6-4/6-5 (Canada: US median, proxy)"}
cat["source"] = cat.opt.map(src)
save(cat, "technology_catalog")
print(cat.drop(columns="source").round(2).to_string())
print(Y.groupby(["case", "fam"])[["SO2", "NOX", "CO2"]].sum().xs("C5").round(0))
