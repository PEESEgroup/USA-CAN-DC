"""Tests of the abatement-technology, financing and wind/solar extensions. Writes checks/extension_tests.csv; exits 1 on any failure."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S.parent / "scripts"))
sys.path.insert(0, str(S / "renewable_reinvestment/scripts"))
sys.path.insert(0, str(S / "finance"))
import rca  # noqa: E402
import rrd  # noqa: E402
import redispatch as rd  # noqa: E402
from model import Scenario, solve  # noqa: E402
import cashflows as cf  # noqa: E402

T = []


def check(name, ok, detail=""):
    T.append(dict(test=name, passed=bool(ok), detail=str(detail)))


# --- gas-fired SCR reproduces the EPA methodology example (500 MW, 9500 Btu/kWh, 0.3 lb/MMBtu, 90%)
g = rca.gas_scr(500, 9500, 0.3)
check("gas SCR TPC = EPA example 67.529 M$ (2021$)", abs(g["tpc"] / 1e6 - 67.529) < 0.01, g["tpc"])
check("gas SCR FOM 0.41 $/kW-yr, VOM 0.87 $/MWh", abs(g["fom"] - 0.41) < 0.01 and abs(g["vom"] - 0.87) < 0.01,
      (g["fom"], g["vom"]))

# --- T1 upgrade options only on wet FGD with measured removal in [0.80, 0.98); cost 5-15% of replacement
O = pd.read_csv(S.parent / "data/options.csv", dtype={"key": str})
E = pd.read_csv(S.parent / "data/eia_controls.csv", dtype={"key": str}).set_index("key")
u = O[O.opt == "Wet FGD upgrade"]
check("T1 upgrades only on EIA wet scrubbers", E.loc[u.key, "eia_wet"].astype(bool).all(), len(u))
check("T1 eta0 in [0.80, 0.98)", ((u.eta0 >= 0.80) & (u.eta0 < 0.98)).all())
rp = O[O.opt == "Wet FGD replacement"].set_index("key")
ratio = (u.set_index("key").tpc24 / u.set_index("key").MW) / (rp.tpc24 / rp.MW).reindex(u.key)
check("T1 capital 5-15% of a new wet FGD (median)", 0.05 <= ratio.median() <= 0.15, round(ratio.median(), 3))
check("no unit with EIA-860 design removal < 50% (IPM 2023 p. 5-1 rule adds nothing)",
      not (E.design_eff < 0.5).any())

# --- data layer
d35 = rrd.load("C5", 2035)
cand = pd.read_csv(S / "renewable_reinvestment/data/re_candidates.csv")
rs = d35["rsc"].set_index(["i", "r", "rscbin"])
mixm = pd.read_csv(S / "renewable_reinvestment/data/re_candidate_mix.csv").set_index("cand").mix
ok_rem, worst = True, 0.0
for c_ in cand[cand.tier == 1].itertuples():  # each class's share of the tier must fit in that class's own bins
    for p in mixm[c_.cand].split(";"):  #
        i, sh = p.split(":")
        rem = sum(float(rs.loc[(i, c_.r, b), "rem"]) for b in c_.bins.split(";") if (i, c_.r, b) in rs.index)
        worst = max(worst, float(sh) * c_.MW - rem)
        ok_rem &= float(sh) * c_.MW <= rem + 1.0
check("tier-1 candidates: each class's share fits in its own remaining bins", ok_rem, round(worst, 2))
z = rs.loc[("upv_5", "CA_S_CAISO", "bin1")]
check("CA_S_CAISO upv_5 bin1 fully used by ReEDS (remaining ~0)", z["rem"] < 1.0, z["rem"])
check("KS 1 GW wind energy includes cf_adj_t (3,940,220 MWh)",
      abs(float(d35["CF"][("wind-ons_10", "KS")] @ d35["w"]) * 1000 - 3940220) < 50)
F35 = d35["F"]
check("bookkeeping: mc = fuel+VOM + carbon, carbon >= 0",
      np.allclose(F35.mc, F35.mc_fuel_vom + F35.co2_cost) and (F35.co2_cost >= -1e-9).all())
can_ = pd.read_csv(rrd.runs["C5"] / "inputs_case/v4_co2_price_can.csv")
can_ = can_[can_.t == 2035].set_index("st") if "t" in can_ else can_.set_index("st")
fc_ = F35[F35.st.isin(can_.index) & (F35.group != "coal")]
# the charge equals an independent per-vintage calculation from ReEDS's own vintage process CO2 rates
gv_ = rrd._read("C5", "gen_ivrt.csv", year=2035)
gv_ = gv_[gv_.Value > 0]
er_ = rrd._read("C5", "emit_rate.csv", year=2035)
er_ = er_[(er_.etype == "process") & (er_.eall == "CO2")].groupby(["i", "v", "r"]).Value.mean()
dir_ = []
for i_, r_, s_ in zip(fc_.i, fc_.r, fc_.st):
    z_ = gv_[(gv_.i == i_) & (gv_.r == r_)]
    rv_ = np.array([float(er_.get((i_, v_, r_), np.nan)) for v_ in z_.v])
    ok_ = np.isfinite(rv_)
    dir_.append(float(np.average(float(can_.loc[s_, "price"]) * np.maximum(0.0, rv_[ok_] - float(can_.loc[s_, "std_gas"])),
                                 weights=z_.Value.values[ok_])) * rrd.K24 if ok_.any() else np.nan)
dir_ = np.array(dir_)
mk_ = np.isfinite(dir_)
check("Canadian OBPS charge = direct per-vintage calculation from emit_rate.csv (gas groups, 2035)",
      mk_.sum() > 0 and np.allclose(fc_.co2_cost.values[mk_], dir_[mk_], rtol=1e-6, atol=1e-6),
      (int(mk_.sum()), round(float(np.nanmax(np.abs(fc_.co2_cost.values - dir_))), 6)))
check("ReEDS generation within reconstructed availability up to avail rounding (< 0.001% of energy)",
      d35["avcap_rounding_MWh"] < 1e-5 * float((d35["G0"] @ d35["w"]).sum()), d35["avcap_rounding_MWh"])
check("seasonal rating rounded as GAMS (final 3-decimal rounding): 2035 excess < 2,000 MWh",
      d35["avcap_rounding_MWh"] < 2000, round(d35["avcap_rounding_MWh"]))

# --- zero-investment regression and energy balance of the anchored redispatch
for y in (2030, 2035):
    a, dev = rd.anchor(rrd.load("C5", y))
    o, _ = rd.solve(a, {})
    check(f"R zero investment -> zero change ({y})", abs(o["fossil_reduced_MWh"]) < 1e-3, o["fossil_reduced_MWh"])
    check(f"R anchor deviation from ReEDS < 0.2% of fossil output ({y})",
          abs(dev["anchor_fossil_change_share"]) < 0.002, dev["anchor_fossil_change_share"])
a, _ = rd.anchor(rrd.load("C5", 2035))
o, x = rd.solve(a, {("wind-ons_10", "KS"): 1000.0}, return_hourly=True)
hh = x["hourly"]
w = a["w"]
lhs = o["used_MWh"] - o["fossil_reduced_MWh"] - o["loss_change_MWh"]
check("energy balance: used = fossil reduced + extra losses", abs(lhs) < 1e-3 * o["used_MWh"], lhs)
check("used <= available, curtailed >= 0", o["used_MWh"] <= o["avail_MWh"] + 1e-6 and o["curtailed_MWh"] >= -1e-6)
check("no fossil group below zero", (hh["D"] <= a["G0"] + 1e-6).all())
fl = a["F0"] + hh["P"] - hh["M"]
check("flows within directional capacity", (fl <= a["CAPL"][:, None] + 1e-4).all() and (fl >= -1e-4).all())
o2, _ = rd.solve(a, {("wind-ons_10", "KS"): 2000.0})
check("diminishing returns: CO2 per MW at 2 GW <= at 1 GW",
      o2["CO2_reduced_t"] / 2000 <= o["CO2_reduced_t"] / 1000 + 1e-6)

# --- cash-flow conservation
sc = Scenario(pair="C5", fam="HEALTH", rule="continental")
out, det = solve(sc)
s, yy, C = cf.summarise(sc, out, det)
check("capital drawn 2027-2035 = capex of projects", abs(yy.capex_drawn.sum() - s["capex_usd"]) < 1e-3 * s["capex_usd"],
      (yy.capex_drawn.sum(), s["capex_usd"]))
check("loan: principal outstanding 2035 <= capex", s["loan_principal_outstanding_2035_usd"] <= s["capex_usd"] + 1)
check("cash regime spends no more than the fund", C.loc[C.in_service_by_2035, "capex"].sum() <= s["fund_2029_2035_usd"]
      + 1)
check("cash regime: no pool balance below zero in any year", s["cash_min_balance_usd"] >= -1.0, s["cash_min_balance_usd"])
L = det["ledger"]
check("cash regime: no project comes into service on or after its unit's retirement",
      (C.online_cash.isna() | (C.online_cash < C.retire)).all(), int((C.online_cash >= C.retire).sum()))
check("calendar receipts (2029-2035, seven years) = allocation ledger",
      abs(sum(cf.fund_by_year(sc, L).values()) - float((L.fund_usd + L.levy_usd).sum())) < 1.0)
pg_out, pg = solve(Scenario(pair="C5", fam="HEALTH", rule="continental", paygo=True))
early = pg["X"][pg["X"].x > 1e-7]
check("pay-as-you-go: no option whose construction starts before 2029 (no funds yet)",
      all(c - int(__import__("model").CONST["lead"].groupby(level=[0, 1]).first().get((k, a), 3)) >= 2029
          for k, a, c in zip(early.key, early.opt, early.comm)), len(early))

# --- solve status flags and damage-weight modes
check("all three lexicographic stages optimal (C5 HEALTH continental 1%)",
      out["status"] == 0 and out["stage1_status"] == 0 and out["stage2_status"] == 0 and out["stage3_status"] in (0, -1),
      out["stage3_status"])
import model as M_  # noqa: E402
r31 = [k for k in M_.RETIRE.index if int(M_.RETIRE[k]) == 2030]
check("survival: a unit retiring in 2030 counts one of the two calendar years (2029-2030) of the 2030 period",
      len(r31) > 0 and all(abs(M_.survival(k, 2030) - 0.5) < 1e-9 and M_.survival(k, 2032) == 0 for k in r31), len(r31))
check("commissioning: an option operating from 2030 counts one of the two years of the 2030 period, from 2029 both",
      M_.op_share(M_.comm_year(2030, 2030), 2030) == 0.5 and M_.op_share(M_.comm_year(2029, 2030), 2030) == 1.0
      and M_.comm_year(2030, 2032) == 2031 and M_.op_share(2031, 2032) == 1.0)
# NGCC plants and physical boilers: one decision per plant / boiler, on a solve that selects them (nonempty)
ng_out, ng = solve(Scenario(pair="Xdefault", fam="CO2", rule="none", theta=0.0))
Xn = ng["X"].assign(oris=ng["X"].key.map(M_.ORIS))
gN = Xn[Xn.opt == "CO2 capture (NGCC)"].dropna(subset=["oris"]).groupby(["oris", "tau"]).x.agg(["min", "max", "size"])
gN = gN[gN["size"] > 1]
# NGCC capture is never selected in the reported solves, so the property is checked on the constraints themselves
check("NGCC capture: plant-level equality constraints present; any selected plant has equal component shares",
      ng_out["n_eq_ngcc"] > 0 and (len(gN) == 0 or ((gN["max"] - gN["min"]) < 1e-6).all()),
      (ng_out["n_eq_ngcc"], len(gN)))
hb_out, hb = solve(Scenario(pair="C5", fam="HEALTH", rule="none", theta=0.0))
Xn = hb["X"].assign(pg=hb["X"].key.map(M_.PG))
gB = Xn[Xn.pg.notna() & ~Xn.pg.astype(str).str.startswith("key")]
gB = gB.groupby(["pg", "opt", "tau"]).x.agg(["min", "max", "size"])
gB = gB[gB["size"] > 1]
check("inventory records of one boiler: one decision (nonempty population, unlimited health solve)",
      hb_out["n_eq_boiler"] > 0 and len(gB) > 0 and ((gB["max"] - gB["min"]) < 1e-6).all(), (hb_out["n_eq_boiler"], len(gB)))
cov = {m: solve(Scenario(pair="C5", fam="HEALTH", rule="continental", md_mode=m))[0]["coverage"]
       for m in ("proxy", "health47", "physical")}
check("damage-weight modes all solve and lie in [0,1]", all(0 <= v <= 1 for v in cov.values()), cov)
ph = solve(Scenario(pair="C5", fam="HEALTH", rule="none", md_mode="physical"))[0]
check("physical tonnes: covered <= target", ph["SO2_covered_t"] <= ph["SO2_target_t"] + 1e-6
      and ph["NOX_covered_t"] <= ph["NOX_target_t"] + 1e-6)

# --- portfolio results (when present)
pf = S / "renewable_reinvestment/data/portfolio_frontier.csv"
if pf.exists():
    P = pd.read_csv(pf)
    bad = P[P.status != 0]
    # non-MULTI infeasibility is allowed only for a contribution target above the LP maximum of its option set
    lpmax = P[P.tag == "re_max"].set_index(["pair", "fam", "re"]).lp_coverage
    nm = bad[bad.fam != "MULTI"]
    nm_ok = (nm.solve_for == "levy").all() and all(
        r.target_share > lpmax.get((r.pair, r.fam, r.re), 1.0) for r in nm.itertuples())
    check("non-MULTI infeasible only for contribution targets above the LP maximum", nm_ok,
          bad.fam.value_counts().to_dict())
    # a MULTI point may be unconfirmed only if the CO2-only allocation of the whole fund (an independent
    # solve, same rules) does not meet its CO2 requirement exactly
    co2o = P[(P.fam == "CO2") & (P.pair == "Xdefault") & (P.rule == "continental") & P.label.isin(["grid", "key"])]
    co2o = co2o.set_index(["theta", "re"]).exact_coverage
    mb = P[(P.fam == "MULTI") & (P.status != 0)]
    mono = all(r.co2_eps > co2o.get((r.theta, r.re), 1.0) - 1e-6 for r in mb.itertuples())
    check("MULTI unconfirmed only where the CO2-only allocation misses the CO2 requirement", mono,
          mb[["theta", "re", "co2_eps"]].to_string() if len(mb) else "none")
    k = ["pair", "fam", "rule", "theta"]
    q = P[P.tag == "re"].pivot_table(index=k, columns="re", values="exact_coverage")
    check("joint >= max(retrofit only, RE only) - 0.01 (exact)",
          ((q.joint + 0.01) >= q[["none", "only"]].max(axis=1)).all(),
          q[(q.joint + 0.01) < q[["none", "only"]].max(axis=1)].round(3).to_string())
    ok_ = P[P.status == 0]
    lim = ok_[ok_.label.isin(["grid", "key", "multi", "split", "cost"])]
    big = ok_[~ok_.label.isin(["grid", "key", "multi", "split", "cost"])]
    # LP vs exact: signed and absolute limits at limited budgets, on both frontiers
    PE = pd.read_csv(S / "renewable_reinvestment/data/portfolio_frontier_epa.csv")
    both_ = pd.concat([P, PE])
    gp = both_[(both_.status == 0) & both_.lp_coverage.notna() & both_.label.isin(["grid", "key", "multi", "split",
                                                                                     "cost"])]
    check("limited budgets: LP overstates exact coverage by <= 0.02 and |LP - exact| <= 0.06 (both frontiers)",
          len(gp) > 0 and gp.lp_exact_gap.notna().all() and gp.lp_exact_gap.max() <= 0.02
          and gp.lp_exact_gap.abs().max() <= 0.06, (round(gp.lp_exact_gap.max(), 4), round(gp.lp_exact_gap.abs().max(), 4)))
    mu = both_[(both_.fam == "MULTI") & (both_.status == 0)]  # zero epsilon included
    co2c = mu.CO2_exact_coverage.fillna(mu.CO2_covered_t / mu.CO2_target_t)
    req_ = mu.co2_eps_required.fillna(mu.co2_eps)
    check("every reported MULTI result (both frontiers, eps = 0 included) meets its CO2 requirement exactly",
          len(mu) > 0 and (co2c >= req_ - 1e-6).all() and (mu.co2_eps == req_).all(),
          mu[co2c < req_ - 1e-6][["theta", "co2_eps", "CO2_exact_coverage"]].to_string())
    vr = both_[(both_.status == 0) & (both_.re != "none")]
    check("every reported wind/solar portfolio passes the funding check at its final displacement",
          len(vr) > 0 and vr.funding_feasible.astype(bool).all(), int((~vr.funding_feasible.astype(bool)).sum()))
    rp = pd.read_csv(S / "renewable_reinvestment/data/renewable_portfolio.csv")
    check("portfolios use only first-GW tiers", rp.key.str.endswith("|T1").all())
tf = S / "finance/data/transfer_conservation.csv"
if tf.exists():
    K = pd.read_csv(tf)
    check("transfer network: pool uses <= sources in every period", (K.unspent_usd >= -1e-3 * K.sources_usd.clip(
        lower=1)).all())
    res_ = K.sources_usd - K.received_usd - K.cross_out_usd - K.unspent_usd
    check("transfer network: sources = received + sent across + unspent in every pool and period (both signs)",
          (res_.abs() <= 1e-6 * K.sources_usd.abs().clip(lower=1) + 10).all(), round(res_.abs().max(), 2))
fc = S / "finance/data/financing_cashflows.csv"
if fc.exists():
    FC_ = pd.read_csv(fc)
    PR_ = pd.read_csv(S / "finance/data/financing_projects_cash_regime.csv")
    kk = ["pair", "fam", "rule", "theta", "techset"]
    npj = PR_.groupby(kk).project.nunique()
    f5 = FC_[(FC_.r == 0.05) & FC_.n_physical_projects.notna()].set_index(kk).n_physical_projects
    check("cash statistics count physical projects (as exported)", len(f5) > 0 and
          (npj.reindex(f5.index) == f5).all(), len(f5))
iu = S.parent / "data/intervention_units.csv"
if iu.exists():
    U_ = pd.read_csv(iu, dtype={"key": str})
    U_ = U_[U_.opt == "CO2 capture (NGCC)"]
    orr = pd.read_csv(S.parent / "data/units.csv", dtype={"key": str}).set_index("key").oris
    U_["oris"] = U_.key.map(orr)
    g_ = U_.dropna(subset=["oris"]).groupby(["pair", "fam", "rule", "theta", "oris", "tau"]).x.agg(["min", "max"])
    check("NGCC capture: one decision per plant (equal shares of its components)",
          ((g_["max"] - g_["min"]) < 1e-6).all() if len(g_) else True, len(g_))
rpf = S / "renewable_reinvestment/data/renewable_portfolio.csv"
if rpf.exists():  # nonempty NGCC population: selected plants in the portfolio export
    V_ = pd.concat([pd.read_csv(rpf, dtype={"key": str}),  # portfolios, their unit exports and rounded allocations
                    pd.read_csv(S / "renewable_reinvestment/data/portfolio_units.csv", dtype={"key": str}),
                    pd.read_csv(S.parent / "data/intervention_units_rounded.csv", dtype={"key": str})])
    for c_ in ("re", "co2_eps", "basis", "label", "variant"):
        V_[c_] = V_[c_].fillna("-") if c_ in V_ else "-"
    V_ = V_[V_.opt == "CO2 capture (NGCC)"]
    orr = pd.read_csv(S.parent / "data/units.csv", dtype={"key": str}).set_index("key").oris
    V_["oris"] = V_.key.map(orr)
    OY = pd.read_csv(S.parent / "data/option_year.csv", dtype={"key": str})  # components with an option in the
    OY = OY[OY.opt == "CO2 capture (NGCC)"].assign(oris=lambda d_: d_.key.map(orr))  # case and commissioning year
    nmem = OY.groupby(["case", "oris", "t"]).key.nunique()
    from rtf import hi as HI_
    gv = V_.dropna(subset=["oris"]).groupby(["pair", "fam", "rule", "theta", "re", "co2_eps", "basis", "label",
                                              "variant", "oris", "tau"]).x.agg(["min", "max", "size"])
    full_ = gv.reset_index().apply(lambda r: r["size"] == nmem.get((HI_[r.pair], r.oris, int(r.tau)), -1), axis=1)
    check("NGCC capture in portfolios: nonempty, equal component shares, complete plant membership",
          len(gv) > 0 and ((gv["max"] - gv["min"]) < 1e-6).all() and full_.all(), (len(gv), int((~full_).sum())))
RU = S.parent / "data/intervention_units_rounded.csv"
if RU.exists():  # every rounded allocation is whole and no rounded result exceeds its LP bound
    RU_ = pd.read_csv(RU)
    IR = pd.read_csv(S.parent / "data/intervention_results.csv")
    ir = IR[IR.integer.astype(bool) & IR.coverage.notna()]
    check("whole units: every released rounded allocation has shares 0 or 1; rounded <= LP stage-1 bound",
          len(RU_) > 0 and np.allclose(RU_.x, RU_.x.round(), atol=1e-6)
          and (ir.coverage <= ir.lp_upper_coverage + 1e-7).all() and (ir.lp_upper_status == 0).all(),
          (len(RU_), int((ir.coverage > ir.lp_upper_coverage + 1e-7).sum())))
    LO = pd.read_csv(S.parent / "data/prudent_loo.csv")
    check("prudent leave-one-out: no relaxation reports less than the prudent result (incumbent carried)",
          (LO.coverage >= LO.coverage.iloc[0] - 1e-9).all(), LO.coverage.round(4).tolist())

R = pd.DataFrame(T)
(S / "checks").mkdir(exist_ok=True)
R.to_csv(S / "checks/extension_tests.csv", index=False)
print(R.to_string())
print(f"{R.passed.sum()}/{len(R)} passed")
sys.exit(0 if R.passed.all() else 1)
