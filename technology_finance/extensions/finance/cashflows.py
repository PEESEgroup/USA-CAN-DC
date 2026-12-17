"""Calendar-year cash flows of the selected abatement projects under explicit financing regimes.

The allocation model (scripts/model.py) charges an annualised capital cost (EPA RCA capital charge rate 14.3% x total
project cost, which already includes AFUDC, i.e. interest during construction) from commissioning on. That is an
economic annual cost, not a contract. Here the selected projects of a solve are laid out year by year:

  calendar mapping of the funds: the allocation's window weights 2/2/2/1 are seven calendar years: model year 2030
  represents 2029-2030, 2032 -> 2031-2032, 2034 -> 2033-2034, 2035 -> 2035 (model.CAL). No fund money exists before
  2029 and none after 2035 is assumed; the calendar receipts equal the allocation ledger exactly (checked).
  commissioning: the calendar year a project starts operating (model.comm_year: the first year of its model period,
  not before its earliest operating year).
  construction: ordered in 2027 at the earliest; capital spent evenly over the EPA lead time (2-3 years, CCS 4-6,
  wind 3, PV 2) before the commissioning year chosen by the allocation.
  principal: the physical investment (retrofits: EPA total project cost incl. AFUDC; wind/PV: overnight capital and
  site cost of the commissioning year, without the ReEDS financing multiplier, which is an economic adjustment).
Regimes
  loan      capital borrowed as spent (developer pre-commitment or a financing entity), repaid as an annuity at the
            real rate r over min(life, term) years from commissioning; AFUDC is in the project cost, so no further
            construction interest is added. Reports payments within 2027-2035, principal outstanding at the end of
            2035 and the present value (2035) of payments after 2035.
  cash      capital paid in cash from the accumulated fund: a project may start construction only when the fund
            balance covers its capital; start dates are pushed back and late projects fall outside 2035.
  annualised  the allocation model's convention (14.3% of TPC per year in service), for reference.
O&M (fixed, variable, CO2 transport and storage, replacement energy) is paid in the year it occurs. Parameters are
transparent scenario values, not committed finance.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TF = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(TF))
from model import CONST, OPT, CCR_EPA, CAL, COUNTRY, RETIRE, ORIS, PG  # noqa: E402
from rtf import hi, years  # noqa: E402

YEARS_CAL = list(range(2027, 2036))


def annuity(r, n):
    return r / (1 - (1 + r) ** -n) if r > 0 else 1.0 / n


def project_table(sc, det, re_table=None):
    """One row per selected project: capex, lead, life, commissioning, annual O&M by calendar year."""
    X = det["X"]
    o = OPT[OPT.case == hi[sc.pair]]
    rows = []
    for k, a, x, tau, cm, st in zip(X.key, X.opt, X.x, X.tau, X.comm, X.st):
        cm = int(cm)
        if x <= 1e-9:
            continue
        if str(a).startswith("RE "):
            r = re_table["re"].loc[k]
            lead = 3 if r.tech == "wind-ons" else 2
            fom = float(re_table.get("fom_tau", {}).get((k, tau), r.fom_usd_yr))  # commissioning year
            om = {t: fom * x for t in YEARS_CAL}
            ov = float(re_table.get("overnight_tau", {}).get((k, tau), r.capex_usd))
            rows.append(dict(key=k, opt=a, st=st, x=x, tau=tau, comm=cm, capex=ov * x, lead=lead, life=30, om=om,
                             retire=9999, grp=f"{k}|{a}|{tau}"))
            continue
        c = CONST.loc[(str(k), a)]
        c = c.iloc[0] if isinstance(c, pd.DataFrame) else c
        oy = o[(o.key.astype(str) == str(k)) & (o.opt == a)].set_index("t")
        us = (re_table or {}).get("unit_scale", {}).get(str(k))  # throughput costs x (1 - phi) at the verified
        thr = (oy.vom + oy.ts + oy.repl)                         # allocation's displacement
        if us is not None:
            thr = thr * pd.Series(dict(zip(years, us))).reindex(thr.index).fillna(1.0)
        omy = (oy.fom + thr) * x
        ret = int(RETIRE[str(k)]) if str(k) in RETIRE.index else 9999
        om = {t: float(omy.get(CAL.get(t, t), 0.0)) if t < ret else 0.0 for t in YEARS_CAL}  # none after retirement
        life = int(c["life"])
        # one physical project: an NGCC plant's components, or the inventory records of one boiler
        if a == "CO2 capture (NGCC)" and str(k) in ORIS.index and pd.notna(ORIS[str(k)]):
            grp = f"ORIS{int(ORIS[str(k)])}|{a}|{tau}"
        else:
            grp = f"{PG.get(str(k), 'key' + str(k))}|{a}|{tau}"
        if str(k) in RETIRE.index:  # debt cannot outlive the unit: term capped at its remaining operating life
            life = max(min(life, int(RETIRE[str(k)]) - cm), 1)
        rows.append(dict(key=k, opt=a, st=st, x=x, tau=tau, comm=cm, capex=float(oy.cap_annual_tpc.max()) * x,
                         lead=int(c["lead"]), life=life, om=om, retire=ret, grp=grp))
    return pd.DataFrame(rows)


def pool_of(sc, st):
    if sc.rule == "local":
        return st
    if sc.rule == "national":
        return COUNTRY.get(st, st)
    return "ALL"


def fund_by_year(sc, out_ledger, by_pool=False):
    """Fund inflow (theta x GVA base + levy) by calendar year (and funding pool), from the model's ledger; the
    calendar total equals the ledger total."""
    L = out_ledger.copy()
    L["per_yr"] = (L.fund_usd + L.levy_usd) / L.w.replace(0, np.nan)
    L["pool"] = [pool_of(sc, s_) for s_ in L.st]
    if not by_pool:
        by_t = L.groupby("t").per_yr.sum()
        f = {y: float(by_t.get(CAL[y], 0.0)) if y in CAL else 0.0 for y in YEARS_CAL}
        tot = float((L.fund_usd + L.levy_usd).sum())
        assert abs(sum(f.values()) - tot) <= 1e-6 * max(tot, 1.0), (sum(f.values()), tot)
        return f
    by = L.groupby(["pool", "t"]).per_yr.sum()
    return {pl: {y: float(by.get((pl, CAL[y]), 0.0)) if y in CAL else 0.0 for y in YEARS_CAL}
            for pl in L.pool.unique()}


def loan(P, r=0.05, term=20):
    rows = []
    for p in P.itertuples():
        start = max(2027, p.comm - p.lead)
        n = max(p.comm - start, 1)
        draw = {start + j: p.capex / n for j in range(n)}
        N = min(p.life, term)
        pay = p.capex * annuity(r, N)
        for y in YEARS_CAL:
            rows.append(dict(key=p.key, opt=p.opt, year=y, capex_drawn=draw.get(y, 0.0),
                             debt_service=pay if p.comm <= y < p.comm + N else 0.0,
                             om=p.om.get(y, 0.0) if y >= p.comm else 0.0))
        # obligations after 2035
        left = max(p.comm + N - 2036, 0)
        paid_n = max(min(2036 - p.comm, N), 0)
        bal = p.capex * (1 + r) ** paid_n - pay * (((1 + r) ** paid_n - 1) / r if r > 0 else paid_n)
        rows.append(dict(key=p.key, opt=p.opt, year=2036, principal_outstanding=max(bal, 0.0),
                         payments_after_2035=pay * left, years_left=left))
    return pd.DataFrame(rows)


def _path(order, started, fund, y0, bal0):
    """Balances from the end of year y0 to 2035 with the started projects' O&M and no further starts."""
    bal, path = bal0, []
    for y in YEARS_CAL:
        if y <= y0:
            continue
        bal += fund.get(y, 0.0)
        bal -= sum(p["om"].get(y, 0.0) for p in order if p["pid"] in started and started[p["pid"]] + p["lead"] <= y)
        path.append(bal)
    return path


def cash(P, fund_pools, sc):
    """Cash-only procurement in each funding pool (region for local, country for national, all for continental):
    a project starts construction only when its pool's balance pays its whole capital and the pool can still pay the
    O&M of every started project in every later year to 2035 (forward check); projects go in the allocation's order
    (commissioning year, then size) and never earlier than planned. Returns the delay, the projects that cannot start
    by 2035 and the lowest annual balance (>= 0 by construction)."""
    P = P.assign(pid=P.grp if "grp" in P else [f"{k}|{a}|{t}" for k, a, t in zip(P.key, P.opt, P.tau)])
    P["pool"] = [pool_of(sc, s_) for s_ in P.st]
    if "retire" not in P:
        P["retire"] = 9999
    # physical projects: components of one plant / records of one boiler start together; a project
    # whose pool spans several regions (continental) is one project, else the first member's pool
    G = P.groupby("pid").agg(comm=("comm", "min"), lead=("lead", "max"), capex=("capex", "sum"),
                             retire=("retire", "min"), pool=("pool", "first"),
                             om=("om", lambda s: {y: sum(d.get(y, 0.0) for d in s) for y in YEARS_CAL})).reset_index()
    started, end_bal, min_bal = {}, 0.0, np.inf
    for pl, Pp in G.groupby("pool"):
        fund = fund_pools.get(pl, {y: 0.0 for y in YEARS_CAL})
        order = Pp.sort_values(["comm", "capex"]).to_dict("records")
        bal = 0.0
        for y in YEARS_CAL:
            bal += fund.get(y, 0.0)
            bal -= sum(p["om"].get(y, 0.0) for p in order if started.get(p["pid"], 9999) + p["lead"] <= y)
            for p in order:
                if p["pid"] in started:
                    continue
                if y + p["lead"] >= p["retire"]:  # would come into service on or after the unit retires
                    continue
                if y >= max(2027, p["comm"] - p["lead"]) and bal >= p["capex"]:  # never earlier than planned
                    trial = dict(started, **{p["pid"]: y})
                    if min(_path(order, trial, fund, y, bal - p["capex"]) or [0.0]) >= -1e-6:
                        bal -= p["capex"]
                        started[p["pid"]] = y
            min_bal = min(min_bal, bal)
        end_bal += bal
    res = []
    for p in P.sort_values(["comm", "capex"]).to_dict("records"):
        s = started.get(p["pid"])  # members of a physical project share its start
        on = s + p["lead"] if s is not None else None
        res.append(dict(key=p["key"], opt=p["opt"], tau_model=p["tau"], comm_model=p["comm"], start_cash=s,
                        online_cash=on, delay_years=(on - p["comm"]) if on is not None else np.nan,
                        in_service_by_2035=on is not None and on <= 2035, capex=p["capex"], pool=p["pool"],
                        retire=p.get("retire", 9999), project=p["pid"]))
    return pd.DataFrame(res), end_bal, min_bal


def summarise(sc, out, det, re_table=None, r=0.05, term=20):
    P = project_table(sc, det, re_table)
    if P.empty:
        return dict(n_projects=0), None, None
    fund = fund_by_year(sc, det["ledger"])
    Ln = loan(P, r, term)
    C, end_bal, min_bal = cash(P, fund_by_year(sc, det["ledger"], by_pool=True), sc)
    # counts and delays per physical project (a boiler group or NGCC plant, by option and commissioning year), not
    # per inventory record
    CP = C.groupby("project")[["in_service_by_2035", "delay_years", "start_cash"]].agg(lambda s_: s_.iloc[0])
    y = Ln[Ln.year <= 2035].groupby("year")[["capex_drawn", "debt_service", "om"]].sum()
    tail = Ln[Ln.year == 2036]
    s = dict(n_projects=len(P), capex_usd=float(P.capex.sum()),
             fund_2029_2035_usd=float(sum(fund.values())),
             loan_debt_service_2027_2035_usd=float(y.debt_service.sum()), om_2027_2035_usd=float(y.om.sum()),
             loan_principal_outstanding_2035_usd=float(tail.principal_outstanding.sum()),
             loan_payments_after_2035_usd=float(tail.payments_after_2035.sum()),
             loan_max_years_left=int(tail.years_left.max()),
             annualised_model_cost_usd_per_yr=float(out["cost_usd_per_yr"]),
             n_physical_projects=int(C.project.nunique()),
             cash_projects_in_service_by_2035=int(CP.in_service_by_2035.sum()),
             cash_capex_in_service_share=float(C.loc[C.in_service_by_2035, "capex"].sum() / C.capex.sum()),
             cash_mean_delay_years=float(CP.delay_years.mean()),
             cash_projects_never_started=int(CP.start_cash.isna().sum()), cash_end_balance_usd=float(end_bal),
             cash_min_balance_usd=float(min_bal),
             r=r, term=term)
    y = y.reset_index()
    y["fund"] = y.year.map(fund)
    y["net_loan_regime"] = y.fund - y.debt_service - y.om
    # affordability under the illustrated loan: cumulative fund minus debt service and O&M
    cum = y.net_loan_regime.cumsum()
    s["loan_window_net_usd"] = float(cum.iloc[-1])
    s["loan_max_cum_deficit_usd"] = float(max(0.0, -cum.min()))
    # interest during construction on wind/solar overnight cost (retrofit total project cost already includes it)
    re_ = P[P.opt.astype(str).str.startswith("RE ")]
    s["re_overnight_usd"] = float(re_.capex.sum())
    s["re_idc_usd"] = float(sum(p.capex / p.lead * sum((1 + r) ** (p.lead - j - 0.5) - 1 for j in range(p.lead))
                                for p in re_.itertuples()))
    return s, y, C


CASES = [("C5", "HEALTH", 0.01), ("C5", "HEALTH", 0.05), ("C5", "SO2", 0.01), ("C4", "HEALTH", 0.01),
         ("Xdefault", "HEALTH", 0.01), ("Xdefault", "CO2", 0.05), ("Xdefault", "CO2", 0.10)]


def main():
    from model import Scenario, solve
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(exist_ok=True)
    S, Y, PR = [], [], []
    for pair, fam, th in CASES:
        for rule in ("local", "continental"):
            for ts in ("upgrade", "extended"):
                for r, term in ((0.05, 20), (0.03, 20), (0.08, 15)):
                    sc = Scenario(pair=pair, fam=fam, rule=rule, theta=th, techset=ts)
                    out, det = solve(sc)
                    key = dict(pair=pair, fam=fam, rule=rule, theta=th, techset=ts, status=out["status"])
                    s, y, C = summarise(sc, out, det, r=r, term=term)
                    S.append(dict(key, coverage=out["coverage"], **s))
                    if y is not None and (r, term) == (0.05, 20):
                        Y.append(y.assign(**key))
                        PR.append(C.assign(**key))
    pd.DataFrame(S).to_csv(out_dir / "financing_cashflows.csv", index=False, float_format="%.8g")
    pd.concat(Y).to_csv(out_dir / "financing_cashflows_years.csv", index=False, float_format="%.8g")
    pd.concat(PR).to_csv(out_dir / "financing_projects_cash_regime.csv", index=False, float_format="%.8g")
    print(pd.DataFrame(S)[["pair", "fam", "rule", "theta", "techset", "r", "term", "n_projects", "capex_usd",
                           "fund_2029_2035_usd", "loan_principal_outstanding_2035_usd",
                           "loan_payments_after_2035_usd", "cash_capex_in_service_share",
                           "cash_mean_delay_years"]].round(3).to_string())


if __name__ == "__main__":
    main()
