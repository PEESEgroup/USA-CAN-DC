"""Technology-finance allocation model (LP; whole-unit retrofits by LP rounding to a feasible lower bound), HiGHS/scipy.

Decision variables (one comparison, one scenario)
  x[j, tau]   share of unit-option j commissioned in solve year tau (0..1; 0 or 1 per physical boiler after LP rounding)
  z[g]        tonnes covered of target group g = (pollutant, region[, year]). SO2 and NOx: the positive cumulative
              (or, as a variant, annual) increase of the source region, no offsets between regions; CO2: one
              continental target, the positive net increase of the two countries together
  out/in[s,t] GVA-linked funds sent to / received from the country pool (rules national and continental)
  g[k,k',t]   transfer between the two country pools (continental rule; loss phi_cb)
  lev         uniform contribution (USD per MWh of the levy base), optional
  theta       funding share of positive GVA, optional (when solving for the required share)
Constraints
  at most one option per unit and pollutant family over all commissioning years (CO2 capture, which carries any
  missing FGD and SCR, excludes the unit's other options); abatement and cost only in the calendar years of each
  period from the commissioning year on (comm_year, op_share: the 2030 period covers 2029-2030, so an option that can
  operate only from 2030 counts for one of its two years);
  z[g] <= target[g]; z[g] <= abatement located in the region of g (in year t of g for annual targets);
  budget of each region-year: cost of options in service <= theta*GVA+ + transfers received - sent (+ local levy);
  country pool: transfers paid out <= transfers received (+ levy, + cross-border receipts net of loss).
  banking (default): unspent funds of a region may be carried to its later periods (no interest).
Objective, lexicographic: (1) maximise covered tonnes (joint SO2+NOx: covered tonnes valued at the state's marginal
health damage), or minimise theta or the levy for a required coverage; (2) minimise window-weighted cost at that
optimum, which picks the cost-minimal technology mix without arbitrary penalty weights; (3) minimise transfers
and carry-over at that coverage and cost (no circular flows in the ledger).
Money is window-weighted (calendar weights 2/2/2/1, 2029-2035): dividing by the sum of weights (7) gives USD per year.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from rtf import DATA, hi, years, windows

# calendar year -> model period: each solve year stands for the calendar years since the previous solve (2029-2035)
CAL = {2029: 2030, 2030: 2030, 2031: 2032, 2032: 2032, 2033: 2034, 2034: 2034, 2035: 2035}
CAL6 = CAL  # former name, kept for importers
UNITS = pd.read_csv(DATA / "units.csv", dtype={"key": str}).set_index("key")
RETIRE = UNITS.RetireYear.fillna(9999).astype(int)
ORIS = UNITS.oris
CALY = {t: [y for y, p in CAL.items() if p == t] for t in sorted(set(CAL.values()))}  # model period -> years


def comm_year(first, tau):
    """Calendar year in which an option commissioned in model period tau starts operating: the first year of the
    period, but not before its earliest operating year (order year plus lead time, or IPM availability)."""
    return max(int(first), min(CALY.get(tau, [tau])))


def op_share(c, t):
    """Share of the calendar years of model period t in which an option operating from calendar year c is in service."""
    ys = CALY.get(t, [t])
    return sum(y >= c for y in ys) / len(ys)


# funding-priority orders for rounding partially built projects (key: larger = rounded up first)
PRIORITY = {"share": lambda gx, val, cap: (lambda g: (gx[g], val[g])),
            "value": lambda gx, val, cap: (lambda g: (val[g], gx[g])),
            "small": lambda gx, val, cap: (lambda g: (-cap[g], val[g])),
            "remaining": lambda gx, val, cap: (lambda g: (-(1 - gx[g]) * cap[g], val[g]))}
ROUND_ORDERS = ("share", "value", "small", "remaining")  # whole-unit lower bound: best of the four roundings


def survival(k, t):
    """Share of the calendar years of model period t in which record k is still in service (ReEDS retirement year:
    in service in the years before it). Annual benefits and costs are counted only for those years."""
    if k not in RETIRE.index:
        return 1.0
    ys = CALY.get(t, [t])
    return sum(y < int(RETIRE[k]) for y in ys) / len(ys)


def annuity(r, n):
    return r / (1 - (1 + r) ** -n) if r > 1e-9 else 1.0 / n


def _r_implied(chg, n=15):
    lo, hi_ = 0.0, 1.0
    for _ in range(80):
        m = (lo + hi_) / 2
        lo, hi_ = (m, hi_) if annuity(m, n) < chg else (lo, m)
    return (lo + hi_) / 2


def life_charge(crf, life_left, book=15):
    """Annual capital charge when the unit retires before the book life of the charge rate (EPA: 15 years): the same
    implied rate, recovered over the remaining years (stranded capital is charged inside the window)."""
    if life_left >= book:
        return crf
    r0 = 0.0 if crf <= 1.0 / book + 1e-12 else _r_implied(crf, book)
    return annuity(r0, max(life_left, 1)) / annuity(r0, book) * crf

WINDOWS = {"full": windows["full"], "short": windows["short"], "end": [0, 0, 0, 1]}
OPT = pd.read_csv(DATA / "option_year.csv", dtype={"key": str})
CONST = pd.read_csv(DATA / "options.csv", dtype={"key": str}).set_index(["key", "opt"])
PG = CONST.pg.groupby(level=0).first()  # record -> physical boiler (options.py)
FIRST = CONST["first"].groupby(level=[0, 1]).first()
FB = pd.read_csv(DATA / "funding_base.csv")
MD = pd.read_csv(DATA / "marginal_damages.csv")
COUNTRY = FB.groupby("st").country.first()
EXTENDED = {"Wet FGD replacement"}
UPGRADE = {"Wet FGD upgrade"}
CCR_EPA = 0.143  # EPA RCA capital charge rate (Notes!A5: blended utility/merchant, 15-year book life)
FAMS = {"SO2": ["SO2"], "NOX": ["NOX"], "CO2": ["CO2"], "HEALTH": ["SO2", "NOX"], "MULTI": ["SO2", "NOX", "CO2"]}
DAMAGE_FAMS = ("HEALTH", "MULTI")


@dataclass
class Scenario:
    pair: str = "C5"
    fam: str = "SO2"  # SO2, NOX, CO2 or HEALTH (joint SO2+NOx, damage-weighted, one shared fund)
    rule: str = "local"  # none (no budget limit), local, national, continental
    theta: float = 0.01
    basis: str = "both_va"  # both_va, dc_va, direct_va
    attrib: str = "eg"  # eg (eGRID-weighted) or uni (uniform model rate)
    crf: float = CCR_EPA
    capex_mult: float = 1.0
    paygo: bool = False
    phi_d: float = 0.0
    phi_cb: float = 0.0
    levy: str = ""  # "", "dc" (data-centre developers, per MWh of positive DC consumption change), "dc_ws" (+ W&S)
    target_share: float = None
    req_t: float = None  # required covered tonnes (USD of damage for HEALTH); overrides target_share
    solve_for: str = "coverage"  # coverage, levy, theta
    integer: bool = False
    exclude_funds: tuple = ()
    co2_case: str = "CO2"  # CO2 (central replacement factor), CO2_low, CO2_high
    annual_target: bool = False
    window: str = "full"
    upg_mult: float = 1.0  # T1 upgrade capital cost multiplier (33/70 to 138.59/70 USD/kW evidence range); FOM too
    upg_eta: float = 0.98  # T1 removal after the upgrade (0.96: the performance of the lower-cost evidence cases)
    upg_src: str = "all"  # T1 eligibility: all (annual, tested or design eta0) or annual (EIA-923 annual measured only)
    remlife: bool = True  # capital charge recovered over the remaining life when the unit retires within the book life
    crf_life: int = 15  # book life of the capital charge rate (EPA 14.3%: 15 years)
    techset: str = "upgrade"  # strict (T0, IPM 2023), upgrade (T1, central), extended (T2, + full replacement), replace
    lead_extra: int = 0  # years added to the earliest commissioning year (construction-delay sensitivity)
    cr: str = "ACS"  # concentration-response for the HEALTH weights
    md_mode: str = "proxy"  # weights of regions without a health-module value: proxy, proxy_low/high, health47, physical
    instant: bool = False
    banking: bool = True  # the fund may carry unspent money forward to later periods (trust fund); False: no carry
    re: str = "none"  # none (retrofits only), only (additional wind/solar only), joint (both, one budget)
    extra: str = ""  # tag of data/extra_<tag>.pkl with the wind/solar options and the retrofit scaling (1-phi)
    incumbent: tuple = ()  # whole units: a feasible rounded allocation of a nested (tighter) scenario, (key, opt, tau,
    # share) tuples; it is offered to the rounding as a candidate, so relaxing a constraint cannot lower the result
    fixed: tuple = ()  # (key, opt, tau, share) of every option, wind/solar included: funding check of a given
    # allocation (all shares fixed, covered tonnes free): stage 1 is feasible iff budgets, pools and carry-over hold
    fixed_levy: float = None  # with fixed: the contribution rate held at its reported value
    co2_eps: float = 0.0  # MULTI: covered CO2 >= co2_eps * CO2 target; SO2+NOx damage maximised (epsilon-constraint)
    tag: str = ""


def weights(sc):
    return dict(zip(years, WINDOWS[sc.window]))


def targets(sc, p):
    """Target tonnes keyed by (region, year or 0)."""
    f = FB[FB.pair == sc.pair].copy()
    f["w"] = f.t.map(weights(sc))
    if p == "CO2":
        return pd.Series({("ALL", 0): max(float((f[p] * f.w).sum()), 0.0)})
    if sc.annual_target:  # one target per calendar year: the positive change of the solve year standing for it
        f = f[f.w > 0]
        rows = [(s, y, max(float(e), 0.0)) for s, tt, e in zip(f.st, f.t, f[p]) for y in CALY.get(tt, [tt])]
        v = pd.Series({(s, y): e for s, y, e in rows if e > 0}, dtype=float)
        if len(v):
            v.index = pd.MultiIndex.from_tuples(v.index)
        return v
    v = (f[p] * f.w).groupby(f.st).sum().clip(lower=0)
    v.index = pd.MultiIndex.from_arrays([v.index, [0] * len(v)])
    return v[v > 0]


def build(sc):
    case = hi[sc.pair]
    pols = FAMS[sc.fam]
    o = OPT[(OPT.case == case) & OPT.fam.isin(pols)].copy()
    if sc.techset == "strict":  # T0: EPA IPM 2023 options only
        o = o[~o.opt.isin(EXTENDED | UPGRADE)]
    elif sc.techset == "upgrade":  # T1: T0 + evidence-calibrated upgrade of existing wet scrubbers
        o = o[~o.opt.isin(EXTENDED)]
    elif sc.techset == "replace":  # T0 + full replacement only (extended set)
        o = o[~o.opt.isin(UPGRADE)]
    # "extended" (T2): T0 + upgrade + replacement (at most one SO2 option per unit)
    upg = o.opt.isin(UPGRADE)
    if sc.upg_mult != 1.0:  # capital and the maintenance cost defined as 1.5% of it
        o.loc[upg, "cap_annual_tpc"] *= sc.upg_mult
        o.loc[upg, "fom"] *= sc.upg_mult
    if sc.capex_mult != 1.0:  # upgrade maintenance is defined as 1.5% of capital, so it follows capital
        o.loc[upg, "fom"] *= sc.capex_mult
    if sc.upg_src == "annual":
        e0s = CONST.eta0_source.groupby(level=[0, 1]).first()
        keep = [not u or str(e0s.get((k, a), "")).startswith("EIA-923 8C annual") for k, a, u in zip(o.key, o.opt, upg)]
        o = o[keep]
        upg = o.opt.isin(UPGRADE)
    if sc.upg_eta != 0.98:  # 96% performance: abatement recomputed with the outlet floor in options.py
        assert abs(sc.upg_eta - 0.96) < 1e-9, "only the 96% variant is precomputed"
        e0 = CONST.eta0.groupby(level=[0, 1]).first()
        f = np.array([max(sc.upg_eta - float(e0.get((k, a), 0.98)), 0.0) / max(0.98 - float(e0.get((k, a), 0.0)), 1e-9)
                      if u else 1.0 for k, a, u in zip(o.key, o.opt, upg)])
        for c_ in ("SO2", "SO2_uni"):
            o.loc[upg, c_] = o.loc[upg, c_ + "_96" if c_ == "SO2" else "SO2_96_uni"]
        o.loc[upg, "vom"] *= np.minimum(f[upg.values], 1.0)  # reagent and power scale with the removal share
    for p in pols:
        col = p if sc.attrib == "eg" else p + "_uni"
        if p == "CO2" and sc.co2_case != "CO2":
            col = sc.co2_case
        o["A_" + p] = o[col]
    o["cost_om"] = o.fom + o.vom + o.ts + o.repl
    o["tpc"] = o.cap_annual_tpc * sc.capex_mult
    jobs = o.groupby(["key", "opt"]).first()[["st", "country", "fam"]].reset_index()
    jobs["first"] = [int(FIRST.get((k, a), 2030)) + sc.lead_extra for k, a in zip(jobs.key, jobs.opt)]
    if sc.instant:  # counterfactual without construction lead time: every option could operate from 2029
        jobs["first"] = min(CAL)
    idx = ["key", "opt"]
    A = {p: o.pivot_table(index=idx, columns="t", values="A_" + p, aggfunc="sum").reindex(columns=years).fillna(0)
         for p in pols}
    C = o.pivot_table(index=idx, columns="t", values="cost_om", aggfunc="sum").reindex(columns=years).fillna(0)
    TPC = o.groupby(idx).tpc.max()
    present = o.pivot_table(index=idx, columns="t", values="G", aggfunc="sum").reindex(columns=years)
    o["cost_thr"] = o.vom + o.ts + o.repl  # throughput costs: scale with the generation a retrofit still treats
    C.attrs["thr"] = o.pivot_table(index=idx, columns="t", values="cost_thr", aggfunc="sum").reindex(
        columns=years).fillna(0)
    return jobs, A, C, TPC, present


def solve(sc):
    jobs, A, C, TPC, present = build(sc)
    pols = FAMS[sc.fam]
    W = weights(sc)
    wv = np.array([W[t] for t in years])
    f = FB[FB.pair == sc.pair].set_index(["st", "t"])
    base = f[sc.basis].clip(lower=0).copy()
    if sc.exclude_funds:
        base[base.index.get_level_values(0).isin(sc.exclude_funds)] = 0.0
    levbase = None
    if sc.levy:
        levbase = f.d_dc_MWh.clip(lower=0)
        if sc.levy == "dc_ws":  # one rate on the positive change of wind+solar output together
            levbase = levbase + f.d_ws_MWh.clip(lower=0)
        elif sc.levy == "dc_w_pv":  # one rate, each payer on its own positive change (wind and PV separately)
            levbase = levbase + f.d_wind_MWh.clip(lower=0) + f.d_pv_MWh.clip(lower=0)
    states = sorted(set(jobs.st) | set(base.index.get_level_values(0)))
    countries = ["USA", "CAN"]
    groups, gval = [], []
    mdc = MD[MD.case == hi[sc.pair]]
    md = mdc.set_index(["st", "pollutant"])[sc.cr]
    # source regions without a ReEDS health-module weight (CT, Canadian provinces): md_mode "proxy" = median of the 47
    # US states with weights (damage-proxy-weighted coverage), proxy_low / proxy_high = 25th / 75th percentile,
    # "health47" = no weight (the target is the 47-state health-weighted target, the paper's health coverage),
    # "physical" = every tonne of SO2 and NOx weighted 1 (unweighted)
    q = {"proxy": 0.5, "proxy_low": 0.25, "proxy_high": 0.75}.get(sc.md_mode, 0.5)
    md_us = mdc.groupby("pollutant")[sc.cr].quantile(q)
    if sc.md_mode == "health47":
        md_us = md_us * 0.0
    for p in pols:
        for (s, t), v in targets(sc, p).items():
            groups.append((p, s, t, float(v)))
            if sc.fam in DAMAGE_FAMS:
                gval.append(0.0 if p == "CO2" else (1.0 if sc.md_mode == "physical" else
                                                     float(md.get((s, p), md_us[p]))))
            else:
                gval.append(1.0)
    gval = np.array(gval)
    xv = [(r.key, r.opt, tau, r.st, r.fam) for r in jobs.itertuples() for tau in years
          if max(CALY[tau]) >= r.first and pd.notna(present.loc[(r.key, r.opt), tau])]
    FJ = dict(zip(zip(jobs.key, jobs.opt), jobs["first"]))
    EX = None
    if sc.re == "only":
        xv = []
    if sc.re in ("only", "joint"):
        import pickle
        EX = pickle.loads((DATA / f"extra_{sc.extra}.pkl").read_bytes())
        for r in EX["re"].itertuples():
            xv += [(r.cand, "RE " + r.tech, tau, r.st, "RE") for tau in years if max(CALY[tau]) >= r.first]
            FJ.update({(r.cand, "RE " + r.tech): int(r.first)})
    isre = np.array([x[4] == "RE" for x in xv], dtype=bool)
    nx, nz = len(xv), len(groups)
    budgeted = sc.rule != "none"
    pooled = budgeted and sc.rule in ("national", "continental")
    tr_out = [(s, t) for s in states for t in years] if pooled else []
    tr_g = [(a, b, t) for a in countries for b in countries if a != b for t in years] \
        if sc.rule == "continental" else []
    ox, oz = 0, nx
    oo = nx + nz
    oi = oo + len(tr_out)
    og = oi + len(tr_out)
    carry = [(s, t) for s in states for t in years[:-1]] if (sc.rule != "none" and sc.banking) else []
    oc = og + len(tr_g)
    n = oc + len(carry) + 2
    i_lev, i_th = n - 2, n - 1
    rows, cols, vals, lo, up = [], [], [], [], []
    nr = [0]

    def add(entries, lb, ub, scale=1.0):
        for c_, v in entries:
            rows.append(nr[0])
            cols.append(c_)
            vals.append(v * scale)
        lo.append(lb * scale)
        up.append(ub * scale)
        nr[0] += 1

    M = 1e-6  # money rows in million USD (numerical scaling; transfer variables stay in USD per year)

    by = {}
    for i, (k, a, tau, s, fam) in enumerate(xv):
        by.setdefault((k, fam), []).append(i)
    for (k, fam), ids in by.items():
        ent = [(ox + i, 1.0) for i in ids]
        if fam != "CO2":
            ent += [(ox + i, 1.0) for i in by.get((k, "CO2"), [])]
        add(ent, -np.inf, 1.0)
    if EX is not None:  # tier 2 of a zone x technology only after (at most as much as) tier 1
        for (k, fam), ids in by.items():
            if fam == "RE" and k.endswith("|T2") and (k[:-1] + "1", "RE") in by:
                add([(ox + i, 1.0) for i in ids] + [(ox + i, -1.0) for i in by[(k[:-1] + "1", "RE")]], -np.inf, 0.0)
    # NGCC capture is one plant-level facility: every component of the plant (ORIS) gets the same share and year
    cc = {}
    for i, (k, a, tau, s, fam) in enumerate(xv):
        if a == "CO2 capture (NGCC)" and k in ORIS.index and pd.notna(ORIS[k]):
            cc.setdefault((int(ORIS[k]), tau), []).append(i)
    plants = {}
    n_eq0 = nr[0]
    for (o_, tau), ids in cc.items():
        plants.setdefault(o_, set()).update(xv[i][0] for i in ids)
    for (o_, tau), ids in cc.items():
        comps = plants[o_]
        have = {xv[i][0]: i for i in ids}
        if len(comps) < 2:
            continue
        ref = sorted(comps)[0]
        for k_ in comps:
            if k_ == ref:
                continue
            if ref in have and k_ in have:
                add([(ox + have[k_], 1.0), (ox + have[ref], -1.0)], 0.0, 0.0)
            elif ref in have:  # a component that cannot be retrofitted in that year blocks the plant
                add([(ox + have[ref], 1.0)], -np.inf, 0.0)
            elif k_ in have:
                add([(ox + have[k_], 1.0)], -np.inf, 0.0)
    n_eq_ngcc = nr[0] - n_eq0
    # one decision per physical boiler: records of the same boiler (ORIS + boiler) share each option's share and year
    pgm = PG
    n_eq0 = nr[0]
    bg = {}
    for i, (k, a, tau, s, fam) in enumerate(xv):
        if fam != "RE" and a != "CO2 capture (NGCC)" and k in pgm.index and not str(pgm[k]).startswith("key"):
            bg.setdefault((pgm[k], a, tau), []).append(i)
    for (_, a, tau), ids in bg.items():
        for i in ids[1:]:
            add([(ox + i, 1.0), (ox + ids[0], -1.0)], 0.0, 0.0)
    n_eq_boiler = nr[0] - n_eq0
    yrs = np.array(years)
    zero = np.zeros(len(years))
    comm = np.array([comm_year(FJ[(k, a)], tau) for k, a, tau, s, fam in xv], dtype=int)
    on = np.array([[op_share(c, t) for t in years] for c in comm]).reshape(nx, len(years))  # in service in period t
    ab0 = {p: np.array([A[p].loc[(k, a)].values if (k, a) in A[p].index else zero
                        for i, (k, a, tau, s, fam) in enumerate(xv)]).reshape(nx, len(years)) for p in pols}
    ab = {p: ab0[p] * on for p in pols}
    # annual targets: in service in calendar year y (from commissioning, before the ReEDS retirement year)
    cyr = sorted(CAL)
    ins = np.array([[float(y >= comm[i] and (fam == "RE" or k not in RETIRE.index or y < int(RETIRE[k])))
                     for y in cyr] for i, (k, a, tau, s, fam) in enumerate(xv)]).reshape(nx, len(cyr))
    xst = np.array([x[3] for x in xv])
    sv = np.array([[1.0 if fam == "RE" else survival(k, t) for t in years] for k, a, tau, s, fam in xv]).reshape(
        nx, len(years))
    for p in pols:
        ab[p] = ab[p] * sv
    abre = {}
    if EX is not None:
        sc_u = EX.get("unit_scale", {})  # retrofit abatement x (1 - share of the unit's generation displaced)
        for i, (k, a, tau, s, fam) in enumerate(xv):
            if fam != "RE" and k in sc_u:
                for p in pols:
                    ab[p][i] = ab[p][i] * sc_u[k]
                    ab0[p][i] = ab0[p][i] * sc_u[k]
        reab = EX["ab"]  # {(cand, pollutant): DataFrame states x years, t/yr}
        for i, (k, a, tau, s, fam) in enumerate(xv):
            if fam == "RE":
                for p in pols:
                    m0 = reab[(k, p)].reindex(columns=years).fillna(0.0)
                    m = m0 * on[i]
                    abre[(i, p)] = m
                    abre[(i, p, "raw")] = m0
                    ab[p][i] = m.sum(axis=0).values
                    ab0[p][i] = m0.sum(axis=0).values
    for gi, (p, s, t, v) in enumerate(groups):
        ids = np.arange(nx) if s == "ALL" else np.where((xst == s) & ~isre)[0]
        if t == 0:
            coef = list((ab[p][ids] * wv).sum(axis=1))
        else:  # annual target of calendar year t: one year of abatement by the options then in service
            coef = list(ab0[p][ids, years.index(CAL[t])] * ins[ids, cyr.index(t)])
        ids = list(ids)
        if s != "ALL":
            for i in np.where(isre)[0]:
                m = abre[(i, p)]
                if s in m.index:
                    ids.append(i)
                    coef.append(float((m.loc[s].values * wv).sum()) if t == 0 else
                                float(abre[(i, p, "raw")].loc[s, CAL[t]]) * ins[i, cyr.index(t)])
        add([(oz + gi, 1.0)] + [(ox + i, -c_) for i, c_ in zip(ids, coef) if c_ != 0], -np.inf, 0.0)
    cost = np.zeros((nx, len(years)))
    capex = np.zeros(nx)
    lead = np.zeros(nx, dtype=int)
    LEAD = CONST["lead"].groupby(level=[0, 1]).first()
    for i, (k, a, tau, s, fam) in enumerate(xv):
        if fam == "RE":  # gross cost of the wind/solar tier: own capital recovery (EX) + fixed O&M, from commissioning
            r = EX["re"].loc[k]
            capex[i] = float(EX.get("capex_tau", {}).get((k, tau), r.capex_usd))
            ann = float(EX.get("ann_tau", {}).get((k, tau), r.ann_cap_usd_yr))
            lead[i] = 3 if r.tech == "wind-ons" else 2
            fom_ = float(EX.get("fom_tau", {}).get((k, tau), r.fom_usd_yr))  # commissioning-year FOM
            cost[i] = (fom_ + (0.0 if sc.paygo else ann)) * on[i]
            continue
        capex[i] = TPC[(k, a)]
        lead[i] = int(LEAD.get((k, a), 3)) + sc.lead_extra
        chg = sc.crf
        if sc.remlife and k in RETIRE.index:
            chg = life_charge(sc.crf, int(RETIRE[k]) - int(comm[i]), sc.crf_life)
        om = C.loc[(k, a)].values
        if EX is not None and k in EX.get("unit_scale", {}):  # VOM, CO2 transport/storage and replacement energy
            om = om - (1.0 - np.asarray(EX["unit_scale"][k])) * C.attrs["thr"].loc[(k, a)].values  # x (1 - phi)
        cost[i] = (om + (0.0 if sc.paygo else chg) * capex[i]) * on[i] * sv[i]

    def draws(i):  # pay-as-you-go: capital drawn evenly over the construction years before commissioning
        c = int(comm[i])
        ys = list(range(c - lead[i], c))
        return {y: capex[i] / len(ys) for y in ys}

    def paid_capex_amt(i, t):
        return sum(v for y, v in draws(i).items() if CAL.get(y) == t)

    if sc.paygo:  # no fund money before 2029: options whose construction starts earlier cannot be paid in cash
        bad = [i for i in range(nx) if min(draws(i)) < min(CAL)]
        for i in bad:
            add([(ox + i, 1.0)], -np.inf, 0.0)

    io = {k: j for j, k in enumerate(tr_out)}
    ic = {k: j for j, k in enumerate(carry)}
    if budgeted:
        for s in states:
            ids = np.where(xst == s)[0]
            for ti, t in enumerate(years):
                ent = [(ox + i, cost[i, ti] * W[t]) for i in ids if cost[i, ti] > 0 and W[t] > 0]
                if sc.paygo:
                    ent += [(ox + i, paid_capex_amt(i, t)) for i in ids if paid_capex_amt(i, t) > 0]
                if pooled:
                    ent += [(oo + io[(s, t)], W[t]), (oi + io[(s, t)], -W[t] * (1 - sc.phi_d))]
                if carry:
                    if ti < len(years) - 1:
                        ent.append((oc + ic[(s, t)], 1.0))
                    if ti > 0:
                        ent.append((oc + ic[(s, years[ti - 1])], -1.0))
                if sc.levy and sc.rule == "local":  # contributions stay in the region where they are raised
                    ent.append((i_lev, -float(levbase.get((s, t), 0.0)) * W[t]))
                b = float(base.get((s, t), 0.0)) * W[t]
                if sc.solve_for == "theta":
                    add(ent + [(i_th, -b)], -np.inf, 0.0, M)
                else:
                    add(ent, -np.inf, sc.theta * b, M)
        if pooled:
            for k in countries:
                for t in years:
                    ent = []
                    for s in states:
                        if COUNTRY.get(s) != k:
                            continue
                        ent += [(oi + io[(s, t)], W[t]), (oo + io[(s, t)], -W[t])]
                        if sc.levy:
                            ent.append((i_lev, -float(levbase.get((s, t), 0.0)) * W[t]))
                    for j, (a, b_, tt) in enumerate(tr_g):
                        if tt == t and a == k:
                            ent.append((og + j, W[t]))
                        if tt == t and b_ == k:
                            ent.append((og + j, -W[t] * (1 - sc.phi_cb)))
                    add(ent, -np.inf, 0.0, M)
    if sc.fam == "MULTI" and sc.co2_eps > 0:
        cg = [gi for gi, g in enumerate(groups) if g[0] == "CO2"]
        add([(oz + gi, 1.0) for gi in cg], sc.co2_eps * sum(groups[gi][3] for gi in cg), np.inf, 1e-6)
    if sc.solve_for in ("levy", "theta"):
        req = sc.req_t if sc.req_t is not None else sc.target_share * float(sum(g[3] * v for g, v in
                                                                                zip(groups, gval)))
        gs = 1.0 / max(gval.max(), 1.0)
        add([(oz + gi, gval[gi]) for gi in range(nz)], req, np.inf, gs)
    Amat = sp.csr_matrix((vals, (rows, cols)), shape=(nr[0], n))
    lb, ub = np.zeros(n), np.full(n, np.inf)
    ub[ox:ox + nx] = 1.0
    ub[oz:oz + nz] = [g[3] for g in groups]
    ub[i_lev] = np.inf if sc.levy else 0.0
    ub[i_th] = 1.0 if sc.solve_for == "theta" else 0.0
    if sc.fixed:  # funding check of a given allocation
        fxm = {(str(k_), a_, int(t_)): float(v_) for k_, a_, t_, v_ in sc.fixed}
        fx = np.array([fxm.get((str(k), a, int(tau)), 0.0) for k, a, tau, s_, fam in xv])
        lb[ox:ox + nx] = ub[ox:ox + nx] = np.clip(fx, 0.0, 1.0)
        lb[oz:oz + nz] = -np.inf
        if sc.fixed_levy is not None and sc.levy:
            lb[i_lev] = ub[i_lev] = sc.fixed_levy
    # whole units (sc.integer): no MILP. The LP is solved (its stage-1 optimum is the upper bound), then partially
    # selected physical projects (boiler group, NGCC plant) are fixed one at a time (dive() below) and the rounded
    # allocation is re-evaluated by the same lexicographic LP with every retrofit share fixed: a feasible lower
    # bound. All solves are linear.
    integ = np.zeros(n)
    wcost = (cost * wv).sum(axis=1) + (np.array([sum(draws(i).values()) for i in range(nx)]) if sc.paygo else 0.0)
    c1 = np.zeros(n)
    if sc.solve_for == "coverage":
        if nz:
            c1[oz:oz + nz] = -gval / gval.max()
    elif sc.solve_for == "levy":
        c1[i_lev] = 1.0
    else:
        c1[i_th] = 1.0
    cons = LinearConstraint(Amat, lo, up)
    opts = dict(disp=False, presolve=True, time_limit=900, mip_rel_gap=1e-4)

    def lexi(lb, ub):
        r1 = milp(c1, constraints=cons, bounds=Bounds(lb, ub), integrality=integ, options=opts)
        if r1.status != 0:  # numerical failure (e.g. HiGHS status 15, unknown model status): retry without presolve
            r1b = milp(c1, constraints=cons, bounds=Bounds(lb, ub), integrality=integ, options=dict(opts, presolve=False))
            if r1b.status == 0:
                r1 = r1b
        if r1.x is None:
            return None, r1, None, None
        tol = abs(r1.fun) * 1e-6 + 1e-6
        c2 = np.zeros(n)
        c2[ox:ox + nx] = wcost / 1e6
        r2 = milp(c2, constraints=[cons, LinearConstraint(sp.csr_matrix(c1.reshape(1, -1)), -np.inf, r1.fun + tol)],
                  bounds=Bounds(lb, ub), integrality=integ, options=opts)
        for k_ in range(2):  # stage 2 can be declared infeasible at a tight coverage bound: retry with the coverage
            if r2.status == 0:  # tolerance of the MIP gap (1e-4 relative), then also without presolve
                break
            tol = abs(r1.fun) * 1e-4 + 1e-6
            r2 = milp(c2, constraints=[cons, LinearConstraint(sp.csr_matrix(c1.reshape(1, -1)), -np.inf, r1.fun + tol)],
                      bounds=Bounds(lb, ub), integrality=integ, options=dict(opts, presolve=(k_ == 0)))
        res = r2 if r2.x is not None else r1
        st3 = None
        if r2.x is not None and (pooled or carry):
            # stage 3: at the same coverage and cost, the smallest transfers and carry-over (removes circular flows,
            # which leave the allocation unchanged but would inflate the transfer ledger)
            c3 = np.zeros(n)
            c3[oo:og + len(tr_g)] = 1e-6
            c3[oc:oc + len(carry)] = 1e-6
            tol2 = abs(r2.fun) * 1e-6 + 1e-6
            r3 = milp(c3, constraints=[cons, LinearConstraint(sp.csr_matrix(c1.reshape(1, -1)), -np.inf, r1.fun + tol),
                                       LinearConstraint(sp.csr_matrix(c2.reshape(1, -1)), -np.inf, r2.fun + tol2)],
                      bounds=Bounds(lb, ub), integrality=integ, options=opts)
            if r3.status != 0:  # numerical difficulty: retry with tolerances x100 (same coverage/cost within 1e-4)
                r3 = milp(c3, constraints=[cons, LinearConstraint(sp.csr_matrix(c1.reshape(1, -1)), -np.inf,
                                                                  r1.fun + 100 * tol),
                                           LinearConstraint(sp.csr_matrix(c2.reshape(1, -1)), -np.inf, r2.fun + 100 * tol2)],
                          bounds=Bounds(lb, ub), integrality=integ, options=opts)
            if r3.status != 0:  # second retry without presolve
                o3 = dict(opts, presolve=False)
                r3 = milp(c3, constraints=[cons, LinearConstraint(sp.csr_matrix(c1.reshape(1, -1)), -np.inf,
                                                                  r1.fun + 100 * tol),
                                           LinearConstraint(sp.csr_matrix(c2.reshape(1, -1)), -np.inf, r2.fun + 100 * tol2)],
                          bounds=Bounds(lb, ub), integrality=integ, options=o3)
            st3 = int(r3.status)
            if r3.status == 0 and r3.x is not None:
                res = r3
        return res, r1, r2, st3

    res, r1, r2, st3 = lexi(lb, ub)
    if res is None:
        return dict(status=int(r1.status), message=str(r1.message), **_meta(sc)), None

    def cov_of(x_):
        zz = x_[oz:oz + nz]
        tg = np.array([g[3] for g in groups])
        if sc.fam in DAMAGE_FAMS:
            return float((zz * gval).sum() / (tg * gval).sum()) if (tg * gval).sum() > 0 else np.nan
        m = np.array([g[0] == pols[0] for g in groups])
        return float(zz[m].sum() / tg[m].sum()) if tg[m].sum() > 0 else np.nan

    rnd = {}
    if sc.integer:
        xlp = res.x[ox:ox + nx].copy()
        rnd["lp_upper_coverage"] = cov_of(r1.x)  # stage-1 optimum, not the cost/transfer stages
        rnd["lp_upper_status"] = int(r1.status)
        gid = []
        for k, a, tau, s_, fam in xv:
            if fam == "RE":
                gid.append(("RE", k, a, tau))
            elif a == "CO2 capture (NGCC)" and k in ORIS.index and pd.notna(ORIS[k]):
                gid.append(("ORIS", int(ORIS[k]), a, tau))
            else:
                gid.append((str(PG.get(k, "key" + str(k))), a, tau))
        gidx = {}
        for i, g_ in enumerate(gid):
            gidx.setdefault(g_, []).append(i)
        # iterative LP rounding (diving): fix projects the LP builds whole; try the partially built project with the
        # highest priority (LP share, then tonnes per dollar) whole and keep it if the LP stays feasible, else exclude
        # it; re-solve the LP over the undecided projects, so money freed by rounding down is spent again
        isre = np.array([g_[0] == "RE" for g_ in gid])
        val = {g_: sum(float(sum((ab[p][i] * wv).sum() for p in pols)) for i in ids)
               / max(float(sum(wcost[i] for i in ids)), 1.0) for g_, ids in gidx.items()}
        gcap = {g_: float(sum(capex[i] for i in ids)) for g_, ids in gidx.items()}

        def lp(lbx_, ubx_):
            lb2, ub2 = lb.copy(), ub.copy()
            lb2[ox:ox + nx], ub2[ox:ox + nx] = lbx_, ubx_
            r_ = milp(c1, constraints=cons, bounds=Bounds(lb2, ub2), integrality=integ, options=opts)
            if r_.status != 0:
                r_ = milp(c1, constraints=cons, bounds=Bounds(lb2, ub2), integrality=integ,
                          options=dict(opts, presolve=False))
            return r_, lb2, ub2

        def dive(order):
            lbx, ubx = np.zeros(nx), np.ones(nx)
            xcur, nfrac0, up_, down_, it_ = xlp, None, 0, 0, 0
            while True:
                it_ += 1
                gx = {g_: float(np.mean(xcur[ids])) for g_, ids in gidx.items() if g_[0] != "RE"}
                for g_, v in gx.items():
                    if v >= 1 - 1e-6:
                        lbx[gidx[g_]] = 1.0
                frac = [g_ for g_, v in gx.items() if 1e-6 < v < 1 - 1e-6 and ubx[gidx[g_][0]] > 0
                        and lbx[gidx[g_][0]] < 1]
                if nfrac0 is None:
                    nfrac0 = len(frac)
                if not frac:
                    break
                g_ = max(frac, key=PRIORITY[order](gx, val, gcap))
                tl, tu = lbx.copy(), ubx.copy()
                tl[gidx[g_]] = tu[gidx[g_]] = 1.0
                rt, _, _ = lp(tl, tu)
                if rt.status == 0:
                    lbx, ubx, up_ = tl, tu, up_ + 1
                    xcur = rt.x[ox:ox + nx]
                else:
                    ubx[gidx[g_]] = 0.0
                    down_ += 1
                    rt, _, _ = lp(lbx, ubx)
                    xcur = rt.x[ox:ox + nx] if rt.status == 0 else xcur
            fix = np.where(isre, xcur, np.where(ubx > 0, np.round(xcur), 0.0))
            lb2, ub2 = lb.copy(), ub.copy()
            lb2[ox:ox + nx] = np.where(isre, 0.0, fix)
            ub2[ox:ox + nx] = np.where(isre, 1.0, fix)
            rr_, _, _ = lp(lb2[ox:ox + nx], ub2[ox:ox + nx])
            cv = cov_of(rr_.x) if rr_.status == 0 else -1.0
            return cv, lb2, ub2, dict(n_fractional_projects=nfrac0, n_rounded_up=up_, n_rounded_down=down_,
                                      rounding_iterations=it_, rounding_order=order)

        cands = [dive(o_) for o_ in ROUND_ORDERS]
        if sc.incumbent:  # rounded allocation of a nested scenario, if still feasible here
            inc = {(k_, a_, int(t_)): float(v_) for k_, a_, t_, v_ in sc.incumbent}
            fx = np.array([inc.get((k, a, int(tau)), 0.0) for k, a, tau, s_, fam in xv])
            lb2, ub2 = lb.copy(), ub.copy()
            lb2[ox:ox + nx] = np.where(isre, 0.0, fx)
            ub2[ox:ox + nx] = np.where(isre, 1.0, fx)
            ri, _, _ = lp(lb2[ox:ox + nx], ub2[ox:ox + nx])
            if ri.status == 0:
                cands.append((cov_of(ri.x), lb2, ub2, dict(n_fractional_projects=cands[0][3]["n_fractional_projects"],
                                                           n_rounded_up=0, n_rounded_down=0, rounding_iterations=0,
                                                           rounding_order="incumbent")))
        best = max(cands, key=lambda d_: d_[0])  # best feasible rounding
        _, lb2, ub2, st_ = best
        rnd.update(st_)
        res, r1, r2, st3 = lexi(lb2, ub2)
        if res is None:
            return dict(status=int(r1.status), message="rounded allocation: " + str(r1.message), **_meta(sc)), None
        rnd["rounded_lower_coverage"] = cov_of(res.x)
    xs = res.x
    X = pd.DataFrame([x[:4] for x in xv], columns=["key", "opt", "tau", "st"])
    X["comm"] = comm
    X["x"] = xs[ox:ox + nx]
    for p in pols:
        X["abated_" + p] = X.x * (ab[p] * wv).sum(axis=1)
    X["cost_w"] = X.x * wcost
    X["capex"] = X.x * capex
    Z = pd.DataFrame(groups, columns=["pollutant", "st", "t", "target_t"])
    Z["covered_t"] = xs[oz:oz + nz]
    Z["value"] = gval
    sw = sum(W.values())
    # every lexicographic stage must be optimal (HiGHS status 0); a later stage that fails leaves the earlier optimum
    # in place, but the solve is then flagged (status 9) instead of being reported as fully optimal
    # stage 3 only removes circular transfers / carry-over at the optimal coverage and cost: if it fails, the
    # allocation, coverage and cost stay those of the optimal stage 2 and transfers_minimised = False flags the ledger
    allok = r1.status == 0 and r2.status == 0
    out = dict(status=0 if allok else 9, transfers_minimised=st3 in (None, 0), **_meta(sc), **rnd)
    out.update(stage1_status=int(r1.status), stage2_status=int(r2.status),
               stage3_status=-1 if st3 is None else st3, stage1_obj=float(r1.fun),
               stage1_residual=float(c1 @ xs - r1.fun), mip_gap_stage1=float(getattr(r1, "mip_gap", 0.0) or 0.0))
    for p in pols:
        z = Z[Z.pollutant == p]
        out[p + "_target_t"] = float(z.target_t.sum())
        out[p + "_covered_t"] = float(z.covered_t.sum())
        out[p + "_coverage"] = float(z.covered_t.sum() / z.target_t.sum()) if z.target_t.sum() > 0 else np.nan
        out[p + "_abated_total_t"] = float(X["abated_" + p].sum())
    if sc.fam in DAMAGE_FAMS:
        out["damage_target_usd"] = float((Z.target_t * Z.value).sum())
        out["damage_covered_usd"] = float((Z.covered_t * Z.value).sum())
        out["coverage"] = out["damage_covered_usd"] / out["damage_target_usd"] if out["damage_target_usd"] else np.nan
    else:
        out["coverage"] = out[pols[0] + "_coverage"]
    out.update(cost_w_usd=float(X.cost_w.sum()), cost_usd_per_yr=float(X.cost_w.sum()) / sw,
               capex_usd=float(X.capex.sum()), theta_used=float(xs[i_th]) if sc.solve_for == "theta" else sc.theta,
               levy_rate=float(xs[i_lev]) if sc.levy else 0.0, n_var=n, n_con=nr[0], n_eq_ngcc=n_eq_ngcc, n_eq_boiler=n_eq_boiler,
               mip_gap=float(getattr(res, "mip_gap", 0.0) or 0.0))
    wser = pd.Series(W)
    out["fund_base_usd_w"] = float((base * wser.reindex(base.index.get_level_values(1)).values).sum())
    out["funds_available_usd_w"] = out["theta_used"] * out["fund_base_usd_w"]
    if sc.levy:
        out["levy_base_MWh_w"] = float((levbase * wser.reindex(levbase.index.get_level_values(1)).values).sum())
        out["levy_usd_w"] = out["levy_rate"] * out["levy_base_MWh_w"]
    else:
        out["levy_usd_w"] = 0.0
    pot = out["funds_available_usd_w"] + out["levy_usd_w"]
    out["funds_spent_share"] = out["cost_w_usd"] / pot if pot > 0 else np.nan
    led = pd.DataFrame([(s, t) for s in states for t in years], columns=["st", "t"])
    led["w"] = led.t.map(W)
    led["fund_usd"] = [out["theta_used"] * float(base.get((s, t), 0.0)) * W[t] for s, t in zip(led.st, led.t)]
    li = {k: j for j, k in enumerate(zip(led.st, led.t))}
    spend = np.zeros(len(led))
    for i in np.where(xs[ox:ox + nx] > 1e-9)[0]:
        for ti, t in enumerate(years):
            spend[li[(xv[i][3], t)]] += xs[i] * (cost[i, ti] * W[t] + (paid_capex_amt(i, t) if sc.paygo else 0.0))
    led["spent_usd"] = spend
    led["sent_usd"] = [xs[oo + io[k]] * W[k[1]] for k in zip(led.st, led.t)] if pooled else 0.0
    led["received_usd"] = [xs[oi + io[k]] * W[k[1]] for k in zip(led.st, led.t)] if pooled else 0.0
    led["received_net_usd"] = led.received_usd * (1 - sc.phi_d)
    led["levy_usd"] = [out["levy_rate"] * float(levbase.get(k, 0.0)) * W[k[1]] for k in zip(led.st, led.t)] \
        if sc.levy else 0.0
    led["carried_forward_usd"] = [xs[oc + ic[k]] if k in ic else 0.0 for k in zip(led.st, led.t)]
    led["country"] = led.st.map(COUNTRY)
    cross = pd.DataFrame(tr_g, columns=["from", "to", "t"])
    cross["flow_usd"] = [xs[og + j] * W[t] for j, (_, _, t) in enumerate(tr_g)]
    return out, dict(X=X[X.x > 1e-7].copy(), Z=Z, ledger=led, cross=cross)


def _meta(sc):
    d = dict(sc.__dict__)
    d["exclude_funds"] = ",".join(sc.exclude_funds)
    d["incumbent"] = len(sc.incumbent)
    d["fixed"] = len(sc.fixed)
    return d
