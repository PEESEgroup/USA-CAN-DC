"""Additional wind/solar as an abatement option next to FGD/DSI/SCR/SNCR/CCS, same fund, same rules.

1. extra(): writes data/extra_<tag>.pkl for model.py: each zone x technology tier (cand) with its gross cost and its
   screening abatement (t/yr by source state and model year, from screen.py), and the retrofit scaling (1 - phi).
2. solve_verified(): solves the allocation (model.solve with re='only' or 'joint'), then re-solves the anchored
   network redispatch of the whole selected wind/solar portfolio, year by year, jointly (so candidates competing for
   the same fossil output are not double counted), computes for every retrofit unit the share phi of its zone's
   coal (or NGCC) generation displaced in that year and scales its abatement by (1 - phi) (no tonne is removed twice:
   a retrofit only treats the generation that remains), and re-evaluates the coverage exactly. The exact
   responses then update the coefficients (portfolio/linear ratio by state-year and pollutant; the unit scaling)
   and the allocation is solved again, up to ITER times. The reported result is the exact re-evaluation of the last
   allocation; the gap between the allocation model's own coverage and the exact one is reported as the residual
   approximation error.
"""

import pickle
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import rrd
import redispatch as rd

TF = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(TF))
from model import Scenario, solve, survival, OPT, FB, MD, WINDOWS, op_share, comm_year  # noqa: E402
from rtf import DATA as TFDATA, hi, years  # noqa: E402

ITER = 3  # coefficient updates; MULTI portfolios that miss the CO2 requirement get up to ITER_MAX
ITER_MAX = 7
CLASSES = ("coaloldscr", "coalolduns", "coal-new", "gas-cc")
_ANCH = {}


def anchored(case, year):
    if (case, year) not in _ANCH:
        _ANCH[(case, year)] = rd.anchor(rrd.load(case, year))[0]
    return _ANCH[(case, year)]


def candidates():
    c = pd.read_csv(rrd.DATA / "re_candidates.csv")
    m = pd.read_csv(rrd.DATA / "re_candidate_mix.csv")
    c = c.merge(m, on="cand")
    c["mixd"] = c.mix.map(lambda s: {i: float(v) for i, v in (p.split(":") for p in s.split(";"))})
    return c.set_index("cand")


def screening(case):
    S = pd.read_csv(rrd.DATA / f"re_screen_{case}.csv")
    D = pd.read_csv(rrd.DATA / f"re_screen_state_{case}.csv")
    return S, D


def extra(tag, case="C5", basis="reeds", ratio=None, unit_scale=None):
    """basis: reeds (ReEDS financing multiplier without credits x ReEDS CRF), epa (overnight x EPA RCA 14.3%
    capital charge, the retrofit convention), itc (ReEDS financing multiplier with the case's tax credits)."""
    c = candidates()
    # first GW of each zone x technology only: the second tier's coefficients are the increment from 1 to 3 GW and are
    # valid only once the first GW exists, which a continuous allocation cannot guarantee (tier order)
    c = c[c.tier == 1]
    S, D = screening(case)
    re = pd.DataFrame(index=c.index)
    re["cand"] = c.index
    re["tech"], re["st"], re["MW"] = c.tech, c.st, c.MW
    re["first"] = RE_FIRST
    if basis == "epa":
        re["capex_usd"] = c.overnight_usd_MW * c.MW
        re["ann_cap_usd_yr"] = re.capex_usd * 0.143
    elif basis == "itc":
        re["capex_usd"] = c.capex_itc_usd_MW * c.MW
        re["ann_cap_usd_yr"] = re.capex_usd * c.crf
    else:
        re["capex_usd"] = c.capex_usd_MW * c.MW
        re["ann_cap_usd_yr"] = re.capex_usd * c.crf
    re["fom_usd_yr"] = c.fom_usd_MW_yr * c.MW
    capex_tau, ann_tau, over_tau, fom_tau = {}, {}, {}, {}
    for cand, r_ in c.iterrows():  # commissioning-year cost and financing
        for t in years:
            ov = r_[f"overnight_{t}"] * r_.MW
            if basis == "epa":
                cx, an = ov, ov * 0.143
            elif basis == "itc":
                cx = r_[f"capex_itc_{t}"] * r_.MW
                an = cx * r_[f"crf_{t}"]
            else:
                cx = r_[f"capex_{t}"] * r_.MW
                an = cx * r_[f"crf_{t}"]
            capex_tau[(cand, t)], ann_tau[(cand, t)], over_tau[(cand, t)] = cx, an, ov
            fom_tau[(cand, t)] = r_[f"fom_{t}"] * r_.MW  # commissioning-year fixed O&M
    ab = {}
    for p, col in (("SO2", "SO2_reduced_t"), ("NOX", "NOX_reduced_t"), ("CO2", "CO2_reduced_t")):
        piv = D.pivot_table(index=["cand", "st"], columns="year", values=col, aggfunc="sum").fillna(0.0)
        for cand in re.index:
            m = piv.loc[cand] if cand in piv.index.get_level_values(0) else pd.DataFrame(columns=years)
            m = m.reindex(columns=years).fillna(0.0)
            if ratio is not None:  # exact portfolio / linear response by state-year (congestion of shared output)
                r_ = ratio[p].reindex(index=m.index, columns=years).fillna(1.0)
                m = m * r_
            ab[(cand, p)] = m.clip(lower=0.0)
    ex = dict(re=re, ab=ab, unit_scale=unit_scale or {}, basis=basis, case=case, capex_tau=capex_tau, ann_tau=ann_tau,
              overnight_tau=over_tau, fom_tau=fom_tau)
    (TFDATA / f"extra_{tag}.pkl").write_bytes(pickle.dumps(ex))
    return ex


RE_FIRST = 2030  # earliest operating year of additional wind and solar (ordered in 2027)


def portfolio_X(sel, c, t):
    """Selected tiers (cand, x, tau) in service in year t -> redispatch capacity dict {(class, zone): MW}."""
    X = {}
    for cand, x, tau in sel:
        if tau > t or x <= 1e-9:
            continue
        row = c.loc[cand]
        for i, sh in row.mixd.items():
            X[(i, row.r)] = X.get((i, row.r), 0.0) + x * row.MW * sh
    return X


def unit_zone():
    u = pd.read_csv(TFDATA / "unit_year.csv", dtype={"key": str}, low_memory=False)
    u = u[u.key != "unidentified"]
    z = u.groupby("key").agg(r=("r", "first"), k=("k", "first"), st=("st", "first"))
    o = OPT[OPT.key.astype(str).str.startswith("CAN_")]  # Canadian NGCC capture pools: province-level gas-cc
    for k in o.key.astype(str).unique():
        z.loc[k] = dict(r="PROV:" + k[4:], k="gas-cc", st=k[4:])
    return z


def exact(sc, det, case="C5"):
    """Exact joint redispatch of the selected wind/solar portfolio; returns per-year results, state reductions,
    phi by (zone, group) and the realised coverage with retrofit abatement scaled by (1 - phi)."""
    c = candidates()
    X = det["X"]
    sel = [(k, x, tau) for k, a, x, tau in zip(X.key, X.opt, X.x, X.tau) if str(a).startswith("RE ")]
    yrs_res, st_red, phi = [], [], {}
    for t in years:
        a = anchored(case, t)
        Xt = portfolio_X(sel, c, t)
        o, x = rd.solve(a, Xt)
        assert o["status"] == 0, o
        o["t"] = t
        yrs_res.append(o)
        dd = x["det"]
        st_red.append(dd.groupby("st")[["SO2_reduced_t", "NOX_reduced_t", "CO2_reduced_t"]].sum().assign(t=t))
        # displaced share by zone and the attribution class of the retrofit inventory (CoalOldScr, CoalOldUns,
        # coal-new, gas-cc), so a retrofit only treats the generation of its own class that remains
        base = a["F"].assign(base=a["G0"] @ a["w"])
        base["grp"] = base.i.map(lambda i: rrd.base_tech(i).lower())
        dd = dd.assign(grp=dd.i.map(lambda i: rrd.base_tech(i).lower()))
        bz = base[base.grp.isin(CLASSES)].groupby(["r", "grp"]).base.sum()
        rz = dd[dd.grp.isin(CLASSES)].groupby(["r", "grp"]).reduced_MWh.sum().reindex(bz.index).fillna(0.0)
        for k_, v in (rz / bz).dropna().items():
            phi[(k_[0], k_[1], t)] = float(min(max(v, 0.0), 1.0))
        # Canadian province pools (gas-cc of all zones of the province)
        bp = base[base.grp == "gas-cc"].groupby("st").base.sum()
        rp = dd[dd.grp == "gas-cc"].groupby("st").reduced_MWh.sum().reindex(bp.index).fillna(0.0)
        for st_, v in (rp / bp).dropna().items():
            phi[("PROV:" + st_, "gas-cc", t)] = float(min(max(v, 0.0), 1.0))
    Y = pd.DataFrame(yrs_res)
    SR = pd.concat(st_red).reset_index() if st_red else pd.DataFrame(columns=["st", "t"])
    return Y, SR, phi


def unit_scale_from_phi(phi):
    uz = unit_zone()
    out = {}
    for key, r, k in zip(uz.index, uz.r, uz.k):
        f = np.array([1.0 - phi.get((r, k, t), 0.0) for t in years])
        if (f < 1 - 1e-9).any():
            out[key] = f
    return out


def realised(sc, det, SR, phi):
    """Coverage with exact wind/solar reductions and retrofit abatement x (1 - phi), capped at each target."""
    from model import targets
    W = dict(zip(years, WINDOWS[sc.window]))
    pols = {"SO2": ["SO2"], "NOX": ["NOX"], "CO2": ["CO2"], "HEALTH": ["SO2", "NOX"],
            "MULTI": ["SO2", "NOX", "CO2"]}[sc.fam]
    uz = unit_zone()
    X = det["X"]
    o = OPT[OPT.case == hi[sc.pair]]
    tot = {p: {} for p in pols}  # (st, t) -> tonnes
    for key, a, x, cm in zip(X.key, X.opt, X.x, X.comm):
        if str(a).startswith("RE ") or x <= 1e-9:
            continue
        rows = o[(o.key.astype(str) == str(key)) & (o.opt == a)]
        for rr in rows.itertuples():
            share = op_share(int(cm), rr.t)  # share of the period's calendar years in service
            if share <= 0:
                continue
            r_ = uz.r.get(str(key))
            f = (1.0 - phi.get((r_, uz.k.get(str(key)), rr.t), 0.0)) * survival(str(key), rr.t) * share
            for p in pols:
                col = p if sc.attrib == "eg" else p + "_uni"
                v = getattr(rr, col) * x * f
                s_ = "ALL" if p == "CO2" else rr.st
                tot[p][(s_, rr.t)] = tot[p].get((s_, rr.t), 0.0) + v
    # wind and solar in service in a solve year were commissioned in that period or earlier; only the first period
    # (2029-2030) starts before their earliest operating year (2030), so its reductions count for one of two years
    re_share = {t: op_share(comm_year(RE_FIRST, years[0]), t) if t == years[0] else 1.0 for t in years}
    for rr in SR.itertuples():
        for p in pols:
            v = getattr(rr, p + "_reduced_t") * re_share[rr.t]
            s_ = "ALL" if p == "CO2" else rr.st
            tot[p][(s_, rr.t)] = tot[p].get((s_, rr.t), 0.0) + v
    Z = det["Z"]
    cov, tgt, cov_d, tgt_d = {}, {}, 0.0, 0.0
    rows = []
    for zr in Z.itertuples():
        p, s, t = zr.pollutant, zr.st, zr.t
        if t == 0:
            ab = sum(v * W[tt] for (ss, tt), v in tot[p].items() if ss == s)
        else:
            ab = tot[p].get((s, t), 0.0) * W[t]
        c_ = min(zr.target_t, ab)
        rows.append(dict(pollutant=p, st=s, t=t, target_t=zr.target_t, lp_covered_t=zr.covered_t,
                         exact_abated_t=ab, exact_covered_t=c_, value=zr.value))
    R = pd.DataFrame(rows)
    out = {}
    for p in pols:
        r_ = R[R.pollutant == p]
        out[p + "_exact_coverage"] = r_.exact_covered_t.sum() / r_.target_t.sum() if r_.target_t.sum() > 0 else np.nan
        out[p + "_lp_coverage"] = r_.lp_covered_t.sum() / r_.target_t.sum() if r_.target_t.sum() > 0 else np.nan
        out[p + "_exact_covered_t"] = r_.exact_covered_t.sum()
        out[p + "_target_t"] = r_.target_t.sum()
    if sc.fam in ("HEALTH", "MULTI"):
        r_ = R[R.pollutant != "CO2"]
        den = (r_.target_t * r_.value).sum()
        out["exact_coverage"] = (r_.exact_covered_t * r_.value).sum() / den if den else np.nan
        out["lp_coverage"] = (r_.lp_covered_t * r_.value).sum() / den if den else np.nan
    else:
        out["exact_coverage"] = out[pols[0] + "_exact_coverage"]
        out["lp_coverage"] = out[pols[0] + "_lp_coverage"]
    return out, R


def _coef_update(case, det, SR, prev_ratio):
    """Portfolio / linear response by state-year and pollutant (damped), from the exact redispatch."""
    S, D = screening(case)
    X = det["X"]
    lin = {}
    for k, a, x, tau in zip(X.key, X.opt, X.x, X.tau):
        if not str(a).startswith("RE "):
            continue
        d_ = D[D.cand == k]
        for r_ in d_.itertuples():
            if r_.year >= tau:
                for p in ("SO2", "NOX", "CO2"):
                    lin[(p, r_.st, r_.year)] = lin.get((p, r_.st, r_.year), 0.0) + x * getattr(r_, p + "_reduced_t")
    ratio = {}
    for p in ("SO2", "NOX", "CO2"):
        m = {}
        for rr_ in SR.itertuples():
            l_ = lin.get((p, rr_.st, rr_.t), 0.0)
            if l_ > 1e-6:
                m[(rr_.st, rr_.t)] = min(getattr(rr_, p + "_reduced_t") / l_, 1.5)
        s_ = pd.Series(m, dtype=float)
        new = s_.unstack() if len(s_) else pd.DataFrame()
        if prev_ratio is not None and len(prev_ratio.get(p, [])) and len(new):  # damped update (no oscillation)
            new = 0.5 * new + 0.5 * prev_ratio[p].reindex(index=new.index, columns=new.columns).fillna(new)
        ratio[p] = new
    return ratio


def _witness(sc, case, Zm, basis, tag):
    """The independently verified CO2-only portfolio of the same fund and rules
    (its own verified search, with its own coefficient file, i.e. the CO2 grid result) is a feasible MULTI allocation
    whenever its exact CO2 coverage meets the requirement; it is evaluated exactly on the MULTI targets."""
    out, w = solve_verified(replace(sc, fam="CO2", co2_eps=0.0, extra=""), case, basis, tag=tag + "_w")
    if w is None or out.get("status") != 0:
        return None, None
    det = w["det"]
    Y, SR, phi = w["Y"], w["SR"], w["phi"]
    dw = dict(det, Z=Zm.assign(covered_t=np.nan))
    rz, R = realised(sc, dw, SR, phi)
    rz["lp_coverage"] = np.nan
    rec = dict(out, fam="MULTI", co2_eps=sc.co2_eps, iteration=-1, witness="verified CO2-only portfolio",
               funding_feasible=out.get("funding_feasible", np.nan), **rz)
    return rec, dict(det=dw, Y=Y, SR=SR, R=R, phi=phi)


def _funding_check(sc, det, phi, case, basis, tag, ratio):
    """The allocation with every share fixed (wind/solar included) and the retrofit throughput
    costs rescaled by the final displacement factors (1 - phi) must still satisfy every regional budget, pool and the
    carry-over (and the contribution rate held at its reported value). Returns True / False."""
    X = det["X"]
    fx = tuple((str(k), a, int(t), float(x)) for k, a, t, x in zip(X.key, X.opt, X.tau, X.x))
    extra(tag + "_f", case, basis, ratio=ratio, unit_scale=unit_scale_from_phi(phi))
    o, _ = solve(replace(sc, extra=tag + "_f", fixed=fx, co2_eps=0.0, solve_for="coverage", target_share=None,
                         req_t=None, fixed_levy=float(det.get("levy_rate", 0.0)) if sc.levy else None))
    return bool(o.get("status") == 0)


def solve_verified(sc, case="C5", basis="reeds", tag=None):
    """Iterated allocation with exact verification. Every iteration's allocation is a feasible use of the same funds;
    the reported one is the best exactly verified allocation: highest exact coverage for coverage solves, lowest
    levy among those whose exact coverage meets the required share for levy solves (an upper bound on the least
    levy). An iteration whose surrogate LP fails ends the search but keeps the earlier iterations: a failure of the search is reported as unconfirmed (status 3), never as proven infeasibility."""
    tag = tag or f"{sc.pair}_{basis}"
    extra(tag, case, basis)
    sc = replace(sc, extra=tag)
    hist, dets = [], []
    ratio, us = None, None
    prev_ratio = None
    eps0 = sc.co2_eps
    need = sc.fam == "MULTI"  # zero epsilon included: net CO2 abatement may not be negative
    levy = sc.solve_for == "levy"
    share0 = sc.target_share
    search_note = ""
    Zm = None
    for it in range(ITER_MAX + 1):
        out, det = solve(sc)
        if det is None and levy and it < ITER_MAX:  # surrogate cannot reach the required share: aim at what the
            o_m, d_m = solve(replace(sc, solve_for="coverage", rule="none", theta=0.0, levy="", target_share=None))
            if d_m is not None and np.isfinite(o_m.get("coverage", np.nan)) and o_m["coverage"] > 0:
                Y_, SR_, phi_ = exact(sc, d_m, case)  # unlimited surrogate allocation reaches exactly
                rz_, _ = realised(replace(sc, solve_for="coverage"), d_m, SR_, phi_)
                if rz_["exact_coverage"] >= share0 - 1e-6:
                    lpmax = rz_["lp_coverage"]
                    sc = replace(sc, target_share=min(0.995 * lpmax, sc.target_share * lpmax
                                                      / max(rz_["exact_coverage"], 1e-9)))
                    search_note = "levy target rescaled to the surrogate's reach"
                    prev_ratio = _coef_update(case, d_m, SR_, prev_ratio)
                    extra(tag, case, basis, ratio=prev_ratio, unit_scale=unit_scale_from_phi(phi_))
                    continue
        if det is None:
            search_note = f"surrogate LP failed at iteration {it}: {out.get('message', '')}"[:200]
            if not hist:
                hist.append(dict(out, iteration=it, co2_eps_required=eps0, co2_eps_lp=sc.co2_eps,
                                 target_share_required=share0, exact_feasible=False))
                dets.append(None)
            break
        Y, SR, phi = exact(sc, det, case)
        rz, R = realised(sc, det, SR, phi)
        if Zm is None:
            Zm = det["Z"][["pollutant", "st", "t", "target_t", "value"]].copy()
        rec = dict(out, iteration=it, **rz)
        rec["co2_eps_required"] = eps0
        rec["co2_eps_lp"] = sc.co2_eps
        rec["target_share_required"] = share0
        rec["target_share_lp"] = sc.target_share
        ok_co2 = (not need) or (rz.get("CO2_exact_coverage", 0.0) >= eps0 - 1e-6)
        ok_lev = (not levy) or (rz["exact_coverage"] >= share0 - 1e-6)
        det["levy_rate"] = out.get("levy_rate", 0.0)
        ok_fun = _funding_check(sc, det, phi, case, basis, tag, ratio)
        rec["funding_feasible"] = ok_fun
        rec["exact_feasible"] = bool(ok_co2 and ok_lev and ok_fun)
        rec["re_MW"] = float(sum(x * candidates().loc[k].MW for k, a, x in zip(det["X"].key, det["X"].opt,
                                                                               det["X"].x)
                                 if str(a).startswith("RE ")))
        hist.append(rec)
        dets.append(dict(det=det, Y=Y, SR=SR, R=R, phi=phi))
        if rec["re_MW"] <= 1e-6 and rec["exact_feasible"]:
            break
        if it >= ITER and (any(h_["exact_feasible"] for h_ in hist) or it == ITER_MAX):
            break
        if need and not ok_co2:  # tighten the surrogate CO2 requirement by the exact shortfall
            sc = replace(sc, co2_eps=min(sc.co2_eps + 1.05 * (eps0 - rz["CO2_exact_coverage"]) + 0.002, 1.0))
        if levy:  # aim the surrogate requirement at the exact required share, both directions (no overshoot)
            ex_ = max(rz["exact_coverage"], 1e-9)
            sc = replace(sc, target_share=min(max(sc.target_share * share0 / ex_ + (0.002 if not ok_lev else 0.0),
                                                  1e-4), 1.0))
        prev_ratio = ratio = _coef_update(case, det, SR, prev_ratio)
        us = unit_scale_from_phi(phi)
        extra(tag, case, basis, ratio=ratio, unit_scale=us)
    if need and Zm is None:  # MULTI targets from the unconstrained-share allocation
        o0, d0 = solve(replace(sc, co2_eps=0.0))
        if d0 is not None:
            Zm = d0["Z"][["pollutant", "st", "t", "target_t", "value"]].copy()
    if need and Zm is not None and not tag.endswith("_w"):  # verified CO2-only portfolio as incumbent
        wrec, wdet = _witness(sc, case, Zm, basis, tag)
        if wrec is not None:
            wrec.update(co2_eps_required=eps0, co2_eps_lp=np.nan, target_share_required=share0,
                        exact_feasible=bool(wrec.get("CO2_exact_coverage", 0.0) >= eps0 - 1e-6
                                            and wrec.get("funding_feasible") is not False),
                        re_MW=float(sum(x * candidates().loc[k].MW for k, a, x in zip(
                            wdet["det"]["X"].key, wdet["det"]["X"].opt, wdet["det"]["X"].x)
                            if str(a).startswith("RE "))))
            hist.append(wrec)
            dets.append(wdet)
    H = pd.DataFrame(hist)
    ok = H.exact_feasible.astype(bool) & (H.status == 0)
    if ok.any():
        if levy:  # least levy among exactly verified allocations meeting the required share
            best = int(H.levy_rate.where(ok, np.inf).idxmin())
        else:
            best = int(H.exact_coverage.where(ok, -1).fillna(-1).idxmax())
        final = dict(hist[best])
    else:  # nothing exactly verified: unconfirmed (status 3), not a proof of infeasibility
        cand_ = H.exact_coverage.fillna(-1) if "exact_coverage" in H else pd.Series([-1] * len(H))
        best = int(cand_.idxmax())
        final = dict(hist[best])
        final["status"] = 3
        final["message"] = ("no exactly verified allocation meets the requirement (search unconfirmed; "
                            + (search_note or "iteration limit") + ")")
    final["search_note"] = search_note
    final["co2_eps"] = eps0  # the original requirement; the surrogate's is co2_eps_lp
    final["n_witness"] = int(sum(1 for h_ in hist if h_.get("iteration") == -1))
    final["levy_is_upper_bound"] = bool(levy)
    final["witness_used"] = bool(final.get("iteration", 0) == -1)
    final["lp_exact_gap"] = final.get("lp_coverage", np.nan) - final.get("exact_coverage", np.nan)
    final["iterations"] = int(sum(1 for h_ in hist if h_.get("iteration", 0) >= 0))  # allocation solves
    out = dict(dets[best]) if dets[best] is not None else None
    if out is not None:
        out["hist"] = H
    return final, out
