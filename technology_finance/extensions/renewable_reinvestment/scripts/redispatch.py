"""Anchored incremental redispatch of one solved ReEDS year after adding wind/solar capacity.

The ReEDS solution of the case (hourly generation of every technology in every zone, directional flows, storage,
imports) is held fixed except for three decision blocks, all measured as changes from that solution:
  u[k,h] >= 0   energy of the added wind/solar candidate k used in time slice h, <= X_k * CF_k,h (rest curtailed)
  d[f,h] >= 0   reduction of fossil group f = (technology, zone) in h, <= its ReEDS generation (no fossil increase;
                existing gas-ct under the V4 cogeneration must-run rule is not reduced)
  p,m[l,h] >= 0 increase / decrease of the directional flow on line l, within 0 <= F0 + p - m <= capacity;
                a flow arriving at the receiving zone is reduced by the line loss, as in ReEDS
Balance of every zone and time slice:  sum_k u - sum_f d + sum_in (1-loss)(p-m) - sum_out (p-m) = 0.
Load, data-centre siting and routing, nuclear, hydro, storage, imports and the existing and planned wind/solar of
the case are not changed, so all-zero is always feasible (the zero-investment regression) and the result is the
incremental effect of the added capacity only. Fossil capacity is not changed (R-Fixed): no retirement or avoided
build is implied.
Objectives: "econ" minimises the operating cost of the remaining fossil generation (fuel + VOM + the carbon prices
ReEDS charged), i.e. the least-cost redispatch; "health" additionally values each tonne of SO2 and NOx removed at the
source state's modelled marginal damage (policy-directed redispatch; its extra operating cost is reported).
Optional: "minload" imposes the ReEDS minimum-loading fraction of each fossil group within each representative day
(eq_minloading form; ReEDS ran this case with GSw_MinLoading = 0, so this is a stricter operational sensitivity).
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

EPS_FLOW = 0.05  # USD/MWh on flow changes, removes degenerate circulation (ReEDS ran with GSw_TransHurdleRate=0)
MINLOAD = {"coal": 0.4, "gas-CC": 0.5, "gas-CC-CCS": 0.5, "gas-CT": 0.42, "o-g-s": 0.5}


def solve(d, X, mode="econ", md=None, minload=False, cf_scale=1.0, fuel_scale=1.0, return_hourly=False,
          dmin=None, allow_up=False, up_penalty=500.0, capscale=None):
    """X: dict {(tech_class, zone): MW}. md: Series indexed (state, pollutant) of USD/t for mode='health'."""
    H, w = d["H"], d["w"]
    nh = len(H)
    F, G0 = d["F"], d["G0"]
    zones = d["zones"]
    zi = {z: j for j, z in enumerate(zones)}
    cand = [(k, mw) for k, mw in X.items() if mw > 0]
    nk, nf, nl = len(cand), len(F), len(d["lines"])
    ou, od = 0, nk * nh
    op = od + nf * nh
    om = op + nl * nh
    n = om + nl * nh
    lb = np.zeros(n)
    ub = np.zeros(n)
    for a, ((i, r), mw) in enumerate(cand):
        ub[ou + a * nh: ou + (a + 1) * nh] = mw * np.clip(d["CF"][(i, r)] * cf_scale, 0, 1)
    gl = G0.copy()
    gl[F.chp_locked.values] = 0.0
    ub[od:op] = gl.ravel()
    ub[op:om] = np.clip(d["CAPL"][:, None] - d["F0"], 0, None).ravel()
    ub[om:n] = d["F0"].ravel()
    if dmin is not None:
        lb[od:op] = np.minimum(dmin, gl).ravel()
    nup = nf * nh if allow_up else 0
    if allow_up:  # other fossil output may rise up to available capacity (capacity-removal test only)
        cs = np.ones(nf) if capscale is None else np.asarray(capscale)
        head = np.clip(d["AVCAP"] * cs[:, None] - G0, 0, None)  # reduced capacity enforced on the final output
        lb = np.r_[lb, np.zeros(nup)]
        ub = np.r_[ub, head.ravel()]
    # balance rows: zone x slice
    rows, cols, vals = [], [], []
    for a, ((i, r), mw) in enumerate(cand):
        z = zi[r]
        rows += list(z * nh + np.arange(nh))
        cols += list(ou + a * nh + np.arange(nh))
        vals += [1.0] * nh
    for f, r in enumerate(F.r):
        z = zi[r]
        rows += list(z * nh + np.arange(nh))
        cols += list(od + f * nh + np.arange(nh))
        vals += [-1.0] * nh
    for l_, ((r, rr, tt), loss) in enumerate(zip(d["lines"], d["LOSS"])):
        if r not in zi or rr not in zi:
            continue
        for off, sgn in ((op, 1.0), (om, -1.0)):
            c = off + l_ * nh + np.arange(nh)
            rows += list(zi[rr] * nh + np.arange(nh))
            cols += list(c)
            vals += [sgn * (1 - loss)] * nh
            rows += list(zi[r] * nh + np.arange(nh))
            cols += list(c)
            vals += [-sgn] * nh
    if allow_up:
        for f, r in enumerate(F.r):
            z = zi[r]
            rows += list(z * nh + np.arange(nh))
            cols += list(n + f * nh + np.arange(nh))
            vals += [1.0] * nh
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(len(zones) * nh, n + nup))
    beq = np.zeros(len(zones) * nh)
    Aub, bub = None, None
    npk = 0
    if minload:
        # within each representative day, remaining generation in every slice >= frac x the day's peak remaining
        # generation, with the peak as a variable pk >= G0[h] - d[h] for every slice of the day (exact eq_minloading
        # form, the peak may move); baseline violations of the rule are carried as slack so all-zero stays feasible
        day = np.array([h[:9] for h in H])
        days = np.unique(day)
        grp = [(f, dd) for f, g in enumerate(F.group) if G0[f].max() > 0 for dd in days]
        npk = len(grp)
        r_, c_, v_, b_ = [], [], [], []
        k = 0
        for j, (f, dd) in enumerate(grp):
            fr = MINLOAD[F.group.iat[f]]
            hs = np.where(day == dd)[0]
            gmax = G0[f, hs].max()
            pcol = n + nup + j
            for h in hs:
                # G0[h] - d[h] - pk <= 0
                r_ += [k, k]
                c_ += [od + f * nh + h, pcol]
                v_ += [-1.0, -1.0]
                b_.append(-G0[f, h])
                k += 1
                # fr*pk - (G0[h] - d[h]) <= slack0
                slack0 = max(0.0, fr * gmax - G0[f, h])
                r_ += [k, k]
                c_ += [pcol, od + f * nh + h]
                v_ += [fr, 1.0]
                b_.append(slack0 + G0[f, h])
                k += 1
        Aub = sp.csr_matrix((v_, (r_, c_)), shape=(k, n + nup + npk))
        bub = np.array(b_)
        Aeq = sp.hstack([Aeq, sp.csr_matrix((Aeq.shape[0], npk))]).tocsr()
        lb = np.r_[lb, np.zeros(npk)]
        ub = np.r_[ub, np.full(npk, np.inf)]
    mc = F.mc_fuel_vom.values * fuel_scale + F.co2_cost.values
    val = mc.copy()
    if mode == "health":
        val = val + np.array([md.get((s, "SO2"), 0.0) * a + md.get((s, "NOX"), 0.0) * b
                              for s, a, b in zip(F.st, F.rate_SO2, F.rate_NOX)])
    c = np.zeros(n)
    c[od:op] = -(val[:, None] * w[None, :]).ravel()
    c[op:n] = EPS_FLOW * np.tile(w, 2 * nl)
    if allow_up:
        # an increase costs its marginal cost plus a penalty, so fossil output rises only where the deferred
        # capacity must be replaced (no merit-order re-optimisation of the anchored ReEDS dispatch)
        c = np.r_[c, ((mc + up_penalty)[:, None] * w[None, :]).ravel()]
    if npk:
        c = np.r_[c, np.zeros(npk)]
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=np.c_[lb, ub], method="highs")
    if res.status != 0:
        return dict(status=res.status, message=res.message), None
    x = res.x
    U = x[ou:od].reshape(nk, nh) if nk else np.zeros((0, nh))
    D = x[od:op].reshape(nf, nh)
    P = x[op:om].reshape(nl, nh)
    M = x[om:n].reshape(nl, nh)
    avail = np.array([ub[ou + a * nh: ou + (a + 1) * nh] for a in range(nk)]).reshape(nk, nh)
    UP = x[n:n + nup].reshape(nf, nh) if allow_up else np.zeros((nf, nh))
    dmwh = (D - UP) @ w
    out = dict(status=0, mode=mode, minload=minload, X_MW=sum(mw for _, mw in cand),
               avail_MWh=float((avail @ w).sum()), used_MWh=float((U @ w).sum()),
               curtailed_MWh=float(((avail - U) @ w).sum()), fossil_reduced_MWh=float(dmwh.sum()),
               loss_change_MWh=float(((P - M) * d["LOSS"][:, None] @ w).sum()),
               flow_change_abs_MWh=float(((P + M) @ w).sum()),
               fuel_vom_saving_usd=float((F.mc_fuel_vom.values * fuel_scale * dmwh).sum()),
               carbon_cost_saving_usd=float((F.co2_cost.values * dmwh).sum()))
    for p in ("CO2", "SO2", "NOX"):
        out[p + "_reduced_t"] = float((F["rate_" + p].values * dmwh).sum())
    det = F[["i", "r", "st", "group", "post2027_cap_share", "rate_CO2", "rate_SO2", "rate_NOX", "mc"]].copy()
    det["base_MWh"] = G0 @ w
    det["reduced_MWh"] = dmwh
    for p in ("CO2", "SO2", "NOX"):
        det[p + "_reduced_t"] = det["rate_" + p] * dmwh
    for g in ("coal", "gas-CC", "gas-CT", "o-g-s", "gas-CC-CCS"):
        out[g + "_reduced_MWh"] = float(det.loc[det.group == g, "reduced_MWh"].sum())
    # capacity-share approximation (no vintage-resolved dispatch): reduction x share of the group's capacity built
    # after 2027
    out["post2027_capshare_reduced_MWh"] = float((det.reduced_MWh * det.post2027_cap_share).sum())
    out["objective"] = float(res.fun)
    hourly = dict(U=U, D=D, P=P, M=M, avail=avail, cand=cand) if return_hourly else None
    return out, dict(det=det[det.reduced_MWh > 1e-6], hourly=hourly)


def anchor(d, **kw):
    """Two-stage anchor: the zero-investment solve of this simplified model redistributes a little fossil output and
    flow relative to ReEDS (start-up, reserve and other costs ReEDS carries are absent here). That solution becomes
    the reference H0, reported as the deviation from ReEDS, and every investment effect is measured from it, so no
    part of the reshuffle is credited to the added wind and solar. Returns (re-anchored data, deviation record)."""
    o, x = solve(d, {}, return_hourly=True, **kw)
    hh = x["hourly"]
    a = dict(d)
    a["G0"] = np.clip(d["G0"] - hh["D"], 0, None)
    a["F0"] = np.clip(d["F0"] + hh["P"] - hh["M"], 0, d["CAPL"][:, None])
    dev = dict(case=d["case"], year=d["year"], mode=kw.get("mode", "econ"), minload=kw.get("minload", False),
               reeds_fossil_MWh=float((d["G0"] @ d["w"]).sum()), anchor_fossil_change_MWh=-o["fossil_reduced_MWh"],
               anchor_fossil_change_share=-o["fossil_reduced_MWh"] / float((d["G0"] @ d["w"]).sum()),
               anchor_flow_change_abs_MWh=o["flow_change_abs_MWh"], anchor_loss_change_MWh=o["loss_change_MWh"],
               anchor_CO2_change_t=-o["CO2_reduced_t"], anchor_SO2_change_t=-o["SO2_reduced_t"],
               anchor_NOX_change_t=-o["NOX_reduced_t"], anchor_cost_change_usd=o["objective"])
    o2, _ = solve(a, {}, **kw)
    dev["regression_fossil_change_MWh"] = o2["fossil_reduced_MWh"]
    return a, dev
