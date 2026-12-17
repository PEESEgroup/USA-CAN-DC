"""Summary tables from the solves: frontier, required theta, required levy, gap decomposition, robustness.

Coverage shares are of the positive regional increases (SO2, NOx: sum over regions of positive cumulative weighted
increases; HEALTH: the same, valued at state marginal damages; CO2: the continental net increase).
Gap decomposition of the target (shares summing to one) for a rule and theta:
  covered          coverage achieved;
  finance          reachable under the rule with theta = 100% of positive GVA, but not at the given theta;
  rule             technically possible but not financeable under the rule (money cannot reach the source region);
  timing           possible only if options could operate from 2029, the first calendar year (lead times, capture from 2035);
  technology       no eligible option even if built at once (no coal unit, already at the floor, Canada without units).
"""

import numpy as np
import pandas as pd

from rtf import DATA, W, save

NY = sum(W.values())  # calendar years of the window (2029-2035)

R = pd.read_csv(DATA / "intervention_results.csv", low_memory=False)
R = R[R.status.isin([0, 1])]
k = ["pair", "fam", "techset"]
fr = R[R.tag == "frontier"]
tech = fr[fr.rule == "none"].set_index(k).coverage.rename("tech")
inst = R[R.tag == "instant"].set_index(k).coverage.rename("instant")
reach = R[R.tag == "reach"].set_index(k + ["rule"]).coverage.rename("reach")
F = fr[fr.rule != "none"][k + ["rule", "theta", "coverage", "cost_usd_per_yr", "funds_available_usd_w",
                               "funds_spent_share", "capex_usd", "SO2_covered_t", "NOX_covered_t", "CO2_covered_t",
                               "SO2_target_t", "NOX_target_t", "CO2_target_t", "damage_target_usd",
                               "damage_covered_usd"]].copy()
F = F.join(tech, on=k).join(inst, on=k).join(reach, on=k + ["rule"])
F["gap_finance"] = (F.reach - F.coverage).clip(lower=0)
F["gap_rule"] = (F.tech - F.reach).clip(lower=0)
F["gap_timing"] = (F.instant - F.tech).clip(lower=0)
F["gap_technology"] = (1 - F.instant).clip(lower=0)
F["check_sum"] = F[["coverage", "gap_finance", "gap_rule", "gap_timing", "gap_technology"]].sum(axis=1)
_v = F.dropna(subset=["coverage", "reach", "tech", "instant"])
# gap decomposition: the four gaps and the coverage close to 1, and the feasible sets are nested
# (coverage <= reach <= technical maximum <= instant build <= 1) within the solver tolerance
assert ((_v.check_sum - 1).abs() < 1e-6).all(), "gap decomposition does not close"
assert ((_v.coverage - _v.reach) < 1e-6).all() and ((_v.reach - _v.tech) < 1e-6).all() \
    and ((_v.tech - _v.instant) < 1e-6).all() and (_v.instant < 1 + 1e-6).all(), "coverage sets not nested"
# undefined coverage only where there is no target (zero net increase), never silently dropped
_u = F[F.coverage.isna()]
_tc = _u.apply(lambda r: r["damage_target_usd"] if r.fam == "HEALTH" else r[r.fam + "_target_t"], axis=1)
assert (_tc.fillna(0) <= 0).all(), "coverage undefined although a target exists"
save(F, "frontier")
G = F[F.theta == 0.01]
save(G, "gaps")
q = R[R.tag == "required"][k + ["rule", "target_share", "theta_used", "cost_usd_per_yr", "capex_usd"]]
Q = []
for (pr, fam, ts), row in tech.items():
    for rule in ["local", "national", "continental"]:
        rr = reach.get((pr, fam, ts, rule), np.nan)
        for sh in [0.25, 0.5, 0.75, 0.9, 1.0]:
            m = q[(q.pair == pr) & (q.fam == fam) & (q.techset == ts) & (q.rule == rule) &
                  np.isclose(q.target_share, sh)]
            reason = "" if len(m) else ("beyond technical maximum" if sh > row + 1e-9 else
                                        "beyond rule reach (theta=100%)" if sh > rr + 1e-9 else "solver")
            Q.append(dict(pair=pr, fam=fam, techset=ts, rule=rule, target_share=sh,
                          theta_required=float(m.theta_used.iloc[0]) if len(m) else np.nan,
                          cost_usd_per_yr=float(m.cost_usd_per_yr.iloc[0]) if len(m) else np.nan,
                          tech_max=row, rule_reach=rr, not_reachable=reason))
save(pd.DataFrame(Q), "required")
lv = R[R.tag == "levy"][k + ["rule", "levy", "target_share", "levy_rate", "levy_usd_w", "levy_base_MWh_w",
                             "funds_available_usd_w", "cost_usd_per_yr", "coverage"]]
lr = R[R.tag == "levy_reach"].set_index(k + ["rule", "levy"]).coverage.rename("levy_reach")
L = []
for (pr, fam, ts, rule, lvy), cap in lr.items():
    T = tech.get((pr, fam, ts), np.nan)
    for sh in [0.25, 0.5, 0.75, 0.9, 1.0]:
        m = lv[(lv.pair == pr) & (lv.fam == fam) & (lv.techset == ts) & (lv.rule == rule) & (lv.levy == lvy) &
               np.isclose(lv.target_share, sh)]
        reason = "" if len(m) else ("beyond technical maximum" if sh > T + 1e-9 else
                                    "beyond reach with any levy" if sh > cap + 1e-9 else "solver")
        L.append(dict(pair=pr, fam=fam, techset=ts, rule=rule, levy=lvy, target_share=sh,
                      levy_usd_per_MWh=float(m.levy_rate.iloc[0]) if len(m) else np.nan,
                      levy_usd_per_yr=float(m.levy_usd_w.iloc[0]) / NY if len(m) else np.nan,
                      gva_fund_usd_per_yr=float(m.funds_available_usd_w.iloc[0]) / NY if len(m) else np.nan,
                      levy_base_TWh_per_yr=float(m.levy_base_MWh_w.iloc[0]) / NY / 1e6 if len(m) else np.nan,
                      tech_max=T, levy_reach=cap, not_reachable=reason))
save(pd.DataFrame(L), "levy")
rb = R[R.tag == "robust"][k + ["rule", "theta", "variant", "coverage", "cost_usd_per_yr", "SO2_coverage",
                               "NOX_coverage", "CO2_coverage"]
                              + [c for c in ("lp_upper_coverage", "n_fractional_projects", "n_rounded_up")
                                 if c in R]].copy()  # whole units: coverage = rounded lower bound, LP upper bound
cen = rb[rb.variant == "central"].set_index(["pair", "fam", "rule", "theta"]).coverage.rename("central")
rb = rb.join(cen, on=["pair", "fam", "rule", "theta"])
rb["delta"] = rb.coverage - rb.central
save(rb, "robustness")
print(G[G.fam == "HEALTH"][["pair", "rule", "coverage", "gap_finance", "gap_rule", "gap_timing", "gap_technology",
                            "check_sum"]].round(3).to_string())
