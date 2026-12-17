"""retrofits only vs additional wind/solar only vs both, one fund, same targets, rules and financing.

Physical system H = C5 for both comparisons; targets and fund bases differ: C5 (C5 - C3) and Xdefault (C5 - C4) are
solved separately (never sharing money or adding tonnes). Families SO2, NOX, HEALTH (SO2+NOx damage-weighted), CO2
(Xdefault: the continental net increase; C5 has none), and MULTI (shared budget for SO2+NOx damage and CO2, epsilon
constraint on CO2 coverage) against a split budget (half to HEALTH, half to CO2). Every wind/solar allocation is
verified by the exact joint redispatch (portfolio.solve_verified). Outputs in data/: portfolio_frontier.csv,
renewable_portfolio.csv (selected tiers), redispatch_balance.csv (exact portfolio redispatch by year),
source_emissions.csv (exact reductions by source state and year), renewable_funding.csv (cash flows of key cases).
"""

import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

import portfolio as pf
import rrd
from model import Scenario, solve

sys.path.insert(0, str(rrd.R.parent / "finance"))
import cashflows as cf  # noqa: E402

RULES = ["local", "national", "continental"]


def tag_of(sc, basis):
    return "_".join(str(v) for v in (sc.pair, sc.fam, sc.rule, sc.theta, sc.re, sc.co2_eps, sc.levy, basis,
                                      sc.techset, sc.solve_for, sc.target_share)).replace(".", "p")


def _ver():  # checkpoints are tied to the code and candidate/screening data that produced them
    import hashlib
    h = hashlib.sha256()
    for f in ("portfolio.py", "redispatch.py", "rrd.py", "run_re.py", "candidates.py", "screen.py"):
        h.update((rrd.R / "scripts" / f).read_bytes())
    for f in ("model.py", "rtf.py", "rca.py"):
        h.update((rrd.R.parents[1] / "scripts" / f).read_bytes())
    h.update((rrd.R.parent / "finance" / "cashflows.py").read_bytes())
    for f in ("re_candidates.csv", "re_candidate_mix.csv", "re_screen_C5.csv", "re_screen_state_C5.csv"):
        p_ = rrd.DATA / f
        if p_.exists():
            h.update(p_.read_bytes())
    # allocation inputs: options, abatement, attribution, funding bases, targets (content)
    for p_ in sorted((rrd.R.parents[1] / "data").glob("*.csv")):
        if p_.name in ("options.csv", "option_year.csv", "unit_year.csv", "units.csv", "eia_controls.csv",
                       "funding_base.csv", "marginal_damages.csv") or p_.name.startswith("fb_"):
            h.update(p_.read_bytes())
    h.update(rrd.run_stamp("C5").encode())  # the ReEDS run itself
    return h.hexdigest()[:10]


CK = rrd.R / "cache" / "run_re" / _ver()


def job(args):
    """Each scenario is checkpointed in cache/run_re/, so an interrupted run resumes where it stopped."""
    sc, basis, label = args
    f = CK / f"{tag_of(sc, basis)}_{label}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    r = _job(sc, basis, label)
    if r[0].get("status") != -1:  # failures are not cached, so they are retried
        CK.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(r, f)
    return r


def _job(sc, basis, label):
    t0 = time.time()
    try:
        if sc.re == "none":
            out, det = solve(sc)
            res = dict(out, exact_coverage=out.get("coverage"), lp_coverage=out.get("coverage"), re_MW=0.0,
                       lp_exact_gap=0.0, iterations=0)
            extra = None
        else:
            res, d = pf.solve_verified(sc, basis=basis, tag=tag_of(sc, basis))
            det = d["det"] if d else None
            extra = d
    except Exception as e:  # recorded, not dropped
        return dict(status=-1, message=repr(e), label=label, basis=basis, **sc.__dict__), None
    res.update(label=label, basis=basis, seconds=time.time() - t0)
    keep = None
    if det is not None:
        X = det["X"].copy()
        keep = dict(X=X)
        if extra is not None:
            keep.update(Y=extra["Y"], SR=extra["SR"])
        if label in ("key",):
            re_tab = None
            if sc.re != "none":
                re_tab = pd.read_pickle(rrd.R.parents[1] / "data" / f"extra_{tag_of(sc, basis)}.pkl")
                if extra is not None and extra.get("phi") is not None:  # throughput costs at the reported
                    re_tab = dict(re_tab, unit_scale=pf.unit_scale_from_phi(extra["phi"]))  # allocation
            s, y, C = cf.summarise(sc, res, det, re_tab)
            keep.update(cash=s, cash_years=y)
    return res, keep


def scenarios():
    S = []
    for pr in ("C5", "Xdefault"):
        fams = ["SO2", "NOX", "HEALTH"] + (["CO2"] if pr == "Xdefault" else [])
        for fam in fams:
            for r in RULES:
                for th in ((0.05, 0.10) if fam == "CO2" else (0.01, 0.05)):
                    for re in ("none", "only", "joint"):
                        lab = "key" if (r == "continental" and th in (0.01, 0.10) and re != "none") else "grid"
                        S.append((Scenario(pair=pr, fam=fam, rule=r, theta=th, re=re, tag="re"), "reeds", lab))
        # technical maximum (no budget limit) of each option set
        for fam in fams:
            for re in ("none", "only", "joint"):
                S.append((Scenario(pair=pr, fam=fam, rule="none", theta=0.0, re=re, tag="re_max"), "reeds", "max"))
    # shared multi-pollutant budget (Xdefault, continental): epsilon on CO2 coverage; split-budget reference
    for th in (0.05, 0.10):
        for re in ("none", "joint"):
            for eps in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                S.append((Scenario(pair="Xdefault", fam="MULTI", rule="continental", theta=th, re=re, co2_eps=eps,
                                   tag="multi"), "reeds", "multi"))
            for fam in ("HEALTH", "CO2"):
                S.append((Scenario(pair="Xdefault", fam=fam, rule="continental", theta=th / 2, re=re, tag="split"),
                          "reeds", "split"))
    # least uniform contribution (data centres, wind and PV each on its own positive change; on a 1% fund, 5% for CO2)
    # for a required coverage, with each option set (renewable-specific contributions)
    for pr, fam, th, share in (("Xdefault", "CO2", 0.05, 0.5), ("C5", "HEALTH", 0.01, 0.75),
                               ("Xdefault", "HEALTH", 0.01, 0.5)):
        for re in ("none", "only", "joint"):
            S.append((Scenario(pair=pr, fam=fam, rule="continental", theta=th, re=re, levy="dc_w_pv",
                               solve_for="levy", target_share=share, tag="re_levy"), "reeds", "levy"))
    # cost-basis sensitivity of the wind/solar options
    for basis in ("epa", "itc"):
        S.append((Scenario(pair="Xdefault", fam="CO2", rule="continental", theta=0.10, re="joint", tag="re_cost"),
                  basis, "cost"))
        S.append((Scenario(pair="C5", fam="HEALTH", rule="continental", theta=0.05, re="joint", tag="re_cost"),
                  basis, "cost"))
        S.append((Scenario(pair="C5", fam="SO2", rule="continental", theta=0.05, re="joint", tag="re_cost"),
                  basis, "cost"))
    return S


def main():
    S = scenarios()
    with Pool(12) as p:
        res = p.map(job, S, chunksize=1)
    R = pd.DataFrame([r for r, _ in res])
    R.to_csv(rrd.DATA / "portfolio_frontier.csv", index=False, float_format="%.8g")
    units, bal, src, cash, cy = [], [], [], [], []
    for (r, k) in res:
        if not k:
            continue
        key = dict(pair=r["pair"], fam=r["fam"], rule=r["rule"], theta=r["theta"], re=r["re"], co2_eps=r["co2_eps"],
                   basis=r["basis"], label=r["label"])
        units.append(k["X"].assign(**key))
        if "Y" in k:
            bal.append(k["Y"].assign(**key))
            src.append(k["SR"].assign(**key))
        if "cash" in k:
            cash.append(dict(key, **k["cash"]))
            if k["cash_years"] is not None:
                cy.append(k["cash_years"].assign(**key))
    U = pd.concat(units)
    U.to_csv(rrd.DATA / "portfolio_units.csv", index=False, float_format="%.8g")
    U[U.opt.astype(str).str.startswith("RE ")].to_csv(rrd.DATA / "renewable_portfolio.csv", index=False,
                                                       float_format="%.8g")
    if bal:
        pd.concat(bal).to_csv(rrd.DATA / "redispatch_balance.csv", index=False, float_format="%.8g")
        pd.concat(src).to_csv(rrd.DATA / "source_emissions.csv", index=False, float_format="%.8g")
    pd.DataFrame(cash).to_csv(rrd.DATA / "renewable_funding.csv", index=False, float_format="%.8g")
    import platform, scipy  # producing fingerprint and environment, stored with the results
    (rrd.DATA / "run_re_fingerprint.txt").write_text(
        f"checkpoint fingerprint {CK.name}\nReEDS C5 content hash {rrd.run_stamp('C5')}\n"
        f"python {platform.python_version()} scipy {scipy.__version__} pandas {pd.__version__} "
        f"numpy {np.__version__} {platform.platform()}\n")
    if cy:
        pd.concat(cy).to_csv(rrd.DATA / "renewable_funding_years.csv", index=False, float_format="%.8g")
    if "message" not in R:
        R["message"] = ""
    bad = R[R.status != 0]
    log = [f"{len(R)} scenarios; status {R.status.value_counts().to_dict()}",
           "non-optimal:\n" + (bad[["pair", "fam", "rule", "theta", "re", "message"]].to_string() if len(bad)
                               else "none"),
           f"max |LP - exact| coverage gap: {R.lp_exact_gap.abs().max():.4f}"]
    (rrd.AUD / "run_re_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
