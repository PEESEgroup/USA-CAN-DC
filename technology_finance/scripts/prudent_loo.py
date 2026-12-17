"""Leave-one-out decomposition of the prudent combined scenario (joint siting C5, health-weighted, US-Canada pool,
1% set-aside): coverage with each prudent assumption reverted to its central value. Writes data/prudent_loo.csv."""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from model import Scenario, solve
from rtf import save
from run import PRUDENT

CENTRAL = dict(upg_mult=1.0, basis="both_va", integer=False, annual_target=False, paygo=False, phi_d=0.0, phi_cb=0.0)


def one(args):
    name, kw = args
    o, _ = solve(Scenario(pair="C5", fam="HEALTH", rule="continental", theta=0.01, tag="loo", **kw))
    return dict(dropped=name, coverage=o["coverage"], status=o["status"], lp_upper_coverage=o.get("lp_upper_coverage"),
                rounding_order=o.get("rounding_order"))


if __name__ == "__main__":
    # the prudent rounded allocation is offered as incumbent to every relaxation in which it stays feasible, so a
    # relaxation cannot report less than the prudent result merely because the rounding heuristic lands elsewhere
    #; coverage is the attained whole-unit result, lp_upper_coverage the continuous bound
    o0, d0 = solve(Scenario(pair="C5", fam="HEALTH", rule="continental", theta=0.01, tag="loo", **PRUDENT))
    X0 = d0["X"]
    inc = tuple(zip(X0.key, X0.opt, X0.tau.astype(int), X0.x.round(9)))
    jobs = [("none (prudent)", dict(PRUDENT))]
    for k in ["upg_mult", "basis", "integer", "annual_target", "paygo"]:
        kw = dict(PRUDENT); kw[k] = CENTRAL[k]; kw["incumbent"] = inc if kw["integer"] else (); jobs.append((k, kw))
    kw = dict(PRUDENT); kw["phi_d"] = 0.0; kw["phi_cb"] = 0.0; kw["incumbent"] = inc
    jobs.append(("transfer losses", kw))
    with ProcessPoolExecutor(7) as ex:
        out = pd.DataFrame(list(ex.map(one, jobs)))
    save(out, "prudent_loo")
    print(out.to_string())
