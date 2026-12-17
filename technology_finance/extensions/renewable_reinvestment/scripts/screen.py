"""Response of the anchored redispatch to each candidate tier, every model year of the window.

For year t (2030, 2032, 2034, 2035) the case is anchored once (redispatch.anchor), then for each zone x technology:
T1 = effect of the first 1,000 MW alone; T2 = effect of 3,000 MW minus effect of 1,000 MW (the marginal 2,000 MW).
Effects are tonnes removed by source state (SO2, NOx) and in total (CO2), fossil MWh by technology group and
vintage share, used/curtailed energy and fuel+VOM / carbon-cost savings. Single-candidate responses ignore the
competition of several candidates for the same fossil output; portfolios are therefore re-solved jointly
(portfolio.py) and the screening coefficients are only the menu of the allocation model.
"""

import sys
from multiprocessing import Pool

import pandas as pd

import rrd
import redispatch as rd

CASE = sys.argv[1] if len(sys.argv) > 1 else "C5"
YEARS = [2030, 2032, 2034, 2035]
_A = {}


def mixX(row, scale):
    return {(i, row.r): scale * float(s) for i, s in (p.split(":") for p in row.mix.split(";"))}


def work(args):
    year, cand_rows = args
    a = _A[year]
    out, det = [], []
    for _, g in cand_rows.groupby(["tech", "r"]):
        g = g.sort_values("tier")
        prev, prevdet = None, None
        X = {}
        for _, row in g.iterrows():
            for k, v in mixX(row, row.MW).items():
                X[k] = X.get(k, 0.0) + v
            o, x = rd.solve(a, dict(X))
            if o["status"] != 0:
                raise RuntimeError(o)
            dd = x["det"].groupby("st")[["SO2_reduced_t", "NOX_reduced_t", "CO2_reduced_t", "reduced_MWh"]].sum()
            gg = x["det"].assign(new_MWh=x["det"].reduced_MWh * x["det"].post2027_cap_share)
            rec = {k: v for k, v in o.items() if isinstance(v, (int, float))}
            rec["post2027_capshare_reduced_MWh"] = float(gg.new_MWh.sum())
            inc = dict(rec)
            incd = dd
            if prev is not None:
                inc = {k: rec[k] - prev.get(k, 0.0) for k in rec}
                incd = dd.sub(prevdet, fill_value=0.0)
            inc.update(cand=row.cand, year=year, MW=row.MW)
            out.append(inc)
            incd = incd.reset_index().assign(cand=row.cand, year=year)
            det.append(incd)
            prev, prevdet = rec, dd
    return out, det


def init(case):
    for y in YEARS:
        a, dev = rd.anchor(rrd.load(case, y))
        _A[y] = a


if __name__ == "__main__":
    cands = pd.read_csv(rrd.DATA / "re_candidates.csv").merge(pd.read_csv(rrd.DATA / "re_candidate_mix.csv"), on="cand")
    devs = []
    for y in YEARS:
        a, dev = rd.anchor(rrd.load(CASE, y))
        devs.append(dev)
    pd.DataFrame(devs).to_csv(rrd.DATA / f"anchor_deviation_{CASE}.csv", index=False)
    zones = sorted(cands.r.unique())
    chunks = [(y, cands[cands.r.isin(zones[j::6])]) for y in YEARS for j in range(6)]
    with Pool(12, initializer=init, initargs=(CASE,)) as p:
        res = p.map(work, chunks, chunksize=1)
    S = pd.DataFrame([r for o, _ in res for r in o])
    D = pd.concat([x for _, dl in res for x in dl])
    S.to_csv(rrd.DATA / f"re_screen_{CASE}.csv", index=False, float_format="%.6g")
    D.to_csv(rrd.DATA / f"re_screen_state_{CASE}.csv", index=False, float_format="%.6g")
    print(len(S), "tier-years")
