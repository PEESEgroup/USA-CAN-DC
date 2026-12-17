"""Same-charge comparison: wind/PV capital annualised with EPA's 14.3% capital charge, as the retrofits and CO2
capture (basis 'epa'); complements run_re.py (ReEDS CRF, 'reeds'). Writes data/portfolio_frontier_epa.csv."""
from multiprocessing import Pool

import pandas as pd

import rrd
from model import Scenario
from run_re import job

S = []
for pr, fams in (("Xdefault", ["CO2", "HEALTH", "SO2"]), ("C5", ["HEALTH", "SO2", "NOX"])):
    for fam in fams:
        rules = ("local", "national", "continental") if fam == "CO2" else ("local", "continental")
        for r in rules:
            for th in ((0.05, 0.10) if fam == "CO2" else (0.01, 0.05)):
                for re in ("only", "joint"):
                    S.append((Scenario(pair=pr, fam=fam, rule=r, theta=th, re=re, tag="re_epa"), "epa", "grid"))
for eps in (0.0, 0.1, 0.2, 0.3):
    S.append((Scenario(pair="Xdefault", fam="MULTI", rule="continental", theta=0.10, re="joint", co2_eps=eps,
                       tag="multi_epa"), "epa", "multi"))

if __name__ == "__main__":
    with Pool(13) as p:
        res = p.map(job, S, chunksize=1)
    R = pd.DataFrame([r for r, _ in res])
    R.to_csv(rrd.DATA / "portfolio_frontier_epa.csv", index=False, float_format="%.8g")
    print(len(R), R.status.value_counts().to_dict())
