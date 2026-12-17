"""Local electricity-balance check of the selected retrofits (work order P1).

CO2 capture lowers a unit's net output by its capacity penalty (EPA Table 6-2), and SO2/NOx controls use auxiliary
power (RCA). The allocation model prices this lost output and charges its emissions to the net avoided CO2. This
script checks whether the lost energy could come from gas combined-cycle capacity that already exists in the same
state in the same case and year: spare NGCC energy = installed NGCC capacity x 8,760 h x 0.85 availability, minus
NGCC generation. A share above 1 means the retrofit would need imports or new capacity, which is outside this
post-processing (no ReEDS rerun).
"""

import pandas as pd

from model import OPT, Scenario, solve
from rtf import DATA, h, hi, save, years

ft = pd.read_csv(DATA / "fleet_totals.csv")
ft["st"] = ft.r.map(h.st)
g = ft[ft.k == "gas-cc"].groupby(["case", "st", "t"])[["G", "C"]].sum()
g["spare_MWh"] = (g.C * 8760 * 0.85 - g.G).clip(lower=0)
rows = []
for pr in ["Xdefault", "Xcap", "Xwind", "C4PM"]:
    for rule, th in [("continental", 0.10), ("none", 0.0)]:
        o, d = solve(Scenario(pair=pr, fam="CO2", rule=rule, theta=th))
        X = d["X"]
        case = hi[pr]
        y = OPT[(OPT.case == case) & (OPT.fam == "CO2")].set_index(["key", "opt", "t"])
        for t in years:
            z = X[X.comm <= t].copy()  # in service in solve year t
            z["lost"] = [y.lost_MWh.get((k, a, t), 0.0) for k, a in zip(z.key, z.opt)]
            z["lost"] *= z.x
            for s, v in z.groupby("st").lost.sum().items():
                sp = float(g.spare_MWh.get((case, s, t), 0.0))
                rows.append(dict(pair=pr, rule=rule, theta=th, t=t, st=s, lost_MWh=v, spare_ngcc_MWh=sp,
                                 share_of_spare=v / sp if sp > 0 else float("inf")))
B = pd.DataFrame(rows)
B = B[B.lost_MWh > 1]
save(B, "local_balance")
print(B.groupby(["pair", "rule"]).agg(states=("st", "nunique"), lost_TWh=("lost_MWh", lambda s: s.sum() / 1e6),
                                      max_share=("share_of_spare", "max")).round(3))
