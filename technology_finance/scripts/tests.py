"""Unit tests required by the work order (section 9) and accounting identities. Run: python3 tests.py"""

from dataclasses import replace

import numpy as np
import pandas as pd

import model
import rca
from model import Scenario, solve
from rtf import AUD, DATA

res = []


def check(name, cond, detail=""):
    res.append((name, bool(cond), detail))
    assert cond, f"{name}: {detail}"


b = Scenario(pair="C5", fam="HEALTH", rule="local", theta=0.01)
# 1. zero budget -> nothing financed
o, d = solve(replace(b, theta=0.0))
check("zero budget gives zero coverage", o["coverage"] < 1e-9 and o["cost_w_usd"] < 1e-3, f"cov={o['coverage']}")
# 2. zero technical capacity -> nothing covered even with no budget limit
saved = model.OPT
model.OPT = saved.iloc[0:0]
o, d = solve(replace(b, rule="none"))
check("no eligible option gives zero coverage", o["coverage"] < 1e-9, f"cov={o['coverage']}")
model.OPT = saved
# 3. unlimited budget equals the technical maximum
tech, _ = solve(replace(b, rule="none"))
big, _ = solve(replace(b, rule="continental", theta=1e6))
# (local rule: regions without positive GVA cannot finance their units at any theta; that is the rule gap)
check("infinite pooled budget reaches technical maximum", abs(big["coverage"] - tech["coverage"]) < 1e-6,
      f"{big['coverage']} vs {tech['coverage']}")
# 4. no transfers: national with total transfer loss equals local; national >= local; continental >= national
loc, _ = solve(b)
nat_l, _ = solve(replace(b, rule="national", phi_d=1.0))
nat, _ = solve(replace(b, rule="national"))
con, dc = solve(replace(b, rule="continental"))
check("national with 100% transfer loss equals local", abs(nat_l["coverage"] - loc["coverage"]) < 1e-6,
      f"{nat_l['coverage']} vs {loc['coverage']}")
check("pooling never lowers coverage", con["coverage"] >= nat["coverage"] - 1e-7 >= loc["coverage"] - 2e-7,
      f"{loc['coverage']}, {nat['coverage']}, {con['coverage']}")
# 5. fully controlled unit: abatement of a unit already at the floor is zero
Y = pd.read_csv(DATA / "option_year.csv", dtype={"key": str})
check("abatement never negative for SO2/NOx", (Y[["SO2", "NOX", "SO2_uni", "NOX_uni"]] >= -1e-9).all().all())
U = pd.read_csv(DATA / "unit_year.csv", dtype={"key": str}).query("key != 'unidentified'").set_index(["case", "key", "t"])
so2 = Y[Y.fam == "SO2"].join(U[["SO2_eg"]], on=["case", "key", "t"])
check("abatement never exceeds the unit's attributed emissions", (so2.SO2 <= so2.SO2_eg + 1e-6).all())
HI = U.HI.reindex(pd.MultiIndex.from_frame(so2[["case", "key", "t"]])).values
rate = so2.SO2_eg.values * rca.LB_PER_T / np.where(HI > 0, HI, np.nan)
at_floor = rate <= 0.06 + 1e-12
check("units at or below the 0.06 lb/MMBtu floor get no wet-FGD abatement",
      (so2.SO2.values[at_floor & so2.opt.str.startswith("Wet FGD").values] < 1e-6).all(), f"n={at_floor.sum()}")
# 6. ledger identities: spending <= funds + net receipts + carry; transfers balance
L = dc["ledger"]
bal = L.fund_usd + L.received_net_usd - L.sent_usd - L.spent_usd
carry_in = L.groupby("st").carried_forward_usd.shift(1).fillna(0)
check("every region-year balances (fund + receipts + carry-in >= spending + sent + carry-out)",
      (bal + carry_in - L.carried_forward_usd >= -1e-3).all(), f"min={float((bal + carry_in - L.carried_forward_usd).min())}")
cr = dc["cross"]
for c in ["USA", "CAN"]:
    for t in L.t.unique():
        rec = L[(L.country == c) & (L.t == t)].received_usd.sum()
        sent = L[(L.country == c) & (L.t == t)].sent_usd.sum()
        inflow = cr[(cr.to == c) & (cr.t == t)].flow_usd.sum()
        outflow = cr[(cr["from"] == c) & (cr.t == t)].flow_usd.sum()
        check(f"pool {c} {t}: paid out <= collected + net cross-border", rec <= sent + inflow - outflow + 1e-3,
              f"{rec} vs {sent + inflow - outflow}")
check("continental spending <= funds", con["cost_w_usd"] <= con["funds_available_usd_w"] * (1 + 1e-6))
# 7. coverage never exceeds target, and monotone in theta
prev = -1
for th in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]:
    o, _ = solve(replace(b, rule="continental", theta=th))
    check(f"coverage within [0,1] at theta {th}", -1e-9 <= o["coverage"] <= 1 + 1e-9)
    check(f"coverage monotone at theta {th}", o["coverage"] >= prev - 1e-7)
    prev = o["coverage"]
# 8. commissioning: no abatement before an option is in service
o, d = solve(replace(b, fam="CO2", pair="Xdefault", rule="none"))
X = d["X"]
first = model.FIRST
check("CO2 capture commissioned no earlier than EPA's first year",
      all(c >= first[(k, a)] for k, a, c in zip(X.key, X.opt, X.comm)))
# 9. LP rounding: whole physical units, lower bound <= LP upper bound
o, d = solve(replace(b, integer=True, rule="continental"))
check("rounded retrofits are whole units", np.allclose(d["X"].x, np.round(d["X"].x), atol=1e-6))
check("rounded coverage (lower bound) <= LP coverage (upper bound)",
      o["rounded_lower_coverage"] <= o["lp_upper_coverage"] + 1e-9 and abs(o["coverage"] - o["rounded_lower_coverage"]) < 1e-9)
# 10. RCA transcription reproduces the workbook
import subprocess, sys  # noqa: E401,E402
r = subprocess.run([sys.executable, "rca.py"], capture_output=True, text=True)
check("RCA formulas reproduce EPA workbook examples", r.returncode == 0, r.stdout[-300:])
pd.DataFrame(res, columns=["test", "passed", "detail"]).to_csv(AUD / "unit_tests.csv", index=False)
print(f"{sum(p for _, p, _ in res)}/{len(res)} tests passed")
