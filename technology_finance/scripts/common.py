"""Paths, comparisons and calendar weights shared by the technology-finance scripts.

Set two environment variables before running:
  USCAN_RUNS  folder that holds the finished ReEDS-USCAN case folders (one per case; the case code, e.g. C3, C4 or
              C5SC50, is the token after the batch prefix in the folder name, as written by runbatch.py)
  TF_INPUTS   folder with ledger.csv, the state/province-year operating ledger of each comparison (source-emission
              changes and operating value added of power and data-centre projects, from the employment
              post-processing)
"""
import os
import re
from pathlib import Path

import pandas as pd

RUNS = Path(os.environ.get("USCAN_RUNS", "runs"))
INPUTS = Path(os.environ.get("TF_INPUTS", "inputs"))
_CASE = re.compile(r"_(C\d[A-Z0-9]*)(?:_|$)")
runs = {m.group(1): p for p in sorted(RUNS.glob("*")) if p.is_dir() and (m := _CASE.search(p.name))}

# comparisons: siting-only (vs fixed siting) and joint minus domestic siting
B = dict.fromkeys("C4 C5 C5S25 C5S75 C4SC50 C5SC50".split(), "C3")
B["C4PM"] = "C2PM"
pairs = {**B, "Xdefault": "C4", "Xcap": "C4SC50", "Xwind": "C4CW4"}
hi = {**{p: p for p in B}, "Xdefault": "C5", "Xcap": "C5SC50", "Xwind": "C5CW4"}
years = [2030, 2032, 2034, 2035]
windows = {"full": [2, 2, 2, 1], "short": [0, 2, 2, 1], "end": [0, 0, 0, 1]}  # calendar weights of the 2030, 2032, 2034 and 2035 solves (2029-2035)

HIER = runs["C3"] / "inputs_case/hierarchy.csv"
h = pd.read_csv(HIER).rename(columns={"*r": "r"}).set_index("r")[["st", "country", "interconnect", "transreg"]]
assert len(h) == 84 and h.st.nunique() == 58
st = h.groupby("st").country.first()
fx = 1 / pd.read_csv(runs["C3"] / "inputs_case/deflator.csv", index_col=0).loc[2024, "Deflator"]  # 2004 -> 2024 USD
