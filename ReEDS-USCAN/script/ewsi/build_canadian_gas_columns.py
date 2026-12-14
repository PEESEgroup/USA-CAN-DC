"""Add the Canadian columns to the natural-gas scenarios that lack them (run once, 2026-12-06).

Only ngscen AEO_2025_reference carries Canadian gas prices, quantities and supply-curve intercepts (the V4 data,
identical to AEO_2025_reference_CANF1PA). The other AEO scenarios (AEO_2025_HOG/LOG, AEO_2023_reference/HOG/LOG)
have only the nine US census divisions, so a US+Canada case with one of them had no gas price in Canada. This
script adds the Canadian columns, built the way the V4 data were built
(current_work_package/ewsi4_v2_gas_fix_f1/code/02_build_candidates.py, candidate PrimaryAEOHub):

- Price. V4: Canadian hub price + median provincial premium, where from 2024 the hub follows the AEO 2025 reference
  Henry Hub (with the CER basis kept for the western NIT hub). Here the hub follows the scenario's own outlook:
  from 2024, the Canadian price is the V4 price plus the change of the scenario's US electric-sector price against
  AEO 2025 reference (mean over the nine US divisions, weighted by AEO 2025 reference electric-sector gas use, both
  in 2004$). The scenarios differ in their US hub and supply outlook, so this moves Canada with the scenario's
  North American gas market. Before 2024 (history) the V4 prices are kept.
- Quantities (ng_demand, ng_tot_demand): the V4 Canadian columns (CER Energy Futures 2023); the AEO scenarios cover
  only the US.
- Intercepts (alpha), rule B of the V4 data: alpha = P - nat_beta * Qnat - cd_beta0(r) * Q_elec(r), with Qnat the
  sum of the scenario's US and the Canadian electric-sector use; alpha = P in 2010.

Prices are written in the scenario's dollar year (inputs/fuelprices/dollaryear.csv). The US columns are not changed
(the Canadian values are appended to each line). The script first applies the calculation to AEO 2025 reference: its
price part is then an identity (the price change is zero), but the alpha part checks that rule B and the quantities
reproduce the V4 Canadian intercepts. It refuses to run twice.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
FP = REEDS / "inputs" / "fuelprices"
REF = "AEO_2025_reference"
SCENARIOS = ["AEO_2025_HOG", "AEO_2025_LOG", "AEO_2023_reference", "AEO_2023_HOG", "AEO_2023_LOG"]
US = ["East_North_Central", "East_South_Central", "Mid_Atlantic", "Mountain", "New_England", "Pacific",
      "South_Atlantic", "West_North_Central", "West_South_Central"]
NAT_BETA = 0.1352          # as in the V4 build
FIRST_OUTLOOK_YEAR = 2024  # V4: the hub follows the AEO outlook from 2024


def read(kind, scen):
    df = pd.read_csv(FP / f"{kind}_{scen}.csv", index_col=0)
    df.index = df.index.astype(int)
    return df


def deflator(scen):
    year = pd.read_csv(FP / "dollaryear.csv").set_index("Scenario")["Dollar.Year"].astype(int)[scen]
    d = pd.read_csv(REEDS / "inputs" / "financials" / "deflator.csv").set_index("*Dollar.Year")["Deflator"]
    return float(d[year])


def canadian(scen, ref=None):
    """Canadian price (file dollars), ng_demand, ng_tot_demand and alpha columns for scen."""
    ref = ref or {k: read(k, REF) for k in ["ng", "ng_demand", "ng_tot_demand", "alpha"]}
    can = [c for c in ref["ng"].columns if c not in US]
    p_ref = ref["ng"] * deflator(REF)                      # 2004$
    p_scen = read("ng", scen) * deflator(scen)
    w = ref["ng_demand"][US]
    years = p_ref.index
    ubar = lambda p: (p.loc[years, US] * w.loc[years]).sum(axis=1) / w.loc[years].sum(axis=1)
    delta = (ubar(p_scen) - ubar(p_ref)).where(years >= FIRST_OUTLOOK_YEAR, 0.0)
    price = p_ref[can].add(delta, axis=0)
    if (price <= 0).any().any():
        raise ValueError(f"{scen}: non-positive Canadian price")
    q_elec = ref["ng_demand"][can]
    q_tot = ref["ng_tot_demand"][can]
    qnat = read("ng_demand", scen)[US].sum(axis=1) + q_elec.sum(axis=1)
    b0 = pd.read_csv(FP / "cd_beta0.csv", index_col=0).iloc[:, 0]
    alpha_years = ref["alpha"].index
    alpha = (price.loc[alpha_years] - NAT_BETA * qnat.loc[alpha_years].values[:, None]
             - q_elec.loc[alpha_years].mul(b0[can], axis=1))
    alpha.loc[alpha_years.min()] = price.loc[alpha_years.min()]
    return {"ng": price / deflator(scen), "ng_demand": q_elec, "ng_tot_demand": q_tot, "alpha": alpha}


def append(kind, scen, cols, fmt):
    path = FP / f"{kind}_{scen}.csv"
    raw = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.split(nl)
    if lines[-1] == "":
        lines = lines[:-1]
    head = lines[0].split(",")
    if set(cols.columns) & set(head):
        raise SystemExit(f"{path.name} already has Canadian columns")
    out = [lines[0] + "," + ",".join(cols.columns)]
    for line in lines[1:]:
        t = int(line.split(",")[0])
        out.append(line + "," + ",".join(fmt(v) for v in cols.loc[t]))
    path.write_bytes((nl.join(out) + nl).encode("utf-8"))


def main():
    ref = {k: read(k, REF) for k in ["ng", "ng_demand", "ng_tot_demand", "alpha"]}
    can = [c for c in ref["ng"].columns if c not in US]
    ## check: the calculation reproduces the V4 Canadian columns of AEO 2025 reference
    chk = canadian(REF, ref)
    assert np.allclose(chk["ng"], ref["ng"][can], atol=1e-6), "price check failed"
    rows = ref["alpha"].index
    err = (chk["alpha"][can] - ref["alpha"].loc[rows, can]).abs().max().max()
    assert err < 1e-5, f"alpha check failed ({err})"
    for scen in SCENARIOS:
        cols = canadian(scen, ref)
        for kind in ["ng", "ng_demand", "ng_tot_demand", "alpha"]:
            order = [c for c in ref[kind].columns if c not in US]
            append(kind, scen, cols[kind][order], lambda v: f"{v:.9f}")
        p = cols["ng"].loc[[2024, 2030, 2035, 2050], ["Alberta", "Ontario"]] * deflator(scen)
        print(f"{scen}: Canadian columns added; 2004$/MMBtu\n{p.round(2).to_string()}")


if __name__ == "__main__":
    main()
