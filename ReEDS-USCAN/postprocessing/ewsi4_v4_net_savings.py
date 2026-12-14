"""EWSI4 V4: case savings relative to C0, net of the cost of closing each case's adequacy shortfall.

    python postprocessing/ewsi4_v4_net_savings.py --runs D:/prgm/ReEDS-USCAN-PC/runs --prefix E4V4_EWSI4V4 --out <csv>

PI decision 2026-11-15 (V4_PRESET_DATA_REVIEW.md section F): report siting savings net of the adequacy shortfall.
Method (static, documented in current_work_package/ewsi4_v4/README.md):
1. Savings = horizon present value of system cost of C0 minus that of the case (investment categories weighted by
   pvf_cap, operating categories by pvf_onm_int, as in the V3 result review). A second column leaves out the
   transfer categories (TRANSFERS: Canadian carbon price payments, RGGI allowance purchases at the floor and
   CCR prices), which are payments between parties, not resource costs.
2. Shortfall, per region, in the last PRAS year. PRAS writes only sample means per hour: <r>_EUE (MWh) and <r>_LOLE
   (probability of a shortfall in that hour). Firm capacity x in a region cuts the unserved energy of every event by
   at most x, so the case's remaining expected unserved energy is at least sum_h max(0, EUE_h - x * LOLE_h). The
   shortfall is the smallest x for which that sum falls to C0's annual total in the region (0 if the case is not
   worse). Using annual totals avoids picking up hourly sampling noise. Per region this is a lower bound on the
   capacity needed; summing regions ignores sharing over transmission, which works the other way.
3. Adequacy cost = shortfall MW x new gas-CT capital cost (cost_cap.csv, 2004$/MW) x the mean gas-CT financial
   multiplier of the shortfall regions (cost_cap_fin_mult.csv), in the PRAS year, weighted by pvf_cap of that year.
4. Net savings = savings - adequacy cost. Static adjustment, not a re-solve; full CT capital is charged with no
   credit for its energy value.

Transmission report correction (2026-11-21): e_report.gms reports interzonal transmission investment as the
year-on-year change of cumulative capex over routes_inv. In the E0 cases (Sw_CrossBorderTransmissionExpansion=0)
the prescribed ND_SPP-SK upgrade (650 MW, 2028) is counted in 2028 and then leaves routes_inv in 2030, so
systemcost.csv shows -172.3 M$ in each of ND_SPP and SK in 2030 although nothing was retired or refunded (the
solution is identical to the E1 case). Before weighting, negative BA-year values of the interzonal transmission
investment categories (systemcost_ba.csv) are therefore set to zero; the removed amount is reported per case.
In the V4 results these are the only negative rows (C0, C2, C6: -344.6 M$ in 2030).
"""

import argparse
import glob
import os

import h5py
import numpy as np
import pandas as pd


def case_dir(runs, prefix, cid):
    hits = sorted(glob.glob(os.path.join(runs, f"{prefix}_{cid}_*")))
    if len(hits) != 1:
        raise FileNotFoundError(f"{prefix}_{cid}_*: {len(hits)} matches in {runs}")
    return hits[0]


def pvf(case, name):
    d = pd.read_csv(os.path.join(case, "inputs_case", name), header=None)
    d = d[pd.to_numeric(d[0], errors="coerce").notna()]
    return dict(zip(d[0].astype(int), d[1].astype(float)))


TRANSFERS = ("op_v4_carbon_price_can", "op_v4_rggi_allowances")
TRANS_INV = ("inv_transmission_interzone_ac_investment", "inv_transmission_interzone_dc_investment")


def transmission_report_fix(case):
    """Per (category, year): amount to add back to systemcost.csv so that negative BA-year interzonal
    transmission investment counts as zero (see the module docstring)."""
    ba = pd.read_csv(os.path.join(case, "outputs", "systemcost_ba.csv"))
    neg = ba[ba.sys_costs.isin(TRANS_INV) & (ba.Value < 0)]
    return (-neg.groupby(["sys_costs", "t"]).Value.sum()).to_dict()


def corrected_systemcost(case):
    sc = pd.read_csv(os.path.join(case, "outputs", "systemcost.csv"))
    for (s, t), add in transmission_report_fix(case).items():
        hit = (sc.sys_costs == s) & (sc.t == t)
        if hit.sum() != 1:
            raise ValueError(f"{case}: expected one systemcost row for {s} {t}, found {hit.sum()}")
        sc.loc[hit, "Value"] += add
    return sc


def horizon_pv(case, exclude=()):
    pc, po = pvf(case, "pvf_cap.csv"), pvf(case, "pvf_onm_int.csv")
    sc = corrected_systemcost(case)
    sc = sc[~sc.sys_costs.isin(exclude)]
    w = [pc[t] if s.startswith("inv_") else po[t] for s, t in zip(sc.sys_costs, sc.t)]
    return float((sc.Value * np.array(w)).sum())


def pras_file(case):
    files = sorted(glob.glob(os.path.join(case, "ReEDS_Augur", "PRAS", "PRAS_*i*.h5")))
    files = [f for f in files if not f.endswith(("-energy.h5", "-flow.h5"))]
    if not files:
        raise FileNotFoundError(f"no PRAS results in {case}")
    return files[-1]


def hourly(path, suffix):
    with h5py.File(path, "r") as f:
        return {k[:-len(suffix)]: np.asarray(f[k]) for k in f.keys() if k.endswith(suffix)}


def shortfall(eue, lole, eue0):
    """Per-region shortfall (MW), see the module docstring: smallest x with
    sum_h max(0, EUE_h - x * LOLE_h) <= sum_h EUE0_h, found by bisection."""
    out = {}
    for r, e in eue.items():
        target = float(np.sum(eue0.get(r, 0.0)))
        p = lole[r]
        if float(np.sum(e)) <= target + 1e-6:
            continue

        def residual(x):
            return float(np.sum(np.maximum(0.0, e - x * p)))

        lo, hi = 0.0, 1.0
        while residual(hi) > target:
            hi *= 2
            if hi > 1e7:
                raise ValueError(f"{r}: no finite shortfall")
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if residual(mid) > target else (lo, mid)
        out[r] = hi
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prefix", default="E4V4_EWSI4V4")
    ap.add_argument("--cases", default="C0,C1,C2,C3,C4,C5,C6")
    ap.add_argument("--base-prefix", help="prefix of the C0 run used as the base (default: --prefix); V4 sensitivity "
                                          "cases: --prefix E4V4S_EWSI4V4S --base-prefix E4V4_EWSI4V4")
    ap.add_argument("--base-id", default="C0", help="case id of the base run (default C0); V4 wind limit sensitivities: "
                                                     "--prefix E4V4S_EWSI4V4S --base-id C0CW4 --cases C4CW4,C5CW4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = a.cases.split(",")
    dirs = {c: case_dir(a.runs, a.prefix, c) for c in ids}
    base = case_dir(a.runs, a.base_prefix or a.prefix, a.base_id)
    pv0, pv0_x = horizon_pv(base), horizon_pv(base, TRANSFERS)
    f0 = pras_file(base)
    year = int(os.path.basename(f0).split("_")[1].split("i")[0])
    eue0 = hourly(f0, "_EUE")
    rows = []
    for c in ids:
        case = dirs[c]
        f = pras_file(case)
        ## PRAS also writes aggregate series (e.g. USA_EUE); keep model regions only
        regions = set(pd.read_csv(os.path.join(case, "inputs_case", "hierarchy.csv")).iloc[:, 0])
        eue = {r: v for r, v in hourly(f, "_EUE").items() if r in regions}
        short = shortfall(eue, hourly(f, "_LOLE"), eue0)
        capcost = pd.read_csv(os.path.join(case, "outputs", "cost_cap.csv"))
        cc = float(capcost[(capcost.i.str.lower() == "gas-ct") & (capcost.t == year)].Value.iloc[0])
        fm = pd.read_csv(os.path.join(case, "outputs", "cost_cap_fin_mult.csv"))
        fm = fm[(fm.i.str.lower() == "gas-ct") & (fm.t == year)]
        mult = float(fm[fm.r.isin(short)].Value.mean()) if short else 0.0
        cost = sum(short.values()) * cc * mult * pvf(case, "pvf_cap.csv")[year]
        saving = pv0 - horizon_pv(case)
        saving_x = pv0_x - horizon_pv(case, TRANSFERS)
        row = {"case": c, "pras_year": year,
               "trans_report_fix_1e9": sum(transmission_report_fix(case).values()) / 1e9,
               "saving_pv_1e9": saving / 1e9,
               "saving_excl_transfers_pv_1e9": saving_x / 1e9, "shortfall_mw": sum(short.values()),
               "adequacy_cost_pv_1e9": cost / 1e9, "net_saving_pv_1e9": (saving - cost) / 1e9,
               "net_saving_excl_transfers_pv_1e9": (saving_x - cost) / 1e9,
               "shortfall_regions": ";".join(f"{r}:{v:.0f}" for r, v in sorted(short.items()))}
        rows.append(row)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(a.out, index=False)
    print(out.drop(columns="shortfall_regions").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
