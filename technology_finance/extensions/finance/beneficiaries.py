"""Who pays, how much, from where to where, for which technology (beneficiary_ledger, transfer_flows).

Base fund: theta x positive GVA change of a region-year (both_va = data-centre + power-sector GVA). Its split by
contributor uses the positive parts of the components in that region-year (data centres; wind and solar; other
power projects = power_va - ws_va); where components have opposite signs the positive parts exceed the positive
total and the split is proportional (the 'positive total' vs 'sum of positive parts' difference is reported).
Supplementary payment schemes for a required coverage (solve_for='levy' or 'theta' in model.py):
  dc        data-centre developers only, USD per MWh of their positive consumption change;
  dc_w_pv   one rate per MWh on data-centre consumption, wind output and PV output, each on its own positive change;
  va_prop   contributions proportional to positive GVA (the set-aside theta raised above 1%; no per-MWh rate).
Transfers: a balanced network per period (flows()): each country pool's sources (regions' transfers, contributions,
net cross-border inflow carrying the sending pool's payer mix) are cleared pro rata to its uses (regions' receipts,
cross-border outflow, unspent); conservation is checked per pool (transfer_conservation.csv). Pro-rata clearing is an
accounting convention: the pool does not identify bilateral contracts. Each recipient's spending is tagged with the technologies and covered tonnes of its projects.
These are hypothetical policy contracts, not existing levies (see sources/institutional_precedents.csv).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TF = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TF / "scripts"))
from model import COUNTRY as COUNTRY_OF, FB, Scenario, solve  # noqa: E402
from rtf import years  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
W = dict(zip(years, [2, 2, 2, 1]))
NY = sum(W.values())  # seven calendar years, 2029-2035
CASES = [("C5", "HEALTH", 0.75), ("C5", "SO2", 0.75), ("C4", "HEALTH", 0.75), ("Xdefault", "HEALTH", 0.5),
         ("Xdefault", "CO2", 0.5)]


def base_split(pair, theta):
    f = FB[FB.pair == pair].copy()
    f["other_power_va"] = f.power_va - f.ws_va
    pos = f[["dc_va", "ws_va", "other_power_va"]].clip(lower=0)
    tot = f.both_va.clip(lower=0)
    sh = pos.div(pos.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    rows = []
    for (i, r), s in zip(f.iterrows(), sh.itertuples(index=False)):
        fund = theta * tot[i] * r.w
        for payer, share in zip(["data-centre GVA", "wind and solar GVA", "other power GVA"], s):
            if fund * share > 0:
                rows.append(dict(st=r.st, country=r.country, t=r.t, payer=payer, basis="theta x positive GVA",
                                 amount_usd_w=fund * share))
    return pd.DataFrame(rows), float((pos.sum(axis=1) * f.w).sum()), float((tot * f.w).sum())


def levy_split(pair, scheme, rate):
    f = FB[FB.pair == pair]
    cols = {"dc": [("data-centre developers", "d_dc_MWh")],
            "dc_ws": [("data-centre developers", "d_dc_MWh"), ("wind and solar owners", "d_ws_MWh")],
            "dc_w_pv": [("data-centre developers", "d_dc_MWh"), ("wind owners", "d_wind_MWh"),
                        ("PV owners", "d_pv_MWh")]}[scheme]
    rows = []
    for _, r in f.iterrows():
        for payer, c in cols:
            mwh = max(float(r[c]), 0.0)
            if mwh > 0:
                rows.append(dict(st=r.st, country=r.country, t=r.t, payer=payer, basis=f"USD/MWh on positive {c}",
                                 base_MWh_w=mwh * r.w, rate_usd_MWh=rate, amount_usd_w=rate * mwh * r.w))
    return pd.DataFrame(rows)


def flows(det, pair, sc):
    """Balanced payer -> recipient network of one solve, by period. Sources of a country pool: what its regions send,
    the contributions raised in them (pooled rules) and the net cross-border inflow; uses: what its regions receive,
    the cross-border outflow and what stays unspent. Pro-rata clearing: every use draws on the pool's sources in
    proportion to their size, and a cross-border inflow carries the payer composition of the sending pool (solved
    jointly). Each row is the amount a payer region finances in a recipient region (gross of the domestic transfer
    loss); node conservation is checked."""
    L = det["ledger"].copy()
    C = det["cross"]
    X = det["X"]
    tech = X.groupby("st").apply(lambda g: "; ".join(f"{a} x{n}" for a, n in g.opt.value_counts().items()),
                                 include_groups=False)
    pooled = sc.rule in ("national", "continental")
    rows, chk = [], []
    if not pooled:
        return pd.DataFrame(rows), pd.DataFrame(chk)
    for t, g in L.groupby("t"):
        pools = sorted(g.country.unique())
        direct = {k: {} for k in pools}  # pool -> {payer region: USD}
        for r in g.itertuples():
            amt = r.sent_usd + (r.levy_usd if sc.levy else 0.0)
            if amt > 1e-9:
                direct[r.country][r.st] = direct[r.country].get(r.st, 0.0) + amt
        cin = {k: [] for k in pools}
        cout = {k: 0.0 for k in pools}
        for c in C[(C.t == t) & (C.flow_usd > 1e-9)].itertuples():
            a, b_ = c._1, c.to
            if a in cout:
                cout[a] += c.flow_usd
            if b_ in cin:
                cin[b_].append((a, c.flow_usd * (1 - sc.phi_cb)))
        comp = {k: {} for k in pools}
        for _ in range(50):  # payer composition of each pool (fixed point; at most two pools)
            new_ = {}
            for k in pools:
                src = dict(direct[k])
                for a, v in cin[k]:
                    for st, sh in comp.get(a, {}).items():
                        src[st] = src.get(st, 0.0) + v * sh
                tot = sum(src.values())
                new_[k] = {st: v / tot for st, v in src.items()} if tot > 0 else {}
            comp = new_
        for k in pools:
            tot_src = sum(direct[k].values()) + sum(v for _, v in cin[k])
            rec = g[(g.country == k) & (g.received_usd > 1e-9)]
            used = float(rec.received_usd.sum()) + cout[k]
            chk.append(dict(t=t, pool=k, sources_usd=tot_src, received_usd=float(rec.received_usd.sum()),
                            cross_out_usd=cout[k], unspent_usd=tot_src - used))
            for r in rec.itertuples():
                for st, sh in comp[k].items():
                    amt = r.received_usd * sh
                    if amt > 1e-6:
                        rows.append(dict(t=t, payer_region=st, payer_country=str(COUNTRY_OF.get(st, "")),
                                         pool=k, recipient=r.st, recipient_country=k, amount_usd_w=amt,
                                         route="cross-border" if COUNTRY_OF.get(st) != k else "domestic",
                                         recipient_technologies=tech.get(r.st, "")))
    return pd.DataFrame(rows), pd.DataFrame(chk)


def main():
    OUT.mkdir(exist_ok=True)
    led, fl, summ, ck = [], [], [], []
    for pair, fam, share in CASES:
        b = Scenario(pair=pair, fam=fam, rule="continental", theta=0.01 if fam != "CO2" else 0.05)
        out0, det0 = solve(b)
        tgt = out0["damage_target_usd"] if fam == "HEALTH" else out0[fam + "_target_t"]
        req = share * tgt
        schemes = [("dc", dict(levy="dc", solve_for="levy")), ("dc_w_pv", dict(levy="dc_w_pv", solve_for="levy")),
                   ("va_prop", dict(solve_for="theta"))]
        for name, kw in schemes:
            sc = Scenario(pair=pair, fam=fam, rule="continental", theta=b.theta, req_t=req, target_share=share, **kw)
            out, det = solve(sc)
            key = dict(pair=pair, fam=fam, target_share=share, scheme=name, status=out["status"])
            if det is None:
                summ.append(dict(key, feasible=False))
                continue
            th = out["theta_used"]
            B, pos_parts, pos_tot = base_split(pair, th)
            parts = [B.assign(component="base fund")]
            if name != "va_prop":
                parts.append(levy_split(pair, name, out["levy_rate"]).assign(component="supplementary payment"))
            else:  # base fund at min(solved share, base share); the excess over the base share is supplementary
                extra = B.copy()
                extra["amount_usd_w"] *= max(th - b.theta, 0.0) / th if th > 0 else 0.0
                parts = [base_split(pair, min(th, b.theta))[0].assign(component="base fund"),
                         extra.assign(component="supplementary payment (GVA-proportional)")]
            P = pd.concat(parts).assign(**key)
            led.append(P)
            F, K_ = flows(det, pair, sc)
            F = F.assign(**key)
            fl.append(F)
            if len(K_):
                ck.append(K_.assign(**key))
            tot = P.groupby(["component", "payer"]).amount_usd_w.sum() / NY
            summ.append(dict(key, feasible=True, theta=th, supplementary_needed=(out["levy_rate"] > 1e-6) if
                             name != "va_prop" else th > b.theta + 1e-9, levy_rate_usd_MWh=out["levy_rate"],
                             spend_usd_per_yr=out["cost_usd_per_yr"], capex_usd=out["capex_usd"],
                             coverage=out["coverage"], positive_total_vs_parts=pos_parts / pos_tot if pos_tot else np.nan,
                             **{f"{c}|{p}": v for (c, p), v in tot.items()},
                             transfers_usd_per_yr=float(F.amount_usd_w.sum() / NY) if len(F) else 0.0))
    pd.concat(led).to_csv(OUT / "beneficiary_ledger.csv", index=False, float_format="%.8g")
    pd.concat(fl).to_csv(OUT / "transfer_flows.csv", index=False, float_format="%.8g")
    K = pd.concat(ck)
    K.to_csv(OUT / "transfer_conservation.csv", index=False, float_format="%.8g")
    assert (K.unspent_usd >= -1e-3 * K.sources_usd.clip(lower=1)).all(), "pool uses exceed sources"
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "beneficiary_summary.csv", index=False, float_format="%.8g")
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    main()
