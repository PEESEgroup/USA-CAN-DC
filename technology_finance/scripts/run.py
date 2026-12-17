"""Scenario runs of the technology-finance model and their ledgers.

Families: SO2 (strict = EPA IPM 2023 retrofit options; extended = + wet FGD replacement of existing scrubbers),
NOX, HEALTH (joint SO2+NOx with one shared fund, damage-weighted) and CO2 (continental net increase).
For each comparison:
  frontier   coverage as a function of theta (0.5-10% of positive GVA change) under the local, national and
             continental rules, and with no budget limit (technical maximum) and without construction lead times;
  required   least theta for 25/50/75/90/100% coverage (when reachable at theta = 100%);
  levy       least contribution of data-centre developers (and of wind and solar owners) in USD per MWh of the
             positive change in their consumption (generation), added to a 1% GVA fund, for the same coverages;
  gap        decomposition of the uncovered target: technology (no option, even built at once), construction
             timing (lead times), rule (money cannot reach the source region under the rule, even with theta=100%)
             and finance (not enough money at the given theta);
  robust     sensitivities of the central settings (theta 1%, local and continental) for C5 and Xdefault.
Outputs in data/: intervention_results.csv (one row per solve), frontier.csv, required.csv, levy.csv, gaps.csv,
robustness.csv, intervention_units.csv, funding_ledger.csv, transfers.csv; checks/solve_log.txt.
"""

import time
from dataclasses import replace
from multiprocessing import Pool

import pandas as pd

from model import Scenario, solve
from rtf import AUD, pairs, save

PAIRS = list(pairs)
# technology tiers: strict = T0 (EPA IPM 2023), upgrade = T1 (T0 + evidence-calibrated upgrade of existing wet FGD,
# the central set), extended = T2 (T1 + full replacement by a new wet FGD, exploratory)
FAMS = [("SO2", "strict"), ("SO2", "upgrade"), ("SO2", "extended"), ("NOX", "upgrade"), ("HEALTH", "strict"),
        ("HEALTH", "upgrade"), ("HEALTH", "extended"), ("CO2", "upgrade")]
UPG_LOW, UPG_HIGH = 33.0 / 70.0, 138.59 / 70.0  # evidence range of the upgrade capital cost (USD/kW)
PRUDENT = dict(techset="upgrade", upg_mult=UPG_HIGH, basis="direct_va", integer=True, annual_target=True,
               paygo=True, phi_d=0.1, phi_cb=0.1)
COMBINED = {"reference": dict(techset="upgrade"), "prudent": PRUDENT, "extended potential": dict(techset="extended")}
RULES = ["local", "national", "continental"]
THETAS = [0.005, 0.01, 0.02, 0.05, 0.10]
SHARES = [0.25, 0.5, 0.75, 0.9, 1.0]
DETAIL = {("C5", "HEALTH", "local", 0.01), ("C5", "HEALTH", "continental", 0.01), ("C5", "HEALTH", "national", 0.01),
          ("Xdefault", "HEALTH", "local", 0.01), ("Xdefault", "HEALTH", "national", 0.01),
          ("Xdefault", "HEALTH", "continental", 0.01), ("Xdefault", "CO2", "continental", 0.10),
          ("C5", "SO2", "continental", 0.01), ("C4", "HEALTH", "continental", 0.01)}


def run(sc):
    t0 = time.time()
    try:
        out, det = solve(sc)
    except Exception as e:  # recorded, never silently dropped
        return dict(status=-1, message=repr(e), **sc.__dict__), None
    out["seconds"] = time.time() - t0
    key = (sc.pair, sc.fam, sc.rule, sc.theta)
    keep = det is not None and sc.tag == "frontier" and key in DETAIL and sc.techset == "upgrade"
    if det is not None and sc.integer:  # rounded allocations are kept for the release and as incumbents
        return out, dict(X=det["X"], rounded=True)
    return out, (det if keep else None)


def pmap(scs):
    with Pool(14) as p:
        return p.map(run, scs, chunksize=1)


def main():
    log = []
    S = []
    for pr in PAIRS:
        for fam, ts in FAMS:
            b = Scenario(pair=pr, fam=fam, techset=ts, tag="frontier")
            S.append(replace(b, rule="none", theta=0.0))
            S.append(replace(b, rule="none", theta=0.0, instant=True, tag="instant"))
            for r in RULES:
                S.append(replace(b, rule=r, theta=1.0, tag="reach"))
                S += [replace(b, rule=r, theta=th) for th in THETAS]
    res = pmap(S)
    R = pd.DataFrame([r[0] for r in res])
    log.append(f"stage 1: {len(S)} solves, status counts {R.status.value_counts().to_dict()}")
    # ---- required theta and levy (requirements capped at what the rule can reach)
    key = ["pair", "fam", "techset"]
    tech = R[(R.tag == "frontier") & (R.rule == "none")].set_index(key)
    reach = R[R.tag == "reach"].set_index(key + ["rule"])

    def target(row, fam):
        return row["damage_target_usd"] if fam == "HEALTH" else row[fam + "_target_t"]

    def covered(row, fam):
        return row["damage_covered_usd"] if fam == "HEALTH" else row[fam + "_covered_t"]

    S2 = []
    for pr in PAIRS:
        for fam, ts in FAMS:
            T = target(tech.loc[(pr, fam, ts)], fam)
            if not T > 0:
                continue
            for r in RULES:
                cap_r = covered(reach.loc[(pr, fam, ts, r)], fam)
                for sh in SHARES:
                    req = sh * T
                    if cap_r * (1 - 1e-4) < req <= cap_r * (1 + 1e-6):  # the share equals the reachable maximum
                        req = cap_r * (1 - 1e-4)
                    if req <= cap_r * (1 - 1e-4):
                        S2.append(Scenario(pair=pr, fam=fam, techset=ts, rule=r, solve_for="theta", req_t=req,
                                           target_share=sh, tag="required"))
            if ts != "upgrade":
                continue
            for lv in (["dc", "dc_ws"] if fam in ("HEALTH", "CO2") else ["dc"]):
                for r in RULES:
                    S2.append(Scenario(pair=pr, fam=fam, techset=ts, rule=r, theta=0.01, levy=lv, tag="levy_reach"))
    res2 = pmap(S2)
    R2 = pd.DataFrame([r[0] for r in res2])
    lr = R2[R2.tag == "levy_reach"].set_index(key + ["rule", "levy"])
    S3 = []
    for (pr, fam, ts, r, lv), row in lr.iterrows():
        T = target(tech.loc[(pr, fam, ts)], fam)
        cap_l = covered(row, fam)
        for sh in SHARES:
            req = sh * T
            if cap_l * (1 - 1e-4) < req <= cap_l * (1 + 1e-6):  # the share equals the reachable maximum
                req = cap_l * (1 - 1e-4)
            if req <= cap_l * (1 - 1e-4):
                S3.append(Scenario(pair=pr, fam=fam, techset=ts, rule=r, theta=0.01, levy=lv, solve_for="levy",
                                   req_t=req, target_share=sh, tag="levy"))
    # ---- robustness
    rob = []
    for pr in ["C5", "Xdefault", "C4", "Xcap", "Xwind"]:
        for fam in ["HEALTH", "SO2", "CO2"]:
            for r, th in [("local", 0.01), ("continental", 0.01), ("continental", 0.05)]:
                if fam == "CO2" and th < 0.05:
                    continue
                b = Scenario(pair=pr, fam=fam, rule=r, theta=th, tag="robust")
                var = {"central": b, "strict technology set": replace(b, techset="strict"),
                       "T2: + full scrubber replacement": replace(b, techset="extended"),
                       "upgrade cost low (33 USD/kW)": replace(b, upg_mult=UPG_LOW),
                       "upgrade cost high (138.59 USD/kW)": replace(b, upg_mult=UPG_HIGH),
                       "upgrade to 96% removal": replace(b, upg_eta=0.96),
                       "upgrade to 96% at 33 USD/kW": replace(b, upg_eta=0.96, upg_mult=UPG_LOW),
                       "upgrade 96% at 138.59 USD/kW": replace(b, upg_eta=0.96, upg_mult=UPG_HIGH),
                       "upgrade only with annual measured removal": replace(b, upg_src="annual"),
                       "no remaining-life capital charge": replace(b, remlife=False),
                       "uniform emission attribution": replace(b, attrib="uni"),
                       "capital cost -30%": replace(b, capex_mult=0.7), "capital cost +30%": replace(b, capex_mult=1.3),
                       "capital charge 7%/20 yr": replace(b, crf=0.07 * 1.07 ** 20 / (1.07 ** 20 - 1), crf_life=20),
                       "capital charge 0%/30 yr": replace(b, crf=1 / 30, crf_life=30),
                       "pay-as-you-go capital": replace(b, paygo=True), "no banking": replace(b, banking=False),
                       "construction +2 yr": replace(b, lead_extra=2),
                       "whole-unit retrofits (LP rounding)": replace(b, integer=True),
                       "annual targets": replace(b, annual_target=True),
                       "short window": replace(b, window="short"), "2035 only": replace(b, window="end"),
                       "data-centre GVA only": replace(b, basis="dc_va"),
                       "direct GVA only": replace(b, basis="direct_va"),
                       "transfer loss 10% (domestic and cross-border)": replace(b, phi_d=0.1, phi_cb=0.1),
                       "cross-border loss 25%": replace(b, phi_cb=0.25)}
                if fam == "HEALTH":
                    var["H6C damage weights"] = replace(b, cr="H6C")
                    var["47-state health weights only"] = replace(b, md_mode="health47")
                    var["proxy weights low (p25)"] = replace(b, md_mode="proxy_low")
                    var["proxy weights high (p75)"] = replace(b, md_mode="proxy_high")
                    var["unweighted tonnes"] = replace(b, md_mode="physical")
                if fam == "CO2":
                    var["replacement energy zero-emission"] = replace(b, co2_case="CO2_low")
                    var["replacement energy at unit rate"] = replace(b, co2_case="CO2_high")
                for name, sc in var.items():
                    sc.tag = "robust"
                    rob.append((name, sc))
    # ---- combined scenarios: every comparison, rule and 1%/5% set-aside
    for pr in PAIRS:
        for fam in ["HEALTH", "SO2", "NOX"]:
            for r in RULES:
                for th in (0.01, 0.05):
                    for name, kw in COMBINED.items():
                        rob.append(("combined: " + name, Scenario(pair=pr, fam=fam, rule=r, theta=th, tag="combined",
                                                                  **kw)))
    S3 += [sc for _, sc in rob]
    # whole-unit scenarios in waves local -> national -> continental: the rounded allocation of the tighter pooling
    # rule is offered as incumbent to the wider one, which nests it
    res3 = [None] * len(S3)
    done = {}
    lkey = lambda sc_, r_: repr(replace(sc_, rule=r_, incumbent=()))  # noqa: E731
    for wave in (["none", "local"], ["national"], ["continental"]):
        idx = [i for i, sc_ in enumerate(S3) if (sc_.integer and sc_.rule in wave)
               or (wave[0] == "none" and not sc_.integer)]
        for i in idx:
            sc_ = S3[i]
            if sc_.integer:
                prev = {"national": ["local"], "continental": ["national", "local"]}.get(sc_.rule, [])
                for r_ in prev:
                    if lkey(sc_, r_) in done:
                        X_ = done[lkey(sc_, r_)]
                        S3[i] = replace(sc_, incumbent=tuple(zip(X_.key, X_.opt, X_.tau.astype(int), X_.x.round(9))))
                        break
        for i, r_ in zip(idx, pmap([S3[i] for i in idx])):
            res3[i] = r_
            if S3[i].integer and r_[1] is not None:
                done[lkey(S3[i], S3[i].rule)] = r_[1]["X"]
    R3 = pd.DataFrame([r[0] for r in res3])
    names = [n for n, _ in rob]
    R3.loc[R3.tag.isin(["robust", "combined"]), "variant"] = names
    # dominant-region exclusion (region with the largest positive GVA change) for the central robustness cases
    S4 = []
    from model import FB
    for pr in ["C5", "Xdefault", "C4", "Xcap", "Xwind"]:
        f = FB[FB.pair == pr]
        dom = (f.both_va.clip(lower=0) * f.w).groupby(f.st).sum().idxmax()
        for fam in ["HEALTH", "SO2", "CO2"]:
            for r, th in [("local", 0.01), ("continental", 0.01), ("continental", 0.05)]:
                if fam == "CO2" and th < 0.05:
                    continue
                S4.append(Scenario(pair=pr, fam=fam, rule=r, theta=th, exclude_funds=(dom,), tag="robust"))
    res4 = pmap(S4)
    R4 = pd.DataFrame([r[0] for r in res4])
    R4["variant"] = "exclude largest fund region (" + R4.exclude_funds + ")"
    ALL = pd.concat([R, R2, R3, R4], ignore_index=True)
    save(ALL, "intervention_results")
    log.append(f"total solves {len(ALL)}, status {ALL.status.value_counts().to_dict()}")
    bad = ALL[ALL.status != 0]
    log.append("non-optimal solves:\n" + (bad[[c for c in ("pair", "fam", "rule", "tag", "variant", "message",
                                                          "stage1_status", "stage2_status") if c in bad]].to_string()
                                           if len(bad) else "none"))
    # ---- detail ledgers
    units, ledg, cross = [], [], []
    for res_ in (res,):
        for o, d in res_:
            if d is None:
                continue
            k = dict(pair=o["pair"], fam=o["fam"], rule=o["rule"], theta=o["theta"], tag=o["tag"])
            units.append(d["X"].assign(**k))
            ledg.append(d["ledger"].assign(**k))
            if len(d["cross"]):
                cross.append(d["cross"].assign(**k))
    save(pd.concat(units).drop_duplicates(), "intervention_units")
    save(pd.concat(ledg).drop_duplicates(), "funding_ledger")
    save(pd.concat(cross).drop_duplicates(), "transfers")
    rx = []  # every rounded whole-unit allocation
    for i, (o, d) in enumerate(res3):
        if d is not None and d.get("rounded"):
            rx.append(d["X"].assign(pair=o["pair"], fam=o["fam"], rule=o["rule"], theta=o["theta"], tag=o["tag"],
                                    variant=R3.variant.iloc[i], rounding_order=o.get("rounding_order")))
    save(pd.concat(rx, ignore_index=True), "intervention_units_rounded")
    (AUD / "solve_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
