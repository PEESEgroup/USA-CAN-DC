"""QA for JEDI/Excel-driven employment results: detect events dropped or corrupted by Office/COM errors.

EWSI4 V4: tracked copy of the V3 QA script (employment/results/_v3_tools/check_jedi.py, git-ignored), used by
script/ewsi/ewsi4_v4_employment.py. Only change: the cross-case comparison (check F) uses every V3 and V4 result
folder (E4V3_EWSI4V3_*, E4V4_EWSI4V4_*), which share the JEDI method (50 MW hydro reference plant).

Usage: python check_jedi.py <case_result_dir> [<case_result_dir> ...]
Writes <case>/jedi_qa_report.md and <case>/jedi_qa_flags.csv; prints one line per case; exit 1 if any FAIL.

Checks (FAIL = must be fixed by rerunning the affected tech; WARN = review):
 A coverage     every supported build event has exactly one construction raw row; every operating response id has
                actual/cf0/cf1 anchors; transmission rows all evaluated; no JEDI error rows.
 B zeros        construction: every direct/indirect/induced/total jobs/earnings/output/VA metric > 0 and finite.
                operating: all metrics > 0 wherever capacity_factor > 0 (cf0/zero-CF rows may legitimately be 0).
 C partial      a component (direct/indirect/induced) is 0 while the total is > 0 (half-written workbook).
 D intensity    jobs per MW far from the (tech, country) median: < 0.2x or > 5x (stale or wrong-workbook values).
 E stale        two events of one tech with different MW but identical total jobs (result copied from the previous event).
 F determinism  an identical event in another case (same st, tech, online_year, MW, CF) must give the same jobs
                (relative tolerance QA_F_REL_TOL = 1e-4; same MW = within QA_F_MW_REL_TOL = 1e-5).
 G popups       Excel popup-monitor log lines other than the start line.
 H merge        JEDI totals in the merged base files equal the JEDI module annual totals (nothing lost in the merge).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["st", "tech", "online_year"]
COMP = ["direct", "indirect", "induced"]
# Check F relative tolerance. 1e-6 flagged Excel recalculation noise (C6 2026-11-20: NE land-based wind 2035,
# 106.36536 vs 106.36520 jobs, rel 1.5e-6); 1e-4 still catches stale or wrong-workbook results.
QA_F_REL_TOL = 1e-4
# Check F pairs events on MW rounded to 4 decimals, which merges different tiny builds (C5S75 2026-11-23: PE ng-cc 2032,
# 0.002740 MW vs 0.002669 MW in V4 C4, identical jobs/MW); only pairs whose unrounded MW agree this closely are compared.
QA_F_MW_REL_TOL = 1e-5


def same_mw(a, b):
    """True where two MW columns are the same event size (relative difference within QA_F_MW_REL_TOL)."""
    return (a - b).abs() <= QA_F_MW_REL_TOL * np.maximum(a.abs(), b.abs())


def metrics(df, kind):
    if kind == "con":
        return [c for c in df.columns if c.startswith("construction_") and c.endswith(tuple("_" + x for x in COMP + ["total"]))]
    return [c for c in df.columns if c.startswith("operating_") and c.endswith(tuple("_" + x + "_annual" for x in COMP + ["total"]))]


def same_method(case: Path) -> bool:
    """True if the case's JEDI run used the 50 MW hydro nameplate cap (results only comparable within one method)."""
    return (case / "jedi" / "hydro_cap_provenance.json").exists()


_SIG = {}
def structural_signatures(case: Path, om):
    """(st, tech, online_year, anchor, zero-pattern) signatures seen in at least one OTHER results dir (V3 or earlier runs)."""
    key = case.name
    if key in _SIG: return _SIG[key]
    out = set()
    for f in case.parent.glob("*/jedi/operating_response_impacts_raw.csv"):
        if f.parent.parent == case: continue
        try: t = pd.read_csv(f, low_memory=False)
        except Exception: continue
        m = [c for c in om if c in t]
        t = t[t.capacity_factor > 0]
        b = t[(~np.isfinite(t[m].astype(float))).any(axis=1) | (t[m] <= 0).any(axis=1)]
        for r in b.itertuples(index=False):
            rr = r._asdict()
            out.add((rr["st"], rr["tech"], rr["online_year"], rr["operating_response_anchor"], ",".join(c for c in om if not (np.isfinite(rr.get(c, np.nan)) and rr.get(c, 0) > 0))))
    _SIG[key] = out
    return out


def load(case: Path):
    j = case / "jedi"
    rd = lambda n: pd.read_csv(j / n, low_memory=False) if (j / n).exists() else None
    return {
        "events": rd("supported_build_events.csv"),
        "con": rd("construction_impacts_raw.csv"),
        "op": rd("operating_response_impacts_raw.csv"),
        "basis": rd("operating_basis_events.csv"),
        "tx": rd("transmission_impacts_raw.csv"),
        "txev": rd("transmission_supported_build_events.csv"),
        "err": rd("construction_impacts_errors.csv"),
        "jcon": rd("construction_impacts_annual.csv"),
        "jop": rd("operating_impacts_annual.csv"),
        "txcon": rd("transmission_construction_impacts_annual.csv"),
        "txop": rd("transmission_operating_impacts_annual.csv"),
    }


def check_case(case: Path, others: list[Path]):
    d = load(case)
    flags = []  # (check, level, detail, n)
    rows = []

    def flag(check, level, detail, sub=None):
        flags.append((check, level, detail))
        if sub is not None and len(sub):
            s = sub.copy(); s.insert(0, "check", check); s.insert(1, "level", level); rows.append(s)

    con, op, ev = d["con"], d["op"], d["events"]
    if con is None or ev is None:
        flag("A", "FAIL", "JEDI raw outputs missing")
        return flags, rows
    # A coverage
    ek = ev.assign(build_mw=ev.build_mw.round(3)).groupby(KEY + ["build_mw"]).size()
    ck = con.assign(build_mw=con.build_mw.round(3)).groupby(KEY + ["build_mw"]).size()
    miss = ek.index.difference(ck.index); extra = ck.index.difference(ek.index); dup = ck[ck > 1]
    if len(miss) or len(extra) or len(dup):
        flag("A", "FAIL", f"construction events missing={len(miss)} unexpected={len(extra)} duplicated={len(dup)}",
             pd.DataFrame(list(miss) + list(extra), columns=KEY + ["build_mw"]))
    else:
        flag("A", "ok", f"construction raw rows = supported events = {len(ev)}")
    if op is not None:
        anch = op.groupby("operating_response_id").agg(tech=("tech", "first"), a=("operating_response_anchor", lambda s: ",".join(sorted(set(s)))))
        norm = anch.groupby("tech").a.agg(lambda s: s.value_counts().index[0])
        bad = anch[anch.a != anch.tech.map(norm)]
        nb = len(d["basis"]) if d["basis"] is not None else None
        lvl = "FAIL" if len(bad) or (nb is not None and op.operating_response_id.nunique() != nb) else "ok"
        flag("A", lvl, f"operating responses {op.operating_response_id.nunique()} (basis events {nb}), responses whose anchor set differs from their tech's usual set {len(bad)}", bad.reset_index() if len(bad) else None)
    if d["tx"] is not None:
        st = d["tx"]["status"].astype(str).value_counts().to_dict() if "status" in d["tx"] else {}
        ntxev = len(d["txev"]) if d["txev"] is not None else None
        notok = {k: v for k, v in st.items() if k not in ("supported", "success", "ok", "evaluated")}
        flag("A", "WARN" if notok else "ok", f"transmission raw rows {len(d['tx'])} (events {ntxev}), status {st}")
    nerr = 0 if d["err"] is None else len(d["err"])
    flag("A", "FAIL" if nerr else "ok", f"JEDI error rows {nerr}", d["err"])

    # B zeros / non-finite
    cm = metrics(con, "con")
    bad = con[(~np.isfinite(con[cm].astype(float))).any(axis=1) | (con[cm] <= 0).any(axis=1)]
    flag("B", "FAIL" if len(bad) else "ok", f"construction events with a zero/NaN metric: {len(bad)}",
         bad[KEY + ["country", "build_mw"]] if len(bad) else None)
    if op is not None:
        om = metrics(op, "op")
        pos = op[op.capacity_factor > 0]
        bad = pos[(~np.isfinite(pos[om].astype(float))).any(axis=1) | (pos[om] <= 0).any(axis=1)].copy()
        z0 = op[(op.capacity_factor <= 0)]
        bad["pattern"] = bad.apply(lambda r: ",".join(c for c in om if not (np.isfinite(r[c]) and r[c] > 0)), axis=1)
        sig = set(zip(bad.st, bad.tech, bad.online_year, bad.operating_response_anchor, bad.pattern))
        known = structural_signatures(case, om)
        new = bad[[(a, b, c, d, e) not in known for a, b, c, d, e in zip(bad.st, bad.tech, bad.online_year, bad.operating_response_anchor, bad.pattern)]]
        rep_ = bad.drop(new.index)
        cols = KEY + ["country", "operating_response_id", "operating_response_anchor", "capacity_factor", "operating_basis_stock_mw", "operating_jobs_fte_direct_annual", "pattern"]
        flag("B", "FAIL" if len(new) else "ok",
             f"operating rows with CF>0 and a zero/negative/NaN metric not reproduced in other runs (Office-error suspects): {len(new)}",
             new[cols] if len(new) else None)
        if len(rep_):
            flag("B", "WARN", "STRUCTURAL (identical in other runs, workbook issue not an Office error): " +
                 "; ".join(f"{r.tech} {r.st} {int(r.online_year)} {r.operating_response_anchor} stock {r.operating_basis_stock_mw:,.0f} MW direct jobs {r.operating_jobs_fte_direct_annual:,.1f}" for r in rep_.itertuples()),
                 rep_[cols])
        flag("B", "ok", f"CF=0 rows (legitimately zero for CF-driven O&M): {len(z0)}")
        # cf1 must be >= cf0 and actual between them
        g = op.pivot_table(index="operating_response_id", columns="operating_response_anchor", values="operating_jobs_fte_total_annual", aggfunc="first")
        if {"actual", "cf0", "cf1"} <= set(g.columns):
            mono = g[(g.cf1 + 1e-9 < g.cf0) | (g.actual > g.cf1 + 1e-6) | (g.actual + 1e-6 < g.cf0)]
            flag("B", "FAIL" if len(mono) else "ok", f"operating responses with actual outside [cf0, cf1]: {len(mono)}",
                 mono.reset_index() if len(mono) else None)

    # C partial components
    def partial(df, pre, suf):
        out = []
        for m in ("jobs_fte", "earnings_usd", "output_usd", "value_added_usd"):
            tot = f"{pre}_{m}_total{suf}"
            if tot not in df: continue
            for c in COMP:
                col = f"{pre}_{m}_{c}{suf}"
                if col in df: out.append(df[(df[tot] > 0) & (df[col] <= 0)])
        return pd.concat(out).drop_duplicates() if out else df.iloc[:0]
    pc = partial(con, "construction", "")
    po = partial(op[op.capacity_factor > 0], "operating", "_annual") if op is not None else con.iloc[:0]
    if op is not None and len(po):
        om_ = metrics(op, "op"); known = structural_signatures(case, om_)
        pat = po.apply(lambda r: ",".join(c for c in om_ if not (np.isfinite(r[c]) and r[c] > 0)), axis=1)
        po = po[[(a, b, c, d, e) not in known for a, b, c, d, e in zip(po.st, po.tech, po.online_year, po.operating_response_anchor, pat)]]
    # direct operating jobs can legitimately be identical across anchors; only zeros count here
    flag("C", "FAIL" if len(pc) else "ok", f"construction events with a zero component under a positive total: {len(pc)}",
         pc[KEY + ["country", "build_mw"]] if len(pc) else None)
    flag("C", "FAIL" if len(po) else "ok", f"operating rows (CF>0) with a zero component under a positive total: {len(po)}",
         po[KEY + ["country", "operating_response_anchor"]] if len(po) else None)

    # D intensity outliers
    c2 = con.assign(jpm=con.construction_jobs_fte_total / con.build_mw)
    c2["med"] = c2.groupby(["tech", "country"]).jpm.transform("median")
    c2["ratio"] = c2.jpm / c2.med
    out = c2[(c2.ratio < 0.2) | (c2.ratio > 5)]
    flag("D", "WARN" if len(out) else "ok", f"construction jobs/MW outliers (<0.2x or >5x tech-country median): {len(out)}",
         out[KEY + ["country", "build_mw", "jpm", "med", "ratio"]] if len(out) else None)
    if op is not None:
        o1 = op[op.operating_response_anchor == "cf1"].copy()
        o1["jpm"] = o1.operating_jobs_fte_total_annual / o1.operating_basis_stock_mw
        o1["med"] = o1.groupby(["tech", "country"]).jpm.transform("median"); o1["ratio"] = o1.jpm / o1.med
        out = o1[(o1.ratio < 0.2) | (o1.ratio > 5)]
        flag("D", "WARN" if len(out) else "ok", f"operating (cf1) jobs/MW outliers: {len(out)}",
             out[KEY + ["country", "operating_basis_stock_mw", "jpm", "med", "ratio"]] if len(out) else None)

    # E stale copies
    s = con.assign(j=con.construction_jobs_fte_total.round(6), mw=con.build_mw.round(3))
    dupj = s.groupby(["tech", "j"]).mw.nunique()
    stale = s.set_index(["tech", "j"]).loc[dupj[dupj > 1].index].reset_index() if (dupj > 1).any() else s.iloc[:0]
    flag("E", "FAIL" if len(stale) else "ok", f"construction events sharing identical jobs with a different MW: {len(stale)}",
         stale[KEY + ["country", "build_mw", "construction_jobs_fte_total"]] if len(stale) else None)

    # F cross-case determinism
    ckey = KEY + ["country", "b"]
    mine = con.assign(b=con.build_mw.round(4))[ckey + ["build_mw", "construction_jobs_fte_total"]]
    nd, ncmp = [], 0
    for oth in others:
        f = oth / "jedi" / "construction_impacts_raw.csv"
        if not f.exists() or oth == case or same_method(oth) != same_method(case): continue
        t = pd.read_csv(f, low_memory=False, usecols=KEY + ["country", "build_mw", "construction_jobs_fte_total"])
        t = t.assign(b=t.build_mw.round(4))[ckey + ["build_mw", "construction_jobs_fte_total"]]
        m = mine.merge(t, on=ckey, suffixes=("", "_other"))
        m = m[same_mw(m.build_mw, m.build_mw_other)]
        ncmp += len(m)
        r = m[(m.construction_jobs_fte_total - m.construction_jobs_fte_total_other).abs() > QA_F_REL_TOL * m.construction_jobs_fte_total.abs().clip(lower=1)]
        if len(r): nd.append(r.assign(other=oth.name))
    if op is not None:
        okey = KEY + ["country", "b", "operating_response_anchor", "cfr"]
        mo = op.assign(b=op.operating_basis_stock_mw.round(4), cfr=op.capacity_factor.round(6))[okey + ["operating_basis_stock_mw", "operating_jobs_fte_total_annual"]]
        for oth in others:
            f = oth / "jedi" / "operating_response_impacts_raw.csv"
            if not f.exists() or oth == case or same_method(oth) != same_method(case): continue
            t = pd.read_csv(f, low_memory=False)
            t = t.assign(b=t.operating_basis_stock_mw.round(4), cfr=t.capacity_factor.round(6))[okey + ["operating_basis_stock_mw", "operating_jobs_fte_total_annual"]]
            m = mo.merge(t, on=okey, suffixes=("", "_other"))
            m = m[same_mw(m.operating_basis_stock_mw, m.operating_basis_stock_mw_other)]; ncmp += len(m)
            r = m[(m.operating_jobs_fte_total_annual - m.operating_jobs_fte_total_annual_other).abs() > QA_F_REL_TOL * m.operating_jobs_fte_total_annual.abs().clip(lower=1)]
            if len(r): nd.append(r.assign(other=oth.name))
    ndf = pd.concat(nd) if nd else None
    nnd = 0 if ndf is None else len(ndf)
    flag("F", "FAIL" if nnd else "ok", f"identical events compared with other cases run with the same hydro method ({'capped' if same_method(case) else 'uncapped'}): {ncmp}, mismatching: {nnd}", ndf)

    # I hydro method (capped runs): reference plant <= 50 MW and positive direct O&M wherever CF > 0
    if same_method(case):
        hc = con[con.tech == "hydro"]
        big = hc[hc.nameplate_value > 50.0 + 1e-9]
        ho = op[(op.tech == "hydro") & (op.capacity_factor > 0)] if op is not None else con.iloc[:0]
        neg = ho[ho.operating_jobs_fte_direct_annual <= 0] if len(ho) else ho
        flag("I", "FAIL" if len(big) or len(neg) else "ok",
             f"hydro 50 MW cap: construction events with nameplate > 50 MW {len(big)}; operating rows (CF>0) with direct O&M jobs <= 0 {len(neg)}; "
             f"direct O&M jobs/MW (cf1) min {((ho.operating_jobs_fte_direct_annual / ho.operating_basis_stock_mw)[ho.operating_response_anchor == 'cf1']).min():.3f}",
             pd.concat([big[KEY + ["country", "nameplate_value"]], neg[KEY + ["country", "operating_jobs_fte_direct_annual"]]]) if len(big) or len(neg) else None)

    # G popups
    pl = case / "jedi" / "excel_popup_monitor.log"
    lines = [l for l in pl.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip() and "started" not in l] if pl.exists() else ["popup log missing"]
    flag("G", "WARN" if lines else "ok", f"popup-monitor events: {len(lines)}" + (f" (first: {lines[0][:150]})" if lines else ""))

    # H merge consistency
    mb = case / "construction_impacts_annual_base.csv"
    if mb.exists() and d["jcon"] is not None:
        mc = pd.read_csv(mb); mo_ = pd.read_csv(case / "operating_impacts_annual_base.csv")
        jcol = next((c for c in ("construction_jobs_fte_total", "jobs_total", "total_jobs") if c in d["jcon"]), None)
        ocol = next((c for c in ("operating_jobs_fte_total_annual", "operating_jobs_fte_total", "jobs_total") if c in d["jop"]), None)
        jt = d["jcon"][jcol].sum(); ot = d["jop"][ocol].sum()  # module annual files already include transmission rows
        mjt = mc[mc.tech != "AIDC"].jobs_total.sum(); mot = mo_[mo_.tech != "AIDC"].jobs_total.sum()
        rel = max(abs(mjt - jt) / max(jt, 1), abs(mot - ot) / max(ot, 1))
        flag("H", "FAIL" if rel > 1e-6 else "ok",
             f"JEDI construction module {jt:,.0f} vs merged {mjt:,.0f}; operating module {ot:,.0f} vs merged {mot:,.0f} (max rel diff {rel:.1e})")
    else:
        flag("H", "FAIL", "merged base files or JEDI annual files missing")
    return flags, rows


def main():
    cases = [Path(p) for p in sys.argv[1:]]
    allv3 = sorted(set(cases[0].parent.glob("E4V3_EWSI4V3_*")) | set(cases[0].parent.glob("E4V4_EWSI4V4_*"))
                   | set(cases[0].parent.glob("E4V4S_EWSI4V4S_*"))) if cases else []
    worst = 0
    for case in cases:
        flags, rows = check_case(case, allv3)
        nfail = sum(1 for f in flags if f[1] == "FAIL"); nwarn = sum(1 for f in flags if f[1] == "WARN")
        worst = max(worst, 1 if nfail else 0)
        verdict = "FAIL" if nfail else ("PASS with warnings" if nwarn else "PASS")
        with open(case / "jedi_qa_report.md", "w", encoding="utf-8") as fh:
            fh.write(f"# JEDI / Excel QA: {case.name}\n\nVerdict: **{verdict}** ({nfail} FAIL, {nwarn} WARN)\n\n| check | level | detail |\n|---|---|---|\n")
            fh.writelines(f"| {c} | {l} | {t.replace('|', '/')} |\n" for c, l, t in flags)
            fh.write("\n" + (__doc__.split("Checks", 1)[1] if "Checks" in __doc__ else ""))
        fl = case / "jedi_qa_flags.csv"
        if rows: pd.concat(rows, ignore_index=True).to_csv(fl, index=False)
        elif fl.exists(): fl.unlink()
        print(f"{case.name}: {verdict} ({nfail} FAIL, {nwarn} WARN)")
        for c, l, t in flags:
            if l != "ok": print(f"   [{c} {l}] {t}")
    sys.exit(worst)


if __name__ == "__main__":
    main()
