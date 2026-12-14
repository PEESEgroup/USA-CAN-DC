"""EWSI4 V4: check that every V4 change actually reached a V4 case (user instruction 2026-11-15: "要确保V4的所有修改能够
真正体现在V4运行的案例中").

Three stages, each read-only on the case folder:

  inputs   after input processing (lstfiles/1_Inputs.lst exists): the case's inputs_case files carry the V4 values
           (switches, border transmission, ND-SK expansion, GAMS tables, Canadian ITC, replaced policy files,
           Canadian wind costs, US coal online years, US PV/storage scaling, Canadian thermal capacity, Quebec load;
           for GSw_PRMPeakWeatherYears=median cases, the median planning peak file)
  gdx      after inputs_case/inputs.gdx is written (first solve year): GAMS read the V4 values (tax credits by
           country, carbon price VOM only in Canada, RGGI eleven-state supply, Alberta cogeneration floor, Canadian
           wind build limit, data center limits, transmission group limits and the exogenous ND-SK line)
  outputs  after the case completed: the V4 report items exist (Canadian carbon price, RGGI allowance purchases,
           no US PTC in Canada, ND-SK and Michigan-Ontario capacity)

Expected values come from inputs/capacity_exogenous/ewsi4_v4/ (the committed V4 tables), so the check follows the
tables. The Quebec load check compares load.h5 with the V3 run of the same case (runs/E4V3_EWSI4V3_<suffix>): V4
changes only Quebec load, by load_growth_scale.csv.

    python script/ewsi/ewsi4_v4_case_check.py --casedir runs/E4V4_EWSI4V4_C0_E0_W0_Sfix --stage inputs [--out f.json]

Prints a JSON report; exit 0 = PASS, 1 = FAIL (any failed item), 2 = not ready (the stage's trigger file is missing).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
V4 = REEDS / "inputs" / "capacity_exogenous" / "ewsi4_v4"
CAN = ["AB", "BC_N", "BC_S", "MB", "NB", "NL_LBR", "NL_NFL", "NS", "ON_E", "ON_GTA", "ON_N", "PE", "QC_N", "QC_S", "SK"]


class Report:
    def __init__(self, stage, casedir):
        self.stage, self.casedir, self.items = stage, str(casedir), []

    def add(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})

    def guard(self, name, fn):
        """Run fn() -> (ok, detail); an exception is a failed item."""
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001 - every error is a failed check
            ok, detail = False, f"error: {e!r}"
        self.add(name, ok, detail)

    def result(self):
        failed = [i["check"] for i in self.items if not i["ok"]]
        return {"stage": self.stage, "casedir": self.casedir, "status": "FAIL" if failed else "PASS",
                "failed": failed, "n_checks": len(self.items), "items": self.items}


def _csv(path, **kw):
    return pd.read_csv(path, **kw)


def _close(a, b, tol=0.01):
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------------------------------------- stage: inputs
def expected_line_limits():
    """{(r, rr, trtype): MW} from the V4 line-level override tables (set rows only; the V3 'add' row is relative)."""
    exp = {}
    t = _csv(V4 / "trancap_init_can_overrides.csv")
    for row in t[t["mode"] == "set"].itertuples():
        exp[(row.r, row.rr, "AC")] = row.MW_f0
        exp[(row.rr, row.r, "AC")] = row.MW_r0
    for row in _csv(V4 / "trancap_init_nonac_can_overrides.csv").itertuples():
        exp[(row.r, row.rr, row.trtype)] = row.MW_f
        exp[(row.rr, row.r, row.trtype)] = row.MW_r
    return exp


def expected_group_limits():
    exp = {}
    for row in _csv(V4 / "trancap_init_transgrp_can_overrides.csv").itertuples():
        exp[(row.transgrp, row.transgrpp)] = row.MW_f0
        exp[(row.transgrpp, row.transgrp)] = row.MW_r0
    return exp


def _lookup(df, keycols, valcol):
    return {tuple(k): v for k, v in zip(df[keycols].itertuples(index=False, name=None), df[valcol])}


MANIFEST = REEDS / "cases_usacan_ewsi4_v4.csv"
# V4 sensitivity cases (folders E4V4S_EWSI4V4S_<id>_*, user instructions 2026-11-21) come from their own append-only
# manifest; they are checked like their base V4 case plus every switch in which their column differs from the base.
SENS_BATCH = "E4V4S"
SENS_MANIFEST = REEDS / "cases_usacan_ewsi4_v4_sens.csv"
CASE_SWITCHES = ["GSw_CapExogDir", "incentives_suffix", "GSw_Clean_Air_Act", "Sw_DatacenterDeploymentType",
                 "Sw_DatacenterEndogenousShare", "Sw_DatacenterLayoutYear"]


def _sens_cases():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ewsi4_v4s_cases
    return ewsi4_v4s_cases


def manifest_switches(casedir, manifest=None):
    """{switch: value} of the case's column in its committed manifest (case = folder name after the batch prefix):
    the V4 manifest for E4V4_* folders, the sensitivity manifest for E4V4S_* folders (CASE_SWITCHES plus every
    switch that differs from the base V4 case)."""
    batch, case = Path(casedir).name.split("_", 1)
    sens = batch == SENS_BATCH
    m = pd.read_csv(manifest or (SENS_MANIFEST if sens else MANIFEST), index_col=0, dtype=str, keep_default_na=False)
    keys = list(CASE_SWITCHES)
    if sens:
        keys += [k for k in _sens_cases().differences(case, manifest or SENS_MANIFEST, MANIFEST) if k not in keys]
    return {k: m.at[k, case] for k in keys}


# GSw_PRMPeakWeatherYears=median (V4S batch 4, audit F1 2026-11-28): the median planning peak depends only on load.h5,
# hierarchy.csv, ccseason_dates.csv, modeledyears.csv, scalars.csv, rep/period_szn.csv, val_r_all.csv and three switches,
# which are byte-identical in V4 C2 and C4, so C2PM and C4PM must write the same rep/peak_ccseason.csv. Input processing
# writes it with CRLF line ends on Windows (raw sha256 e459985376e34f266b0e72fffb74c775c1b73795ddf9d456c11a5b5ca94be278,
# audit data/A02); git stores copies with LF, so the check hashes the content with CRLF replaced by LF.
PEAK_CCSEASON_MEDIAN_SHA256_LF = "dd4df12c4253c5b214e49b88ffa27ac1cb2f8d8756e471c0969488492707099c"
PEAK_CCSEASON_DEFAULT_SHA256_LF = "54604afb3c5fb2c351ad56b1036eecc4a92928ed94a1a3d8c43788951bc5d317"   # V4 C0/C2/C4/C5
# Cases that end before 2035 (V4S E1, endyear 2030, PI 2026-12-02 "Year-aware check, 2030") write the same file with
# only the years up to endyear. The value for 2030 is the C4PM/C2PM file above with every row of t > 2030 removed
# (header and row order kept; sha256 with LF line ends), i.e. the same median peaks on 2010-2030.
PEAK_CCSEASON_MEDIAN_SHA256_LF_BY_ENDYEAR = {
    2035: PEAK_CCSEASON_MEDIAN_SHA256_LF,
    2030: "43f927d1cef67769a82a39a8407090c6a9ec4f7cd86d80fdbeb99cdf26c4eefb",
}
FULL_ENDYEAR = 2035                                     # every V4 and V4S case except the E1 near-twins


def case_endyear(casedir):
    """endyear of the case's committed manifest column (the case_switches item checks switches.csv against it)."""
    batch, case = Path(casedir).name.split("_", 1)
    m = pd.read_csv(SENS_MANIFEST if batch == SENS_BATCH else MANIFEST, index_col=0, dtype=str, keep_default_na=False)
    return int(m.at["endyear", case])


def peak_ccseason_sha256_lf(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def prm_peak_switch(casedir):
    """GSw_PRMPeakWeatherYears from the case's switches.csv ("default" if absent: runs before 2026-11-28)."""
    p = Path(casedir) / "inputs_case" / "switches.csv"
    if p.exists():
        s = _csv(p, header=None, index_col=0).iloc[:, 0].astype(str)
        if s.get("GSw_PRMPeakWeatherYears") not in (None, "", "nan"):
            return str(s["GSw_PRMPeakWeatherYears"])
    return "default"


def _num_or_str(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def check_inputs(casedir, rep, v3_casedir=None):
    ic = Path(casedir) / "inputs_case"

    def case_switches():
        s = _csv(ic / "switches.csv", header=None, index_col=0).iloc[:, 0].astype(str)
        want = manifest_switches(casedir)
        if s.get("GSw_CapExogDir") is None:   # retired 2026-12-05: V4 data are always used, no switch row
            want.pop("GSw_CapExogDir", None)
        bad = {k: (s.get(k), v) for k, v in want.items() if _num_or_str(s.get(k)) != _num_or_str(v)}
        return not bad, bad or want
    rep.guard("case switches equal the V4 manifest (incl. data center siting share)", case_switches)

    def switches():
        s = _csv(ic / "switches.csv", header=None, index_col=0).iloc[:, 0].astype(str)
        want = {"GSw_CapExogDir": "ewsi4_v4", "incentives_suffix": "obbba", "GSw_Clean_Air_Act": "0"}
        if s.get("GSw_CapExogDir") is None:   # retired 2026-12-05: V4 data are always used, no switch row
            want.pop("GSw_CapExogDir")
        bad = {k: s.get(k) for k, v in want.items() if s.get(k) != v}
        return not bad, bad or want
    rep.guard("switches (ewsi4_v4, obbba, Clean Air Act 111 off)", switches)

    def lines(fname):
        def f():
            df = _csv(ic / fname)
            df.columns = ["r", "rr", "trtype", "MW"]
            got = _lookup(df, ["r", "rr", "trtype"], "MW")
            bad = {k: (got.get(k), v) for k, v in expected_line_limits().items() if not _close(got.get(k, -1), v)}
            return not bad, bad or f"{len(expected_line_limits())} border line limits as in the V4 tables"
        return f
    for fname in ["trancap_init_energy.csv", "trancap_init_prm.csv"]:
        rep.guard(f"border line limits in {fname}", lines(fname))

    def groups():
        df = _csv(ic / "trancap_init_transgroup.csv")
        df.columns = ["g", "gg", "trtype", "MW"]
        got = _lookup(df, ["g", "gg"], "MW")
        bad = {k: (got.get(k), v) for k, v in expected_group_limits().items() if not _close(got.get(k, -1), v)}
        return not bad, bad or "interface group limits as in the V4 table"
    rep.guard("interface group limits (Ontario-Michigan, Ontario-Minnesota, SK-SPP North)", groups)

    def future():
        df = _csv(ic / "trancap_fut.csv")
        df.columns = ["r", "rr", "status", "trtype", "t", "MW"]
        bad = []
        for row in _csv(V4 / "trancap_fut_can_add.csv").itertuples():
            m = df[(df.r == row.r) & (df.rr == row.rr) & (df.status == row.status) & (df.trtype == row.trtype)
                   & (df.t == row.t) & np.isclose(df.MW, row.MW)]
            if len(m) != 1:
                bad.append(f"{row.r}-{row.rr} {row.status} {row.t} {row.MW}")
        chpe = df[(df.r == "NY_NYCLI") & (df.rr == "QC_S") & (df.trtype == "VSC")]
        if chpe.empty:
            bad.append("CHPE (NY_NYCLI-QC_S VSC) missing")
        return not bad, bad or "ND-SK 500 MW certain 2028 and CHPE at NY_NYCLI present"
    rep.guard("future transmission (ND-SK PP-503 lines, CHPE)", future)

    def gams_tables():
        bad = [p.name for p in sorted((V4 / "gams_tables").iterdir())
               if not (ic / p.name).exists() or (ic / p.name).read_bytes() != expected_table_bytes(p, casedir)]
        return not bad, bad or ("all V4 GAMS tables copied byte-identical (v4_build_limits.csv after "
                                f"GSw_V4CanWindBuildLimit={wind_switch(casedir)}, v4_datacenter_limits.csv after "
                                f"GSw_V4DCShareCap={share_switch(casedir)})")
    rep.guard("V4 GAMS tables (carbon price, RGGI, limits, cogeneration)", gams_tables)

    if prm_peak_switch(casedir) == "median":                 # V4S batch 4 audit F1 (2026-11-28); nothing for default
        def prm_peak():
            end = case_endyear(casedir)
            want = PEAK_CCSEASON_MEDIAN_SHA256_LF_BY_ENDYEAR.get(end)
            if want is None:
                return False, f"no reference median planning peak for endyear {end}"
            got = peak_ccseason_sha256_lf(ic / "rep" / "peak_ccseason.csv")
            return got == want, (
                f"rep/peak_ccseason.csv sha256 with line ends normalised to LF {got}; expected {want} for endyear {end} "
                f"(the 2012 default file to 2035 gives {PEAK_CCSEASON_DEFAULT_SHA256_LF})")
        rep.guard("planning peak from the median weather year (GSw_PRMPeakWeatherYears=median)", prm_peak)

    def can_itc():
        df = _csv(ic / "itc_frac_monetized_can.csv")
        df.columns = ["i", "t", "v"]
        w = df[df.i.str.startswith("wind-ons") & (df.t == 2030)].v
        h = df[(df.i.str.lower() == "nuclear") & (df.t == 2030)].v
        ok = len(w) and np.allclose(w, 0.30) and len(h) and np.allclose(h, 0.15) and (df.v > 0).sum() > 100
        return ok, f"wind-ons 2030 {sorted(set(w))}, nuclear 2030 {sorted(set(h))}, {(df.v > 0).sum()} non-zero rows"
    rep.guard("Canadian ITC table written", can_itc)

    def policy_files():
        bad = []
        off = _csv(ic / "offshore_req.csv")
        if (off.drop(columns=off.columns[0]).to_numpy(dtype=float) != 0).any():
            bad.append("offshore_req not all zero")
        sc = _csv(ic / "state_cap.csv")
        if (sc.iloc[:, 0].astype(str) == "DE").any():
            bad.append("state_cap still has DE")
        for f in ["unbundled_limit_ces.csv", "unbundled_limit_rps.csv"]:
            if not (_csv(ic / f).iloc[:, 0].astype(str) == "NS").any():
                bad.append(f"{f} has no NS row")
        yu = _csv(ic / "years_until_endogenous.csv")
        ofs = yu[yu.iloc[:, 0].astype(str).str.startswith("wind-ofs")]
        if ofs.empty or not (ofs.iloc[:, 1] == 6).all():
            bad.append(f"wind-ofs years_until_endogenous {ofs.values.tolist()}")
        return not bad, bad or "offshore mandates 0, no DE cap, NS unbundled limits, offshore endogenous after 6 years"
    rep.guard("replaced policy files", policy_files)

    def offshore_builds():
        df = _csv(ic / "prescribed_builds_wind-ofs.csv")
        df.columns = ["region", "year", "capacity"]
        got = df.groupby(["region", "year"]).capacity.sum()
        want = {("VA", 2027): 2587.0, ("NY_NYCLI", 2024): 132.0, ("NY_NYCLI", 2027): 1734.01}
        bad = {k: (got.get(k), v) for k, v in want.items() if not _close(got.get(k, -1), v)}
        if (df.region == "DE").any() or (df.region == "OH").any():
            bad["DE/OH"] = "still prescribed"
        if ((df.region == "MA") & (df.year == 2026)).any():
            bad["MA 2026"] = "Sunrise Wind still in MA"
        return not bad, bad or "CVOW, South Fork, Sunrise in NY; no DE/OH"
    rep.guard("prescribed offshore wind builds", offshore_builds)

    def can_wind_cost():
        df = _csv(ic / "supplycurve_wind-ons.csv", usecols=["region", "capital_adder_per_mw"])
        c = df[df.region.isin(CAN)]
        return len(c) > 0 and c.capital_adder_per_mw.median() > 0, \
            f"{len(c)} Canadian points, median capital adder {c.capital_adder_per_mw.median():.0f} $/MW"
    rep.guard("Canadian onshore wind capital adder", can_wind_cost)

    unit = {}

    def unitdata():
        if "u" not in unit:
            unit["u"] = _csv(ic / "unitdata.csv", low_memory=False)
        return unit["u"]

    def coal_years():
        u = unitdata().set_index("Unique ID")
        fix = _csv(V4 / "applied" / "unitdata_us_coal_startyear.csv").set_index("Unique ID")
        got = u.loc[u.index.intersection(fix.index), "StartYear"].astype(int)
        bad = int((got != fix.loc[got.index, "start_year_new"]).sum()) + (len(fix) - len(got))
        return bad == 0, f"{len(got)} of {len(fix)} US coal units carry their original online year ({bad} wrong)"
    rep.guard("US coal original online years", coal_years)

    def us_scale():
        u = unitdata()
        us = pd.to_numeric(u["FIPS"].astype(str).str.lstrip("p"), errors="coerce") < 90000
        bad = []
        for row in _csv(V4 / "applied" / "unitdata_us_capacity_scale.csv").itertuples():
            mw = u.loc[us & (u.tech == row.tech) & (u.StartYear.astype(int) == row.start_year),
                       "summer_power_capacity_MW"].sum()
            if not _close(mw, row.mw_before * row.factor, 1.0):
                bad.append(f"{row.tech} {row.start_year}: {mw:.1f} != {row.mw_before * row.factor:.1f}")
        return not bad, bad or "US PV/storage 2024-2026 scaled to EIA"
    rep.guard("US PV and storage scaled to EIA", us_scale)

    def can_thermal():
        u = unitdata()
        ov = _csv(V4 / "applied" / "unitdata_can_overrides.csv")
        ov = ov[(ov["drop"] == 0) & ov.tech.isin(["gas-cc", "gas-ct", "o-g-s", "coal-new", "coal-igcc"])]
        got = u.dropna(subset=["Unique ID"]).groupby("Unique ID").summer_power_capacity_MW.sum()
        m = ov.set_index("Unique ID")[["v2_mw"]].join(got, how="inner")
        bad = int((~np.isclose(m.summer_power_capacity_MW, m.v2_mw, atol=0.01)).sum())
        return bad == 0 and len(m) > 0, f"{len(m)} Canadian thermal units at CODERS capacity ({bad} differ)"
    rep.guard("Canadian thermal capacity (CODERS)", can_thermal)

    def quebec_load():
        v3 = Path(v3_casedir) if v3_casedir else None
        if v3 is None or not (v3 / "inputs_case" / "load.h5").exists():
            return False, f"V3 reference load.h5 not found ({v3})"
        a, b = _annual_load(ic / "load.h5"), _annual_load(v3 / "inputs_case" / "load.h5")
        end = case_endyear(casedir)                  # V3 ends in 2035; a case ending earlier is compared up to endyear
        b = b[b.index <= end]
        if list(a.index) != list(b.index) or list(a.columns) != list(b.columns):
            return False, f"load.h5 years/regions differ from V3 (years up to endyear {end})"
        r = a / b
        qc = [c for c in r if c.startswith("QC")]
        other = float((r.drop(columns=qc) - 1).abs().max().max())
        m = _csv(V4 / "load_growth_scale.csv").set_index("year").multiplier
        want = pd.Series({y: (1.0 if y <= m.index.min() else float(m.loc[min(y, m.index.max())])) for y in r.index})
        dev = float(r[qc].sub(want, axis=0).abs().max().max())
        return other < 1e-6 and dev < 1e-4, f"other regions max |ratio-1| {other:.1e}; Quebec max deviation {dev:.1e}"
    rep.guard("Quebec load scaled (other regions as V3)", quebec_load)


def _annual_load(path):
    import h5py
    with h5py.File(path, "r") as f:
        cols = [c.decode() for c in f["columns"][:]]
        df = pd.DataFrame(f["data"][:].astype("float64"), columns=cols)
        df["year"] = f["index_0"][:]
    return df.groupby("year").sum()


# ---------------------------------------------------------------------------------------------- stage: gdx
V4_CAN_WIND_TABLE = 2000.0
V4_DC_SHARE_TABLE = 0.333


def _table_switch(casedir, name):
    """A V4 table switch from the case's switches.csv as a string ("-1" = table value, also if absent)."""
    p = Path(casedir) / "inputs_case" / "switches.csv"
    if p.exists():
        s = _csv(p, header=None, index_col=0).iloc[:, 0].astype(str)
        if s.get(name) not in (None, "", "nan"):
            return str(s[name])
    return "-1"


def wind_switch(casedir):
    """GSw_V4CanWindBuildLimit from the case's switches.csv as a string ("-1" if absent: runs before 2026-11-21)."""
    return _table_switch(casedir, "GSw_V4CanWindBuildLimit")


def share_switch(casedir):
    """GSw_V4DCShareCap from the case's switches.csv as a string ("-1" if absent: runs before 2026-11-28)."""
    return _table_switch(casedir, "GSw_V4DCShareCap")


def expected_dc_share(casedir):
    """Data center share cap the case should carry, from GSw_V4DCShareCap in its switches.csv: -1 or absent = the
    ewsi4_v4 table value 0.333 (V4S batch 4, 2026-11-28)."""
    v = float(share_switch(casedir))
    return V4_DC_SHARE_TABLE if v == -1 else v


def expected_can_wind(casedir):
    """Canadian onshore wind limit the case should carry (MW/yr; 0 = no limit), from GSw_V4CanWindBuildLimit in its
    switches.csv: -1 or absent = the ewsi4_v4 table value (V4 sensitivities 2026-11-21)."""
    v = float(wind_switch(casedir))
    return V4_CAN_WIND_TABLE if v == -1 else v


def expected_table_bytes(src, casedir):
    """Bytes a copied V4 GAMS table should have in inputs_case: the source table, except v4_build_limits.csv, which
    input processing rewrites with the case's GSw_V4CanWindBuildLimit (ewsi4_v4_tables.override_can_wind; the
    default -1 leaves it byte-identical; review 2026-11-21: a plain byte comparison stopped every wind case), and
    v4_datacenter_limits.csv, rewritten with GSw_V4DCShareCap (ewsi4_v4_tables.override_dc_share, 2026-11-28; the
    default -1 leaves it byte-identical)."""
    overrides = {"v4_build_limits.csv": ("override_can_wind", wind_switch),
                 "v4_datacenter_limits.csv": ("override_dc_share", share_switch)}
    if src.name not in overrides:
        return src.read_bytes()
    import importlib.util
    import shutil
    import tempfile
    spec = importlib.util.spec_from_file_location("ewsi4_v4_tables_for_check",
                                                  REEDS / "input_processing" / "ewsi4_v4_tables.py")
    tables = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tables)
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / src.name
        shutil.copy(src, dst)
        func, switch = overrides[src.name]
        getattr(tables, func)(str(dst), switch(casedir))
        return dst.read_bytes()


def check_gdx(casedir, rep):
    import gdxpds
    gdx = str(Path(casedir) / "inputs_case" / "inputs.gdx")
    cache = {}

    def sym(n):
        if n not in cache:
            cache[n] = gdxpds.to_dataframe(gdx, n)[n]
        return cache[n]

    def scalar(n):
        return float(sym(n)["Value"].iloc[0])

    country = sym("r_country")
    can_r = set(country[country.country == "CAN"].r)
    us_r = set(country[country.country == "USA"].r)

    rep.guard("Sw_IncentivesByCountry = 1", lambda: (scalar("Sw_IncentivesByCountry") == 1, scalar("Sw_IncentivesByCountry")))
    rep.guard("Sw_Clean_Air_Act = 0", lambda: (scalar("Sw_Clean_Air_Act") == 0, scalar("Sw_Clean_Air_Act")))

    def siting():
        want = manifest_switches(casedir)
        got = {k: scalar(k) for k in ["Sw_DatacenterDeploymentType", "Sw_DatacenterEndogenousShare"]}
        ok = all(abs(got[k] - float(want[k])) < 1e-9 for k in got)
        return ok, f"GAMS {got}, manifest { {k: want[k] for k in got} }"
    rep.guard("data center siting mode and endogenous share as in the manifest", siting)

    def us_credit():
        r = set(sym("r_us_credit").r)
        return r == us_r and not (r & can_r), f"{len(r)} US-credit regions, {len(r & can_r)} Canadian among them"
    rep.guard("US tax credits only in US regions", us_credit)

    def can_itc():
        d = sym("itc_frac_monetized_can")
        return (d.Value > 0).sum() > 100, f"{(d.Value > 0).sum()} non-zero Canadian ITC values"
    rep.guard("Canadian ITC read", can_itc)

    def co2_vom():
        d = sym("v4_co2_vom")
        d = d[d.Value > 0]
        return len(d) > 0 and set(d.r) <= can_r, f"{len(d)} non-zero rows in {sorted(set(d.r))}"
    rep.guard("Canadian carbon price in VOM, Canadian regions only", co2_vom)

    def no_45q_can():
        d = sym("co2_captured_incentive")
        return not (d[d.r.isin(can_r)].Value != 0).any(), "no 45Q in Canadian regions"
    rep.guard("no US 45Q in Canada", no_45q_can)

    def rggi():
        d = sym("v4_rggi")
        caps = d[d["*"] == "cap"].set_index("allt").Value
        src = _csv(V4 / "gams_tables" / "v4_rggi.csv").set_index("t").cap
        ok = sorted(map(int, caps.index)) == sorted(src.index) and all(_close(caps[str(t)], v, 1) for t, v in src.items())
        rr = sym("v4_rggi_r")
        va = {r for r in rr.r if r.startswith("VA")}
        in28 = set(rr[rr.allt == "2028"].r)
        ok = ok and bool(va) and va <= in28
        return ok, f"cap years {sorted(map(int, caps.index))}; Virginia regions {sorted(va)} in the 2028 market"
    rep.guard("RGGI eleven-state allowance supply", rggi)

    def limits():
        chp = sym("v4_mingen_chp").set_index("r").Value
        bl = sym("v4_build_limit")
        bl = bl.set_index(bl.columns[0]).Value if len(bl) else pd.Series(dtype=float)   # empty: no limit
        dc = sym("v4_dc_limits").set_index("*").Value
        src_chp = _csv(V4 / "gams_tables" / "v4_mingen_chp.csv").iloc[0, 1]
        want_wind = expected_can_wind(casedir)
        got_wind = bl.get("can_wind", 0.0)                  # no row = no limit (eq_v4_can_wind_build not generated)
        want_share = expected_dc_share(casedir)              # GSw_V4DCShareCap (-1 = table 0.333), 2026-11-28
        ok = _close(chp.get("AB", -1), src_chp, 1e-6) and _close(got_wind, want_wind) \
            and _close(dc.get("share", -1), want_share, 1e-6) and _close(dc.get("build_mw_per_yr", -1), 1000)
        return ok, (f"AB cogeneration {chp.to_dict()}, wind limit {bl.to_dict()} (expected can_wind {want_wind:g}, "
                    f"0 = none), DC {dc.to_dict()} (expected share {want_share:g})")
    rep.guard("Alberta cogeneration floor, Canadian wind limit, data center limits", limits)

    def cogen_kept():
        regions = set(sym("v4_mingen_chp").r)
        gct = set(sym("gas_ct").i)
        rt = sym("retiretech")
        bad_rt = rt[rt.r.isin(regions) & rt.i.isin(gct)]                      # every vintage (2026-11-16)
        up = sym("UPGRADES")
        up = up[up.r.isin(regions) & up.i.str.split("_").str[0].isin(gct)]
        bad_up = up[up.Upper > 0]
        ok = bad_rt.empty and bad_up.empty
        return ok, (f"{len(bad_rt)} economic-retirement entries and {len(bad_up)} open upgrades for gas-ct (all vintages) in "
                    f"{sorted(regions)} ({len(up)} upgrade bounds fixed at 0)")
    rep.guard("Alberta cogeneration cannot retire economically or be upgraded away", cogen_kept)

    def trans():
        g = sym("trancap_init_transgroup")
        got = {(a, b): v for a, b, v in zip(g.transgrp, g.transgrpp, g.Value)}
        bad = {k: (got.get(k), v) for k, v in expected_group_limits().items() if not _close(got.get(k, -1), v)}
        ex = sym("invtran_exog")
        nd = ex[(ex.r == "ND_SPP") & (ex.rr == "SK") & (ex.trtype == "AC")]
        if nd.empty or not _close(nd.Value.sum(), 500):
            bad["ND_SPP-SK invtran_exog"] = nd.to_dict("records")
        return not bad, bad or f"group limits as in V4 table; ND-SK exogenous {nd.to_dict('records')}"
    rep.guard("transmission groups and exogenous ND-SK line", trans)


# ---------------------------------------------------------------------------------------------- stage: outputs
def check_outputs(casedir, rep):
    import reeds
    case = str(casedir)

    def rd(name):
        return reeds.io.read_output(case, name)

    def sysc():
        d = rd("systemcost_ba")
        d.columns = [str(c) for c in d.columns]
        cat = d.columns[0]
        tot = d.groupby(cat)[d.columns[-1]].sum()
        ok = tot.get("op_v4_carbon_price_can", 0) > 0 and tot.get("op_v4_rggi_allowances", 0) > 0
        return ok, {k: float(tot.get(k, 0)) for k in ["op_v4_carbon_price_can", "op_v4_rggi_allowances",
                                                     "op_ptc_payments_negative"]}
    rep.guard("V4 cost items reported (Canadian carbon price, RGGI allowances)", sysc)

    def ptc_can():
        d = rd("systemcost_techba")
        d.columns = ["cost_cat", "i", "r", "t", "Value"][: len(d.columns)]
        p = d[(d.cost_cat == "op_ptc_payments_negative") & d.r.isin(CAN)]
        return (p.Value.abs() < 1e-6).all(), f"{len(p)} Canadian PTC rows, max |value| {p.Value.abs().max() if len(p) else 0}"
    rep.guard("no US PTC paid in Canada", ptc_can)

    def ndsk():
        d = rd("tran_out")
        d.columns = ["r", "rr", "trtype", "t", "Value"][: len(d.columns)]
        s = d[((d.r == "ND_SPP") & (d.rr == "SK")) | ((d.r == "SK") & (d.rr == "ND_SPP"))]
        s = s[s.trtype == "AC"].groupby("t").Value.max()
        late = s[s.index.astype(int) >= 2028]
        return len(late) > 0 and (late >= 650 - 1).all(), f"ND-SK AC capacity by year {s.round(0).to_dict()}"
    rep.guard("ND-SK capacity 650 MW from 2028", ndsk)

    def ab_cogen():
        d = rd("cap")
        d.columns = ["i", "r", "t", "Value"][: len(d.columns)]
        s = d[(d.r == "AB") & (d.i.str.lower() == "gas-ct")].groupby("t").Value.sum()
        base, late = s.get(2026, 0), s[s.index.astype(int) >= 2028]
        ok = base > 0 and len(late) > 0 and (late >= 0.98 * base).all()      # no economic retirement at all
        return ok, f"Alberta gas-ct capacity by year (MW) {s.round(0).to_dict()}"
    rep.guard("Alberta cogeneration kept (gas-ct >= 98% of 2026 in later years)", ab_cogen)


# ---------------------------------------------------------------------------------------------- driver
TRIGGER = {"inputs": Path("lstfiles") / "1_Inputs.lst", "gdx": Path("inputs_case") / "inputs.gdx",
           "outputs": Path("outputs") / "outputs.h5"}


def v3_reference(casedir):
    name = Path(casedir).name                       # E4V4_EWSI4V4_C0_E0_W0_Sfix
    batch, case = name.split("_", 1)
    if batch == SENS_BATCH:                         # E4V4S_EWSI4V4S_C5S25_E1_W1_Scb -> the V3 run of base case C5
        case = _sens_cases().base_name(case)
    suffix = case.split("EWSI4V4_", 1)[-1]
    return REEDS / "runs" / f"E4V3_EWSI4V3_{suffix}"


def run(casedir, stage, v3_casedir=None, force=False):
    casedir = Path(casedir)
    if not force and not (casedir / TRIGGER[stage]).exists():
        return {"stage": stage, "casedir": str(casedir), "status": "NOT_READY", "failed": [], "items": []}
    rep = Report(stage, casedir)
    if stage == "inputs":
        check_inputs(casedir, rep, v3_casedir or v3_reference(casedir))
    elif stage == "gdx":
        check_gdx(casedir, rep)
    else:
        check_outputs(casedir, rep)
    return rep.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--casedir", required=True)
    ap.add_argument("--stage", required=True, choices=sorted(TRIGGER))
    ap.add_argument("--v3-casedir")
    ap.add_argument("--out")
    ap.add_argument("--force", action="store_true", help="run even if the stage's trigger file is missing")
    a = ap.parse_args()
    sys.path.insert(0, str(REEDS))
    res = run(a.casedir, a.stage, a.v3_casedir, a.force)
    text = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    sys.exit({"PASS": 0, "FAIL": 1}.get(res["status"], 2))


if __name__ == "__main__":
    main()
