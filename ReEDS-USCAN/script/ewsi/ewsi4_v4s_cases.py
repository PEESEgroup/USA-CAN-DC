"""EWSI4 V4 sensitivities: the case table, shared by the V4S launcher, scheduler, employment step and case check.

One append-only manifest holds every V4 sensitivity case (user instructions 2026-11-21: run C5 at endogenous share
0.25 and 0.75; more sensitivities may be queued while these run). Each column is one V4 case (the base, given by the
leading C<n> of the case id) with the switch changes declared in VARIED, e.g. C5S25 = V4 C5 with
Sw_DatacenterEndogenousShare 0.25. Case names: EWSI4V4S_<id>_<suffix of the base V4 case name>.

Adding a sensitivity (see current_work_package/ewsi4_v4_sens/README.md):
  1. append its columns to the manifest (never change or remove a column of a queued or launched case) and declare
     its changes in VARIED;
  2. update EWSI4_V4_SENS_MANIFEST_SHA256 and EWSI4_V4_SENS_CASE_IDS in reeds/ewsi_gate.py;
  3. add one PHASE_EWSI4V4S_<id>_AUTHORIZATION.json per new case (bound to the case column hash, so appending columns
     never invalidates the authorizations of cases still waiting);
  4. commit, then rewrite the approval record for every case not yet launched (Commit B), then enqueue the new ids
     with ewsi4_v4s_scheduler.py --enqueue.
tests/test_ewsi4_v4_sens.py checks that the manifest, VARIED, the gate and the authorizations agree.
"""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
MANIFEST = "cases_usacan_ewsi4_v4_sens.csv"
BASE_MANIFEST = "cases_usacan_ewsi4_v4.csv"
PREFIX = "EWSI4V4S"
BASE_PREFIX = "EWSI4V4"
BATCH = "E4V4S"
BASE_BATCH = "E4V4"
AUTH_KIND = "EWSI4_V4_SENS"
WAVE = "V4S"
MONITOR_DIRNAME = "_EWSI4V4S_monitor"
SCHEDULER_DIRNAME = "_EWSI4V4S_scheduler"
META_COLUMNS = ("Description", "Choices", "Default Value")

# Declared switch changes of each sensitivity case against its base V4 case (the only rows allowed to differ).
VARIED = {
    "C5S25": {"Sw_DatacenterEndogenousShare": "0.25"},
    "C5S75": {"Sw_DatacenterEndogenousShare": "0.75"},
    # Canadian onshore wind build limit (V4: 2000 MW/yr, binding 2028-2034 in every case; exploration report
    # 2026-11-21, section 10 item 5): 4000 MW/yr for C5 (cross-border siting), C4 (domestic siting) and C0 (base at
    # the same limit). The no-limit variants (value 0) were dropped before authorization (user 2026-11-21).
    "C5CW4": {"GSw_V4CanWindBuildLimit": "4000"},
    "C4CW4": {"GSw_V4CanWindBuildLimit": "4000"},
    "C0CW4": {"GSw_V4CanWindBuildLimit": "4000"},
    # Data center growth path (user 2026-11-25): low and high IT capacity paths for C0 (fixed siting, the base of its own
    # path) and C5 (W + cross-border siting); V4 C0 and C5 are the mid path.
    "C0LO": {"Sw_DatacenterScenario": "low"},
    "C0HI": {"Sw_DatacenterScenario": "high"},
    "C5LO": {"Sw_DatacenterScenario": "low"},
    "C5HI": {"Sw_DatacenterScenario": "high"},
    # Tier 1 of the mechanism identification round (PI 2026-11-28; current_work_package/ewsi4_mechanism_identification/
    # NEW_CASES_FOR_APPROVAL.md): data center share cap 0.333 -> 0.5 for C5 (cross-border siting) and C4 (domestic
    # siting), and the planning reserve peak from the median weather year instead of 2012 for C2 (W only) and C4.
    "C5SC50": {"GSw_V4DCShareCap": "0.5"},
    "C4SC50": {"GSw_V4DCShareCap": "0.5"},
    "C2PM": {"GSw_PRMPeakWeatherYears": "median"},
    "C4PM": {"GSw_PRMPeakWeatherYears": "median"},
    # E1 near-twin test (prepared 2026-12-01; current_work_package/ewsi4_e1_prep/PREPARATION_REPORT.md): C4PM with the
    # data center share cap nudged 0.333 -> 0.32, to test whether the 2030 US CO2 rule difference of domestic siting
    # reproduces; C4SC32 is the matching 2012-rule control (C4 with the same nudge). Both end in 2030 (PI 2026-12-01:
    # only 2030 is tested; in the sequential solve the 2030 solution does not depend on the end year).
    "C4PMSC32": {"GSw_PRMPeakWeatherYears": "median", "GSw_V4DCShareCap": "0.32", "endyear": "2030"},
    "C4SC32": {"GSw_V4DCShareCap": "0.32", "endyear": "2030"},
    # E1 rerun (PI 2026-12-02 "Year-aware check, 2030"): C4PMSC32 and C4SC32 were stopped by the in-run inputs check,
    # which then compared whole files with full-horizon references; the check now compares years up to endyear. The
    # launched columns stay as they are; the rerun uses new ids with identical columns.
    "C4PMSC32R": {"GSw_PRMPeakWeatherYears": "median", "GSw_V4DCShareCap": "0.32", "endyear": "2030"},
    "C4SC32R": {"GSw_V4DCShareCap": "0.32", "endyear": "2030"},
}


def read_manifest(path=None):
    return pd.read_csv(path or REEDS / MANIFEST, index_col=0, dtype=str, keep_default_na=False)


def case_names(path=None):
    """{case_id: case_name} from the manifest header, in column order."""
    out = {}
    for col in read_manifest(path).columns:
        if col in META_COLUMNS:
            continue
        parts = col.split("_")
        if len(parts) < 2 or parts[0] != PREFIX:
            raise ValueError(f"{MANIFEST}: column {col!r} is not an {PREFIX}_<id>_* case name")
        if parts[1] in out:
            raise ValueError(f"{MANIFEST}: case id {parts[1]} appears twice")
        out[parts[1]] = col
    return out


def base_id(cid):
    m = re.match(r"C\d+", cid)
    if not m or m.group(0) == cid:
        raise ValueError(f"{cid} is not a sensitivity id (base C<n> plus a suffix)")
    return m.group(0)


def base_name(case_name):
    """EWSI4V4S_C5S25_E1_W1_Scb -> EWSI4V4_C5_E1_W1_Scb (the V4 case it varies)."""
    parts = case_name.split("_")
    return "_".join([BASE_PREFIX, base_id(parts[1])] + parts[2:])


def column_sha256(case_name, path=None):
    """Hash of one case column (switch name and value of every non-blank row), independent of the other columns.
    Blank cells (runbatch fills them from the Default Value) are left out, so a switch row appended later for new
    cases, blank in the columns of earlier cases, leaves the hashes of those columns unchanged."""
    col = read_manifest(path)[case_name]
    text = json.dumps([[k, v] for k, v in col.items() if v != ""], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def differences(case_name, path=None, base_path=None):
    """{switch: (sensitivity value, base V4 value)} for every row that differs from the base V4 case."""
    s = read_manifest(path)[case_name]
    b = read_manifest(base_path or REEDS / BASE_MANIFEST)[base_name(case_name)]
    s, b = s[s != ""], b[b != ""]           # blank = not set (filled from the default by runbatch)
    rows = sorted(set(s.index) | set(b.index))
    return {k: (s.get(k), b.get(k)) for k in rows if s.get(k) != b.get(k)}
