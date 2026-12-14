"""One-time migration (2026-12-05): write the EWSI4 V4 data corrections into the original input files.

    python script/ewsi/bake_v4_data_into_inputs.py            # apply (refuses if the sources were already changed)
    python script/ewsi/bake_v4_data_into_inputs.py --unitdb   # only correct this machine's unit database (no git needed)

Before this migration the V4 corrections lived in inputs/capacity_exogenous/ewsi4_v4/ and were applied on the fly
when the case switch GSw_CapExogDir was ewsi4_v4 (V1 data with '.', V2/V3 data with ewsi4_v2/ewsi4_v3). The V1-V3
data were wrong, so the user decided (2026-12-05) that the V4-corrected data are the only input data. This script
writes every correction that is a whole file or is keyed by unit, state or supply-curve point into the source file
the model reads; the corrections expressed in model regions stay as always-applied tables
(input_processing/data_corrections.py). The correction logic is loaded unchanged from the parent commit
(BASE_COMMIT:input_processing/copy_files.py), so the written files give the same inputs as the V4 runs; the check
is an input-processing comparison of the V4 C0 case before and after (see the commit message).

The applied correction tables are moved to inputs/capacity_exogenous/ewsi4_v4/applied/ as provenance records (with
their evidence columns); no model code reads them.
"""

import argparse
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
BASE_COMMIT = "eab531c2622a25f525b135bc707ab67b387ee8a8"
V4 = REEDS / "inputs" / "capacity_exogenous" / "ewsi4_v4"
APPLIED = V4 / "applied"
CAPEXOG = REEDS / "inputs" / "capacity_exogenous"

# Whole files in ewsi4_v4/ that replace the reference-siting source files of the same name
WHOLE_FILES = [
    "exog_cap_upv_reference.csv",
    "exog_cap_wind-ons_reference.csv",
    "prescribed_builds_wind-ons_reference_ba.csv",
    "prescribed_builds_wind-ons_reference_county.csv",
]
# ewsi4_v4/replace/<file> -> source file for the switch values of every V4 case
REPLACE = {
    "offshore_req.csv": "inputs/state_policies/offshore_req_default.csv",
    "prescribed_builds_wind-ofs.csv": "inputs/capacity_exogenous/prescribed_builds_wind-ofs_radial_reference_ba.csv",
    "state_cap.csv": "inputs/emission_constraints/state_cap.csv",
    "supplycurve_wind-ons.csv": "inputs/supply_curve/supplycurve_wind-ons-reference.csv",
    "unbundled_limit_ces.csv": "inputs/state_policies/unbundled_limit_ces.csv",
    "unbundled_limit_rps.csv": "inputs/state_policies/unbundled_limit_rps.csv",
    "years_until_endogenous.csv": "inputs/plant_characteristics/years_until_endogenous.csv",
}
# Tables whose content is written into source files below (moved to applied/ afterwards)
APPLIED_TABLES = ["unitdata_can_overrides.csv", "unitdata_us_coal_startyear.csv", "unitdata_us_capacity_scale.csv",
                  "techs_banned_can_add.csv", "policy_can_overrides.csv", "can_post2024_commitment_review.csv"]
UNITDB = CAPEXOG / "ReEDS_generator_database_final_EIA-NEMS.csv"
# The unit database is a local-only file (> 5 MB, .gitignore), so each machine applies the unit corrections itself
# with --unitdb. Before: the database every run since V2 used (current_work_package/ewsi4_v2_baseline/data/
# build_metadata.json); after: data_corrections.UNITDB_SHA256, checked by copy_files.py.
UNITDB_SHA256_ORIGINAL = "d23fbd171fc887b8a17041b7d42d3af0b4d41e4dac4c6646b551522c75a50233"
GAS = [("ng_{}.csv"), ("ng_demand_{}.csv"), ("ng_tot_demand_{}.csv"), ("alpha_{}.csv")]


def old_copy_files():
    """input_processing/copy_files.py of BASE_COMMIT as a module (its V2-V4 correction functions)."""
    src = subprocess.run(["git", "-C", str(REEDS), "show", f"{BASE_COMMIT}:input_processing/copy_files.py"],
                         check=True, capture_output=True).stdout.decode("utf-8")
    sys.path.insert(0, str(REEDS))
    sys.path.insert(0, str(REEDS / "input_processing"))
    mod = types.ModuleType("copy_files_base")
    mod.__file__ = str(REEDS / "input_processing" / "copy_files_base.py")
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def fmt(v):
    """Shortest text for a corrected number (integers without a decimal point)."""
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return ""
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bake_unitdb(cf, tables="ewsi4_v4"):
    """Apply the unit overrides, US coal online years and US capacity scaling to the unit database. Only changed
    cells are rewritten (the rest of the text is kept); dropped units are removed; in the Canadian rows a '#' in a
    text field is replaced by 'No.' so that the comment='#' reader no longer truncates them (the old code restored
    those rows from a second read; truncated rows it did not restore stay as they were)."""
    raw = pd.read_csv(UNITDB, dtype=str, keep_default_na=False)
    num = pd.read_csv(UNITDB, dtype={"FIPS": str, "fips": str, "cnty_fips": str}, low_memory=False)
    assert len(raw) == len(num)
    num["reeds_ba"] = "x"
    src = str(UNITDB)
    fixed = cf.apply_unitdata_overrides(num.copy(), src, tables)
    fixed = cf.apply_us_coal_startyear(fixed, src, tables)
    fixed = cf.apply_us_capacity_scale(fixed, src, tables)
    assert fixed.index.isin(num.index).all(), "rows were added"
    out = raw.loc[fixed.index].copy()
    changed = 0
    for col in raw.columns:
        a, b = num.loc[fixed.index, col], fixed[col]
        if b.dtype == object or a.dtype == object:
            diff = ~((a.astype(str) == b.astype(str)) | (a.isna() & b.isna()))
        else:
            diff = pd.Series(~np.isclose(a.astype(float), b.astype(float), rtol=0, atol=0, equal_nan=True),
                             index=b.index)
        if diff.any():
            out.loc[diff[diff].index, col] = [fmt(v) for v in b[diff]]
            changed += int(diff.sum())
    ## only the Canadian units the old code restored (those in unitdata_can_overrides.csv)
    restored = set(pd.read_csv(CAPEXOG / tables / "unitdata_can_overrides.csv")["Unique ID"].astype(str))
    fips = pd.to_numeric(out["FIPS"].str.lstrip("p"), errors="coerce")
    can = (fips > 90000) & out["Unique ID"].isin(restored)
    for col in out.columns:
        hit = can & out[col].str.contains("#", regex=False)
        out.loc[hit, col] = out.loc[hit, col].str.replace("#", "No.", regex=False)
    print(f"unit database: {len(raw) - len(out)} units dropped, {changed} cells changed")
    head = UNITDB.read_bytes()[:2000]
    eol = "\r\n" if b"\r\n" in head else "\n"
    out.to_csv(UNITDB, index=False, lineterminator=eol,
               encoding="utf-8-sig" if head.startswith(b"\xef\xbb\xbf") else "utf-8")


def bake_techs_banned():
    """Quote ON in techs_banned.yaml (yaml.safe_load read the unquoted ON as True, so the Ontario bans were lost;
    techs_banned_can_add.csv restored them). Checks that the quoted file gives exactly the table's bans."""
    import yaml
    path = REEDS / "inputs" / "state_policies" / "techs_banned.yaml"
    text = path.read_text(encoding="utf-8")
    new = re.sub(r"^(\s*)- ON(\r?)$", r"\1- 'ON'\2", text, flags=re.M)
    old_on = {i for i, sts in yaml.safe_load(text).items() for st in ((sts or {}).get("st") or []) if st is True}
    new_on = {i for i, sts in yaml.safe_load(new).items() for st in ((sts or {}).get("st") or []) if st == "ON"}
    add = pd.read_csv(V4 / "techs_banned_can_add.csv", keep_default_na=False)
    assert set(add.loc[add.st == "ON", "i"]) == new_on and (add.st == "ON").all(), (new_on, add)
    assert old_on == new_on
    path.write_text(new, encoding="utf-8", newline="")
    print(f"techs_banned.yaml: ON quoted for {sorted(new_on)}")


def bake_policy(cf):
    """Write policy_can_overrides.csv into rps_fraction.csv and ces_fraction.csv (only changed cells)."""
    for fname in ["rps_fraction.csv", "ces_fraction.csv"]:
        path = REEDS / "inputs" / "state_policies" / fname
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        num = pd.read_csv(path)
        fixed = cf.apply_can_v3_scalars(num.copy(), fname, str(CAPEXOG / "x"), "ewsi4_v4")
        n = 0
        for col in raw.columns:
            diff = pd.Series(~np.isclose(num[col], fixed[col], rtol=0, atol=0, equal_nan=True), index=num.index) \
                if num[col].dtype != object else (num[col] != fixed[col])
            raw.loc[diff, col] = [fmt(v) for v in fixed.loc[diff, col]]
            n += int(diff.sum())
        eol = "\r\n" if b"\r\n" in path.read_bytes()[:2000] else "\n"
        raw.to_csv(path, index=False, lineterminator=eol)
        print(f"{fname}: {n} cells changed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unitdb", action="store_true",
                        help="only correct this machine's local unit database (after the migration commit)")
    args = parser.parse_args()
    if sha256(UNITDB) != UNITDB_SHA256_ORIGINAL:
        raise SystemExit(f"{UNITDB.name} is not the original database (sha256 {sha256(UNITDB)}); nothing done")
    if args.unitdb:
        ## no git history needed: verbatim copies of the eab531c functions
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import unitdb_v4_corrections
        bake_unitdb(unitdb_v4_corrections, tables="ewsi4_v4/applied")
        print(f"unit database corrected, sha256 {sha256(UNITDB)}")
        return
    cf = old_copy_files()
    if not (V4 / "replace").is_dir() or APPLIED.exists():
        raise SystemExit("already applied (ewsi4_v4/replace is gone or ewsi4_v4/applied exists)")
    bake_unitdb(cf)
    print(f"unit database sha256 {sha256(UNITDB)}")
    bake_techs_banned()
    bake_policy(cf)
    APPLIED.mkdir()
    for f in WHOLE_FILES:
        shutil.copyfile(V4 / f, CAPEXOG / f)
        shutil.move(V4 / f, APPLIED / f)
    (APPLIED / "replace").mkdir()
    for f, dst in REPLACE.items():
        shutil.copyfile(V4 / "replace" / f, REEDS / dst)
        shutil.move(V4 / "replace" / f, APPLIED / "replace" / f)
    (V4 / "replace").rmdir()
    for f in APPLIED_TABLES:
        shutil.move(V4 / f, APPLIED / f)
    fp = REEDS / "inputs" / "fuelprices"
    for pattern in GAS:
        shutil.copyfile(fp / pattern.format("AEO_2025_reference_CANF1PA"), fp / pattern.format("AEO_2025_reference"))
    print("done")


if __name__ == "__main__":
    main()
