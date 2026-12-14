"""Write the V4 data corrections into the siting/offshore variants of the input files (run once, 2026-12-06).

bake_v4_data_into_inputs.py corrected only the variants the V4 runs read (reference siting, radial BA-level offshore
builds). The other variants kept the wrong data. The V4 changes to those files are:

- Canadian onshore wind (all in the reference variant): the capital adder of the Canadian supply-curve points (was
  0, now the US median by wind class), the Canadian existing capacity in exog_cap_wind-ons, and the Canadian rows of
  prescribed_builds_wind-ons (BA and county). The open/limited variants have the same Canadian supply-curve points
  (same classes, capital adders and CFs; only the developable capacity differs) but no Canadian existing or
  prescribed capacity at all, so the corrected Canadian rows of the reference variant are copied into them. The
  US rows of these files were not changed by V4 and stay as they are. (exog_cap_upv: V4 removed the Canadian rows
  from the reference variant; the other variants never had any.)
- Offshore wind prescribed builds (current_work_package/ewsi4_v4/README.md, A4): US Wind (DE/MD, 966 MW, 2026) and
  Icebreaker (OH, 20.4 MW, 2026) removed; Sunrise Wind (924 MW) moved from Massachusetts 2026 to New York 2027;
  Coastal Virginia Offshore Wind (2,587 MW, 2027) and South Fork (132 MW, 2024) added. In each variant a project is
  found by its year and capacity; CVOW goes to the variant's region of the Virginia pilot (12 MW, 2021), South Fork
  and Sunrise to the variant's region of Empire Wind 1 (810 MW, 2027), as in the reference BA file.

The script checks that applying the offshore rules to the original reference BA file gives the corrected file, and
refuses to run twice.
"""

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

REEDS = Path(__file__).resolve().parents[2]
CAPEXOG = REEDS / "inputs" / "capacity_exogenous"
SC = REEDS / "inputs" / "supply_curve"
BEFORE_BAKE = "09f9580^"     # inputs before bake_v4_data_into_inputs.py
CAN_GID = 500000             # Canadian supply-curve points have sc_point_gid >= 500000


def git_csv(path):
    out = subprocess.run(["git", "-C", str(REEDS), "show", f"{BEFORE_BAKE}:{path}"], check=True, capture_output=True)
    return pd.read_csv(io.BytesIO(out.stdout))


def eol(path):
    return "\r\n" if b"\r\n" in Path(path).read_bytes()[:4000] else "\n"


def write(df, path):
    df.to_csv(path, index=False, lineterminator=eol(path))


def canadian_bas():
    h = pd.read_csv(REEDS / "inputs" / "hierarchy_usacan.csv")
    return set(h.loc[h.country == "CAN", "ba"])


def county_ba():
    c = pd.read_csv(REEDS / "inputs" / "county2zone.csv")
    return dict(zip("p" + c.FIPS.astype(str).str.zfill(5), c.ba))


def onshore_wind():
    ref_sc = pd.read_csv(SC / "supplycurve_wind-ons-reference.csv", dtype=str)
    adder = ref_sc.loc[ref_sc.sc_point_gid.astype(int) >= CAN_GID].set_index(["sc_point_gid", "class"])
    for v in ["open", "limited"]:
        path = SC / f"supplycurve_wind-ons-{v}.csv"
        df = pd.read_csv(path, dtype=str)
        key = pd.MultiIndex.from_frame(df[["sc_point_gid", "class"]])
        can = df.sc_point_gid.astype(int) >= CAN_GID
        new = pd.Series(key.map(adder["capital_adder_per_mw"].to_dict()), index=df.index)
        assert new[can].notna().all(), f"{path.name}: Canadian points missing from the reference supply curve"
        assert (pd.to_numeric(df.loc[can, "capital_adder_per_mw"]) == 0).all(), f"{path.name}: already corrected?"
        df.loc[can, "capital_adder_per_mw"] = new[can]
        write(df, path)
        print(f"{path.name}: capital adder of {can.sum()} Canadian points")

    ref = pd.read_csv(CAPEXOG / "exog_cap_wind-ons_reference.csv", dtype=str)
    ref_can = ref.loc[ref.sc_point_gid.astype(int) >= CAN_GID]
    for v in ["open", "limited"]:
        path = CAPEXOG / f"exog_cap_wind-ons_{v}.csv"
        df = pd.read_csv(path, dtype=str)
        assert not (df.sc_point_gid.astype(int) >= CAN_GID).any(), f"{path.name}: already has Canadian rows"
        write(pd.concat([df, ref_can], ignore_index=True), path)
        print(f"{path.name}: {len(ref_can)} Canadian rows added")

    can_ba, cty_ba = canadian_bas(), county_ba()
    for lvl in ["ba", "county"]:
        ref = pd.read_csv(CAPEXOG / f"prescribed_builds_wind-ons_reference_{lvl}.csv", dtype=str)
        is_can = (lambda d: d.region.isin(can_ba)) if lvl == "ba" else (lambda d: d.region.map(cty_ba).isin(can_ba))
        for v in ["open", "limited"]:
            path = CAPEXOG / f"prescribed_builds_wind-ons_{v}_{lvl}.csv"
            df = pd.read_csv(path, dtype=str)
            assert not is_can(df).any(), f"{path.name}: already has Canadian rows"
            write(pd.concat([df, ref.loc[is_can(ref)]], ignore_index=True), path)
            print(f"{path.name}: {is_can(ref).sum()} Canadian rows added")


def offshore(df, ba_of):
    """Apply the V4 offshore project changes to one variant (region, year, capacity); ba_of maps a region to its BA
    (meshed variants name offshore zones, e.g. oNY)."""
    df = df.copy()
    cap, yr = df.capacity.astype(float), df.year.astype(int)

    def one(sel, what):
        if sel.sum() != 1:
            raise ValueError(f"{what}: {sel.sum()} rows")
        return df.index[sel][0]

    va = df.at[one((yr == 2021) & np.isclose(cap, 12.0), "Virginia pilot"), "region"]
    ny = df.at[one((yr == 2027) & np.isclose(cap, 810.0, atol=0.02), "Empire Wind 1"), "region"]
    drop = [one((yr == 2026) & np.isclose(cap, 966.0), "US Wind"),
            one((yr == 2026) & np.isclose(cap, 924.0, atol=0.02), "Sunrise Wind 2026")]
    ice = df.index[(yr == 2026) & (df.region.map(ba_of) == "p111")]
    if not np.isclose(cap[ice].sum(), 20.4):
        raise ValueError(f"Icebreaker: {cap[ice].sum()} MW")
    df = df.drop(drop + list(ice))
    add = pd.DataFrame([{"region": va, "year": 2027, "capacity": 2587.0},     # Coastal Virginia Offshore Wind
                        {"region": ny, "year": 2024, "capacity": 132.0},      # South Fork
                        {"region": ny, "year": 2027, "capacity": 924.0}])     # Sunrise Wind
    df = pd.concat([df.astype({"year": int, "capacity": float}), add])
    out = df.groupby(["region", "year"], as_index=False).capacity.sum().sort_values(["year", "region"])
    out["capacity"] = out.capacity.round(2)
    return out[["region", "year", "capacity"]]


def offshore_all():
    cty_ba = county_ba()
    ba_of = lambda r: cty_ba.get(r, r)
    ## check: the rules reproduce the corrected reference BA file from the original
    rel = "inputs/capacity_exogenous/prescribed_builds_wind-ofs_radial_reference_ba.csv"
    check = offshore(git_csv(rel), ba_of).reset_index(drop=True)
    done = pd.read_csv(REEDS / rel)
    pd.testing.assert_frame_equal(check, done, check_dtype=False)
    for path in sorted(CAPEXOG.glob("prescribed_builds_wind-ofs_*.csv")):
        if path.name.endswith("radial_reference_ba.csv"):
            continue
        df = pd.read_csv(path)
        if ((df.year == 2027) & np.isclose(df.capacity, 2587.0)).any():
            raise SystemExit(f"{path.name} already corrected")
        out = offshore(df, ba_of)
        write(out, path)
        print(f"{path.name}: {len(df)} -> {len(out)} rows")


if __name__ == "__main__":
    offshore_all()
    onshore_wind()
    print("done")
