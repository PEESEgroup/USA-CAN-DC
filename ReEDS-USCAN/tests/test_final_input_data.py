"""Final input data (2026-12-05): the EWSI4 V4 corrected data are the only input data of ReEDS-USCAN.

The V1-V3 data were wrong, so there is no switch to choose a data version: GSw_CapExogDir is retired, the
inputs/capacity_exogenous/ewsi4_v2 and ewsi4_v3 folders are gone, the V4 corrections that are whole files or are keyed
by unit, state or supply-curve point are written into the original input files (script/ewsi/bake_v4_data_into_inputs.py)
and the rest are always-applied tables (input_processing/data_corrections.py). No GAMS, no solver, no launch.
Superseded IDs: current_work_package/final_input_data/superseded_tests.txt.
"""

import ast
import csv
import io
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

REEDS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REEDS), str(REEDS / "input_processing")]
import data_corrections as dc  # noqa: E402
import ewsi4_v4_tables as v4t  # noqa: E402

CAPEXOG = REEDS / "inputs" / "capacity_exogenous"
V4_DIR = CAPEXOG / "ewsi4_v4"
APPLIED = V4_DIR / "applied"


def cases_rows():
    with open(REEDS / "cases.csv", newline="", encoding="utf-8") as f:
        return {r[0]: r for r in csv.reader(f) if r}


def runbatch_function(name):
    """A function of runbatch.py (importing runbatch needs GAMS on the PATH)."""
    tree = ast.parse((REEDS / "runbatch.py").read_text(encoding="utf-8"))
    ns = {"pd": pd}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "RETIRED_SWITCHES":
            exec(compile(ast.Module([node], []), "runbatch.py", "exec"), ns)
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), "runbatch.py", "exec"), ns)
    return ns[name]


# ---------------------------------------------------------------- cases.csv defaults = V4 C0
def test_cases_csv_defaults_are_the_v4_c0_case():
    """The Default Value column of cases.csv is the EWSI4 V4 C0 case (user decision 2026-12-06).

    Only the run-approval gate differs (Sw_EWSIRunGate=0 by default; it changes no data), and
    GSw_CapExogDir is retired. Switches added after V4 must default to the V4 behaviour (-1 / default).
    """
    rows = cases_rows()
    v4 = pd.read_csv(REEDS / "cases_usacan_ewsi4_v4.csv", index_col=0, dtype=str, keep_default_na=False)
    c0 = v4["EWSI4V4_C0_E0_W0_Sfix"].where(v4["EWSI4V4_C0_E0_W0_Sfix"] != "", v4["Default Value"])
    same = lambda a, b: a == b or (_num(a) is not None and _num(a) == _num(b))
    diff = {k: (rows[k][3], c0[k]) for k in rows if k in c0.index and k not in ("", "GSw_CapExogDir", "Sw_EWSIRunGate")
            and not same(rows[k][3], c0[k])}
    assert diff == {}
    assert rows["Sw_EWSIRunGate"][3] == "0"
    assert {k: rows[k][3] for k in ("GSw_V4CanWindBuildLimit", "GSw_V4DCShareCap", "GSw_PRMPeakWeatherYears")} == {
        "GSw_V4CanWindBuildLimit": "-1", "GSw_V4DCShareCap": "-1", "GSw_PRMPeakWeatherYears": "default"}


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


# ---------------------------------------------------------------- no data-version switch
def test_no_data_version_switch():
    rows = cases_rows()
    assert "GSw_CapExogDir" not in rows
    assert rows["GSw_Clean_Air_Act"][3] == "0" and rows["GSw_NoGenQueue"][3] == "1"
    assert rows["ngscen"][3] == "AEO_2025_reference_CANF1PA"  # = AEO_2025_reference, byte for byte
    for f in (REEDS / "input_processing").glob("*.py"):
        assert "GSw_CapExogDir" not in f.read_text(encoding="utf-8"), f.name
    assert "GSw_CapExogDir" not in (REEDS / "runfiles.csv").read_text(encoding="utf-8")


def test_retired_switch_in_old_case_files():
    drop = runbatch_function("drop_retired_switches")
    df = pd.DataFrame({"Choices": ["x", "y"], "Default Value": [".", "1"], "A": ["ewsi4_v4", "1"],
                       "B": [None, "2"]}, index=["GSw_CapExogDir", "other"])
    assert list(drop(df, "cases_x.csv").index) == ["other"]
    for old in [".", "ewsi4_v2", "ewsi4_v3"]:
        with pytest.raises(ValueError):
            drop(df.assign(B=[old, "2"]), "cases_x.csv")
    assert list(drop(df.drop("GSw_CapExogDir"), "c.csv").index) == ["other"]


# ---------------------------------------------------------------- data in place
def test_wrong_data_versions_removed():
    assert not (CAPEXOG / "ewsi4_v2").exists() and not (CAPEXOG / "ewsi4_v3").exists()
    assert not (V4_DIR / "replace").exists()
    for f in ["exog_cap_upv_reference.csv", "exog_cap_wind-ons_reference.csv",
              "prescribed_builds_wind-ons_reference_ba.csv", "prescribed_builds_wind-ons_reference_county.csv"]:
        assert (CAPEXOG / f).read_bytes() == (APPLIED / f).read_bytes(), f
        assert not (V4_DIR / f).exists()


def test_replacement_files_are_the_sources():
    for f, dst in [("offshore_req.csv", "inputs/state_policies/offshore_req_default.csv"),
                   ("prescribed_builds_wind-ofs.csv",
                    "inputs/capacity_exogenous/prescribed_builds_wind-ofs_radial_reference_ba.csv"),
                   ("state_cap.csv", "inputs/emission_constraints/state_cap.csv"),
                   ("supplycurve_wind-ons.csv", "inputs/supply_curve/supplycurve_wind-ons-reference.csv"),
                   ("unbundled_limit_ces.csv", "inputs/state_policies/unbundled_limit_ces.csv"),
                   ("unbundled_limit_rps.csv", "inputs/state_policies/unbundled_limit_rps.csv"),
                   ("years_until_endogenous.csv", "inputs/plant_characteristics/years_until_endogenous.csv")]:
        assert (REEDS / dst).read_bytes() == (APPLIED / "replace" / f).read_bytes(), f


def test_gas_reference_is_the_corrected_series():
    fp = REEDS / "inputs" / "fuelprices"
    for p in ["ng_{}.csv", "ng_demand_{}.csv", "ng_tot_demand_{}.csv", "alpha_{}.csv"]:
        assert (fp / p.format("AEO_2025_reference")).read_bytes() == \
            (fp / p.format("AEO_2025_reference_CANF1PA")).read_bytes(), p


def test_ontario_bans_in_the_yaml():
    bans = yaml.safe_load((REEDS / "inputs" / "state_policies" / "techs_banned.yaml").read_text(encoding="utf-8"))
    assert not any(st is True for sts in bans.values() for st in ((sts or {}).get("st") or []))
    on = {i for i, sts in bans.items() if "ON" in ((sts or {}).get("st") or [])}
    assert on == set(pd.read_csv(APPLIED / "techs_banned_can_add.csv").i)


def test_policy_overrides_in_the_sources():
    for row in pd.read_csv(APPLIED / "policy_can_overrides.csv").itertuples():
        df = pd.read_csv(REEDS / "inputs" / "state_policies" / row.file)
        tcol = "t" if "t" in df else "*t"
        sel = (df.st == row.st) & df[tcol].between(row.t_from, row.t_to)
        assert sel.any() and (df.loc[sel, row.column] == row.value).all(), row


def test_unit_database_carries_the_unit_corrections():
    u = pd.read_csv(CAPEXOG / "ReEDS_generator_database_final_EIA-NEMS.csv", dtype={"FIPS": str}, comment="#",
                    low_memory=False)
    ov = pd.read_csv(APPLIED / "unitdata_can_overrides.csv")
    ids = set(u["Unique ID"].dropna().astype(int))
    assert not (set(ov.loc[ov["drop"] == 1, "Unique ID"]) & ids)
    keep = ov[ov["drop"] == 0].set_index("Unique ID")
    assert set(keep.index) <= ids          # no restored Canadian unit is truncated by comment='#'
    cap = u.dropna(subset=["Unique ID"]).astype({"Unique ID": int}).groupby("Unique ID").summer_power_capacity_MW.sum()
    assert (abs(cap.loc[keep.index] - keep.v2_mw) < 0.01).all()
    coal = pd.read_csv(APPLIED / "unitdata_us_coal_startyear.csv").set_index("Unique ID")
    sy = u.dropna(subset=["Unique ID"]).astype({"Unique ID": int}).set_index("Unique ID").StartYear
    assert (sy.loc[coal.index].astype(int) == coal.start_year_new).all()


# ---------------------------------------------------------------- always-applied tables
def test_correction_tables_present():
    for name in ["trancap_init_can_overrides.csv", "trancap_init_nonac_can_overrides.csv",
                 "trancap_init_transgrp_can_overrides.csv", "trancap_fut_can_add.csv", "trancap_fut_can_remap.csv",
                 "hydcf_can_scale.csv", "hydro_firm_can_adj.csv", "cf_can_wind_exist_adj.csv",
                 "load_growth_scale.csv", "incentives_can.csv"]:
        assert dc.table_path(str(REEDS), name) is not None, name
    assert dc.table_path(str(REEDS), "nonexistent.csv") is None


def test_keep_rows_in_case(capsys):
    df = pd.DataFrame({"r": ["NY_UP", "VT", "ND_SPP"], "rr": ["QC_S", "QC_S", "SK"]})
    out = dc.keep_rows_in_case(df, ["r", "rr"], ["NY_UP", "VT", "ND_SPP"], "t.csv")
    assert out.empty and "3 of 3 rows skipped" in capsys.readouterr().out
    out = dc.keep_rows_in_case(df, ["r", "rr"], ["NY_UP", "QC_S", "SK", "ND_SPP"], "t.csv")
    assert out.r.tolist() == ["NY_UP", "ND_SPP"]


def test_gams_tables_follow_the_case(tmp_path):
    pd.DataFrame({"*r": ["NY_UP", "VA_PJM"], "st": ["NY", "VA"]}).to_csv(tmp_path / "hierarchy.csv", index=False)
    pd.DataFrame({"*r": ["NY_UP"], "ba": ["p127"]}).to_csv(tmp_path / "hierarchy_with_res.csv", index=False)
    v4t.copy_gams_tables(str(REEDS), str(tmp_path))
    names = {p.name for p in tmp_path.iterdir()}
    assert "v4_co2_price_can.csv" not in names and "v4_mingen_chp.csv" not in names    # no Canadian region
    assert {"v4_rggi.csv", "v4_rggi_add_states.csv", "v4_build_limits.csv", "v4_datacenter_limits.csv"} <= names
    usacan = tmp_path / "usacan"
    usacan.mkdir()
    pd.DataFrame({"*r": ["AB", "BC_N", "VA_PJM"], "st": ["AB", "BC", "VA"]}).to_csv(usacan / "hierarchy.csv",
                                                                                 index=False)
    pd.DataFrame({"*r": ["AB", "AB", "BC_N"], "ba": ["p140", "p141", "p139"]}).to_csv(
        usacan / "hierarchy_with_res.csv", index=False)
    v4t.copy_gams_tables(str(REEDS), str(usacan))
    co2 = pd.read_csv(usacan / "v4_co2_price_can.csv")
    assert set(co2.st) == {"AB", "BC"}
    assert (usacan / "v4_mingen_chp.csv").read_bytes() == (V4_DIR / "gams_tables" / "v4_mingen_chp.csv").read_bytes()
    # BA resolution: the AB fraction goes to both Alberta BAs
    ba = tmp_path / "ba"
    ba.mkdir()
    pd.DataFrame({"*r": ["p140", "p141"], "st": ["AB", "AB"]}).to_csv(ba / "hierarchy.csv", index=False)
    pd.DataFrame({"*r": ["p140", "p141"], "ba": ["p140", "p141"]}).to_csv(ba / "hierarchy_with_res.csv", index=False)
    v4t.copy_gams_tables(str(REEDS), str(ba))
    chp = pd.read_csv(ba / "v4_mingen_chp.csv")
    assert chp["*r"].tolist() == ["p140", "p141"] and chp.fraction.nunique() == 1


def test_scale_load_growth_skips_absent_provinces():
    idx = pd.MultiIndex.from_product([[2030], [0, 1]], names=["year", "hour"])
    load = pd.DataFrame({"NY_UP": [1.0, 2.0]}, index=idx)
    out = v4t.scale_load_growth(load, str(REEDS), pd.DataFrame({"st": ["NY"]}, index=["NY_UP"]))
    assert out.equals(load)


# ---------------------------------------------------------------------------------------------------------------
# Corrections follow the case's regions at any resolution and hierarchy (audit 2026-12-06 and its follow-up)

TRANS = REEDS / "inputs" / "transmission"
import ewsi4_trancap_overrides as ov  # noqa: E402


def ref_pairs(column):
    """(r, ba) pairs of a case built from a hierarchy file at aggreg resolution (r = that file's aggreg)."""
    h = pd.read_csv(REEDS / "inputs" / column)
    return h[["aggreg", "ba"]].rename(columns={"aggreg": "r"})


def ba_pairs(column="hierarchy_usacan_aggreg.csv"):
    return pd.read_csv(REEDS / "inputs" / column)[["ba"]].assign(r=lambda d: d.ba)


def county_pairs(countries=("USA",)):
    c2z = pd.read_csv(REEDS / "inputs" / "county2zone.csv")
    h = pd.read_csv(REEDS / "inputs" / "hierarchy_usacan.csv")[["ba", "country"]]
    c2z = c2z.merge(h, on="ba")
    c2z = c2z.loc[c2z.country.isin(countries)]
    county = "p" + c2z.FIPS.astype(str).str.zfill(5)
    return pd.DataFrame({"r": county, "ba": c2z.ba, "county": county})


def ac_case_file(pairs, source="transmission_capacity_init_AC_ba_NARIS2024.csv"):
    """The AC init file as aggregate_regions builds it: source lines with r, rr mapped, internal lines dropped."""
    df = pd.read_csv(TRANS / source).drop(columns=["Unnamed: 0"], errors="ignore")
    node_r = dict(zip(pairs.get("county", pairs.ba), pairs.r)) if "county" in pairs else dict(zip(pairs.ba, pairs.r))
    df["r"], df["rr"] = df.r.map(node_r), df.rr.map(node_r)
    return df.dropna(subset=["r", "rr"]).loc[lambda d: d.r != d.rr].reset_index(drop=True)


def zone_total(df, rm, z1, z2):
    """Total capacity of the lines crossing z1 -> z2 and z2 -> z1."""
    n = df.interface.str.split("||", regex=False)
    ka, kb = n.str[0].map(rm.node_key), n.str[1].map(rm.node_key)
    a_is_r = [(x == r) or (rm.node_ba(x) in rm.region_bas.get(r, ())) for x, r in zip(n.str[0], df.r)]
    f = r = 0.0
    for i in df.index:
        if {ka[i], kb[i]} != {z1, z2}:
            continue
        fwd_col = "MW_f0" if ((ka[i] == z1) == a_is_r[i]) else "MW_r0"
        f += df.at[i, fwd_col]
        r += df.at[i, "MW_r0" if fwd_col == "MW_f0" else "MW_f0"]
    return round(f, 6), round(r, 6)


INIT = pd.read_csv(V4_DIR / "trancap_init_can_overrides.csv")


def expected_totals(rm_ref, base):
    out = {}
    for _, row in INIT.iterrows():
        f, r = zone_total(base, rm_ref, row.r, row.rr)
        out[(row.r, row.rr)] = ((f + row.MW_f0, r + row.MW_r0) if row["mode"] == "add" else (row.MW_f0, row.MW_r0))
    return out


def test_ac_corrections_identity_at_usacan_aggreg():
    rm = dc.RegionMap(REEDS, case_pairs=ref_pairs("hierarchy_usacan_aggreg.csv"))
    base = ac_case_file(ref_pairs("hierarchy_usacan_aggreg.csv"))
    out = ov.correct_ac_lines(base, INIT, rm, "t")
    # one line per corrected interface: exactly the old set/add on that row
    mmtp = out.loc[out.interface == "p42||p143"].iloc[0]
    assert (mmtp.MW_f0, mmtp.MW_r0) == (50.0 + 750.0, 800.0 + 750.0)
    for key, tot in expected_totals(rm, base).items():
        assert zone_total(out, rm, *key) == pytest.approx(tot), key
    changed = (out[["MW_f0", "MW_r0"]] != base[["MW_f0", "MW_r0"]]).any(axis=1)
    assert changed.sum() == len(INIT)


@pytest.mark.parametrize("pairs_fn", [lambda: ba_pairs(), lambda: ref_pairs("hierarchy_usacan_agg79.csv"),
                                      lambda: ref_pairs("hierarchy_usacan.csv")])
def test_ac_corrections_at_other_resolutions_keep_zone_totals(pairs_fn):
    pairs = pairs_fn()
    rm = dc.RegionMap(REEDS, case_pairs=pairs)
    rm_ref = dc.RegionMap(REEDS, case_pairs=ref_pairs("hierarchy_usacan_aggreg.csv"))
    expected = expected_totals(rm_ref, ac_case_file(ref_pairs("hierarchy_usacan_aggreg.csv")))
    out = ov.correct_ac_lines(ac_case_file(pairs), INIT, rm, "t")
    for key, tot in expected.items():
        assert zone_total(out, rm, *key) == pytest.approx(tot), key


def test_mmtp_not_added_twice_with_an_older_network():
    """REFS2009 represents 2009: MMTP (2020) is then a future line in the baseline file, so it is not added."""
    rm = dc.RegionMap(REEDS, case_pairs=ref_pairs("hierarchy_usacan_aggreg.csv"))
    base = ac_case_file(ref_pairs("hierarchy_usacan_aggreg.csv"))
    out = ov.correct_ac_lines(base, INIT, rm, "t", network_year=2009)
    assert zone_total(out, rm, "MN", "MB") == zone_total(base, rm, "MN", "MB")
    assert zone_total(out, rm, "NY_UP", "NY_NYCLI") == (4000.0, 4000.0)
    fut = pd.read_csv(TRANS / "transmission_capacity_future_ba_baseline.csv")
    assert ((fut.r == "p42") & (fut.rr == "p143") & (fut.t == 2020) & (fut.MW == 750)).sum() == 1
    out = ov.correct_ac_lines(base, INIT, rm, "t", network_year=2024)
    assert zone_total(out, rm, "MN", "MB")[0] == zone_total(base, rm, "MN", "MB")[0] + 750


def test_ac_ny_correction_at_county_resolution():
    pairs = county_pairs()
    rm = dc.RegionMap(REEDS, case_pairs=pairs)
    base = ac_case_file(pairs, "transmission_capacity_init_AC_county_NARIS2024.csv")
    out = ov.correct_ac_lines(base, INIT, rm, "t")
    assert zone_total(base, rm, "NY_UP", "NY_NYCLI")[0] != 4000.0
    assert zone_total(out, rm, "NY_UP", "NY_NYCLI") == pytest.approx((4000.0, 4000.0))
    # with Canada at county resolution the base network has no cross-border lines: the run stops
    can = county_pairs(("USA", "CAN"))
    with pytest.raises(ValueError, match="no line of this case crosses"):
        ov.correct_ac_lines(ac_case_file(can, "transmission_capacity_init_AC_county_NARIS2024.csv"), INIT,
                            dc.RegionMap(REEDS, case_pairs=can), "t")


def nonac_case(pairs):
    df = pd.read_csv(TRANS / "transmission_capacity_init_nonAC_ba.csv")
    m = dict(zip(pairs.ba, pairs.r))
    df["r"], df["rr"] = df.r.map(m), df.rr.map(m)
    df = df.dropna(subset=["r", "rr"]).loc[lambda d: d.r != d.rr]
    return df.groupby(["r", "rr", "trtype"], as_index=False).MW.sum()


def test_nonac_corrections_ba_and_merged():
    ba_lines = pd.read_csv(TRANS / "transmission_capacity_init_nonAC_ba.csv")
    nonac = pd.read_csv(V4_DIR / ov.NONAC_TABLE)
    # BA resolution: ON_E-QC_S B2B is two lines (p147-p148 800, p147-p149 1835), shared 2040 / 2235
    pairs = ba_pairs()
    out = ov.apply_nonac_overrides(nonac_case(pairs), nonac, "r", "rr", dc.RegionMap(REEDS, case_pairs=pairs),
                                   ba_lines)
    g = out.groupby(["r", "rr", "trtype"]).MW.sum()
    assert g[("p147", "p148", "B2B")] + g[("p147", "p149", "B2B")] == pytest.approx(2040.0)
    assert g[("p148", "p147", "B2B")] + g[("p149", "p147", "B2B")] == pytest.approx(2235.0)
    assert (g[("p127", "p148", "B2B")], g[("p148", "p127", "B2B")]) == (1000.0, 1500.0)
    # agg79: ON-QC B2B also holds ON_N-QC_N (95 MW), which keeps its value
    pairs = ref_pairs("hierarchy_usacan_agg79.csv")
    out = ov.apply_nonac_overrides(nonac_case(pairs), nonac, "r", "rr", dc.RegionMap(REEDS, case_pairs=pairs),
                                   ba_lines)
    g = out.groupby(["r", "rr", "trtype"]).MW.sum()
    assert (g[("ON", "QC", "B2B")], g[("QC", "ON", "B2B")]) == (pytest.approx(2040.0 + 95.0),
                                                              pytest.approx(2235.0 + 95.0))


def test_future_remap_and_addition_at_any_resolution():
    remap = pd.read_csv(V4_DIR / "trancap_fut_can_remap.csv")
    add = pd.read_csv(V4_DIR / ov.FUT_ADD_TABLE)
    fut = pd.DataFrame({"r": ["p127"], "rr": ["p148"], "status": ["Certain"], "trtype": ["VSC"], "t": [2026],
                        "MW": [1250.0]})
    pairs = ba_pairs()
    rm = dc.RegionMap(REEDS, case_pairs=pairs)
    assert ov.remap_future_projects(fut, remap, rm, "t").r.tolist() == ["p128"]
    placed = ov.place_future_additions(add, rm, ac_case_file(pairs))
    assert placed[["r", "rr"]].values.tolist() == [["p36", "p142"]] and placed.exact.all()
    # agg79: QC_S and QC_N merged; the CHPE row shares its case row with another project -> split off
    pairs = ref_pairs("hierarchy_usacan_agg79.csv")
    rm = dc.RegionMap(REEDS, case_pairs=pairs)
    fut = pd.DataFrame({"r": ["NY_UP"], "rr": ["QC"], "status": ["Certain"], "trtype": ["VSC"], "t": [2026],
                        "MW": [1250.0 + 100.0]})
    out = ov.remap_future_projects(fut, remap, rm, "t")
    assert sorted(out[["r", "MW"]].values.tolist()) == [["NY_NYCLI", 1250.0], ["NY_UP", 100.0]]
    # county resolution (USA only): CHPE lands in Queens; Canadian additions are not modeled
    pairs = county_pairs(("USA", "CAN"))
    rm = dc.RegionMap(REEDS, case_pairs=pairs)
    fut = pd.DataFrame({"r": ["p36019"], "rr": ["p94824"], "status": ["Certain"], "trtype": ["VSC"], "t": [2026],
                        "MW": [1250.0]})
    if rm.node_key("p36019") == "NY_UP" and rm.node_key("p94824") == "QC_S":
        assert ov.remap_future_projects(fut, remap, rm, "t").r.tolist() == ["p36081"]
    assert ov.place_future_additions(add, dc.RegionMap(REEDS, case_pairs=county_pairs()),
                                     ac_case_file(county_pairs(),
                                                  "transmission_capacity_init_AC_county_NARIS2024.csv")).empty


def test_merged_zones_get_capacity_weighted_values():
    rm79 = dc.RegionMap(REEDS, case_pairs=ref_pairs("hierarchy_usacan_agg79.csv"))
    firm = pd.read_csv(V4_DIR / "hydro_firm_can_adj.csv")
    with pytest.raises(ValueError, match="no weights"):
        rm79.translate_values(firm, "r", "firm_frac", "f", by=["i"])
    w = pd.DataFrame({"i": ["hydED", "hydED"], "r": ["QC_S", "QC_N"], "weight": [1657.0, 33823.5]})
    out = rm79.translate_values(firm, "r", "firm_frac", "f", by=["i"], weights=w, default=1.0).set_index("r")
    assert out.loc["QC", "firm_frac"] == pytest.approx((0.971394 * 1657.0 + 33823.5) / (1657.0 + 33823.5))
    assert out.loc["ON", "firm_frac"] == pytest.approx(0.7, abs=1e-4)    # equal values merge as before
    # per-region values are broadcast to the parts of a split zone
    ba = dc.RegionMap(REEDS, case_pairs=ba_pairs())
    out = ba.translate_values(pd.DataFrame({"r": ["ON_N"], "value": [0.8]}), "r", "value", "w")
    assert sorted(out.r) == ["p144", "p145"] and (out.value == 0.8).all()


def test_region_map_rejects_unknown_region_names():
    rm = dc.RegionMap(REEDS, case_pairs=ref_pairs("hierarchy_usacan_aggreg.csv"))
    with pytest.raises(ValueError, match="not an aggreg region"):
        rm.case_regions("XX", "t")


def test_all_siting_and_offshore_variants_carry_the_corrections():
    ofs = sorted(CAPEXOG.glob("prescribed_builds_wind-ofs_*.csv"))
    assert len(ofs) == 9
    for path in ofs:
        df = pd.read_csv(path)
        assert ((df.year == 2027) & (df.capacity == 2587.0)).sum() == 1, path.name          # CVOW
        assert ((df.year == 2024) & (df.capacity == 132.0)).sum() == 1, path.name           # South Fork
        assert not (df.year == 2026).any(), path.name    # US Wind, Icebreaker, Sunrise 2026 gone
    ref = pd.read_csv(REEDS / "inputs" / "supply_curve" / "supplycurve_wind-ons-reference.csv")
    can = lambda d: d.loc[d.sc_point_gid >= 500000].set_index(["sc_point_gid", "class"]).sort_index()
    exog_ref = pd.read_csv(CAPEXOG / "exog_cap_wind-ons_reference.csv")
    for v in ["open", "limited"]:
        sc = pd.read_csv(REEDS / "inputs" / "supply_curve" / f"supplycurve_wind-ons-{v}.csv")
        assert can(sc).capital_adder_per_mw.equals(can(ref).capital_adder_per_mw)
        exog = pd.read_csv(CAPEXOG / f"exog_cap_wind-ons_{v}.csv")
        assert can(exog.rename(columns={"*tech": "class"})).equals(can(exog_ref.rename(columns={"*tech": "class"})))
        for lvl in ["ba", "county"]:
            pb = pd.read_csv(CAPEXOG / f"prescribed_builds_wind-ons_{v}_{lvl}.csv")
            pr = pd.read_csv(CAPEXOG / f"prescribed_builds_wind-ons_reference_{lvl}.csv")
            is_can = lambda d: d.region.str[1:].astype(int) >= (137 if lvl == "ba" else 90000)
            assert pb.loc[is_can(pb)].reset_index(drop=True).equals(pr.loc[is_can(pr)].reset_index(drop=True))


def test_every_gas_scenario_has_canadian_columns():
    fp = REEDS / "inputs" / "fuelprices"
    ref = pd.read_csv(fp / "ng_AEO_2025_reference.csv", index_col=0)
    can = [c for c in ref.columns if c in ("Alberta", "Ontario", "Quebec", "British_Columbia", "Nova_Scotia")]
    dy = pd.read_csv(fp / "dollaryear.csv").set_index("Scenario")["Dollar.Year"]
    defl = pd.read_csv(REEDS / "inputs" / "financials" / "deflator.csv").set_index("*Dollar.Year")["Deflator"]
    for path in sorted(fp.glob("ng_AEO_*.csv")):
        scen = path.stem[3:]
        for kind in ["ng", "ng_demand", "ng_tot_demand", "alpha"]:
            cols = pd.read_csv(fp / f"{kind}_{scen}.csv", nrows=0).columns
            assert set(can) <= set(cols), (kind, scen)
        df = pd.read_csv(path, index_col=0)
        hist = [t for t in df.index if t < 2024]
        assert ((df.loc[hist, can] * defl[dy[scen]]).values
                == pytest.approx((ref.loc[hist, can] * defl[2024]).values, abs=1e-6)), scen


def test_unitdb_functions_are_the_eab531c_code():
    import subprocess
    try:
        old = subprocess.run(["git", "-C", str(REEDS), "show", "eab531c:input_processing/copy_files.py"],
                             capture_output=True, check=True).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history with eab531c not available")
    new = (REEDS / "script" / "ewsi" / "unitdb_v4_corrections.py").read_text(encoding="utf-8")
    funcs = lambda src: {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body
                         if isinstance(n, ast.FunctionDef)}
    o, n = funcs(old), funcs(new)
    assert set(n) == {"apply_us_coal_startyear", "apply_us_capacity_scale", "apply_unitdata_overrides"}
    for name in n:
        assert n[name] == o[name], name


def test_hydcf_scale_applies_at_county_resolution():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cf", REEDS / "input_processing" / "copy_files.py")
    src = (REEDS / "input_processing" / "copy_files.py").read_text(encoding="utf-8")
    ns = {}
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "apply_hydcf_can_scale")
    exec(compile(ast.Module([fn], []), "copy_files.py", "exec"), {"pd": pd, "data_corrections": dc}, ns)
    scale = pd.read_csv(V4_DIR / "hydcf_can_scale.csv")
    ba, tech = scale.iloc[0]["ba"], scale.iloc[0]["i"]
    expected = scale.iloc[0]["scale"]
    df = pd.DataFrame({"r": ["p99999", "p99998"], "*i": [tech, tech], "value": [1.0, 1.0]})
    if "t" in scale:
        df["t"] = int(scale.iloc[0]["t"])
    out = ns["apply_hydcf_can_scale"](df.copy(), REEDS, county_ba=pd.Series({"p99999": ba}))
    assert out["value"].tolist() == [pytest.approx(expected), 1.0]


def test_applied_tables_equal_the_v4_tables_of_eab531c():
    """Non-circular: the provenance copies equal the tables that the V4 production runs read (git eab531c)."""
    import subprocess
    try:
        names = subprocess.run(["git", "-C", str(REEDS), "ls-tree", "-r", "--name-only", "eab531c",
                                "inputs/capacity_exogenous/ewsi4_v4/"], capture_output=True, text=True,
                               check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history with eab531c not available")
    assert names
    for name in names:
        rel = name.split("ewsi4_v4/", 1)[1]
        here = V4_DIR / rel if (V4_DIR / rel).exists() else APPLIED / rel
        old = subprocess.run(["git", "-C", str(REEDS), "show", f"eab531c:{name}"], capture_output=True,
                             check=True).stdout
        added = {"trancap_fut_can_remap.csv": "landing_county",       # columns added 2026-12-06
                 "trancap_init_can_overrides.csv": "in_service"}
        if rel in added:
            assert pd.read_csv(here).drop(columns=added[rel]).equals(pd.read_csv(io.BytesIO(old))), rel
            continue
        assert here.read_bytes().replace(b"\r\n", b"\n") == old.replace(b"\r\n", b"\n"), rel
