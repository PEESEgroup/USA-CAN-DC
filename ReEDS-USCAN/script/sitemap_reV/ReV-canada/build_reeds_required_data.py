"""Build ReEDS-required formatted files from intermediate Canada inputs.

This script intentionally skips raw weather/resource simulation and starts from
intermediate point-level data:
- capacity factor (cf)
- cost components for LCOE reconstruction
- transmission connection costs/distances
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd
from reV.SAM.SAM import _add_cost_defaults
from reV.econ.economies_of_scale import EconomiesOfScale
from reV.supply_curve.points import GenerationSupplyCurvePoint


TECH_FILES = {
    "upv": "upv_points.csv",
    "wind-ons": "wind_ons_points.csv",
    "wind-ofs": "wind_ofs_points.csv",
}

MERGED_INPUT_FILES = {
    "land": "canada_land_inputs.csv",
    "offshore": "canada_offshore_inputs.csv",
}

TECH_CF_INPUT_COL = {
    "upv": "pv_cf",
    "wind-ons": "wind_cf",
    "wind-ofs": "wind_cf",
}

# CF class bins inferred from ReEDS_required_data/supplycurve_*-reference.csv.
TECH_CF_CLASS_BINS = {
    "upv": [0.0, 0.2402, 0.2642, 0.2875, 0.3135, 1.0],
    "wind-ons": [0.0, 0.1501, 0.1946, 0.2342, 0.2716, 0.3065, 0.3410, 0.3736, 0.4040, 0.4366, 1.0],
}

# Offshore has two grading standards:
# - fixed foundation: classes 1..5
# - floating foundation: classes 6..10
TECH_CF_CLASS_BINS_WIND_OFS = {
    "fixed": [0.0, 0.2946, 0.3720, 0.4388, 0.4957, 1.0],      # -> class 1..5
    "floating": [0.0, 0.3230, 0.3847, 0.4434, 0.4976, 1.0],   # -> class 6..10
}

TECH_TO_REV_TECH = {
    "upv": "pv",
    "wind-ons": "wind",
    "wind-ofs": "wind",
}

# Optional reV economies-of-scale equations by technology.
# If None, reV EconomiesOfScale returns multiplier 1.
TECH_CAP_COST_SCALE_EQN = {
    "upv": None,
    "wind-ons": None,
    "wind-ofs": None,
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input file: {path}")
    return pd.read_csv(path)


def _validate_sites(sites: pd.DataFrame) -> pd.DataFrame:
    required = {"sc_point_gid", "latitude", "longitude", "FIPS"}
    missing = required - set(sites.columns)
    if missing:
        raise ValueError(f"sites file missing columns: {sorted(missing)}")

    if sites["sc_point_gid"].duplicated().any():
        dupes = sites.loc[sites["sc_point_gid"].duplicated(), "sc_point_gid"].tolist()
        raise ValueError(f"Duplicate sc_point_gid in sites file: {dupes[:10]}")

    out = sites.copy()
    out["sc_point_gid"] = out["sc_point_gid"].astype(np.int32)
    out["latitude"] = out["latitude"].astype(np.float32)
    out["longitude"] = out["longitude"].astype(np.float32)
    out["FIPS"] = out["FIPS"].astype(str)
    return out


def _validate_grid_base(grid: pd.DataFrame, label: str) -> pd.DataFrame:
    required = {"sc_point_gid", "grid_area_sq_km"}
    missing = required - set(grid.columns)
    if missing:
        raise ValueError(f"{label} grid base missing columns: {sorted(missing)}")

    out = grid.copy()
    out["sc_point_gid"] = out["sc_point_gid"].astype(np.int32)
    out["grid_area_sq_km"] = out["grid_area_sq_km"].astype(np.float32)
    if (out["grid_area_sq_km"] <= 0).any():
        raise ValueError(f"{label} grid base has non-positive grid_area_sq_km values")
    return out


def _validate_exclusions(excl: pd.DataFrame, label: str) -> pd.DataFrame:
    if "sc_point_gid" not in excl.columns:
        raise ValueError(f"{label} exclusion layers missing column: sc_point_gid")

    out = excl.copy()
    out["sc_point_gid"] = out["sc_point_gid"].astype(np.int32)
    incl_cols = [c for c in out.columns if c.endswith("_inclusion")]
    if "total_inclusion" in out.columns:
        out["total_inclusion"] = out["total_inclusion"].astype(np.float32)
    else:
        if not incl_cols:
            raise ValueError(
                f"{label} exclusion layers require total_inclusion or *_inclusion columns"
            )
        for c in incl_cols:
            out[c] = out[c].astype(np.float32)
        out["total_inclusion"] = out[incl_cols].prod(axis=1).astype(np.float32)

    out["total_inclusion"] = out["total_inclusion"].clip(lower=0.0, upper=1.0)
    return out


def _extract_unique_by_gid(df: pd.DataFrame, cols: List[str], label: str) -> pd.DataFrame:
    sub = df[cols].copy()
    unique_rows = sub.drop_duplicates().reset_index(drop=True)
    if unique_rows["sc_point_gid"].duplicated().any():
        bad = unique_rows.loc[unique_rows["sc_point_gid"].duplicated(), "sc_point_gid"]
        raise ValueError(
            f"{label} has conflicting duplicate rows for sc_point_gid: {bad.tolist()[:10]}"
        )
    return unique_rows


def _validate_transmission_land(trans: pd.DataFrame) -> pd.DataFrame:
    required = {
        "sc_point_gid",
        "trans_gid",
        "trans_type",
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
    }
    missing = required - set(trans.columns)
    if missing:
        raise ValueError(f"transmission land file missing columns: {sorted(missing)}")

    out = trans.copy()
    out["sc_point_gid"] = out["sc_point_gid"].astype(np.int32)
    out["trans_gid"] = out["trans_gid"].astype(str)
    out["trans_type"] = out["trans_type"].astype(str)

    float_cols = [
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
    ]
    for c in float_cols:
        out[c] = out[c].astype(np.float32)

    if "cost_total_trans_usd_per_mw" not in out.columns:
        out["cost_total_trans_usd_per_mw"] = (
            out["cost_spur_usd_per_mw"]
            + out["cost_poi_usd_per_mw"]
            + out["cost_reinforcement_usd_per_mw"]
        ).astype(np.float32)
    else:
        out["cost_total_trans_usd_per_mw"] = out["cost_total_trans_usd_per_mw"].astype(
            np.float32
        )

    return out


def _validate_transmission_offshore(trans: pd.DataFrame) -> pd.DataFrame:
    required = {
        "sc_point_gid",
        "trans_gid",
        "node_latitude",
        "node_longitude",
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
        "dist_export_km|radial",
        "dist_export_km|meshed",
        "cost_export_usd_per_mw|radial",
        "cost_export_usd_per_mw|meshed",
    }
    missing = required - set(trans.columns)
    if missing:
        raise ValueError(
            f"transmission offshore file missing columns: {sorted(missing)}"
        )

    out = trans.copy()
    out["sc_point_gid"] = out["sc_point_gid"].astype(np.int32)
    out["trans_gid"] = out["trans_gid"].astype(str)

    float_cols = [
        "node_latitude",
        "node_longitude",
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
        "dist_export_km|radial",
        "dist_export_km|meshed",
        "cost_export_usd_per_mw|radial",
        "cost_export_usd_per_mw|meshed",
    ]
    for c in float_cols:
        out[c] = out[c].astype(np.float32)

    if "cost_total_trans_usd_per_mw|radial" not in out.columns:
        out["cost_total_trans_usd_per_mw|radial"] = (
            out["cost_spur_usd_per_mw"]
            + out["cost_poi_usd_per_mw"]
            + out["cost_reinforcement_usd_per_mw"]
            + out["cost_export_usd_per_mw|radial"]
        ).astype(np.float32)
    else:
        out["cost_total_trans_usd_per_mw|radial"] = out[
            "cost_total_trans_usd_per_mw|radial"
        ].astype(np.float32)

    if "cost_total_trans_usd_per_mw|meshed" not in out.columns:
        out["cost_total_trans_usd_per_mw|meshed"] = (
            out["cost_spur_usd_per_mw"]
            + out["cost_poi_usd_per_mw"]
            + out["cost_reinforcement_usd_per_mw"]
            + out["cost_export_usd_per_mw|meshed"]
        ).astype(np.float32)
    else:
        out["cost_total_trans_usd_per_mw|meshed"] = out[
            "cost_total_trans_usd_per_mw|meshed"
        ].astype(np.float32)

    if "ba" not in out.columns:
        out["ba"] = "CAN_BA1"
    out["ba"] = out["ba"].astype(str)

    if "always_radial" not in out.columns:
        out["always_radial"] = True
    out["always_radial"] = out["always_radial"].astype(bool)

    return out


def _assign_resource_class_from_bins(cf: pd.Series, bins: List[float], class_offset: int = 0) -> pd.Series:
    # Base class IDs are 1..(n_bins-1). Out-of-range values are clipped to worst class.
    classes = pd.cut(cf, bins=bins, labels=False, include_lowest=True, right=False)
    classes = classes.astype("float32") + 1 + np.float32(class_offset)
    worst_class = np.float32(len(bins) - 1 + class_offset)
    classes = classes.fillna(worst_class).astype(np.int32)
    return classes


def _assign_resource_class(tech_name: str, tech_df: pd.DataFrame) -> pd.Series:
    if tech_name in TECH_CF_CLASS_BINS:
        return _assign_resource_class_from_bins(tech_df["cf"], TECH_CF_CLASS_BINS[tech_name])

    if tech_name == "wind-ofs":
        if "technology" not in tech_df.columns:
            raise ValueError(
                "wind-ofs points file must include 'technology' with values "
                "'fixed' or 'floating' when class is not provided."
            )

        tech = tech_df["technology"].astype(str).str.strip().str.lower()
        out = pd.Series(np.nan, index=tech_df.index, dtype=np.float32)

        fixed_mask = tech == "fixed"
        floating_mask = tech == "floating"

        if fixed_mask.any():
            out.loc[fixed_mask] = _assign_resource_class_from_bins(
                tech_df.loc[fixed_mask, "cf"],
                TECH_CF_CLASS_BINS_WIND_OFS["fixed"],
                class_offset=0,  # class 1..5
            ).astype(np.float32)

        if floating_mask.any():
            out.loc[floating_mask] = _assign_resource_class_from_bins(
                tech_df.loc[floating_mask, "cf"],
                TECH_CF_CLASS_BINS_WIND_OFS["floating"],
                class_offset=5,  # class 6..10
            ).astype(np.float32)

        if out.isna().any():
            bad = tech.loc[out.isna()].drop_duplicates().tolist()
            raise ValueError(
                f"Unexpected wind-ofs technology values: {bad}. "
                "Expected only 'fixed' or 'floating'."
            )

        return out.astype(np.int32)

    raise ValueError(f"Unsupported technology for class assignment: {tech_name}")


def _compute_lcoe_from_components(df: pd.DataFrame) -> pd.Series:
    # LCOE [$/MWh] = (FCR*CAPEX + FOC) / (CF*8760) + VOC
    annual_mwh_per_mw = df["cf"] * 8760.0
    annual_mwh_per_mw = annual_mwh_per_mw.clip(lower=1e-6)
    return (
        (df["fcr"] * df["capex_usd_per_mw"] + df["foc_usd_per_mw_yr"]) / annual_mwh_per_mw
        + df["voc_usd_per_mwh"]
    ).astype(np.float32)


def _compute_rev_cost_fields(df: pd.DataFrame, tech_name: str) -> pd.DataFrame:
    """Compute cost fields that are normally derivable in reV outputs."""
    out = df.copy()

    if "capital_cost_multiplier" not in out.columns:
        out["capital_cost_multiplier"] = np.float32(1.0)
    out["capital_cost_multiplier"] = out["capital_cost_multiplier"].astype(np.float32)

    out["multiplier_cc_regional"] = out["capital_cost_multiplier"].astype(np.float32)

    cap_eqn = TECH_CAP_COST_SCALE_EQN.get(tech_name)
    eos = EconomiesOfScale(data={"capacity": out["capacity_mw"].astype(np.float32)}, cap_eqn=cap_eqn)
    out["multiplier_cc_eos"] = np.asarray(eos.capital_cost_scalar, dtype=np.float32)

    # Reproduce SAM-style defaults for base vs regionally scaled capex using reV helper.
    sam_defaults = []
    for _, row in out.iterrows():
        cap_mw = float(row["capacity_mw"])
        cap_cost_per_mw = float(row["capex_usd_per_mw"])
        sam_inputs = {
            "capital_cost_multiplier": float(row["capital_cost_multiplier"]),
            "capital_cost": cap_cost_per_mw * cap_mw,
            "fixed_operating_cost": float(row["foc_usd_per_mw_yr"]) * cap_mw,
            "variable_operating_cost": float(row["voc_usd_per_mwh"]) / 1000.0,
        }
        _add_cost_defaults(sam_inputs)
        sam_defaults.append(
            (
                sam_inputs["base_capital_cost"],
                sam_inputs["capital_cost"],
            )
        )

    base_capital_cost = np.asarray([x[0] for x in sam_defaults], dtype=np.float32)
    regional_capital_cost = np.asarray([x[1] for x in sam_defaults], dtype=np.float32)
    denom = out["capacity_mw"].to_numpy(np.float32)
    denom = np.clip(denom, 1e-6, None)

    out["cost_base_occ_usd_per_ac_mw"] = (base_capital_cost / denom).astype(np.float32)
    out["cost_site_occ_usd_per_ac_mw"] = (
        (regional_capital_cost / denom) * out["multiplier_cc_eos"].to_numpy(np.float32)
    ).astype(np.float32)

    return out


def _compute_capital_adder_per_mw(df: pd.DataFrame, tech_name: str) -> pd.Series:
    """Compute generation-side capital adder (separate from transmission cost)."""
    if tech_name in {"upv", "wind-ons"}:
        if "land_cap_adder_per_mw" not in df.columns:
            df["land_cap_adder_per_mw"] = np.float32(0.0)
        df["land_cap_adder_per_mw"] = df["land_cap_adder_per_mw"].astype(np.float32)
        return (
            (df["cost_site_occ_usd_per_ac_mw"] - df["cost_base_occ_usd_per_ac_mw"])
            + df["land_cap_adder_per_mw"]
        ).astype(np.float32)

    if tech_name == "wind-ofs":
        if "cost_occ_2035_usd_per_mw" in df.columns:
            costcol = "cost_occ_2035_usd_per_mw"
        elif "cost_capex_2035_usd_per_mw" in df.columns:
            costcol = "cost_capex_2035_usd_per_mw"
        else:
            raise ValueError(
                "wind-ofs file must contain cost_occ_2035_usd_per_mw or "
                "cost_capex_2035_usd_per_mw for capital adder calculation"
            )

        df[costcol] = df[costcol].astype(np.float32)
        for c in ["multiplier_cc_eos", "multiplier_cc_regional", "multiplier_cc_site_specific"]:
            if c not in df.columns:
                if c == "multiplier_cc_site_specific":
                    df[c] = np.float32(1.0)
                else:
                    # For eos/regional prefer values computed from reV helper path.
                    df[c] = np.float32(1.0)
            df[c] = df[c].astype(np.float32)

        if (df["multiplier_cc_site_specific"] <= 0).any():
            raise ValueError("wind-ofs multiplier_cc_site_specific must be > 0")

        return (
            df[costcol] * df["multiplier_cc_eos"] * df["multiplier_cc_regional"]
            - (df[costcol] / df["multiplier_cc_site_specific"])
        ).astype(np.float32)

    raise ValueError(f"Unsupported technology for capital adder: {tech_name}")


def _process_tech_points(
    tech_name: str,
    tech_df: pd.DataFrame,
    site_mask: pd.DataFrame,
    trans_min_cost: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cf_col = TECH_CF_INPUT_COL[tech_name]
    required = {
        "sc_point_gid",
        cf_col,
        "capex_usd_per_mw",
        "foc_usd_per_mw_yr",
        "voc_usd_per_mwh",
        "fcr",
    }
    missing = required - set(tech_df.columns)
    if missing:
        raise ValueError(f"{tech_name} file missing columns: {sorted(missing)}")

    df = tech_df.copy()
    df["sc_point_gid"] = df["sc_point_gid"].astype(np.int32)
    for c in [
        cf_col,
        "capex_usd_per_mw",
        "foc_usd_per_mw_yr",
        "voc_usd_per_mwh",
        "fcr",
    ]:
        df[c] = df[c].astype(np.float32)
    df["cf"] = df[cf_col].astype(np.float32)

    if "class" in df.columns:
        df["class"] = df["class"].astype(np.int32)
    else:
        df["class"] = _assign_resource_class(tech_name, df)

    df["lcoe_site_usd_per_mwh"] = _compute_lcoe_from_components(df)
    df = df.merge(
        site_mask[["sc_point_gid", "total_inclusion", "grid_area_sq_km", "developable_area_sq_km"]],
        on="sc_point_gid",
        how="left",
        validate="many_to_one",
    )
    if df[["total_inclusion", "grid_area_sq_km", "developable_area_sq_km"]].isna().any().any():
        bad = df.loc[
            df[["total_inclusion", "grid_area_sq_km", "developable_area_sq_km"]]
            .isna()
            .any(axis=1),
            "sc_point_gid",
        ].drop_duplicates()
        raise ValueError(
            f"{tech_name}: missing exclusion/grid-base mapping for sc_point_gid: {bad.tolist()}"
        )

    # reV-style capacity calculation: capacity_mw = developable_area_sq_km * power_density
    rev_tech = TECH_TO_REV_TECH[tech_name]
    default_pd = GenerationSupplyCurvePoint.POWER_DENSITY[rev_tech]
    if "power_density_mw_per_km2" in df.columns:
        df["power_density_mw_per_km2"] = df["power_density_mw_per_km2"].astype(np.float32)
    else:
        df["power_density_mw_per_km2"] = np.float32(default_pd)

    df["capacity_mw"] = (
        df["developable_area_sq_km"] * df["power_density_mw_per_km2"]
    ).astype(np.float32)
    df = _compute_rev_cost_fields(df, tech_name)

    df["capital_adder_per_mw"] = _compute_capital_adder_per_mw(df, tech_name)

    df["cost_total_trans_usd_per_mw_min"] = df["sc_point_gid"].map(trans_min_cost).astype(
        np.float32
    )
    if df["cost_total_trans_usd_per_mw_min"].isna().any():
        missing_ids = (
            df.loc[df["cost_total_trans_usd_per_mw_min"].isna(), "sc_point_gid"]
            .drop_duplicates()
            .tolist()
        )
        raise ValueError(
            f"{tech_name}: missing transmission cost for sc_point_gid: {missing_ids[:10]}"
        )
    df["supply_curve_cost_per_mw"] = (
        df["capital_adder_per_mw"] + df["cost_total_trans_usd_per_mw_min"]
    ).astype(np.float32)

    df["capacity"] = df["capacity_mw"].astype(np.float32)
    ref = df[["sc_point_gid", "class", "capacity", "capital_adder_per_mw", "cf"]].copy()
    ref = ref.sort_values(["sc_point_gid", "class"]).reset_index(drop=True)

    lcoe_debug = df[
        [
            "sc_point_gid",
            "class",
            "cf",
            "capex_usd_per_mw",
            "foc_usd_per_mw_yr",
            "voc_usd_per_mwh",
            "fcr",
            "lcoe_site_usd_per_mwh",
            "grid_area_sq_km",
            "total_inclusion",
            "developable_area_sq_km",
            "capacity_mw",
            "capacity",
            "cost_total_trans_usd_per_mw_min",
            "capital_adder_per_mw",
            "supply_curve_cost_per_mw",
        ]
    ].copy()
    for c in [
        "cost_site_occ_usd_per_ac_mw",
        "cost_base_occ_usd_per_ac_mw",
        "land_cap_adder_per_mw",
        "cost_occ_2035_usd_per_mw",
        "cost_capex_2035_usd_per_mw",
        "multiplier_cc_eos",
        "multiplier_cc_regional",
        "multiplier_cc_site_specific",
    ]:
        if c in df.columns:
            lcoe_debug[c] = df[c].astype(np.float32)
    lcoe_debug.insert(0, "tech", tech_name)

    return ref, lcoe_debug


def _write_fixed_ascii_dataset(group: h5py.Group, name: str, values: List[str] | np.ndarray) -> None:
    arr = np.asarray(values)
    max_len = int(max(1, max(len(str(v)) for v in arr)))
    dt = f"S{max_len}"
    group.create_dataset(name, data=arr.astype(dt))


def _write_sitemap_h5(path: Path, sites: pd.DataFrame) -> None:
    cols = ["sc_point_gid", "latitude", "longitude", "FIPS"]
    s = sites[cols].sort_values("sc_point_gid").reset_index(drop=True)

    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        g.attrs["index"] = "sc_point_gid"

        g.create_dataset("sc_point_gid", data=s["sc_point_gid"].to_numpy(np.int32))
        g.create_dataset("latitude", data=s["latitude"].to_numpy(np.float32))
        g.create_dataset("longitude", data=s["longitude"].to_numpy(np.float32))
        _write_fixed_ascii_dataset(g, "FIPS", s["FIPS"].astype(str).to_numpy())
        _write_fixed_ascii_dataset(g, "columns", cols)


def _write_interconnection_h5(path: Path, trans_full: pd.DataFrame) -> None:
    cols = [
        "sc_point_gid",
        "latitude",
        "longitude",
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "trans_gid",
        "trans_type",
        "FIPS",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
        "cost_total_trans_usd_per_mw",
    ]

    t = trans_full[cols].sort_values(["sc_point_gid", "trans_gid"]).reset_index(drop=True)

    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        g.attrs["index"] = "sc_point_gid"
        g.attrs["crs"] = "EPSG:4326"
        g.attrs["dollaryear"] = np.int64(2020)

        g.create_dataset("sc_point_gid", data=t["sc_point_gid"].to_numpy(np.int32))
        g.create_dataset("latitude", data=t["latitude"].to_numpy(np.float32))
        g.create_dataset("longitude", data=t["longitude"].to_numpy(np.float32))
        g.create_dataset("latitude_poi", data=t["latitude_poi"].to_numpy(np.float32))
        g.create_dataset("longitude_poi", data=t["longitude_poi"].to_numpy(np.float32))
        g.create_dataset(
            "latitude_reinforcement_poi",
            data=t["latitude_reinforcement_poi"].to_numpy(np.float32),
        )
        g.create_dataset(
            "longitude_reinforcement_poi",
            data=t["longitude_reinforcement_poi"].to_numpy(np.float32),
        )
        _write_fixed_ascii_dataset(g, "trans_gid", t["trans_gid"].astype(str).to_numpy())
        _write_fixed_ascii_dataset(g, "trans_type", t["trans_type"].astype(str).to_numpy())
        _write_fixed_ascii_dataset(g, "FIPS", t["FIPS"].astype(str).to_numpy())
        g.create_dataset("dist_spur_km", data=t["dist_spur_km"].to_numpy(np.float32))
        g.create_dataset(
            "dist_reinforcement_km", data=t["dist_reinforcement_km"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_spur_usd_per_mw", data=t["cost_spur_usd_per_mw"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_poi_usd_per_mw", data=t["cost_poi_usd_per_mw"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_reinforcement_usd_per_mw",
            data=t["cost_reinforcement_usd_per_mw"].to_numpy(np.float32),
        )
        g.create_dataset(
            "cost_total_trans_usd_per_mw",
            data=t["cost_total_trans_usd_per_mw"].to_numpy(np.float32),
        )
        _write_fixed_ascii_dataset(g, "columns", cols)


def _write_interconnection_offshore_h5(path: Path, trans_full: pd.DataFrame) -> None:
    cols = [
        "sc_point_gid",
        "latitude",
        "longitude",
        "node_latitude",
        "node_longitude",
        "latitude_poi",
        "longitude_poi",
        "latitude_reinforcement_poi",
        "longitude_reinforcement_poi",
        "trans_gid",
        "FIPS",
        "dist_spur_km",
        "dist_reinforcement_km",
        "cost_spur_usd_per_mw",
        "cost_poi_usd_per_mw",
        "cost_reinforcement_usd_per_mw",
        "dist_export_km|radial",
        "dist_export_km|meshed",
        "cost_export_usd_per_mw|radial",
        "cost_export_usd_per_mw|meshed",
        "cost_total_trans_usd_per_mw|radial",
        "cost_total_trans_usd_per_mw|meshed",
        "ba",
        "always_radial",
    ]
    t = trans_full[cols].sort_values(["sc_point_gid", "trans_gid"]).reset_index(drop=True)

    with h5py.File(path, "w") as f:
        g = f.create_group("data")
        g.attrs["index"] = "sc_point_gid"
        g.attrs["crs"] = "EPSG:4326"
        g.attrs["dollaryear"] = np.int64(2020)

        g.create_dataset("sc_point_gid", data=t["sc_point_gid"].to_numpy(np.int32))
        g.create_dataset("latitude", data=t["latitude"].to_numpy(np.float32))
        g.create_dataset("longitude", data=t["longitude"].to_numpy(np.float32))
        g.create_dataset("node_latitude", data=t["node_latitude"].to_numpy(np.float32))
        g.create_dataset("node_longitude", data=t["node_longitude"].to_numpy(np.float32))
        g.create_dataset("latitude_poi", data=t["latitude_poi"].to_numpy(np.float32))
        g.create_dataset("longitude_poi", data=t["longitude_poi"].to_numpy(np.float32))
        g.create_dataset(
            "latitude_reinforcement_poi",
            data=t["latitude_reinforcement_poi"].to_numpy(np.float32),
        )
        g.create_dataset(
            "longitude_reinforcement_poi",
            data=t["longitude_reinforcement_poi"].to_numpy(np.float32),
        )
        _write_fixed_ascii_dataset(g, "trans_gid", t["trans_gid"].astype(str).to_numpy())
        _write_fixed_ascii_dataset(g, "FIPS", t["FIPS"].astype(str).to_numpy())
        g.create_dataset("dist_spur_km", data=t["dist_spur_km"].to_numpy(np.float32))
        g.create_dataset(
            "dist_reinforcement_km", data=t["dist_reinforcement_km"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_spur_usd_per_mw", data=t["cost_spur_usd_per_mw"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_poi_usd_per_mw", data=t["cost_poi_usd_per_mw"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_reinforcement_usd_per_mw",
            data=t["cost_reinforcement_usd_per_mw"].to_numpy(np.float32),
        )
        g.create_dataset(
            "dist_export_km|radial", data=t["dist_export_km|radial"].to_numpy(np.float32)
        )
        g.create_dataset(
            "dist_export_km|meshed", data=t["dist_export_km|meshed"].to_numpy(np.float32)
        )
        g.create_dataset(
            "cost_export_usd_per_mw|radial",
            data=t["cost_export_usd_per_mw|radial"].to_numpy(np.float32),
        )
        g.create_dataset(
            "cost_export_usd_per_mw|meshed",
            data=t["cost_export_usd_per_mw|meshed"].to_numpy(np.float32),
        )
        g.create_dataset(
            "cost_total_trans_usd_per_mw|radial",
            data=t["cost_total_trans_usd_per_mw|radial"].to_numpy(np.float32),
        )
        g.create_dataset(
            "cost_total_trans_usd_per_mw|meshed",
            data=t["cost_total_trans_usd_per_mw|meshed"].to_numpy(np.float32),
        )
        _write_fixed_ascii_dataset(g, "ba", t["ba"].astype(str).to_numpy())
        g.create_dataset("always_radial", data=t["always_radial"].to_numpy(np.bool_))
        _write_fixed_ascii_dataset(g, "columns", cols)


def build(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    land_all = _read_csv(input_dir / MERGED_INPUT_FILES["land"])
    offshore_all = _read_csv(input_dir / MERGED_INPUT_FILES["offshore"])

    sites_land = _validate_sites(
        _extract_unique_by_gid(
            land_all, ["sc_point_gid", "latitude", "longitude", "FIPS"], "land sites"
        )
    )
    sites_offshore = _validate_sites(
        _extract_unique_by_gid(
            offshore_all,
            ["sc_point_gid", "latitude", "longitude", "FIPS"],
            "offshore sites",
        )
    )

    grid_land = _validate_grid_base(
        _extract_unique_by_gid(land_all, ["sc_point_gid", "grid_area_sq_km"], "land grid"),
        "land",
    )
    grid_offshore = _validate_grid_base(
        _extract_unique_by_gid(
            offshore_all, ["sc_point_gid", "grid_area_sq_km"], "offshore grid"
        ),
        "offshore",
    )

    land_excl_cols = ["sc_point_gid"] + [
        c for c in land_all.columns if c == "total_inclusion" or c.endswith("_inclusion")
    ]
    offshore_excl_cols = ["sc_point_gid"] + [
        c for c in offshore_all.columns if c == "total_inclusion" or c.endswith("_inclusion")
    ]
    excl_land = _validate_exclusions(
        _extract_unique_by_gid(land_all, land_excl_cols, "land exclusions"), "land"
    )
    excl_offshore = _validate_exclusions(
        _extract_unique_by_gid(offshore_all, offshore_excl_cols, "offshore exclusions"),
        "offshore",
    )

    trans_land_full = _validate_transmission_land(land_all)
    trans_offshore_full = _validate_transmission_offshore(offshore_all)
    trans_land = trans_land_full.copy()
    trans_offshore = trans_offshore_full.copy()

    land_mask = grid_land.merge(excl_land[["sc_point_gid", "total_inclusion"]], on="sc_point_gid", how="inner")
    offshore_mask = grid_offshore.merge(
        excl_offshore[["sc_point_gid", "total_inclusion"]], on="sc_point_gid", how="inner"
    )
    for label, mask_df, sites_df in [
        ("land", land_mask, sites_land),
        ("offshore", offshore_mask, sites_offshore),
    ]:
        if mask_df["sc_point_gid"].duplicated().any():
            raise ValueError(f"{label} mask has duplicated sc_point_gid")
        missing = sorted(set(sites_df["sc_point_gid"]) - set(mask_df["sc_point_gid"]))
        if missing:
            raise ValueError(
                f"{label} mask missing sc_point_gid from site table: {missing[:10]}"
            )
        mask_df["developable_area_sq_km"] = (
            mask_df["grid_area_sq_km"] * mask_df["total_inclusion"]
        ).astype(np.float32)

    # Use cheapest transmission connection for transmission-side cost reporting.
    land_min_cost = trans_land_full.groupby("sc_point_gid")["cost_total_trans_usd_per_mw"].min()
    offshore_min_cost = trans_offshore_full.groupby("sc_point_gid")[
        "cost_total_trans_usd_per_mw|radial"
    ].min()

    lcoe_frames = []
    refs: Dict[str, pd.DataFrame] = {}
    land_ids = set(sites_land["sc_point_gid"].tolist())
    offshore_ids = set(sites_offshore["sc_point_gid"].tolist())
    for tech_name, file_name in TECH_FILES.items():
        tech_df = _read_csv(input_dir / file_name)
        tech_ids = set(tech_df["sc_point_gid"].astype(int).tolist())
        if tech_name in {"upv", "wind-ons"}:
            invalid = sorted(tech_ids - land_ids)
            if invalid:
                raise ValueError(
                    f"{tech_name} contains non-land sc_point_gid values: {invalid[:10]}"
                )
        if tech_name == "wind-ofs":
            invalid = sorted(tech_ids - offshore_ids)
            if invalid:
                raise ValueError(
                    f"{tech_name} contains non-offshore sc_point_gid values: {invalid[:10]}"
                )
        site_mask = offshore_mask if tech_name == "wind-ofs" else land_mask
        trans_min_cost = offshore_min_cost if tech_name == "wind-ofs" else land_min_cost
        ref, lcoe_debug = _process_tech_points(
            tech_name=tech_name,
            tech_df=tech_df,
            site_mask=site_mask,
            trans_min_cost=trans_min_cost,
        )
        refs[tech_name] = ref
        lcoe_frames.append(lcoe_debug)

    refs["upv"].to_csv(output_dir / "supplycurve_upv-reference.csv", index=False)
    refs["wind-ons"].to_csv(output_dir / "supplycurve_wind-ons-reference.csv", index=False)
    refs["wind-ofs"].to_csv(output_dir / "supplycurve_wind-ofs-reference.csv", index=False)

    # Sitemap is land-only for this workflow.
    _write_sitemap_h5(output_dir / "sitemap.h5", sites_land)
    _write_interconnection_h5(output_dir / "interconnection_land.h5", trans_land_full)
    _write_interconnection_offshore_h5(
        output_dir / "interconnection_offshore.h5", trans_offshore_full
    )

    lcoe_all = pd.concat(lcoe_frames, ignore_index=True)
    lcoe_all.to_csv(output_dir / "site_lcoe_from_components.csv", index=False)
    mask_summary = pd.concat(
        [
            land_mask.assign(domain="land"),
            offshore_mask.assign(domain="offshore"),
        ],
        ignore_index=True,
    )
    mask_summary.to_csv(output_dir / "exclusion_mask_summary.csv", index=False)

    print("Done. Generated files:")
    for p in [
        output_dir / "supplycurve_upv-reference.csv",
        output_dir / "supplycurve_wind-ons-reference.csv",
        output_dir / "supplycurve_wind-ofs-reference.csv",
        output_dir / "sitemap.h5",
        output_dir / "interconnection_land.h5",
        output_dir / "interconnection_offshore.h5",
        output_dir / "site_lcoe_from_components.csv",
        output_dir / "exclusion_mask_summary.csv",
    ]:
        print(f"- {p}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("examples/canada/input"),
        help="Input folder containing example CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/canada/output"),
        help="Output folder for ReEDS-required formatted files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    build(ns.input_dir, ns.output_dir)
