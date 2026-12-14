from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
CAN_DIR = BASE_DIR / "can_unit_data"

REEDS_PATH = BASE_DIR / "ReEDS_generator_database_final_EIA-NEMS.csv"
REEDS_OUTPUT_PATH = BASE_DIR / "ReEDS_generator_database_final_EIA-NEMS_with_can.csv"
UNIT_COL_PATH = BASE_DIR / "unitdata_column.csv"
CAN_GEN_PATH = CAN_DIR / "can_generators.csv"
CAN_STORAGE_PATH = CAN_DIR / "can_storage.csv"
CAN_GEN_GENERIC_PATH = CAN_DIR / "can_generation_generic.csv"
CAN_TYPE_TECH_MAP_PATH = BASE_DIR / "can_type2reeds_tech.csv"

GEN_VALUE_MAP_PATH = BASE_DIR / "can_gen_value_option_mapping.csv"
STORAGE_VALUE_MAP_PATH = BASE_DIR / "can_storage_value_option_mapping.csv"

SIMILARITY_FILL_COLUMNS = [
    "HeatRate",
    "T_CCSROV",
    "T_CCSF",
    "T_CCSV",
    "T_CCSHR",
    "T_CCSCAPA",
    "T_CCSLOC",
    "T_VOM",
    "T_FOM",
    "T_CAPAD",
]

# Semantic mapping used only for can_generation_generic service_life fallback.
# This mapping is intentionally independent from can_type2reeds_tech.csv.
GENERIC_TYPE_TO_TECH_SEMANTIC: Dict[str, str] = {
    "MSW": "biopower",
    "NG_CC": "gas-cc",
    "NG_CCS": "gas-cc",
    "NG_CG": "gas-ct",
    "NG_SC": "o-g-s",
    "biogas": "lfill-gas",
    "biomass": "biopower",
    "biomass_CG": "biopower",
    "coal": "coal-new",
    "coal_CCS": "coal-igcc",
    "diesel_CT": "gas-ct",
    "diesel_ST": "o-g-s",
    "gasoline_CT": "gas-ct",
    "geothermal": "geohydro_allkm",
    "h2blue_CT": "gas-ct",
    "h2green_CT": "gas-ct",
    "hydro_daily": "hydED",
    "hydro_monthly": "hydEND",
    "hydro_run": "hydND",
    "nuclear": "nuclear",
    "nuclear_SMR": "nuclear",
    "oil_CT": "gas-ct",
    "oil_ST": "o-g-s",
    "solar_PV": "upv",
    "solar_recon": "upv",
    "storage_lithium": "battery_li",
    "storage_pump": "pumped-hydro",
    "wind_offshore": "wind-ofs",
    "wind_onshore": "wind-ons",
    "wind_recon": "wind-ons",
}

# Explicit source preference for service_life on selected techs.
# Example: battery_li must come from storage_lithium.
TECH_SERVICE_LIFE_SOURCE_GEN_TYPE: Dict[str, str] = {
    "battery_li": "storage_lithium",
}


COOLING_BY_TECH: Dict[str, str] = {
    "battery_li": "battery_li_n_fsu",
    "biopower": "biopower_r_fsa",
    "coal-igcc": "coal-igcc_r_fg",
    "coal-new": "coal-new_r_fsa",
    "coalolduns": "coalolduns_r_fsa",
    "gas-cc": "gas-cc_r_fsa",
    "gas-ct": "gas-ct_n_fsa",
    "hydED": "hydED_n_fsa",
    "hydEND": "hydEND_n_fsa",
    "hydND": "hydND_n_fsa",
    "lfill-gas": "lfill-gas_r_fsa",
    "nuclear": "nuclear_r_fsa",
    "o-g-s": "o-g-s_n_fsa",
    "pumped-hydro": "pumped-hydro_n_fsa",
    "upv": "upv_n_fsa",
    "wind-ons": "wind-ons_n_fsa",
}


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, dtype=str, encoding=encoding).fillna("")
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("encoding", b"", 0, 0, f"Unable to decode {path}")


def load_type_to_tech_map(path: Path) -> dict[str, str]:
    map_df = read_csv_with_fallback(path)
    required_cols = {"type", "tech"}
    if not required_cols.issubset(set(map_df.columns)):
        raise ValueError(f"{path} must contain columns: type, tech")
    clean = map_df[["type", "tech"]].copy()
    clean["type"] = clean["type"].astype(str).str.strip()
    clean["tech"] = clean["tech"].astype(str).str.strip()
    clean = clean[(clean["type"] != "") & (clean["tech"] != "")]
    return dict(zip(clean["type"], clean["tech"]))


def to_number(value: str) -> float | None:
    try:
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def choose_capacity(primary: str, fallback: str) -> float | None:
    first = to_number(primary)
    if first is not None and first > 0:
        return first
    second = to_number(fallback)
    if second is not None and second > 0:
        return second
    return first if first is not None else second


def derive_retire_year_from_closure(closure: str) -> int | None:
    closure_val = to_number(closure)
    if closure_val is not None and closure_val > 0:
        return int(round(closure_val))
    return None


def load_service_life_by_tech(path: Path, generic_to_tech_map: dict[str, str]) -> dict[str, float]:
    df = read_csv_with_fallback(path)
    if "gen_type" not in df.columns or "service_life" not in df.columns:
        return {}
    work = df[["gen_type", "service_life"]].copy()
    work["gen_type"] = work["gen_type"].astype(str).str.strip()
    work["service_life"] = pd.to_numeric(work["service_life"], errors="coerce")
    work = work[(work["gen_type"] != "") & work["service_life"].notna()]
    if work.empty:
        return {}

    work["tech"] = work["gen_type"].map(generic_to_tech_map).fillna("")
    work = work[work["tech"] != ""]
    if work.empty:
        return {}

    # Apply explicit gen_type source constraints for specific techs.
    for tech, src_gen_type in TECH_SERVICE_LIFE_SOURCE_GEN_TYPE.items():
        mask = work["tech"] == tech
        if mask.any():
            preferred = mask & (work["gen_type"] == src_gen_type)
            if preferred.any():
                work = work[~mask | preferred]

    # Multiple generic gen_type may map to one ReEDS tech; use median service life by tech.
    agg = work.groupby("tech", as_index=False)["service_life"].median()
    return {str(r["tech"]): float(r["service_life"]) for _, r in agg.iterrows()}


def derive_retire_year_for_generator(
    closure: str, start_year: float | None, mapped_tech: str, service_life_by_tech: dict[str, float]
) -> int | None:
    retire = derive_retire_year_from_closure(closure)
    if retire is not None:
        return retire
    life = service_life_by_tech.get(str(mapped_tech).strip())
    if life is not None and start_year is not None and start_year > 0:
        return int(round(start_year + life))
    return None


def derive_retire_year_for_storage(
    closure: str, start_year: float | None, mapped_tech: str, service_life_by_tech: dict[str, float]
) -> int | None:
    retire = derive_retire_year_from_closure(closure)
    if retire is not None:
        return retire
    if str(mapped_tech).strip() == "battery_li":
        life = service_life_by_tech.get("battery_li")
        if life is not None and start_year is not None and start_year > 0:
            return int(round(start_year + life))
    return None


def split_cooling(cooling: str) -> Tuple[str, str]:
    parts = cooling.split("_")
    if len(parts) >= 3:
        return parts[-2], parts[-1]
    return "n", "fsa"


def first_valid(options: Iterable[str], valid_set: set[str], fallback: str = "") -> str:
    for option in options:
        if option in valid_set:
            return option
    return fallback


def format_value(value: float | int | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int,)):
        return str(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value}"


def get_value_options(unit_cols: pd.DataFrame, column: str) -> list[str]:
    row = unit_cols[unit_cols["column"] == column]
    if row.empty:
        return []
    val = row.iloc[0]["value_options"]
    if not isinstance(val, str) or val.strip() == "" or val.strip().lower() == "num":
        return []
    return [x.strip() for x in val.split("|") if x.strip()]


def build_mode_by_tech(
    reeds_df: pd.DataFrame, tech_col: str, target_col: str, allowed: set[str] | None = None
) -> dict[str, str]:
    cols = {tech_col, target_col}
    if not cols.issubset(set(reeds_df.columns)):
        return {}

    subset = reeds_df[[tech_col, target_col]].copy()
    subset[tech_col] = subset[tech_col].astype(str).str.strip()
    subset[target_col] = subset[target_col].astype(str).str.strip()
    subset = subset[(subset[tech_col] != "") & (subset[target_col] != "")]
    if allowed:
        subset = subset[subset[target_col].isin(allowed)]
    if subset.empty:
        return {}

    mode_df = (
        subset.groupby([tech_col, target_col], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values([tech_col, "n", target_col], ascending=[True, False, True])
        .drop_duplicates(subset=[tech_col], keep="first")
    )
    return dict(zip(mode_df[tech_col], mode_df[target_col]))


def build_similarity_reference_df(reeds_df: pd.DataFrame) -> pd.DataFrame:
    use_cols = ["tech", "summer_power_capacity_MW", "StartYear", *SIMILARITY_FILL_COLUMNS]
    exist_cols = [c for c in use_cols if c in reeds_df.columns]
    ref = reeds_df[exist_cols].copy()
    for col in ["summer_power_capacity_MW", "StartYear", *SIMILARITY_FILL_COLUMNS]:
        if col in ref.columns:
            ref[col] = pd.to_numeric(ref[col], errors="coerce")
    if "tech" in ref.columns:
        ref["tech"] = ref["tech"].astype(str).str.strip()
    return ref


def get_similarity_fill_values(
    ref_df: pd.DataFrame, target_tech: str, target_capacity: float | None, target_start_year: float | None
) -> dict[str, str]:
    empty_result = {c: "" for c in SIMILARITY_FILL_COLUMNS}
    if "tech" not in ref_df.columns:
        return empty_result

    candidates = ref_df[ref_df["tech"] == str(target_tech).strip()].copy()
    if candidates.empty:
        return empty_result

    score = pd.Series(0.0, index=candidates.index)
    used_feature = False

    def add_feature_distance(feature: str, target_value: float | None) -> None:
        nonlocal score, used_feature
        if target_value is None or feature not in candidates.columns:
            return
        col = candidates[feature]
        valid = col.dropna()
        if valid.empty:
            return
        used_feature = True
        scale = valid.max() - valid.min()
        if scale == 0 or pd.isna(scale):
            scale = 1.0
        dist = (col - target_value).abs() / scale
        dist = dist.fillna(dist.max(skipna=True) if dist.notna().any() else 1e9)
        score = score + dist

    add_feature_distance("summer_power_capacity_MW", target_capacity)
    add_feature_distance("StartYear", target_start_year)

    if used_feature:
        candidates = candidates.assign(_score=score).sort_values(["_score"])

    ref_group = candidates.head(50) if len(candidates) > 50 else candidates

    result = {}
    for col in SIMILARITY_FILL_COLUMNS:
        if col not in ref_group.columns:
            result[col] = ""
            continue
        med = ref_group[col].median(skipna=True)
        if pd.isna(med):
            med = candidates[col].median(skipna=True)
        result[col] = format_value(med if not pd.isna(med) else None)
    return result


def build_row_from_generator(
    src: pd.Series,
    reeds_columns: list[str],
    max_uid: int,
    tech_options: set[str],
    cooling_options: set[str],
    type_to_tech: dict[str, str],
    tech_mode_cooling: dict[str, str],
    tech_mode_ctt: dict[str, str],
    tech_mode_wst: dict[str, str],
    similarity_ref_df: pd.DataFrame,
    service_life_by_tech: dict[str, float],
) -> tuple[dict[str, str], int]:
    row = {col: "" for col in reeds_columns}

    mapped_tech = type_to_tech.get(src.get("gen_type", ""), "o-g-s")
    if mapped_tech not in tech_options and tech_options:
        mapped_tech = first_valid([mapped_tech, "o-g-s", "upv"], tech_options, fallback=next(iter(tech_options)))

    summer_capacity = choose_capacity(src.get("unit_effective_capacity", ""), src.get("unit_installed_capacity", ""))
    start_year_num = to_number(src.get("start_year", ""))
    retire_year = derive_retire_year_for_generator(
        src.get("closure_year", ""), start_year_num, mapped_tech, service_life_by_tech
    )
    fill_values = get_similarity_fill_values(similarity_ref_df, mapped_tech, summer_capacity, start_year_num)
    nuke_ref_retire_year = retire_year
    nuke_60_retire_year = retire_year
    nuke_80_retire_year = retire_year
    if mapped_tech == "nuclear" and start_year_num is not None and start_year_num > 0:
        nuke_ref_retire_year = retire_year
        nuke_60_retire_year = int(round(start_year_num + 60))
        nuke_80_retire_year = int(round(start_year_num + 80))

    cooling_fallback = COOLING_BY_TECH.get(mapped_tech, "o-g-s_n_fsa")
    ctt_fallback, wst_fallback = split_cooling(cooling_fallback)

    cooling = tech_mode_cooling.get(mapped_tech, cooling_fallback)
    ctt = tech_mode_ctt.get(mapped_tech, ctt_fallback)
    wst = tech_mode_wst.get(mapped_tech, wst_fallback)

    if cooling_options and cooling not in cooling_options:
        cooling = first_valid([cooling_fallback], cooling_options, fallback=next(iter(cooling_options)))
    ctt_options = {"d", "n", "o", "p", "r"}
    wst_options = {"fg", "fsa", "fsu", "sg", "ss", "ww"}
    if ctt not in ctt_options:
        ctt = ctt_fallback
    if wst not in wst_options:
        wst = wst_fallback

    max_uid += 1

    row.update(
        {
            "tech": mapped_tech,
            "resource_region": src.get("resource_region", ""),
            "summer_power_capacity_MW": format_value(summer_capacity),
            "RetireYear": format_value(retire_year),
            "NukeRefRetireYear": format_value(nuke_ref_retire_year),
            "Nuke60RetireYear": format_value(nuke_60_retire_year),
            "Nuke80RetireYear": format_value(nuke_80_retire_year),
            "NukeEarlyRetireYear": format_value(retire_year),
            "StartYear": format_value(start_year_num),
            "IsExistUnit": "TRUE",
            "HeatRate": fill_values["HeatRate"],
            "FIPS": src.get("FIPS", ""),
            "county": src.get("location", ""),
            "TSTATE": src.get("province", ""),
            "TC_WIN": format_value(summer_capacity),
            "T_CCSROV": fill_values["T_CCSROV"],
            "T_CCSF": fill_values["T_CCSF"],
            "T_CCSV": fill_values["T_CCSV"],
            "T_CCSHR": fill_values["T_CCSHR"],
            "T_CCSCAPA": fill_values["T_CCSCAPA"],
            "T_CCSLOC": fill_values["T_CCSLOC"],
            "T_VOM": fill_values["T_VOM"],
            "T_FOM": fill_values["T_FOM"],
            "T_CAPAD": fill_values["T_CAPAD"],
            "T_LONG": src.get("longitude", ""),
            "T_LAT": src.get("latitude", ""),
            "coolingwatertech": cooling,
            "ctt": ctt,
            "wst": wst,
            "in_nems": "1",
            "status": "(OP) Operating",
            "in_eia860M": "0",
            "Description": src.get("generation_facility_name", "") or src.get("generation_unit_name", ""),
            "RetireYearGiven": "FALSE",
            "Unique ID": str(max_uid),
        }
    )

    return row, max_uid


def build_row_from_storage(
    src: pd.Series,
    reeds_columns: list[str],
    max_uid: int,
    tech_options: set[str],
    cooling_options: set[str],
    type_to_tech: dict[str, str],
    similarity_ref_df: pd.DataFrame,
    service_life_by_tech: dict[str, float],
) -> tuple[dict[str, str], int]:
    row = {col: "" for col in reeds_columns}

    mapped_tech = type_to_tech.get(src.get("storage_type", ""), "battery_li")
    if mapped_tech not in tech_options and tech_options:
        mapped_tech = first_valid([mapped_tech, "battery_li", "pumped-hydro"], tech_options, fallback=next(iter(tech_options)))

    summer_capacity = to_number(src.get("storage_capacity", ""))
    energy_capacity = to_number(src.get("storage_energy", ""))
    start_year_num = to_number(src.get("start_year", ""))
    duration = to_number(src.get("storage_duration", ""))
    if duration is None and summer_capacity and energy_capacity:
        duration = energy_capacity / summer_capacity

    retire_year = derive_retire_year_for_storage(
        src.get("closure_year", ""), start_year_num, mapped_tech, service_life_by_tech
    )
    fill_values = get_similarity_fill_values(similarity_ref_df, mapped_tech, summer_capacity, start_year_num)

    cooling = COOLING_BY_TECH.get(mapped_tech, "battery_li_n_fsu")
    if cooling_options:
        if cooling not in cooling_options:
            cooling = first_valid([cooling], cooling_options, fallback=next(iter(cooling_options)))

    ctt, wst = split_cooling(cooling)

    max_uid += 1

    row.update(
        {
            "tech": mapped_tech,
            "resource_region": src.get("resource_region", ""),
            "summer_power_capacity_MW": format_value(summer_capacity),
            "energy_capacity_MWh": format_value(energy_capacity),
            "battery_duration": format_value(duration),
            "RetireYear": format_value(retire_year),
            "NukeRefRetireYear": format_value(retire_year),
            "Nuke60RetireYear": format_value(retire_year),
            "Nuke80RetireYear": format_value(retire_year),
            "NukeEarlyRetireYear": format_value(retire_year),
            "StartYear": format_value(start_year_num),
            "IsExistUnit": "TRUE",
            "HeatRate": fill_values["HeatRate"],
            "FIPS": src.get("FIPS", ""),
            "county": src.get("location", ""),
            "TSTATE": src.get("province", ""),
            "TC_WIN": format_value(summer_capacity),
            "T_CCSROV": fill_values["T_CCSROV"],
            "T_CCSF": fill_values["T_CCSF"],
            "T_CCSV": fill_values["T_CCSV"],
            "T_CCSHR": fill_values["T_CCSHR"],
            "T_CCSCAPA": fill_values["T_CCSCAPA"],
            "T_CCSLOC": fill_values["T_CCSLOC"],
            "T_VOM": fill_values["T_VOM"],
            "T_FOM": fill_values["T_FOM"],
            "T_CAPAD": fill_values["T_CAPAD"],
            "T_LONG": src.get("longitude", ""),
            "T_LAT": src.get("latitude", ""),
            "coolingwatertech": cooling,
            "ctt": ctt,
            "wst": wst,
            "in_nems": "1",
            "status": "(OP) Operating",
            "in_eia860M": "0",
            "Description": src.get("storage_facility_name", ""),
            "RetireYearGiven": "FALSE",
            "Unique ID": str(max_uid),
        }
    )

    return row, max_uid


def update_unit_column_mappings(unit_cols: pd.DataFrame) -> pd.DataFrame:
    gen_col_map = {
        "tech": "gen_type (via can_type2reeds_tech.csv)",
        "resource_region": "resource_region",
        "summer_power_capacity_MW": "unit_effective_capacity|unit_installed_capacity",
        "RetireYear": "closure_year | (start_year + service_life by semantic mapping to can_generation_generic)",
        "Nuke80RetireYear": "nuclear: start_year+80; else RetireYear",
        "StartYear": "start_year",
        "IsExistUnit": "(constant TRUE)",
        "FIPS": "FIPS",
        "county": "location",
        "TSTATE": "province",
        "TC_WIN": "unit_effective_capacity|unit_installed_capacity",
        "T_LONG": "longitude",
        "T_LAT": "latitude",
        "coolingwatertech": "gen_type (via tech mapping)",
        "ctt": "gen_type (via coolingwatertech)",
        "wst": "gen_type (via coolingwatertech)",
        "status": "(constant '(OP) Operating')",
        "in_nems": "(constant 1)",
        "in_eia860M": "(constant 0)",
        "Description": "generation_facility_name|generation_unit_name",
        "Unique ID": "(generated sequential)",
    }

    storage_col_map = {
        "tech": "storage_type (via can_type2reeds_tech.csv)",
        "resource_region": "resource_region",
        "summer_power_capacity_MW": "storage_capacity",
        "energy_capacity_MWh": "storage_energy",
        "battery_duration": "storage_duration",
        "RetireYear": "closure_year",
        "Nuke80RetireYear": "closure_year",
        "StartYear": "start_year",
        "IsExistUnit": "(constant TRUE)",
        "FIPS": "FIPS",
        "county": "location",
        "TSTATE": "province",
        "TC_WIN": "storage_capacity",
        "T_LONG": "longitude",
        "T_LAT": "latitude",
        "coolingwatertech": "storage_type (via tech mapping)",
        "ctt": "storage_type (via coolingwatertech)",
        "wst": "storage_type (via coolingwatertech)",
        "status": "(constant '(OP) Operating')",
        "in_nems": "(constant 1)",
        "in_eia860M": "(constant 0)",
        "Description": "storage_facility_name",
        "Unique ID": "(generated sequential)",
    }

    if "can_gen_col_name" not in unit_cols.columns:
        unit_cols["can_gen_col_name"] = ""
    if "can_storage_col_name" not in unit_cols.columns:
        unit_cols["can_storage_col_name"] = ""

    unit_cols["can_gen_col_name"] = unit_cols.apply(
        lambda r: gen_col_map.get(r["column"], r.get("can_gen_col_name", "")), axis=1
    )
    unit_cols["can_storage_col_name"] = unit_cols.apply(
        lambda r: storage_col_map.get(r["column"], r.get("can_storage_col_name", "")), axis=1
    )

    if "need_add" not in unit_cols.columns:
        unit_cols["need_add"] = ""

    ref_true = unit_cols["referenced_in_python"].astype(str).str.strip().str.lower() == "true"
    gen_empty = unit_cols["can_gen_col_name"].astype(str).str.strip() == ""
    storage_empty = unit_cols["can_storage_col_name"].astype(str).str.strip() == ""
    auto_filled_cols = set(SIMILARITY_FILL_COLUMNS)
    unit_cols["need_add"] = ""
    missing_mapping = ref_true & gen_empty & storage_empty
    is_auto_filled = unit_cols["column"].astype(str).isin(auto_filled_cols)
    unit_cols.loc[missing_mapping & (~is_auto_filled), "need_add"] = "TRUE"
    unit_cols.loc[missing_mapping & is_auto_filled, "need_add"] = "ADD"

    return unit_cols


def export_value_mapping_files(
    gen_df: pd.DataFrame,
    storage_df: pd.DataFrame,
    type_to_tech: dict[str, str],
    tech_mode_cooling: dict[str, str],
    tech_mode_ctt: dict[str, str],
    tech_mode_wst: dict[str, str],
) -> None:
    gen_rows = []
    for src_value in sorted(gen_df["gen_type"].dropna().astype(str).unique()):
        tech = type_to_tech.get(src_value, "o-g-s")
        cooling_fallback = COOLING_BY_TECH.get(tech, "o-g-s_n_fsa")
        ctt_fallback, wst_fallback = split_cooling(cooling_fallback)
        cooling = tech_mode_cooling.get(tech, cooling_fallback)
        ctt = tech_mode_ctt.get(tech, ctt_fallback)
        wst = tech_mode_wst.get(tech, wst_fallback)
        gen_rows.extend(
            [
                {
                    "target_column": "tech",
                    "source_column": "gen_type",
                    "source_value": src_value,
                    "mapped_value_option": tech,
                    "mapping_rule": "mapped using can_type2reeds_tech.csv",
                },
                {
                    "target_column": "coolingwatertech",
                    "source_column": "gen_type",
                    "source_value": src_value,
                    "mapped_value_option": cooling,
                    "mapping_rule": "mode by tech from ReEDS_generator_database_final_EIA-NEMS.csv",
                },
                {
                    "target_column": "ctt",
                    "source_column": "gen_type",
                    "source_value": src_value,
                    "mapped_value_option": ctt,
                    "mapping_rule": "mode by tech from ReEDS_generator_database_final_EIA-NEMS.csv",
                },
                {
                    "target_column": "wst",
                    "source_column": "gen_type",
                    "source_value": src_value,
                    "mapped_value_option": wst,
                    "mapping_rule": "mode by tech from ReEDS_generator_database_final_EIA-NEMS.csv",
                },
            ]
        )

    storage_rows = []
    for src_value in sorted(storage_df["storage_type"].dropna().astype(str).unique()):
        tech = type_to_tech.get(src_value, "battery_li")
        cooling = COOLING_BY_TECH.get(tech, "battery_li_n_fsu")
        ctt, wst = split_cooling(cooling)
        storage_rows.extend(
            [
                {
                    "target_column": "tech",
                    "source_column": "storage_type",
                    "source_value": src_value,
                    "mapped_value_option": tech,
                    "mapping_rule": "mapped using can_type2reeds_tech.csv",
                },
                {
                    "target_column": "coolingwatertech",
                    "source_column": "storage_type",
                    "source_value": src_value,
                    "mapped_value_option": cooling,
                    "mapping_rule": "tech-mapped default coolingwatertech option",
                },
                {
                    "target_column": "ctt",
                    "source_column": "storage_type",
                    "source_value": src_value,
                    "mapped_value_option": ctt,
                    "mapping_rule": "derived from coolingwatertech option",
                },
                {
                    "target_column": "wst",
                    "source_column": "storage_type",
                    "source_value": src_value,
                    "mapped_value_option": wst,
                    "mapping_rule": "derived from coolingwatertech option",
                },
            ]
        )

    pd.DataFrame(gen_rows).to_csv(GEN_VALUE_MAP_PATH, index=False, encoding="utf-8-sig")
    pd.DataFrame(storage_rows).to_csv(STORAGE_VALUE_MAP_PATH, index=False, encoding="utf-8-sig")


def main() -> None:
    reeds_df = read_csv_with_fallback(REEDS_PATH)
    unit_cols_df = read_csv_with_fallback(UNIT_COL_PATH)
    gen_df = read_csv_with_fallback(CAN_GEN_PATH)
    storage_df = read_csv_with_fallback(CAN_STORAGE_PATH)
    type_to_tech = load_type_to_tech_map(CAN_TYPE_TECH_MAP_PATH)
    service_life_by_tech = load_service_life_by_tech(CAN_GEN_GENERIC_PATH, GENERIC_TYPE_TO_TECH_SEMANTIC)

    tech_options = set(get_value_options(unit_cols_df, "tech"))
    cooling_options = set(get_value_options(unit_cols_df, "coolingwatertech"))
    tech_mode_cooling = build_mode_by_tech(reeds_df, "tech", "coolingwatertech", cooling_options)
    tech_mode_ctt = build_mode_by_tech(reeds_df, "tech", "ctt")
    tech_mode_wst = build_mode_by_tech(reeds_df, "tech", "wst")
    similarity_ref_df = build_similarity_reference_df(reeds_df)

    max_uid = pd.to_numeric(reeds_df.get("Unique ID", pd.Series([], dtype=str)), errors="coerce").max()
    max_uid = int(max_uid) if pd.notna(max_uid) else 0

    new_rows = []
    for _, src in gen_df.iterrows():
        row, max_uid = build_row_from_generator(
            src,
            list(reeds_df.columns),
            max_uid,
            tech_options,
            cooling_options,
            type_to_tech,
            tech_mode_cooling,
            tech_mode_ctt,
            tech_mode_wst,
            similarity_ref_df,
            service_life_by_tech,
        )
        new_rows.append(row)

    for _, src in storage_df.iterrows():
        row, max_uid = build_row_from_storage(
            src,
            list(reeds_df.columns),
            max_uid,
            tech_options,
            cooling_options,
            type_to_tech,
            similarity_ref_df,
            service_life_by_tech,
        )
        new_rows.append(row)

    merged_df = pd.concat([reeds_df, pd.DataFrame(new_rows, columns=reeds_df.columns)], ignore_index=True)

    # For non-nuclear units, keep all Nuke* retirement columns aligned with RetireYear.
    if "tech" in merged_df.columns and "RetireYear" in merged_df.columns:
        non_nuclear = merged_df["tech"].astype(str).str.strip() != "nuclear"
        for col in ["NukeRefRetireYear", "Nuke60RetireYear", "Nuke80RetireYear", "NukeEarlyRetireYear"]:
            if col in merged_df.columns:
                merged_df.loc[non_nuclear, col] = merged_df.loc[non_nuclear, "RetireYear"]

    # Manual fix requested for the identified empty-RetireYear row.
    if {"Description", "RetireYear"}.issubset(set(merged_df.columns)):
        retire_missing = merged_df["RetireYear"].isna() | (merged_df["RetireYear"].astype(str).str.strip() == "")
        beck_mask = (
            merged_df["Description"].astype(str).str.strip() == "Beck Pump"
        ) & retire_missing
        if beck_mask.any():
            merged_df.loc[beck_mask, "RetireYear"] = "2057"
            for col in ["NukeRefRetireYear", "Nuke60RetireYear", "Nuke80RetireYear", "NukeEarlyRetireYear"]:
                if col in merged_df.columns:
                    merged_df.loc[beck_mask, col] = "2057"

    # Hard check: generated output must not contain empty RetireYear rows.
    retire_empty = merged_df["RetireYear"].astype(str).str.strip() == ""
    empty_count = int(retire_empty.sum())
    if empty_count > 0:
        cols = [c for c in ["Unique ID", "Description", "tech", "StartYear", "RetireYear"] if c in merged_df.columns]
        sample = merged_df.loc[retire_empty, cols].head(5).to_dict(orient="records")
        raise ValueError(
            f"Validation failed: {empty_count} rows have empty RetireYear in output. sample={sample}"
        )

    merged_df.to_csv(REEDS_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    updated_unit_cols = update_unit_column_mappings(unit_cols_df)
    unit_col_updated = True
    try:
        updated_unit_cols.to_csv(UNIT_COL_PATH, index=False, encoding="utf-8-sig")
    except PermissionError:
        unit_col_updated = False

    export_value_mapping_files(
        gen_df, storage_df, type_to_tech, tech_mode_cooling, tech_mode_ctt, tech_mode_wst
    )

    print(f"Merged rows added: generators={len(gen_df)}, storage={len(storage_df)}, total={len(new_rows)}")
    print(f"Source file (unchanged): {REEDS_PATH}")
    print(f"Output merged file: {REEDS_OUTPUT_PATH}")
    if unit_col_updated:
        print(f"Updated file: {UNIT_COL_PATH}")
    else:
        print(f"Skipped update (file is open/locked): {UNIT_COL_PATH}")
    print(f"Created mapping files: {GEN_VALUE_MAP_PATH.name}, {STORAGE_VALUE_MAP_PATH.name}")


if __name__ == "__main__":
    main()
