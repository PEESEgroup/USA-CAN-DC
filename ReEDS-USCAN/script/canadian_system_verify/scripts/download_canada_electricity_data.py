"""
Download and process Canadian provincial electricity generation and grid GHG
intensity data for 2022 and 2024.

Primary source : Environment and Climate Change Canada (ECCC) - Canada's
                  Official Greenhouse Gas Inventory, Annex 7 electricity
                  intensity workbook.
Secondary/cross-check source : Statistics Canada Table 25-10-0021-01
                  (Electric power, electric utilities and industry, annual
                  supply and disposition).

Run from the project root (the directory containing this ``scripts/`` folder):

    python scripts/download_canada_electricity_data.py

All outputs are written under ``data/raw`` and ``data/processed`` (relative to
the project root, i.e. this file's parent directory).
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests

# --------------------------------------------------------------------------
# Paths / constants
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ECCC_RAW_DIR = DATA_RAW / "eccc"
STATCAN_RAW_DIR = DATA_RAW / "statcan"

TARGET_YEARS = [2022, 2024]

# Canonical province list & codes, in the order requested.
PROVINCES = [
    ("Newfoundland and Labrador", "NL"),
    ("Prince Edward Island", "PE"),
    ("Nova Scotia", "NS"),
    ("New Brunswick", "NB"),
    ("Quebec", "QC"),
    ("Ontario", "ON"),
    ("Manitoba", "MB"),
    ("Saskatchewan", "SK"),
    ("Alberta", "AB"),
    ("British Columbia", "BC"),
]
PROVINCE_CODE = dict(PROVINCES)
PROVINCE_NAMES = set(PROVINCE_CODE)

EXCLUDED_GEOS = {"Canada", "Yukon", "Northwest Territories", "Nunavut"}

ECCC_LISTING_URL = (
    "https://data-donnees.az.ec.gc.ca/data/substances/monitor/"
    "canada-s-official-greenhouse-gas-inventory/"
    "C-Tables-Electricity-Canada-Provinces-Territories/?lang=en"
)
ECCC_DOWNLOAD_URL = (
    "https://data-donnees.az.ec.gc.ca/api/file?path=%2Fsubstances%2Fmonitor"
    "%2Fcanada-s-official-greenhouse-gas-inventory%2F"
    "C-Tables-Electricity-Canada-Provinces-Territories%2F"
    "EN_Annex7_Electricity_Intensity.xlsx"
)
ECCC_FILENAME = "EN_Annex7_Electricity_Intensity.xlsx"

STATCAN_GENERATION_TABLE_ID = "25-10-0021-01"
STATCAN_GENERATION_URL = "https://www150.statcan.gc.ca/n1/tbl/csv/25100021-eng.zip"
STATCAN_GENERATION_ZIP = "25100021-eng.zip"
STATCAN_GENERATION_CSV = "25100021.csv"

STATCAN_MIX_TABLE_ID = "25-10-0015-01"
STATCAN_MIX_URL = "https://www150.statcan.gc.ca/n1/tbl/csv/25100015-eng.zip"
STATCAN_MIX_ZIP = "25100015-eng.zip"
STATCAN_MIX_CSV = "25100015.csv"

GENERATION_MIX_CATEGORIES = [
    "Combustion",
    "Coal",
    "Natural Gas",
    "Other Fuels",
    "Nuclear",
    "Hydro",
    "Other Renewables",
    "Other Generation",
    "Overall Total",
]
# Longest-prefix-first so that e.g. "Other Renewables" is checked before a
# shorter, coincidentally-matching prefix.
GENERATION_MIX_CATEGORIES_SORTED = sorted(
    GENERATION_MIX_CATEGORIES, key=len, reverse=True
)

SUPPRESSED_TOKENS = {"x", "c", "..", "n/a", "-", "f", "e"}

SUMMARY_SOURCE = (
    "Environment and Climate Change Canada, Canada's Official Greenhouse Gas Inventory"
)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


def fail(msg: str) -> None:
    raise RuntimeError(msg)


# --------------------------------------------------------------------------
# Download helpers
# --------------------------------------------------------------------------


def download_file(url: str, dest: Path, min_bytes: int = 1000) -> datetime:
    """Download ``url`` to ``dest`` via requests. Fails loudly on problems."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading {url}")
    resp = requests.get(url, timeout=120, headers={"User-Agent": "reeds-uscan-data-pull/1.0"})
    if resp.status_code != 200:
        fail(f"Download failed ({resp.status_code}) for {url}")
    content = resp.content
    if len(content) < min_bytes:
        fail(f"Downloaded file from {url} is suspiciously small ({len(content)} bytes)")
    dest.write_bytes(content)
    ts = datetime.now(timezone.utc)
    log(f"Saved {dest} ({len(content):,} bytes)")
    return ts


def download_and_unzip(url: str, zip_dest: Path, extract_dir: Path, min_bytes: int = 1000) -> datetime:
    ts = download_file(url, zip_dest, min_bytes=min_bytes)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dest) as zf:
        names = zf.namelist()
        if not names:
            fail(f"Zip archive {zip_dest} is empty")
        zf.extractall(extract_dir)
    log(f"Extracted {zip_dest.name} -> {[n for n in names]}")
    return ts


# --------------------------------------------------------------------------
# Value parsing
# --------------------------------------------------------------------------


def parse_numeric_cell(value) -> tuple[float, str]:
    """Return (numeric_value_or_nan, status) for a raw worksheet cell value."""
    if value is None:
        return np.nan, "missing"
    if isinstance(value, (int, float)):
        return float(value), "reported"
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            return np.nan, "missing"
        if stripped.lower() in SUPPRESSED_TOKENS:
            return np.nan, "suppressed"
        try:
            return float(stripped.replace(",", "")), "reported"
        except ValueError:
            return np.nan, "unparsed:" + stripped
    return np.nan, f"unparsed:{value!r}"


def strip_footnote(label: str) -> str:
    """Strip trailing footnote-letter markers, e.g. 'Overall Totale,f,g' handling
    is done via prefix matching elsewhere; this just trims whitespace."""
    return label.strip() if isinstance(label, str) else label


YEAR_HEADER_RE = re.compile(r"^\s*(\d{4})\s*([a-zA-Z]*)\s*$")


# --------------------------------------------------------------------------
# ECCC workbook parsing
# --------------------------------------------------------------------------


@dataclass
class ProvinceSheetData:
    province: str
    province_code: str
    sheet_name: str
    year_col: dict           # year(int) -> 1-based column index
    year_is_preliminary: dict  # year(int) -> bool
    rows: list = field(default_factory=list)  # list of (row_idx, label, section)


def identify_province_sheets(wb: openpyxl.Workbook) -> dict:
    """Map province name -> sheet name by reading each sheet's title cell,
    not by relying on the 'Table A7-N' numbering."""
    mapping = {}
    for sheet_name in wb.sheetnames:
        if not sheet_name.lower().startswith("table a7"):
            continue
        ws = wb[sheet_name]
        title = ws.cell(row=1, column=2).value
        if not title:
            continue
        for province in PROVINCE_NAMES:
            if title.strip().endswith(province):
                if province in mapping:
                    fail(
                        f"Province '{province}' matched multiple sheets: "
                        f"{mapping[province]!r} and {sheet_name!r}"
                    )
                mapping[province] = sheet_name
                break
    missing = PROVINCE_NAMES - set(mapping)
    if missing:
        fail(f"Could not locate sheets for provinces: {sorted(missing)}")
    log(f"Identified {len(mapping)} province sheets by title text.")
    return mapping


def find_year_header_row(ws) -> int:
    for row_idx in range(1, 8):
        values = [ws.cell(row=row_idx, column=c).value for c in range(1, 16)]
        year_hits = 0
        for v in values:
            if isinstance(v, (int, float)) and 1980 <= v <= 2100:
                year_hits += 1
            elif isinstance(v, str) and YEAR_HEADER_RE.match(v):
                year_hits += 1
        if year_hits >= 4:
            return row_idx
    fail("Could not locate the year-header row in an ECCC sheet")


def build_year_column_map(ws, header_row: int) -> tuple[dict, dict]:
    year_col, year_prelim = {}, {}
    max_col = ws.max_column
    for c in range(1, max_col + 1):
        v = ws.cell(row=header_row, column=c).value
        if v is None:
            continue
        m = YEAR_HEADER_RE.match(str(v))
        if not m:
            continue
        year = int(m.group(1))
        suffix = m.group(2).lower()
        if year in TARGET_YEARS:
            year_col[year] = c
            year_prelim[year] = "a" in suffix
    return year_col, year_prelim


SECTION_KEYWORDS = [
    "Greenhouse Gas Emissions",
    "Electricity Generation",
    "Greenhouse Gas Intensity",
    "Losses",
    "Consumption Intensity",
]


def match_section_header(text: str):
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    for kw in SECTION_KEYWORDS:
        if stripped.startswith(kw):
            return kw
    return None


def match_prefix(label: str, candidates) -> str | None:
    if not isinstance(label, str):
        return None
    stripped = label.strip()
    for cand in candidates:
        if stripped.startswith(cand):
            return cand
    return None


def parse_province_sheet(ws, province: str, sheet_name: str) -> dict:
    """Parse one province worksheet. Returns a dict keyed by year with the
    core metrics plus a list of generation-mix rows."""
    header_row = find_year_header_row(ws)
    year_col, year_prelim = build_year_column_map(ws, header_row)
    for y in TARGET_YEARS:
        if y not in year_col:
            fail(f"Year {y} not found in header row of sheet '{sheet_name}' ({province})")

    max_row = ws.max_row
    label_col = 2  # column B holds row labels
    value_ref_col = 3  # column C is where section headers / first data col live

    current_section = None
    overall_total_emissions_row = None
    overall_total_generation_row = None
    gen_intensity_row = None
    cons_intensity_row = None
    mix_rows = []  # (category, row_idx)

    for r in range(header_row + 1, max_row + 1):
        label = ws.cell(row=r, column=label_col).value
        ref_val = ws.cell(row=r, column=value_ref_col).value

        if label is None:
            section = match_section_header(ref_val)
            if section is not None:
                current_section = section
            continue

        label_str = strip_footnote(label)

        if match_prefix(label_str, ["Generation Intensity (g CO2 eq / kWh"]):
            gen_intensity_row = r
            continue
        if match_prefix(label_str, ["Consumption Intensity (g CO2 eq / kWh"]):
            cons_intensity_row = r
            continue

        if current_section == "Greenhouse Gas Emissions":
            if match_prefix(label_str, ["Overall Total"]):
                overall_total_emissions_row = r
        elif current_section == "Electricity Generation":
            cat = match_prefix(label_str, GENERATION_MIX_CATEGORIES_SORTED)
            if cat is not None:
                mix_rows.append((cat, r))
                if cat == "Overall Total":
                    overall_total_generation_row = r

    missing_fields = []
    if overall_total_emissions_row is None:
        missing_fields.append("Overall Total (Greenhouse Gas Emissions)")
    if overall_total_generation_row is None:
        missing_fields.append("Overall Total (Electricity Generation)")
    if gen_intensity_row is None:
        missing_fields.append("Generation Intensity (g CO2 eq / kWh)")
    if cons_intensity_row is None:
        missing_fields.append("Consumption Intensity (g CO2 eq / kWh)")
    if missing_fields:
        fail(f"Sheet '{sheet_name}' ({province}) missing required rows: {missing_fields}")

    result = {"years": {}, "mix": []}
    for year in TARGET_YEARS:
        col = year_col[year]
        emissions, emissions_status = parse_numeric_cell(ws.cell(row=overall_total_emissions_row, column=col).value)
        generation, generation_status = parse_numeric_cell(ws.cell(row=overall_total_generation_row, column=col).value)
        gen_intensity, gen_intensity_status = parse_numeric_cell(ws.cell(row=gen_intensity_row, column=col).value)
        cons_intensity, cons_intensity_status = parse_numeric_cell(ws.cell(row=cons_intensity_row, column=col).value)
        result["years"][year] = {
            "electricity_GHG_emissions_ktCO2e": emissions,
            "electricity_generation_GWh": generation,
            "generation_intensity_gCO2e_per_kWh": gen_intensity,
            "consumption_intensity_gCO2e_per_kWh": cons_intensity,
            "is_preliminary": bool(year_prelim.get(year, False)),
            "_status": {
                "emissions": emissions_status,
                "generation": generation_status,
                "generation_intensity": gen_intensity_status,
                "consumption_intensity": cons_intensity_status,
            },
        }

        for cat, row_idx in mix_rows:
            val, status = parse_numeric_cell(ws.cell(row=row_idx, column=col).value)
            result["mix"].append(
                {
                    "province": province,
                    "province_code": PROVINCE_CODE[province],
                    "year": year,
                    "generation_type": cat,
                    "generation_GWh": val,
                    "status": status,
                }
            )

    return result


def parse_eccc_workbook(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    log(f"Parsing ECCC workbook: {path}")
    wb = openpyxl.load_workbook(path, data_only=True)
    province_sheets = identify_province_sheets(wb)

    main_rows = []
    mix_rows = []
    for province, code in PROVINCES:
        sheet_name = province_sheets[province]
        ws = wb[sheet_name]
        log(f"  parsing sheet '{sheet_name}' for {province}")
        parsed = parse_province_sheet(ws, province, sheet_name)
        for year, vals in parsed["years"].items():
            emissions = vals["electricity_GHG_emissions_ktCO2e"]
            generation = vals["electricity_generation_GWh"]
            main_rows.append(
                {
                    "province": province,
                    "province_code": code,
                    "year": year,
                    "electricity_generation_GWh": generation,
                    "electricity_generation_TWh": generation / 1000.0 if pd.notna(generation) else np.nan,
                    "electricity_GHG_emissions_ktCO2e": emissions,
                    "generation_intensity_gCO2e_per_kWh": vals["generation_intensity_gCO2e_per_kWh"],
                    "consumption_intensity_gCO2e_per_kWh": vals["consumption_intensity_gCO2e_per_kWh"],
                    "is_preliminary": vals["is_preliminary"],
                    "source": SUMMARY_SOURCE,
                }
            )
        mix_rows.extend(parsed["mix"])

    main_df = pd.DataFrame(main_rows)
    mix_df = pd.DataFrame(mix_rows).drop(columns=["status"], errors="ignore") if mix_rows else pd.DataFrame(
        columns=["province", "province_code", "year", "generation_type", "generation_GWh"]
    )
    if not mix_df.empty:
        # keep a status column too, useful for diagnosing suppressed entries
        status_df = pd.DataFrame(mix_rows)[["province", "year", "generation_type", "status"]]
        mix_df = pd.DataFrame(mix_rows)[
            ["province", "province_code", "year", "generation_type", "generation_GWh", "status"]
        ]
    return main_df, mix_df


# --------------------------------------------------------------------------
# Statistics Canada parsing
# --------------------------------------------------------------------------


def parse_statcan_generation(csv_path: Path) -> pd.DataFrame:
    log(f"Parsing StatCan generation table: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)

    component_col = "Electric power, components"
    if component_col not in df.columns:
        fail(f"Expected column '{component_col}' not found in {csv_path}; columns are {list(df.columns)}")

    components = df[component_col].unique().tolist()
    target_component = "Total generation of electricity"
    if target_component not in components:
        fail(
            f"Could not find component '{target_component}' in StatCan table. "
            f"Available components: {components}"
        )

    sub = df[
        (df[component_col] == target_component)
        & (df["REF_DATE"].isin(TARGET_YEARS))
        & (df["GEO"].isin(PROVINCE_NAMES))
    ].copy()

    if sub.empty:
        fail("No matching StatCan rows found for target provinces/years")

    uom_values = sub["UOM"].unique().tolist()
    if len(uom_values) != 1 or uom_values[0] != "Megawatt hours":
        log(f"  WARNING: unexpected UOM values in StatCan generation data: {uom_values}")

    sub["province"] = sub["GEO"]
    sub["province_code"] = sub["province"].map(PROVINCE_CODE)
    sub["statcan_generation_GWh"] = sub["VALUE"] / 1000.0

    out = sub.rename(columns={"REF_DATE": "year"})[
        ["province", "province_code", "year", "statcan_generation_GWh", "STATUS"]
    ]
    out = out.sort_values(["province", "year"]).reset_index(drop=True)
    log(
        f"  StatCan dimension selected: '{component_col}' == '{target_component}', "
        f"UOM == 'Megawatt hours', GEO in the 10 provinces, REF_DATE in {TARGET_YEARS}."
    )
    return out


def try_parse_statcan_mix(csv_path: Path) -> pd.DataFrame | None:
    """Best-effort secondary cross-check; failures here are non-fatal."""
    try:
        log(f"Parsing StatCan generation-by-type table: {csv_path}")
        df = pd.read_csv(csv_path, low_memory=False)
        type_col = next((c for c in df.columns if "type of electricity generation" in c.lower()), None)
        if type_col is None:
            log("  WARNING: could not identify generation-type column; skipping mix cross-check.")
            return None
        df["REF_DATE"] = df["REF_DATE"].astype(str)
        df["year"] = df["REF_DATE"].str.slice(0, 4).astype(int)
        sub = df[(df["year"].isin(TARGET_YEARS)) & (df["GEO"].isin(PROVINCE_NAMES))].copy()
        if sub.empty:
            log("  WARNING: no rows matched target provinces/years in StatCan mix table.")
            return None
        agg = (
            sub.groupby(["GEO", "year", type_col], as_index=False)["VALUE"]
            .sum()
            .rename(columns={"GEO": "province", type_col: "generation_type", "VALUE": "statcan_generation_MWh"})
        )
        agg["province_code"] = agg["province"].map(PROVINCE_CODE)
        return agg
    except Exception as exc:  # noqa: BLE001 - best-effort secondary source
        log(f"  WARNING: StatCan generation-by-type parsing failed non-fatally: {exc}")
        return None


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def run_validation(main_df: pd.DataFrame, statcan_df: pd.DataFrame) -> pd.DataFrame:
    log("Running validation checks...")

    n_expected = len(PROVINCES) * len(TARGET_YEARS)
    if len(main_df) != n_expected:
        fail(f"Expected {n_expected} province-year rows, got {len(main_df)}")
    log(f"  [OK] {len(main_df)} province-year observations (10 provinces x {len(TARGET_YEARS)} years)")

    core_cols = [
        "electricity_generation_GWh",
        "electricity_GHG_emissions_ktCO2e",
        "generation_intensity_gCO2e_per_kWh",
        "consumption_intensity_gCO2e_per_kWh",
    ]
    n_missing = main_df[core_cols].isna().sum()
    if n_missing.sum() > 0:
        fail(f"Missing values found in core variables:\n{n_missing}")
    log("  [OK] No missing values in core variables")

    validation = main_df.copy()
    validation["calculated_generation_intensity_gCO2e_per_kWh"] = (
        validation["electricity_GHG_emissions_ktCO2e"] * 1000.0 / validation["electricity_generation_GWh"]
    )
    validation["intensity_abs_diff"] = (
        validation["calculated_generation_intensity_gCO2e_per_kWh"]
        - validation["generation_intensity_gCO2e_per_kWh"]
    )
    validation["intensity_pct_diff"] = (
        validation["intensity_abs_diff"] / validation["generation_intensity_gCO2e_per_kWh"] * 100.0
    )

    large_discrepancy = validation[validation["intensity_pct_diff"].abs() > 5.0]
    if not large_discrepancy.empty:
        log(
            "  WARNING: large discrepancy (>5%) between reported and recomputed "
            f"generation intensity for:\n{large_discrepancy[['province', 'year', 'intensity_pct_diff']]}"
        )
    else:
        log("  [OK] Recomputed generation intensity matches ECCC reported values (within 5%)")

    merged = validation.merge(
        statcan_df[["province", "year", "statcan_generation_GWh"]],
        on=["province", "year"],
        how="left",
    )
    merged["statcan_abs_diff_GWh"] = merged["electricity_generation_GWh"] - merged["statcan_generation_GWh"]
    merged["statcan_pct_diff"] = merged["statcan_abs_diff_GWh"] / merged["statcan_generation_GWh"] * 100.0

    if merged["statcan_generation_GWh"].isna().any():
        missing_rows = merged[merged["statcan_generation_GWh"].isna()][["province", "year"]]
        log(f"  WARNING: missing StatCan cross-check values for:\n{missing_rows}")

    material = merged[merged["statcan_pct_diff"].abs() > 10.0]
    if not material.empty:
        log(
            "  NOTE: ECCC vs StatCan generation differs by >10% for some rows "
            "(scopes/definitions may differ; ECCC value retained):\n"
            f"{material[['province', 'year', 'statcan_pct_diff']]}"
        )

    print("\n=== Validation summary (generation intensity sanity check) ===")
    print(
        validation[
            [
                "province",
                "year",
                "generation_intensity_gCO2e_per_kWh",
                "calculated_generation_intensity_gCO2e_per_kWh",
                "intensity_abs_diff",
                "intensity_pct_diff",
            ]
        ].to_string(index=False)
    )

    print("\n=== Validation summary (ECCC vs StatCan generation) ===")
    print(
        merged[
            [
                "province",
                "year",
                "electricity_generation_GWh",
                "statcan_generation_GWh",
                "statcan_abs_diff_GWh",
                "statcan_pct_diff",
            ]
        ].to_string(index=False)
    )

    out_cols = [
        "province",
        "province_code",
        "year",
        "electricity_generation_GWh",
        "statcan_generation_GWh",
        "statcan_abs_diff_GWh",
        "statcan_pct_diff",
        "generation_intensity_gCO2e_per_kWh",
        "calculated_generation_intensity_gCO2e_per_kWh",
        "intensity_abs_diff",
        "intensity_pct_diff",
    ]
    return merged[out_cols]


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def build_summary(main_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in main_df.groupby("year"):
        total_gen_gwh = g["electricity_generation_GWh"].sum()
        total_emissions = g["electricity_GHG_emissions_ktCO2e"].sum()
        weighted_intensity = total_emissions * 1000.0 / total_gen_gwh
        rows.append(
            {
                "year": year,
                "n_provinces": len(g),
                "total_generation_GWh": total_gen_gwh,
                "total_generation_TWh": total_gen_gwh / 1000.0,
                "total_electricity_GHG_emissions_ktCO2e": total_emissions,
                "generation_weighted_intensity_gCO2e_per_kWh": weighted_intensity,
            }
        )
    return pd.DataFrame(rows)


def write_metadata(
    out_path: Path,
    eccc_ts: datetime,
    statcan_ts: datetime,
    statcan_mix_ts: datetime | None,
) -> None:
    metadata = {
        "primary_source": {
            "organization": "Environment and Climate Change Canada (ECCC)",
            "dataset": "Canada's Official Greenhouse Gas Inventory - Annex 7, Electricity Intensity Tables",
            "listing_url": ECCC_LISTING_URL,
            "direct_download_url": ECCC_DOWNLOAD_URL,
            "source_file_name": ECCC_FILENAME,
            "download_timestamp_utc": eccc_ts.isoformat(),
        },
        "cross_check_sources": [
            {
                "organization": "Statistics Canada",
                "table_id": STATCAN_GENERATION_TABLE_ID,
                "table_name": "Electric power, electric utilities and industry, annual supply and disposition",
                "download_url": STATCAN_GENERATION_URL,
                "download_timestamp_utc": statcan_ts.isoformat(),
                "dimension_used": "Electric power, components == 'Total generation of electricity'",
            },
            {
                "organization": "Statistics Canada",
                "table_id": STATCAN_MIX_TABLE_ID,
                "table_name": "Electric power generation, monthly generation by type of electricity",
                "download_url": STATCAN_MIX_URL,
                "download_timestamp_utc": statcan_mix_ts.isoformat() if statcan_mix_ts else None,
                "note": "Optional secondary cross-check for generation mix; monthly values aggregated to annual.",
            },
        ],
        "target_provinces": [{"name": n, "code": c} for n, c in PROVINCES],
        "target_years": TARGET_YEARS,
        "units": {
            "electricity_generation_GWh": "gigawatt-hours",
            "electricity_generation_TWh": "terawatt-hours",
            "electricity_GHG_emissions_ktCO2e": "kilotonnes CO2 equivalent",
            "generation_intensity_gCO2e_per_kWh": "grams CO2 equivalent per kWh generated",
            "consumption_intensity_gCO2e_per_kWh": "grams CO2 equivalent per kWh consumed",
        },
        "preliminary_data_definition": (
            "2024 values are flagged 'a' (preliminary) in the ECCC workbook's year header "
            "(e.g. '2024a'). is_preliminary=True for any year carrying that footnote."
        ),
        "parsing_rules": [
            "Province identified from each worksheet's title text ('...for <Province>'), not from the 'Table A7-N' label.",
            "Year columns located dynamically by scanning the header row for 4-digit years, matching e.g. '2024a' to year 2024.",
            "Row labels matched by prefix after stripping footnote markers (e.g. 'Overall Totale,f,g' matches 'Overall Total').",
            "Section boundaries ('Greenhouse Gas Emissions', 'Electricity Generation', etc.) tracked to disambiguate repeated 'Overall Total' rows.",
            "Suppressed/non-numeric cells (e.g. 'x') converted to NaN, never to zero; a status flag is retained in the generation-mix file.",
        ],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path.write_text(json.dumps(metadata, indent=2))
    log(f"Wrote metadata: {out_path}")


README_TEMPLATE = """# Canadian Provincial Electricity Generation & Grid GHG Data (2022, 2024)

## Source data

- **Primary source (GHG emissions & official grid carbon intensities):**
  Environment and Climate Change Canada (ECCC), *Canada's Official Greenhouse
  Gas Inventory*, Annex 7 "Electricity Generation and GHG Emission Details"
  workbook (`{eccc_filename}`).
  - Listing: <{eccc_listing_url}>
  - Direct download (used by the script): <{eccc_download_url}>
- **Cross-check source (generation totals):** Statistics Canada Table
  {statcan_table_id}, "Electric power, electric utilities and industry, annual
  supply and disposition". Bulk CSV: <{statcan_url}>
  - Dimension selected: `Electric power, components == 'Total generation of
    electricity'`, `UOM == 'Megawatt hours'`, filtered to the 10 provinces and
    to 2022/2024.
- **Optional secondary cross-check (generation mix):** Statistics Canada Table
  {statcan_mix_table_id}, "Electric power generation, monthly generation by
  type of electricity". Bulk CSV: <{statcan_mix_url}> (monthly values summed
  to annual).

## How to rerun

From the project root (this directory):

```
python scripts/download_canada_electricity_data.py
```

This downloads the raw ECCC workbook and StatCan CSV bulk files into
`data/raw/`, parses them, validates the results, and writes the processed
CSV/JSON outputs into `data/processed/`. The script creates any missing
directories automatically and raises an error (rather than silently
producing incomplete output) if a required sheet, row, or year cannot be
found.

## Generation intensity vs. consumption intensity

- **Generation intensity** (`generation_intensity_gCO2e_per_kWh`) is the
  emissions intensity of electricity generated within the province and
  delivered to the grid. Use this for electricity-**generation** analyses.
- **Consumption intensity** (`consumption_intensity_gCO2e_per_kWh`) reflects
  the emissions intensity of electricity **consumed** in the province,
  accounting for interprovincial/international trade. Use this for
  location-based **consumption** analyses.
- These are official ECCC figures, taken directly from the workbook. They are
  conceptually different and are **not** interchangeable, and consumption
  intensity is never derived from generation intensity in this pipeline.

## Units

- `electricity_generation_GWh` / `electricity_generation_TWh`: gigawatt-hours / terawatt-hours
- `electricity_GHG_emissions_ktCO2e`: kilotonnes CO2 equivalent
- `generation_intensity_gCO2e_per_kWh`, `consumption_intensity_gCO2e_per_kWh`: grams CO2e per kWh

## Preliminary and suppressed data

- The ECCC year header marks 2024 as preliminary with an `a` suffix (e.g.
  `2024a`). This is captured in the `is_preliminary` column and does not
  affect the numeric value itself.
- Suppressed/confidential cells in the source workbook (shown as `x`) are
  converted to `NaN`, **never** to zero. The generation-mix output retains a
  `status` column (`reported` / `suppressed` / `missing`) so suppressed
  entries can be identified.

## Validation performed

1. Row-count check: exactly 10 provinces x {n_years} years = {n_expected}
   province-year rows in the main dataset.
2. Completeness check: no missing values in the four core variables
   (`electricity_generation_GWh`, `electricity_GHG_emissions_ktCO2e`,
   `generation_intensity_gCO2e_per_kWh`, `consumption_intensity_gCO2e_per_kWh`).
3. Internal consistency: `calculated_generation_intensity =
   electricity_GHG_emissions_ktCO2e * 1000 / electricity_generation_GWh` is
   compared against the ECCC-reported generation intensity; differences
   >5% are flagged as warnings for investigation.
4. External cross-check: ECCC generation totals are compared against
   Statistics Canada Table {statcan_table_id} ("Total generation of
   electricity"). Absolute and percentage differences are reported in
   `canada_provincial_electricity_validation_2022_2024.csv`. The ECCC value
   is retained in the main dataset regardless of the StatCan comparison
   outcome, since the two sources can differ in scope/definitions (e.g.
   NAICS 22111 coverage vs. utility/industry reporting boundaries).

## Output files

- `data/processed/canada_provincial_electricity_2022_2024.csv` - main dataset
- `data/processed/canada_provincial_electricity_validation_2022_2024.csv` - validation/cross-check results
- `data/processed/canada_provincial_generation_mix_2022_2024.csv` - generation by fuel/source type (long format)
- `data/processed/canada_provincial_electricity_summary_2022_2024.csv` - national (10-province) totals and generation-weighted intensity by year
- `data/processed/canada_provincial_electricity_metadata.json` - provenance/reproducibility metadata
"""


def write_readme(out_path: Path) -> None:
    text = README_TEMPLATE.format(
        eccc_filename=ECCC_FILENAME,
        eccc_listing_url=ECCC_LISTING_URL,
        eccc_download_url=ECCC_DOWNLOAD_URL,
        statcan_table_id=STATCAN_GENERATION_TABLE_ID,
        statcan_url=STATCAN_GENERATION_URL,
        statcan_mix_table_id=STATCAN_MIX_TABLE_ID,
        statcan_mix_url=STATCAN_MIX_URL,
        n_years=len(TARGET_YEARS),
        n_expected=len(PROVINCES) * len(TARGET_YEARS),
    )
    out_path.write_text(text)
    log(f"Wrote README: {out_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    eccc_path = ECCC_RAW_DIR / ECCC_FILENAME
    eccc_ts = download_file(ECCC_DOWNLOAD_URL, eccc_path)

    statcan_zip = STATCAN_RAW_DIR / STATCAN_GENERATION_ZIP
    statcan_ts = download_and_unzip(STATCAN_GENERATION_URL, statcan_zip, STATCAN_RAW_DIR)
    statcan_csv = STATCAN_RAW_DIR / STATCAN_GENERATION_CSV
    if not statcan_csv.exists():
        fail(f"Expected {statcan_csv} after unzip but it was not found")

    statcan_mix_ts = None
    statcan_mix_df = None
    try:
        statcan_mix_zip = STATCAN_RAW_DIR / STATCAN_MIX_ZIP
        statcan_mix_ts = download_and_unzip(STATCAN_MIX_URL, statcan_mix_zip, STATCAN_RAW_DIR)
        statcan_mix_csv = STATCAN_RAW_DIR / STATCAN_MIX_CSV
        if statcan_mix_csv.exists():
            statcan_mix_df = try_parse_statcan_mix(statcan_mix_csv)
    except Exception as exc:  # noqa: BLE001 - optional secondary source
        log(f"WARNING: optional StatCan generation-by-type download/parsing failed non-fatally: {exc}")

    main_df, mix_df = parse_eccc_workbook(eccc_path)
    statcan_gen_df = parse_statcan_generation(statcan_csv)

    validation_df = run_validation(main_df, statcan_gen_df)
    summary_df = build_summary(main_df)

    main_out = DATA_PROCESSED / "canada_provincial_electricity_2022_2024.csv"
    validation_out = DATA_PROCESSED / "canada_provincial_electricity_validation_2022_2024.csv"
    mix_out = DATA_PROCESSED / "canada_provincial_generation_mix_2022_2024.csv"
    summary_out = DATA_PROCESSED / "canada_provincial_electricity_summary_2022_2024.csv"
    metadata_out = DATA_PROCESSED / "canada_provincial_electricity_metadata.json"
    readme_out = PROJECT_ROOT / "README.md"

    main_df = main_df.sort_values(["province", "year"]).reset_index(drop=True)
    main_df.to_csv(main_out, index=False)
    validation_df.to_csv(validation_out, index=False)
    summary_df.to_csv(summary_out, index=False)
    if not mix_df.empty:
        mix_df = mix_df.sort_values(["province", "year", "generation_type"]).reset_index(drop=True)
        mix_df.to_csv(mix_out, index=False)
        log(f"Wrote generation mix: {mix_out} ({len(mix_df)} rows)")
    else:
        log("WARNING: generation-mix extraction produced no rows; file not written.")

    if statcan_mix_df is not None and not statcan_mix_df.empty:
        secondary_mix_out = DATA_PROCESSED / "canada_provincial_generation_mix_statcan_secondary_2022_2024.csv"
        statcan_mix_df.to_csv(secondary_mix_out, index=False)
        log(f"Wrote secondary StatCan generation-mix cross-check: {secondary_mix_out}")

    write_metadata(metadata_out, eccc_ts, statcan_ts, statcan_mix_ts)
    write_readme(readme_out)

    print("\n=== Files created ===")
    for p in [eccc_path, statcan_zip, statcan_csv, main_out, validation_out, mix_out, summary_out, metadata_out, readme_out]:
        if p.exists():
            print(f"  {p.relative_to(PROJECT_ROOT)}  ({p.stat().st_size:,} bytes)")

    print("\n=== Final provincial dataset (20 rows) ===")
    print(main_df.to_string(index=False))

    print("\n=== Summary by year ===")
    print(summary_df.to_string(index=False))

    log("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"\nFATAL: {exc}", file=sys.stderr)
        raise
