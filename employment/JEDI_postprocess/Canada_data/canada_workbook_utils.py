from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import openpyxl
from openpyxl.utils import get_column_letter


REPO_ROOT = Path(__file__).resolve().parents[3]
EMPLOYMENT_ROOT = Path(__file__).resolve().parents[2]
JEDI_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "jedi_us"
CANADA_DATA_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "Canada_data"
JEDI_CANADA_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "jedi_canada"


CANADA_PROVINCES: list[dict[str, str]] = [
    {"abbr": "AB", "name": "Alberta", "caps": "ALBERTA"},
    {"abbr": "BC", "name": "British Columbia", "caps": "BRITISH COLUMBIA"},
    {"abbr": "MB", "name": "Manitoba", "caps": "MANITOBA"},
    {"abbr": "NB", "name": "New Brunswick", "caps": "NEW BRUNSWICK"},
    {"abbr": "NL", "name": "Newfoundland and Labrador", "caps": "NEWFOUNDLAND AND LABRADOR"},
    {"abbr": "NS", "name": "Nova Scotia", "caps": "NOVA SCOTIA"},
    {"abbr": "ON", "name": "Ontario", "caps": "ONTARIO"},
    {"abbr": "PE", "name": "Prince Edward Island", "caps": "PRINCE EDWARD ISLAND"},
    {"abbr": "QC", "name": "Quebec", "caps": "QUEBEC"},
    {"abbr": "SK", "name": "Saskatchewan", "caps": "SASKATCHEWAN"},
]

US_EXAMPLE_STATES: dict[str, str] = {
    "NY": "New York",
    "WA": "Washington",
    "MN": "Minnesota",
}

ONWIND_REGION_PROXY_BY_ABBR: dict[str, str] = {
    "BC": "West",
    "AB": "Interior",
    "SK": "Interior",
    "MB": "Great Lakes",
    "ON": "Great Lakes",
    "QC": "Northeast",
    "NB": "Northeast",
    "NS": "Northeast",
    "PE": "Northeast",
    "NL": "Northeast",
}

ONWIND_DEFAULT_STATE_PROXY_BY_ABBR: dict[str, str] = {
    "BC": "Washington",
    "AB": "Colorado",
    "SK": "North Dakota",
    "MB": "Minnesota",
    "ON": "Michigan",
    "QC": "New York",
    "NB": "Maine",
    "NS": "Maine",
    "PE": "Maine",
    "NL": "Maine",
}

OFFWIND_PROXY_DEFAULTS_BY_ABBR: dict[str, dict[str, str]] = {
    "BC": {
        "analysis_area_proxy": "West Coast [Region]",
        "project_area_proxy": "West Coast [Region]",
        "orbit_region_proxy": "West Coast",
        "weather_proxy": "West Coast",
    },
    "ON": {
        "analysis_area_proxy": "Great Lakes [Region]",
        "project_area_proxy": "Great Lakes [Region]",
        "orbit_region_proxy": "Great Lakes",
        "weather_proxy": "Great Lakes",
    },
    "QC": {
        "analysis_area_proxy": "North Atlantic [Region]",
        "project_area_proxy": "North Atlantic [Region]",
        "orbit_region_proxy": "North Atlantic",
        "weather_proxy": "North Atlantic",
    },
    "NB": {
        "analysis_area_proxy": "North Atlantic [Region]",
        "project_area_proxy": "North Atlantic [Region]",
        "orbit_region_proxy": "North Atlantic",
        "weather_proxy": "North Atlantic",
    },
    "NS": {
        "analysis_area_proxy": "North Atlantic [Region]",
        "project_area_proxy": "North Atlantic [Region]",
        "orbit_region_proxy": "North Atlantic",
        "weather_proxy": "North Atlantic",
    },
    "PE": {
        "analysis_area_proxy": "North Atlantic [Region]",
        "project_area_proxy": "North Atlantic [Region]",
        "orbit_region_proxy": "North Atlantic",
        "weather_proxy": "North Atlantic",
    },
    "NL": {
        "analysis_area_proxy": "North Atlantic [Region]",
        "project_area_proxy": "North Atlantic [Region]",
        "orbit_region_proxy": "North Atlantic",
        "weather_proxy": "North Atlantic",
    },
}

STATE_TABLE_SHEET_CANDIDATES = ("DefaultData", "Default Data")


@dataclass(frozen=True)
class WorkbookSpec:
    filename: str
    family: str
    location_defined_names: tuple[str, ...]


WORKBOOK_SPECS: tuple[WorkbookSpec, ...] = (
    WorkbookSpec("jedi-pv-model.xlsm", "pv", ("Location",)),
    WorkbookSpec("jedi-ngas-model.xlsm", "standard", ("Location",)),
    WorkbookSpec("jedi-biopower-model.xlsm", "standard", ("Location",)),
    WorkbookSpec("jedi-coal-model.xlsm", "standard", ("Location",)),
    WorkbookSpec("jedi-chydro-model.xlsm", "standard", ("Location",)),
    WorkbookSpec("jedi-csp-trough-model.xlsm", "standard", ("Locations",)),
    WorkbookSpec("jedi-geothermal-model.xlsm", "standard", ("States", "Statelist")),
    # Transmission Line JEDI uses the same IMPLAN multiplier/household tables and a
    # state/province Location list as the other "standard" workbooks.  Province data
    # are supplied by the existing StatCan-based standard_* sheets in CA_*.xlsx.
    WorkbookSpec("jedi-transmission-line-model.xlsm", "standard", ("Location",)),
    WorkbookSpec("jedi-onwind-model/jedi-lbw-model.xlsm", "onwind", ()),
)


FAMILY_TEMPLATE_SHEETS: dict[str, tuple[str, str]] = {
    "standard": ("standard_multipliers", "standard_household_exp"),
    "pv": ("pv_multipliers", "pv_household_exp"),
    "onwind": ("onwind_multipliers", "onwind_household_exp"),
}


RANGE_REF_RE = re.compile(
    r"(?P<sheet>'[^']+'|[A-Za-z0-9 ]+)!"
    r"(?P<start_abs_col>\$?)(?P<start_col>[A-Z]+)"
    r"(?P<start_abs_row>\$?)(?P<start_row>\d+):"
    r"(?P<end_abs_col>\$?)(?P<end_col>[A-Z]+)"
    r"(?P<end_abs_row>\$?)(?P<end_row>\d+)"
)


def load_workbook(path: Path, *, read_only: bool = False):
    return openpyxl.load_workbook(path, keep_vba=True, data_only=False, read_only=read_only)


def col_to_int(col: str) -> int:
    return openpyxl.utils.column_index_from_string(col)


def iter_formula_cells(workbook) -> Iterable[tuple[str, str, str]]:
    for sheet_name in workbook.sheetnames:
        ws = workbook[sheet_name]
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    yield sheet_name, cell.coordinate, cell.value


def normalize_label(text: object) -> str:
    if text is None:
        return ""
    return str(text).strip().replace("\n", " ")


def make_multiplier_row_entries(ws) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    current_section = ""
    for row in range(1, ws.max_row + 1):
        label = normalize_label(ws.cell(row, 3).value)
        if not label:
            continue
        if "Multipliers" in label:
            current_section = label
            continue
        if not current_section:
            continue
        value = ws.cell(row, 4).value
        if not isinstance(value, (int, float)):
            continue
        if label in {
            "Warning",
            "Year of Data",
            "This Worksheet contains Data and Formulas that are an integral part of the JEDI model.",
            "Although the data and formulas are available for review they must not be changed.",
            "To view the data and formulas simply scroll over to the adjacent columns to the right.",
            "Any changes to the data or formulas will impact the analysis and may invalidate the model results.",
        }:
            continue
        row_key = f"{current_section} :: {label}" if current_section else label
        entries.append({"row_key": row_key, "sheet_row": row, "example_value": value})
    return entries


def make_household_row_entries(ws, *, label_col: int = 3, value_col: int = 4) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    for row in range(1, ws.max_row + 1):
        label = normalize_label(ws.cell(row, label_col).value)
        value = ws.cell(row, value_col).value
        if not label or not isinstance(value, (int, float)):
            continue
        if label in {
            "Warning",
            "This Worksheet contains Data and Formulas that are an integral part of the JEDI model.",
            "Although the data and formulas are available for review they must not be changed.",
            "To view the data and formulas simply scroll over to the adjacent columns to the right.",
            "Any changes to the data or formulas will impact the analysis and may invalidate the model results.",
            "Jobs Per Million Dollars Change in Final Demand",
            "Year of Data",
        }:
            continue
        entries.append({"row_key": label, "sheet_row": row, "example_value": value})
    return entries


def extract_family_row_specs() -> dict[str, dict[str, list[dict[str, object]]]]:
    standard_path = JEDI_DIR / "jedi-ngas-model.xlsm"
    pv_path = JEDI_DIR / "jedi-pv-model.xlsm"
    onwind_path = JEDI_DIR / "jedi-onwind-model" / "jedi-lbw-model.xlsm"
    standard_wb = load_workbook(standard_path, read_only=True)
    pv_wb = load_workbook(pv_path, read_only=True)
    onwind_wb = load_workbook(onwind_path, read_only=True)
    return {
        "standard": {
            "standard_multipliers": make_multiplier_row_entries(standard_wb["Multipliers"]),
            "standard_household_exp": make_household_row_entries(standard_wb["Household Exp"]),
        },
        "pv": {
            "pv_multipliers": make_multiplier_row_entries(pv_wb["Multipliers"]),
            "pv_household_exp": make_household_row_entries(pv_wb["Household Exp"]),
        },
        "onwind": {
            "onwind_multipliers": make_multiplier_row_entries(onwind_wb["Multipliers"]),
            # jedi-lbw-model.xlsm's Household Exp sheet is shifted one column left of the
            # standard/pv workbooks' (label in B, states from C) rather than (label in C,
            # states from D), even though the row layout and state header row are otherwise
            # identical.
            "onwind_household_exp": make_household_row_entries(
                onwind_wb["Household Exp"], label_col=2, value_col=3
            ),
        },
    }


def find_state_column(ws, header_row: int, state_name: str) -> int:
    target = normalize_label(state_name)
    for col in range(1, ws.max_column + 1):
        if normalize_label(ws.cell(header_row, col).value) == target:
            return col
    raise KeyError(f"State/province '{state_name}' not found on {ws.title} row {header_row}")


def get_state_table_sheet_name(workbook) -> str | None:
    for name in STATE_TABLE_SHEET_CANDIDATES:
        if name in workbook.sheetnames:
            return name
    return None


def find_template_output_column(values: list[object]) -> int:
    last_non_empty = 0
    for idx, value in enumerate(values, start=1):
        if value not in (None, ""):
            last_non_empty = idx
    return last_non_empty + 1


def compute_extended_column(col: str, delta: int) -> str:
    return get_column_letter(col_to_int(col) + delta)


def apply_formula_replacements(workbook, replacements: dict[str, str]) -> None:
    if not replacements:
        return
    for sheet_name in workbook.sheetnames:
        ws = workbook[sheet_name]
        for row in ws.iter_rows():
            for cell in row:
                value = cell.value
                if not isinstance(value, str) or not value.startswith("="):
                    continue
                new_value = value
                for old, new in replacements.items():
                    if old in new_value:
                        new_value = new_value.replace(old, new)
                if new_value != value:
                    cell.value = new_value


def parse_range_bounds(ref: str) -> tuple[str, int, int, int]:
    match = RANGE_REF_RE.fullmatch(ref)
    if not match:
        raise ValueError(f"Unsupported range reference: {ref}")
    sheet = match.group("sheet").strip("'")
    return (
        sheet,
        col_to_int(match.group("start_col")),
        int(match.group("start_row")),
        col_to_int(match.group("end_col")),
        int(match.group("end_row")),
    )


def build_range_ref(
    sheet: str,
    start_col: int,
    start_row: int,
    end_col: int,
    end_row: int,
) -> str:
    return f"'{sheet}'!${get_column_letter(start_col)}${start_row}:${get_column_letter(end_col)}${end_row}"


def collect_formula_ranges(workbook, target_sheet: str) -> dict[str, tuple[int, int, int, int]]:
    ranges: dict[str, tuple[int, int, int, int]] = {}
    for _sheet_name, _coord, formula in iter_formula_cells(workbook):
        for match in RANGE_REF_RE.finditer(formula):
            sheet_name = match.group("sheet").strip("'")
            if sheet_name != target_sheet:
                continue
            full = match.group(0)
            ranges[full] = (
                col_to_int(match.group("start_col")),
                int(match.group("start_row")),
                col_to_int(match.group("end_col")),
                int(match.group("end_row")),
            )
    return ranges


def is_state_header_row(ws, start_col: int, end_col: int, row: int) -> bool:
    values = [normalize_label(ws.cell(row, col).value) for col in range(start_col, end_col + 1)]
    return "Alabama" in values and "United States" in values


def dedupe_dicts(rows: Iterable[dict[str, object]], key_field: str) -> list[dict[str, object]]:
    seen: set[object] = set()
    ordered: list[dict[str, object]] = []
    for row in rows:
        key = row[key_field]
        if key in seen:
            continue
        seen.add(key)
        ordered.append(row)
    return ordered
