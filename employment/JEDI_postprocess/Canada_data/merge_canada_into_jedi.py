from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill

from canada_workbook_utils import (
    CANADA_DATA_DIR,
    JEDI_CANADA_DIR,
    JEDI_DIR,
    WORKBOOK_SPECS,
    WorkbookSpec,
    apply_formula_replacements,
    build_range_ref,
    collect_formula_ranges,
    extract_family_row_specs,
    find_state_column,
    get_state_table_sheet_name,
    is_state_header_row,
    load_workbook,
    normalize_label,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read enabled CA_*.xlsx province templates and merge them into Canada-enhanced "
            "copies of the US JEDI workbooks."
        )
    )
    parser.add_argument("--templates-dir", type=Path, default=CANADA_DATA_DIR)
    parser.add_argument("--source-jedi-dir", type=Path, default=JEDI_DIR)
    parser.add_argument("--output-jedi-dir", type=Path, default=JEDI_CANADA_DIR)
    parser.add_argument(
        "--lookup-output",
        type=Path,
        default=CANADA_DATA_DIR / "canada_state_lookup.xlsx",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=CANADA_DATA_DIR / "merge_report.csv",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Merge CA_*.xlsx templates even when meta.enabled is false.",
    )
    return parser


def read_meta_sheet(path: Path) -> dict[str, str]:
    df = pd.read_excel(path, sheet_name="meta")
    if list(df.columns[:2]) != ["field", "value"]:
        raise ValueError(f"{path.name} meta sheet must start with columns ['field', 'value']")
    meta: dict[str, str] = {}
    for _, row in df.iterrows():
        field = str(row["field"]).strip()
        value = "" if pd.isna(row["value"]) else str(row["value"]).strip()
        meta[field] = value
    return meta


def read_template_table(path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    required = ["row_key", "value", "sheet_row"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} sheet {sheet_name} is missing columns: {missing}")
    return df[required].copy()


def read_single_row_sheet(path: Path, sheet_name: str, required: list[str]) -> dict[str, str]:
    df = pd.read_excel(path, sheet_name=sheet_name)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path.name} sheet {sheet_name} is missing columns: {missing}")
    if df.empty:
        raise ValueError(f"{path.name} sheet {sheet_name} must contain one populated row")
    row = df.iloc[0].to_dict()
    output: dict[str, str] = {}
    for col in required:
        value = row.get(col, "")
        output[col] = "" if pd.isna(value) else str(value).strip()
    return output


def load_template_bundle(
    templates_dir: Path,
    *,
    include_disabled: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    family_rows = extract_family_row_specs()
    expected_row_keys = {
        sheet_name: {str(row["row_key"]) for row in rows}
        for family_name, family in family_rows.items()
        if family_name in {"standard", "pv", "onwind"}
        for sheet_name, rows in family.items()
    }

    active_templates: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    seen_names: set[str] = set()
    seen_abbrs: set[str] = set()

    for path in sorted(templates_dir.glob("CA_*.xlsx")):
        meta = read_meta_sheet(path)
        enabled = meta.get("enabled", "").strip().lower() == "true"
        province_name = meta.get("province_name", "")
        province_abbr = meta.get("province_abbr", "")
        if not enabled and not include_disabled:
            report_rows.append(
                {
                    "province_abbr": province_abbr,
                    "province_name": province_name,
                    "workbook": "",
                    "status": "skipped_disabled_template",
                    "detail": path.name,
                }
            )
            continue

        if province_name in seen_names:
            raise ValueError(f"Duplicate province_name across enabled templates: {province_name}")
        if province_abbr in seen_abbrs:
            raise ValueError(f"Duplicate province_abbr across enabled templates: {province_abbr}")

        validated = {
            "path": path,
            "province_name": province_name,
            "province_abbr": province_abbr,
            "state_caps": meta.get("state_caps", ""),
            "jedi_display_name": meta.get("jedi_display_name", province_name),
            "country": meta.get("country", "Canada"),
            "tables": {},
        }
        if not validated["province_name"] or not validated["province_abbr"] or not validated["state_caps"]:
            raise ValueError(f"{path.name} meta sheet must define province_name/province_abbr/state_caps")

        validated["onwind_proxy"] = read_single_row_sheet(
            path,
            "onwind_state_defaults",
            [
                "province_abbr",
                "province_name",
                "jedi_display_name",
                "country",
                "region_proxy",
                "default_state_proxy",
                "notes",
            ],
        )
        validated["offwind_proxy"] = read_single_row_sheet(
            path,
            "offwind_region_proxy",
            [
                "province_abbr",
                "province_name",
                "jedi_display_name",
                "country",
                "analysis_area_proxy",
                "project_area_proxy",
                "orbit_region_proxy",
                "weather_proxy",
                "notes",
            ],
        )
        if not validated["onwind_proxy"]["region_proxy"] or not validated["onwind_proxy"]["default_state_proxy"]:
            raise ValueError(f"{path.name} sheet onwind_state_defaults must define region_proxy/default_state_proxy")

        wage_df = pd.read_excel(path, sheet_name="transmission_wages")
        wage_required = {
            "jedi_wage_role",
            "hourly_wage_cad_2022",
            "hourly_wage_usd_2022",
            "province_index_to_canada_noc",
            "data_basis",
            "source_table",
            "source_year",
        }
        wage_missing = sorted(wage_required - set(wage_df.columns))
        if wage_missing:
            raise ValueError(
                f"{path.name} sheet transmission_wages is missing columns: {wage_missing}"
            )
        expected_wage_roles = {
            "install_and_repair",
            "substation",
            "civil_construction",
        }
        if set(wage_df["jedi_wage_role"].astype(str)) != expected_wage_roles:
            raise ValueError(f"{path.name} sheet transmission_wages has incomplete roles")
        validated["transmission_wages"] = {
            str(row["jedi_wage_role"]): row.to_dict()
            for _, row in wage_df.iterrows()
        }

        wage_index_df = pd.read_excel(path, sheet_name="provincial_wage_index")
        wage_index_required = {
            "province",
            "province_name",
            "province_caps",
            "hourly_wage_cad_2022",
            "canada_hourly_wage_cad_2022",
            "province_index_to_canada",
            "source_table",
            "source_year",
        }
        wage_index_missing = sorted(wage_index_required - set(wage_index_df.columns))
        if wage_index_missing or len(wage_index_df) != 1:
            raise ValueError(
                f"{path.name} sheet provincial_wage_index must contain one complete row; "
                f"missing={wage_index_missing}"
            )
        validated["provincial_wage_index"] = wage_index_df.iloc[0].to_dict()

        for sheet_name, row_keys in expected_row_keys.items():
            df = read_template_table(path, sheet_name)
            actual_keys = set(df["row_key"].astype(str))
            if actual_keys != row_keys:
                missing = sorted(row_keys - actual_keys)
                extra = sorted(actual_keys - row_keys)
                raise ValueError(
                    f"{path.name} sheet {sheet_name} row_key mismatch. missing={missing[:5]} extra={extra[:5]}"
                )
            if df["value"].isna().any():
                bad_rows = df.loc[df["value"].isna(), "row_key"].astype(str).head(5).tolist()
                raise ValueError(f"{path.name} sheet {sheet_name} has blank values for rows: {bad_rows}")
            validated["tables"][sheet_name] = {
                str(row["row_key"]): {
                    "sheet_row": int(row["sheet_row"]),
                    "value": float(row["value"]),
                }
                for _, row in df.iterrows()
            }

        seen_names.add(province_name)
        seen_abbrs.add(province_abbr)
        active_templates.append(validated)

    return active_templates, report_rows


def extend_formula_ranges(workbook, sheet_name: str, delta: int) -> dict[str, str]:
    replacements: dict[str, str] = {}
    for ref, (start_col, start_row, end_col, end_row) in collect_formula_ranges(workbook, sheet_name).items():
        new_ref = build_range_ref(sheet_name, start_col, start_row, end_col + delta, end_row)
        replacements[ref] = new_ref
    return replacements


def _force_exact_hlookup(formula: str, sheet_tokens: tuple[str, ...]) -> str:
    """Add FALSE to targeted three-argument HLOOKUP calls.

    Canada columns are appended after the alphabetically sorted US columns.  Approximate
    HLOOKUP therefore cannot safely find a province even when an exact province header exists.
    """
    output = formula
    search_from = 0
    while True:
        start = output.find("HLOOKUP(", search_from)
        if start < 0:
            return output
        arg_start = start + len("HLOOKUP(")
        depth = 1
        commas: list[int] = []
        pos = arg_start
        while pos < len(output) and depth:
            char = output[pos]
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "," and depth == 1:
                commas.append(pos)
            pos += 1
        if depth:
            return output
        call_end = pos - 1
        call_text = output[start : call_end + 1]
        if len(commas) == 2 and any(token in call_text for token in sheet_tokens):
            output = output[:call_end] + ",FALSE" + output[call_end:]
            search_from = call_end + len(",FALSE)")
        else:
            search_from = call_end + 1


def force_exact_hlookups(workbook, sheet_tokens: tuple[str, ...]) -> None:
    for ws in workbook.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    cell.value = _force_exact_hlookup(cell.value, sheet_tokens)


def configure_transmission_canada_inputs(
    workbook,
    province_templates: list[dict[str, object]],
) -> dict[str, str]:
    """Finish the Canada-specific inputs used only by Transmission Line JEDI.

    Economic multipliers and wages are 2022 StatCan values.  Published province/NOC wages
    are used directly; suppressed cells use a Canada-only national-NOC/provincial-wage-index
    fallback prepared in Canada_data_patch.  CAD wages are converted to USD at the same
    1.30 CAD/USD assumption used by the Canada multiplier preparation.
    """
    formula_replacements = extend_formula_ranges(
        workbook, "Wage Data", len(province_templates)
    )
    wages = workbook["Wage Data"]
    source_col = find_state_column(wages, 4, "United States")
    last_used_col = max(
        col
        for col in range(1, wages.max_column + 1)
        if normalize_label(wages.cell(4, col).value)
    )
    role_rows = {
        "install_and_repair": (5, 7),
        "substation": (13, 15),
        "civil_construction": (21, 23),
    }
    for offset, template in enumerate(province_templates, start=1):
        target_col = last_used_col + offset
        for row in range(1, wages.max_row + 1):
            wages.cell(row, target_col).value = wages.cell(row, source_col).value
        province_name = str(template["jedi_display_name"])
        for header_row in (4, 12, 20):
            wages.cell(header_row, target_col).value = province_name
        for role, (wage_row, index_row) in role_rows.items():
            record = template["transmission_wages"][role]
            wages.cell(wage_row, target_col).value = float(
                record["hourly_wage_usd_2022"]
            )
            wages.cell(index_row, target_col).value = float(
                record["province_index_to_canada_noc"]
            )

    multipliers = workbook["Multipliers"]
    household = workbook["Household Exp"]
    multipliers["D2"] = (
        '=IF(COUNTIF($BF$4:$BO$4,Calculations!$E$1)>0,2022,2014)'
    )
    household["D2"] = "='Multipliers'!D2"
    multipliers["C207"] = (
        '=IF(COUNTIF($BF$4:$BO$4,Calculations!$E$1)>0,'
        '"Source: Statistics Canada tables 36-10-0595-01 and 36-10-0478-01, '
        '2022 provincial data.",CONCATENATE("Source:  IMPLAN™, using ",D2,'
        '" state data."))'
    )
    household["C20"] = (
        '=IF(COUNTIF($BF$3:$BO$3,Calculations!$E$1)>0,'
        '"Source: Statistics Canada table 36-10-0478-01, 2022 provincial household '
        'expenditure shares.",CONCATENATE("Source:  All values are averages for all '
        'income classes and are derived from IMPLAN™ using ",D2," state data."))'
    )
    wages["D26"] = (
        "Source for Canadian columns: Statistics Canada table 14-10-0444-01, "
        "2022 quarterly average offered hourly wages by province and NOC. "
        "Suppressed province/NOC cells use the Canada NOC wage scaled by the "
        "province/all-occupations wage index; converted at 1.30 CAD/USD."
    )
    wages["D27"] = "https://doi.org/10.25318/1410044401-eng"
    return formula_replacements


def _set_scaled_numeric_wage(ws, coordinate: str, factor_ref: str) -> None:
    value = ws[coordinate].value
    if isinstance(value, (int, float)):
        expression = f"{value:.15g}"
    elif isinstance(value, str) and value.startswith("="):
        expression = f"({value[1:]})"
    else:
        raise ValueError(f"Expected numeric wage in {ws.title}!{coordinate}, got {value!r}")
    ws[coordinate] = f"={expression}*{factor_ref}"


def add_canada_wage_index_sheet(
    workbook,
    spec: WorkbookSpec,
    province_templates: list[dict[str, object]],
) -> None:
    """Add a visible StatCan province wage index and connect it to wage-driven models."""
    sheet_name = "Canada Wage Index"
    if sheet_name in workbook.sheetnames:
        del workbook[sheet_name]
    ws = workbook.create_sheet(sheet_name)

    if spec.family == "onwind":
        location_formula = "='STEP 1 - Project Information'!$C$6"
    elif spec.filename == "jedi-geothermal-model.xlsm":
        location_formula = "='ProjectData'!$B$13"
    else:
        location_formula = "='Calculations'!$E$1"

    ws["A1"] = "Canadian Provincial Wage Adjustment (Statistics Canada, 2022)"
    ws["A3"] = "Selected location"
    ws["B3"] = location_formula
    ws["A4"] = "Canadian province selected"
    ws["B4"] = (
        "=OR(COUNTIF($A$8:$A$17,B3)>0,COUNTIF($B$8:$B$17,B3)>0,"
        "COUNTIF($C$8:$C$17,B3)>0)"
    )
    ws["A5"] = "Provincial wage factor"
    ws["B5"] = (
        "=IFERROR(VLOOKUP(B3,$A$8:$G$17,4,FALSE),"
        "IFERROR(VLOOKUP(B3,$B$8:$G$17,3,FALSE),"
        "IFERROR(VLOOKUP(B3,$C$8:$G$17,2,FALSE),1)))"
    )
    ws["A6"] = (
        "The factor is the province's all-occupations offered hourly wage divided by "
        "the Canada value. It changes provincial wage differentiation only; each JEDI "
        "model retains its technology/occupation-specific base wage and dollar year."
    )
    headers = [
        "Province name",
        "Province caps",
        "Abbr",
        "Province / Canada wage index",
        "Province wage (CAD/hour)",
        "Canada wage (CAD/hour)",
        "Source",
    ]
    for col, label in enumerate(headers, start=1):
        cell = ws.cell(7, col, label)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
    for row, template in enumerate(province_templates, start=8):
        data = template["provincial_wage_index"]
        values = [
            data["province_name"],
            data["province_caps"],
            data["province"],
            float(data["province_index_to_canada"]),
            float(data["hourly_wage_cad_2022"]),
            float(data["canada_hourly_wage_cad_2022"]),
            f"{data['source_table']} ({int(data['source_year'])}); https://doi.org/10.25318/1410044401-eng",
        ]
        for col, value in enumerate(values, start=1):
            ws.cell(row, col, value)
    ws.freeze_panes = "A8"
    ws.auto_filter.ref = "A7:G17"
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 36
    ws.column_dimensions["C"].width = 10
    ws.column_dimensions["D"].width = 28
    ws.column_dimensions["E"].width = 27
    ws.column_dimensions["F"].width = 26
    ws.column_dimensions["G"].width = 58
    ws["A1"].font = Font(bold=True, size=14, color="1F4E78")
    ws.merge_cells("A1:G1")
    ws.merge_cells("A6:G6")
    ws["A6"].alignment = openpyxl.styles.Alignment(wrap_text=True)
    ws.row_dimensions[6].height = 42
    for row in range(8, 18):
        ws.cell(row, 4).number_format = "0.000"
        ws.cell(row, 5).number_format = '"CAD "$0.00'
        ws.cell(row, 6).number_format = '"CAD "$0.00'
        ws.cell(row, 7).alignment = openpyxl.styles.Alignment(wrap_text=True)
        ws.row_dimensions[row].height = 30

    flag_ref = "'Canada Wage Index'!$B$4"
    factor_ref = "'Canada Wage Index'!$B$5"
    filename = spec.filename
    if filename == "jedi-biopower-model.xlsm":
        data = workbook["DefaultData"]
        _set_scaled_numeric_wage(data, "E96", factor_ref)
        for coordinate in ("E98", "E99", "E100", "E101", "E102"):
            formula = str(data[coordinate].value)
            base = formula.lstrip("=").split("*", 1)[0]
            data[coordinate] = (
                f"={base}*IF({flag_ref},{factor_ref},'Multipliers'!D233)"
            )
    elif filename == "jedi-ngas-model.xlsm":
        _set_scaled_numeric_wage(workbook["DefaultData"], "E93", factor_ref)
    elif filename == "jedi-coal-model.xlsm":
        _set_scaled_numeric_wage(workbook["DefaultData"], "E89", factor_ref)
    elif filename == "jedi-chydro-model.xlsm":
        data = workbook["DefaultData"]
        for coordinate in ("D94", "D95", "D96", "D97", "D98", "D99"):
            formula = str(data[coordinate].value)
            base = formula.lstrip("=").split("*", 1)[0]
            data[coordinate] = f"={base}*IF({flag_ref},{factor_ref},AK$95)"
    elif filename == "jedi-pv-model.xlsm":
        calculations = workbook["Calculations"]
        us_formula = str(calculations["E27"].value).lstrip("=")
        calculations["E27"] = (
            f"=IF({flag_ref},21.39*{factor_ref},{us_formula})"
        )
    elif spec.family == "onwind":
        data = workbook["DefaultData"]
        for coordinate in ("E110", "E111", "E112", "E113"):
            _set_scaled_numeric_wage(data, coordinate, factor_ref)
        for coordinate in ("E115", "E116", "E117"):
            formula = str(data[coordinate].value)
            base = formula.lstrip("=").split("*", 1)[0]
            data[coordinate] = f"={base}*IF({flag_ref},{factor_ref},R7)"
    elif filename == "jedi-geothermal-model.xlsm":
        rates = workbook["Rates & Misc"]
        hourly_wage_cells = [
            "C20",
            "C21",
            "C24",
            "C25",
            "C26",
            "C27",
            "C28",
            "C29",
            "G20",
            "G21",
            "G25",
            "G28",
            "G29",
            "G30",
            "G32",
            "G33",
            "G34",
            "G35",
            "G38",
            "G39",
            "G40",
            "G41",
            "G42",
            "C37",
            "D37",
            "C38",
            "D38",
            "C39",
            "D39",
            "C40",
            "D40",
            "C41",
            "D41",
            "C42",
            "D42",
            "C43",
            "D43",
            "C50",
            "C60",
            "C61",
            "C62",
        ]
        for coordinate in hourly_wage_cells:
            _set_scaled_numeric_wage(rates, coordinate, factor_ref)


def inject_location_list(workbook, spec: WorkbookSpec, province_names: list[str]) -> None:
    for defined_name in spec.location_defined_names:
        dn = workbook.defined_names.get(defined_name)
        if dn is None:
            continue
        ref = dn.attr_text
        sheet_name, start_col, start_row, end_col, end_row = (
            ref.split("!")[0].strip("'"),
            None,
            None,
            None,
            None,
        )
        ws = workbook[sheet_name]
        cells = ref.split("!")[1]
        start_cell, end_cell = cells.split(":")
        start_col = openpyxl.utils.column_index_from_string(start_cell.split("$")[1])
        start_row = int(start_cell.split("$")[2])
        end_col = openpyxl.utils.column_index_from_string(end_cell.split("$")[1])
        end_row = int(end_cell.split("$")[2])
        if start_col != end_col:
            raise ValueError(f"{spec.filename} defined name {defined_name} is not a single-column range: {ref}")

        write_row = start_row
        while write_row <= end_row and normalize_label(ws.cell(write_row, start_col).value):
            write_row += 1
        for province_name in province_names:
            ws.cell(write_row, start_col).value = province_name
            write_row += 1
        if write_row - 1 > end_row:
            new_ref = (
                f"'{sheet_name}'!${get_column_letter(start_col)}${start_row}:"
                f"${get_column_letter(end_col)}${write_row - 1}"
            )
            dn.attr_text = new_ref


def inject_sheet_columns(
    workbook,
    sheet_name: str,
    header_row: int,
    source_header: str,
    province_templates: list[dict[str, object]],
    template_sheet_name: str,
) -> None:
    ws = workbook[sheet_name]
    source_col = find_state_column(ws, header_row, source_header)
    last_used_col = source_col
    for col in range(source_col, ws.max_column + 1):
        if normalize_label(ws.cell(header_row, col).value):
            last_used_col = col
    for offset, template in enumerate(province_templates, start=1):
        target_col = last_used_col + offset
        province_name = str(template["jedi_display_name"])
        for row in range(1, ws.max_row + 1):
            ws.cell(row, target_col).value = ws.cell(row, source_col).value
        ws.cell(header_row, target_col).value = province_name
        row_map = template["tables"][template_sheet_name]
        for row_entry in row_map.values():
            ws.cell(int(row_entry["sheet_row"]), target_col).value = float(row_entry["value"])


def inject_defaultdata_state_tables(
    workbook,
    province_templates: list[dict[str, object]],
) -> dict[str, str]:
    sheet_name = get_state_table_sheet_name(workbook)
    if sheet_name is None:
        return {}
    ws = workbook[sheet_name]
    range_map = collect_formula_ranges(workbook, sheet_name)
    target_ranges: dict[tuple[int, int], tuple[str, int, int, int, int]] = {}
    for ref, (start_col, start_row, end_col, end_row) in range_map.items():
        if is_state_header_row(ws, start_col, end_col, start_row):
            key = (start_col, start_row)
            current = target_ranges.get(key)
            if current is None or end_row > current[4]:
                target_ranges[key] = (ref, start_col, start_row, end_col, end_row)

    replacements = extend_formula_ranges(workbook, sheet_name, len(province_templates))
    for (_start_col, _start_row), (_ref, start_col, start_row, end_col, end_row) in target_ranges.items():
        for offset, template in enumerate(province_templates, start=1):
            source_col = find_state_column(ws, start_row, "United States")
            target_col = end_col + offset
            for row in range(start_row + 1, end_row + 1):
                ws.cell(row, target_col).value = ws.cell(row, source_col).value
            ws.cell(start_row, target_col).value = str(template["jedi_display_name"])
    return replacements


def overwrite_proxy_state_column(
    workbook,
    sheet_name: str,
    header_row: int,
    proxy_state_header: str,
    row_map: dict[str, dict[str, object]],
) -> None:
    """Overwrite one existing state column's data rows in place with `row_map`'s values,
    leaving the column's header label and every other column untouched.

    Used for onwind instead of inject_sheet_columns's append-a-new-column approach: the
    onshore-wind workbook's Location cell keeps pointing at the proxy US state (see
    build_onwind_province_workbooks), so the data a real province needs must live under
    that pre-existing, alphabetically-sorted column -- not a new one -- to avoid the
    approximate-match/range-extension hazards a newly appended, out-of-order province
    column would hit throughout the rest of the workbook.
    """
    ws = workbook[sheet_name]
    col = find_state_column(ws, header_row, proxy_state_header)
    for entry in row_map.values():
        ws.cell(int(entry["sheet_row"]), col).value = float(entry["value"])


def build_onwind_province_workbooks(
    source_path: Path,
    output_dir: Path,
    spec: WorkbookSpec,
    province_templates: list[dict[str, object]],
) -> list[Path]:
    """Write one onshore-wind workbook per enabled province instead of one shared
    workbook with an appended column per province.

    Each province's copy keeps Location resolving to its own onwind_default_state_proxy
    US state exactly as before (case_construction_jedi.py is unchanged), but that proxy
    state's own Multipliers/Household Exp column is overwritten in place with the
    province's real StatCan-derived onwind_multipliers/onwind_household_exp values.
    Wind-resource region and LandBOSSE cost defaults (DefaultData, keyed by the same
    proxy state) are left untouched, so they stay proxy-based as intended.

    One file per province also avoids a real collision: NB, NS, PE and NL all proxy to
    Maine, so a single shared workbook could only hold one province's override under
    Maine's column at a time.
    """
    output_paths: list[Path] = []
    for template in province_templates:
        abbr = str(template["province_abbr"])
        output_path = output_dir / f"{source_path.stem}__{abbr}{source_path.suffix}"
        shutil.copy2(source_path, output_path)
        wb = load_workbook(output_path, read_only=False)
        proxy_state = str(template["onwind_proxy"]["default_state_proxy"])
        overwrite_proxy_state_column(
            wb, "Multipliers", header_row=4, proxy_state_header=proxy_state,
            row_map=template["tables"]["onwind_multipliers"],
        )
        overwrite_proxy_state_column(
            wb, "Household Exp", header_row=3, proxy_state_header=proxy_state,
            row_map=template["tables"]["onwind_household_exp"],
        )
        add_canada_wage_index_sheet(wb, spec, [template])
        meta = wb.create_sheet("province_override_note")
        meta["A1"] = (
            f"This workbook's Multipliers/Household Exp column labeled "
            f"'{proxy_state}' has been overwritten in place with "
            f"{template['jedi_display_name']}'s own 2022 Statistics Canada "
            "multiplier/household-expenditure data (Location stays set to "
            f"'{proxy_state}' so the workbook's existing lookups keep resolving "
            "correctly -- the label is now misleading, not the location choice). "
            "Wind-resource region and cost defaults (DefaultData) are still "
            f"{proxy_state}'s own, unmodified, proxy data."
        )
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            try:
                ws.legacy_drawing = None
            except Exception:  # noqa: BLE001
                pass
        wb.save(output_path)
        wb.close()
        output_paths.append(output_path)
    return output_paths


def merge_offwind_workbook(workbook, _province_templates: list[dict[str, object]]) -> None:
    return


def merge_workbook(
    source_path: Path,
    output_path: Path,
    spec: WorkbookSpec,
    province_templates: list[dict[str, object]],
) -> None:
    shutil.copy2(source_path, output_path)
    wb = load_workbook(output_path, read_only=False)

    formula_replacements: dict[str, str] = {}
    if spec.family == "standard":
        formula_replacements.update(extend_formula_ranges(wb, "Multipliers", len(province_templates)))
        formula_replacements.update(extend_formula_ranges(wb, "Household Exp", len(province_templates)))
        inject_sheet_columns(
            wb,
            "Multipliers",
            header_row=4,
            source_header="United States",
            province_templates=province_templates,
            template_sheet_name="standard_multipliers",
        )
        inject_sheet_columns(
            wb,
            "Household Exp",
            header_row=3,
            source_header="United States",
            province_templates=province_templates,
            template_sheet_name="standard_household_exp",
        )
    elif spec.family == "pv":
        formula_replacements.update(extend_formula_ranges(wb, "Multipliers", len(province_templates)))
        formula_replacements.update(extend_formula_ranges(wb, "Household Exp", len(province_templates)))
        inject_sheet_columns(
            wb,
            "Multipliers",
            header_row=4,
            source_header="United States",
            province_templates=province_templates,
            template_sheet_name="pv_multipliers",
        )
        inject_sheet_columns(
            wb,
            "Household Exp",
            header_row=3,
            source_header="United States",
            province_templates=province_templates,
            template_sheet_name="pv_household_exp",
        )
    elif spec.family == "offwind":
        merge_offwind_workbook(wb, province_templates)
    else:
        raise ValueError(f"Unknown workbook family: {spec.family}")

    if spec.family in {"standard", "pv"}:
        formula_replacements.update(inject_defaultdata_state_tables(wb, province_templates))
        if spec.filename == "jedi-transmission-line-model.xlsm":
            formula_replacements.update(
                configure_transmission_canada_inputs(wb, province_templates)
            )
        apply_formula_replacements(wb, formula_replacements)
        force_exact_hlookups(
            wb,
            ("'Multipliers'!", "'Household Exp'!", "'Wage Data'!"),
        )
        inject_location_list(wb, spec, [str(t["jedi_display_name"]) for t in province_templates])
    add_canada_wage_index_sheet(wb, spec, province_templates)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        try:
            ws.legacy_drawing = None
        except Exception:  # noqa: BLE001
            pass
    wb.save(output_path)
    wb.close()


def write_lookup(templates: list[dict[str, object]], lookup_output: Path) -> None:
    columns = [
        "State",
        "Abbr",
        "Caps",
        "Country",
        "JEDIName",
        "onwind_region_proxy",
        "onwind_default_state_proxy",
        "offwind_analysis_area_proxy",
        "offwind_project_area_proxy",
        "offwind_orbit_region_proxy",
        "offwind_weather_proxy",
        "proxy_notes",
    ]
    rows = [
        {
            "State": template["province_name"],
            "Abbr": template["province_abbr"],
            "Caps": template["state_caps"],
            "Country": template["country"],
            "JEDIName": template["jedi_display_name"],
            "onwind_region_proxy": template["onwind_proxy"]["region_proxy"],
            "onwind_default_state_proxy": template["onwind_proxy"]["default_state_proxy"],
            "offwind_analysis_area_proxy": template["offwind_proxy"]["analysis_area_proxy"],
            "offwind_project_area_proxy": template["offwind_proxy"]["project_area_proxy"],
            "offwind_orbit_region_proxy": template["offwind_proxy"]["orbit_region_proxy"],
            "offwind_weather_proxy": template["offwind_proxy"]["weather_proxy"],
            "proxy_notes": template["offwind_proxy"]["notes"] or template["onwind_proxy"]["notes"],
        }
        for template in templates
    ]
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df = df.sort_values(["State"])
    lookup_output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(lookup_output) as writer:
        df.to_excel(writer, index=False, sheet_name="canada_lookup")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    templates, report_rows = load_template_bundle(
        args.templates_dir,
        include_disabled=args.include_disabled,
    )
    args.output_jedi_dir.mkdir(parents=True, exist_ok=True)

    if not templates:
        write_lookup([], args.lookup_output)
        pd.DataFrame(report_rows).to_csv(args.report_output, index=False)
        return

    for spec in WORKBOOK_SPECS:
        source_path = args.source_jedi_dir / spec.filename
        output_path = args.output_jedi_dir / spec.filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if spec.family == "onwind":
                # One workbook per province (see build_onwind_province_workbooks'
                # docstring), not one shared workbook -- so report per-province
                # detail paths instead of a single output_path.
                onwind_paths = build_onwind_province_workbooks(
                    source_path, output_path.parent, spec, templates
                )
                for template, province_path in zip(templates, onwind_paths):
                    report_rows.append(
                        {
                            "province_abbr": template["province_abbr"],
                            "province_name": template["province_name"],
                            "workbook": spec.filename,
                            "status": "merged",
                            "detail": str(province_path),
                        }
                    )
                continue
            merge_workbook(source_path, output_path, spec, templates)
            for template in templates:
                report_rows.append(
                    {
                        "province_abbr": template["province_abbr"],
                        "province_name": template["province_name"],
                        "workbook": spec.filename,
                        "status": "merged",
                        "detail": str(output_path),
                    }
                )
        except Exception as exc:  # noqa: BLE001
            for template in templates:
                report_rows.append(
                    {
                        "province_abbr": template["province_abbr"],
                        "province_name": template["province_name"],
                        "workbook": spec.filename,
                        "status": "error",
                        "detail": repr(exc),
                    }
                )
            raise

    write_lookup(templates, args.lookup_output)
    pd.DataFrame(report_rows).to_csv(args.report_output, index=False)


if __name__ == "__main__":
    main()
