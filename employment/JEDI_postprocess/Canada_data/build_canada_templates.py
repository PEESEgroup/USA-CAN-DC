from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook

from canada_workbook_utils import (
    CANADA_DATA_DIR,
    CANADA_PROVINCES,
    JEDI_DIR,
    OFFWIND_PROXY_DEFAULTS_BY_ABBR,
    ONWIND_DEFAULT_STATE_PROXY_BY_ABBR,
    ONWIND_REGION_PROXY_BY_ABBR,
    US_EXAMPLE_STATES,
    extract_family_row_specs,
    find_state_column,
    load_workbook,
)


META_FIELDS = [
    ("province_name", ""),
    ("province_abbr", ""),
    ("state_caps", ""),
    ("jedi_display_name", ""),
    ("country", "Canada"),
    ("enabled", "false"),
    ("notes", ""),
]


def write_meta_sheet(
    ws,
    province: dict[str, str],
    enabled: bool,
    notes: str = "",
    *,
    country: str = "Canada",
) -> None:
    ws.title = "meta"
    ws["A1"] = "field"
    ws["B1"] = "value"
    values = {
        "province_name": province["name"],
        "province_abbr": province["abbr"],
        "state_caps": province["caps"],
        "jedi_display_name": province["name"],
        "country": country,
        "enabled": "true" if enabled else "false",
        "notes": notes,
    }
    for row_idx, (field, default) in enumerate(META_FIELDS, start=2):
        ws.cell(row_idx, 1).value = field
        ws.cell(row_idx, 2).value = values.get(field, default)


def write_aliases_sheet(ws, province: dict[str, str], *, country: str = "Canada", notes: str = "") -> None:
    ws.title = "province_aliases"
    headers = [
        "reeds_st",
        "country",
        "jedi_display_name",
        "state_caps",
        "lookup_state_name",
        "enabled",
        "notes",
    ]
    for col_idx, header in enumerate(headers, start=1):
        ws.cell(1, col_idx).value = header
    ws.cell(2, 1).value = province["abbr"]
    ws.cell(2, 2).value = country
    ws.cell(2, 3).value = province["name"]
    ws.cell(2, 4).value = province["caps"]
    ws.cell(2, 5).value = province["name"]
    ws.cell(2, 6).value = "true"
    ws.cell(2, 7).value = notes


def write_onwind_defaults_sheet(
    ws,
    province: dict[str, str],
    *,
    country: str = "Canada",
    region_proxy: str = "",
    default_state_proxy: str = "",
    notes: str = "",
) -> None:
    ws.title = "onwind_state_defaults"
    headers = [
        "province_abbr",
        "province_name",
        "jedi_display_name",
        "country",
        "region_proxy",
        "default_state_proxy",
        "notes",
    ]
    for col_idx, header in enumerate(headers, start=1):
        ws.cell(1, col_idx).value = header
    values = [
        province["abbr"],
        province["name"],
        province["name"],
        country,
        region_proxy,
        default_state_proxy,
        notes,
    ]
    for col_idx, value in enumerate(values, start=1):
        ws.cell(2, col_idx).value = value


def write_offwind_proxy_sheet(
    ws,
    province: dict[str, str],
    *,
    country: str = "Canada",
    analysis_area_proxy: str = "",
    project_area_proxy: str = "",
    orbit_region_proxy: str = "",
    weather_proxy: str = "",
    notes: str = "",
) -> None:
    ws.title = "offwind_region_proxy"
    headers = [
        "province_abbr",
        "province_name",
        "jedi_display_name",
        "country",
        "analysis_area_proxy",
        "project_area_proxy",
        "orbit_region_proxy",
        "weather_proxy",
        "notes",
    ]
    for col_idx, header in enumerate(headers, start=1):
        ws.cell(1, col_idx).value = header
    values = [
        province["abbr"],
        province["name"],
        province["name"],
        country,
        analysis_area_proxy,
        project_area_proxy,
        orbit_region_proxy,
        weather_proxy,
        notes,
    ]
    for col_idx, value in enumerate(values, start=1):
        ws.cell(2, col_idx).value = value


def write_template_data_sheet(ws, entries: list[dict[str, object]], with_values: bool) -> None:
    ws["A1"] = "row_key"
    ws["B1"] = "value"
    ws["C1"] = "sheet_row"
    for row_idx, entry in enumerate(entries, start=2):
        ws.cell(row_idx, 1).value = entry["row_key"]
        ws.cell(row_idx, 2).value = entry["example_value"] if with_values else None
        ws.cell(row_idx, 3).value = entry["sheet_row"]


def extract_example_entries(
    state_name: str,
    family_specs: dict[str, dict[str, list[dict[str, object]]]],
    standard_wb,
    pv_wb,
    onwind_wb,
) -> dict[str, list[dict[str, object]]]:
    output: dict[str, list[dict[str, object]]] = {}

    standard_multipliers = standard_wb["Multipliers"]
    standard_household = standard_wb["Household Exp"]
    pv_multipliers = pv_wb["Multipliers"]
    pv_household = pv_wb["Household Exp"]
    onwind_multipliers = onwind_wb["Multipliers"]
    onwind_household = onwind_wb["Household Exp"]

    standard_state_col = find_state_column(standard_multipliers, 4, state_name)
    standard_pce_col = find_state_column(standard_household, 3, state_name)
    pv_state_col = find_state_column(pv_multipliers, 4, state_name)
    pv_pce_col = find_state_column(pv_household, 3, state_name)
    onwind_state_col = find_state_column(onwind_multipliers, 4, state_name)
    # Household Exp's state header row is 3 in both families; only the label/value
    # column offset differs (see extract_family_row_specs's onwind comment).
    onwind_pce_col = find_state_column(onwind_household, 3, state_name)

    standard_mult_entries = []
    for entry in family_specs["standard"]["standard_multipliers"]:
        row_copy = dict(entry)
        row_copy["example_value"] = standard_multipliers.cell(int(entry["sheet_row"]), standard_state_col).value
        standard_mult_entries.append(row_copy)
    output["standard_multipliers"] = standard_mult_entries

    standard_pce_entries = []
    for entry in family_specs["standard"]["standard_household_exp"]:
        row_copy = dict(entry)
        row_copy["example_value"] = standard_household.cell(int(entry["sheet_row"]), standard_pce_col).value
        standard_pce_entries.append(row_copy)
    output["standard_household_exp"] = standard_pce_entries

    pv_mult_entries = []
    for entry in family_specs["pv"]["pv_multipliers"]:
        row_copy = dict(entry)
        row_copy["example_value"] = pv_multipliers.cell(int(entry["sheet_row"]), pv_state_col).value
        pv_mult_entries.append(row_copy)
    output["pv_multipliers"] = pv_mult_entries

    pv_pce_entries = []
    for entry in family_specs["pv"]["pv_household_exp"]:
        row_copy = dict(entry)
        row_copy["example_value"] = pv_household.cell(int(entry["sheet_row"]), pv_pce_col).value
        pv_pce_entries.append(row_copy)
    output["pv_household_exp"] = pv_pce_entries

    onwind_mult_entries = []
    for entry in family_specs["onwind"]["onwind_multipliers"]:
        row_copy = dict(entry)
        row_copy["example_value"] = onwind_multipliers.cell(int(entry["sheet_row"]), onwind_state_col).value
        onwind_mult_entries.append(row_copy)
    output["onwind_multipliers"] = onwind_mult_entries

    onwind_pce_entries = []
    for entry in family_specs["onwind"]["onwind_household_exp"]:
        row_copy = dict(entry)
        row_copy["example_value"] = onwind_household.cell(int(entry["sheet_row"]), onwind_pce_col).value
        onwind_pce_entries.append(row_copy)
    output["onwind_household_exp"] = onwind_pce_entries

    return output


def build_province_template(
    path: Path,
    province: dict[str, str],
    *,
    enabled: bool,
    family_specs: dict[str, dict[str, list[dict[str, object]]]],
    example_entries=None,
    country: str = "Canada",
    alias_notes: str = "",
    onwind_region_proxy: str = "",
    onwind_default_state_proxy: str = "",
    offwind_analysis_area_proxy: str = "",
    offwind_project_area_proxy: str = "",
    offwind_orbit_region_proxy: str = "",
    offwind_weather_proxy: str = "",
    wind_notes: str = "",
) -> None:
    wb = Workbook()
    write_meta_sheet(wb.active, province, enabled=enabled, country=country, notes=alias_notes)

    ordered_sheets = [
        "standard_multipliers",
        "standard_household_exp",
        "pv_multipliers",
        "pv_household_exp",
        "onwind_multipliers",
        "onwind_household_exp",
        "onwind_state_defaults",
        "offwind_region_proxy",
        "province_aliases",
    ]
    for sheet_name in ordered_sheets:
        ws = wb.create_sheet(sheet_name)
        if sheet_name == "province_aliases":
            write_aliases_sheet(ws, province, country=country, notes=alias_notes)
            continue
        if sheet_name == "onwind_state_defaults":
            write_onwind_defaults_sheet(
                ws,
                province,
                country=country,
                region_proxy=onwind_region_proxy,
                default_state_proxy=onwind_default_state_proxy,
                notes=wind_notes,
            )
            continue
        if sheet_name == "offwind_region_proxy":
            write_offwind_proxy_sheet(
                ws,
                province,
                country=country,
                analysis_area_proxy=offwind_analysis_area_proxy,
                project_area_proxy=offwind_project_area_proxy,
                orbit_region_proxy=offwind_orbit_region_proxy,
                weather_proxy=offwind_weather_proxy,
                notes=wind_notes,
            )
            continue
        if sheet_name.startswith("standard"):
            family_name = "standard"
        elif sheet_name.startswith("onwind"):
            family_name = "onwind"
        else:
            family_name = "pv"
        source_entries = (
            example_entries[sheet_name]
            if example_entries is not None
            else family_specs[family_name][sheet_name]
        )
        write_template_data_sheet(ws, source_entries, with_values=example_entries is not None)

    wb.save(path)


def main() -> None:
    CANADA_DATA_DIR.mkdir(parents=True, exist_ok=True)
    family_specs = extract_family_row_specs()
    standard_wb = load_workbook(JEDI_DIR / "jedi-ngas-model.xlsm", read_only=True)
    pv_wb = load_workbook(JEDI_DIR / "jedi-pv-model.xlsm", read_only=True)
    onwind_wb = load_workbook(JEDI_DIR / "jedi-onwind-model" / "jedi-lbw-model.xlsm", read_only=True)

    for province in CANADA_PROVINCES:
        out_path = CANADA_DATA_DIR / f"CA_{province['abbr']}.xlsx"
        offwind_defaults = OFFWIND_PROXY_DEFAULTS_BY_ABBR.get(province["abbr"], {})
        build_province_template(
            out_path,
            province,
            enabled=False,
            family_specs=family_specs,
            country="Canada",
            onwind_region_proxy=ONWIND_REGION_PROXY_BY_ABBR.get(province["abbr"], ""),
            onwind_default_state_proxy=ONWIND_DEFAULT_STATE_PROXY_BY_ABBR.get(province["abbr"], ""),
            offwind_analysis_area_proxy=offwind_defaults.get("analysis_area_proxy", ""),
            offwind_project_area_proxy=offwind_defaults.get("project_area_proxy", ""),
            offwind_orbit_region_proxy=offwind_defaults.get("orbit_region_proxy", ""),
            offwind_weather_proxy=offwind_defaults.get("weather_proxy", ""),
            wind_notes="Proxy-based Canada wind defaults. Replace with calibrated Canada data if available.",
        )

    for abbr, state_name in US_EXAMPLE_STATES.items():
        entries = extract_example_entries(state_name, family_specs, standard_wb, pv_wb, onwind_wb)
        province_stub = {"abbr": abbr, "name": state_name, "caps": state_name.upper()}
        out_path = CANADA_DATA_DIR / f"US_{abbr}_example.xlsx"
        onwind_region_proxy = {
            "NY": "Northeast",
            "WA": "West",
            "MN": "Great Lakes",
        }[abbr]
        offwind_defaults = {
            "NY": {
                "analysis_area_proxy": "New York - Atlantic Coast",
                "project_area_proxy": "New York - Atlantic Coast",
                "orbit_region_proxy": "Mid-Atlantic",
                "weather_proxy": "Mid-Atlantic",
            },
            "WA": {
                "analysis_area_proxy": "West Coast [Region]",
                "project_area_proxy": "West Coast [Region]",
                "orbit_region_proxy": "West Coast",
                "weather_proxy": "West Coast",
            },
            "MN": {
                "analysis_area_proxy": "Great Lakes [Region]",
                "project_area_proxy": "Great Lakes [Region]",
                "orbit_region_proxy": "Great Lakes",
                "weather_proxy": "Great Lakes",
            },
        }[abbr]
        build_province_template(
            out_path,
            province_stub,
            enabled=True,
            family_specs=family_specs,
            example_entries=entries,
            country="USA",
            onwind_region_proxy=onwind_region_proxy,
            onwind_default_state_proxy=state_name,
            offwind_analysis_area_proxy=offwind_defaults["analysis_area_proxy"],
            offwind_project_area_proxy=offwind_defaults["project_area_proxy"],
            offwind_orbit_region_proxy=offwind_defaults["orbit_region_proxy"],
            offwind_weather_proxy=offwind_defaults["weather_proxy"],
            wind_notes="US reference example extracted from existing workbook behavior.",
        )


if __name__ == "__main__":
    main()
