"""Merge the human-reviewed Canada_data_patch CSVs into the US LoCaTED reference data.

Fixes two silent fallbacks in case_construction_jedi.py that only triggered for Canadian
provinces (because the underlying LoCaTED tables only cover US states):

1. load_nameplate_table() -> nameplate_value.fillna(build_mw) in prepare_supported_builds()
   (treats the entire province/year aggregated build as a single JEDI "project").
2. load_gas_local_share() / load_coal_local_share() -> fillna(0.0) (treats every Canadian
   province as 0% local gas/coal production).

This script does NOT modify anything under JEDI_postprocess/LoCaTED/ (kept read-only as a
reference project). It reads the original LoCaTED files plus the patch CSVs in this
directory, and writes combined US+Canada files directly into
JEDI_postprocess/auxiliary_data/runtime_inputs/, where case_construction_jedi.py reads them
from. Run this again any time the patch CSVs are edited; outputs are fully regenerated each run.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Font, PatternFill

REPO_ROOT = Path(__file__).resolve().parents[3]
EMPLOYMENT_ROOT = Path(__file__).resolve().parents[2]
PATCH_DIR = Path(__file__).resolve().parent
RUNTIME_INPUTS_DIR = (
    EMPLOYMENT_ROOT / "JEDI_postprocess" / "auxiliary_data" / "runtime_inputs"
)
LOCATED_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "LoCaTED"

NAMEPLATE_SOURCE = LOCATED_DIR / "data" / "energy_system" / "nameplate_capacity" / "all_cap_fac_scenarios.csv"
GAS_SHARE_SOURCE = LOCATED_DIR / "data" / "energy_system" / "fuel_production" / "localshare_ng_state.xlsx"
COAL_SHARE_SOURCE = LOCATED_DIR / "data" / "energy_system" / "fuel_production" / "localshare_coal_state.xlsx"

NAMEPLATE_PATCH = PATCH_DIR / "canada_nameplate_capacity_patch.csv"
GAS_SHARE_PATCH = PATCH_DIR / "canada_local_gas_share_patch.csv"
COAL_SHARE_PATCH = PATCH_DIR / "canada_local_coal_share_patch.csv"
TRANSMISSION_WAGE_PATCH = PATCH_DIR / "canada_transmission_wage_patch.csv"
PROVINCIAL_WAGE_INDEX_PATCH = PATCH_DIR / "canada_provincial_wage_index.csv"
CANADA_TEMPLATE_DIR = EMPLOYMENT_ROOT / "JEDI_postprocess" / "Canada_data"

NAMEPLATE_OUTPUT = RUNTIME_INPUTS_DIR / "all_cap_fac_scenarios_with_canada.csv"
GAS_SHARE_OUTPUT = RUNTIME_INPUTS_DIR / "localshare_ng_state_with_canada.xlsx"
COAL_SHARE_OUTPUT = RUNTIME_INPUTS_DIR / "localshare_coal_state_with_canada.xlsx"

SKIPPED_ROWS_OUTPUT = PATCH_DIR / "canada_patch_skipped_rows.csv"


def write_transmission_wages_to_canada_templates() -> int:
    """Add an auditable transmission_wages sheet to every CA_*.xlsx template."""
    wages = pd.read_csv(TRANSMISSION_WAGE_PATCH)
    required = {
        "province",
        "province_name",
        "jedi_wage_role",
        "hourly_wage_cad_2022",
        "hourly_wage_usd_2022",
        "data_basis",
        "source_table",
        "source_year",
    }
    missing = sorted(required - set(wages.columns))
    if missing:
        raise ValueError(f"{TRANSMISSION_WAGE_PATCH.name} is missing columns: {missing}")
    if wages.duplicated(["province", "jedi_wage_role"]).any():
        raise ValueError("Transmission wage patch has duplicate province/role rows")

    expected_roles = {"install_and_repair", "substation", "civil_construction"}
    wage_index = pd.read_csv(PROVINCIAL_WAGE_INDEX_PATCH)
    written = 0
    for path in sorted(CANADA_TEMPLATE_DIR.glob("CA_*.xlsx")):
        meta = pd.read_excel(path, sheet_name="meta")
        meta_values = dict(zip(meta["field"].astype(str), meta["value"].astype(str)))
        province = meta_values.get("province_abbr", "").strip()
        subset = wages[wages["province"].eq(province)].copy()
        index_subset = wage_index[wage_index["province"].eq(province)].copy()
        if set(subset["jedi_wage_role"]) != expected_roles:
            raise ValueError(f"{path.name}: incomplete transmission wages for {province}")
        if len(index_subset) != 1:
            raise ValueError(f"{path.name}: missing provincial wage index for {province}")

        wb = openpyxl.load_workbook(path)
        if "transmission_wages" in wb.sheetnames:
            del wb["transmission_wages"]
        ws = wb.create_sheet("transmission_wages")
        columns = list(subset.columns)
        for col, label in enumerate(columns, start=1):
            cell = ws.cell(1, col, label)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        for row_index, record in enumerate(subset.to_dict("records"), start=2):
            for col, label in enumerate(columns, start=1):
                ws.cell(row_index, col, record[label])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col, label in enumerate(columns, start=1):
            values = [str(label), *(str(v) for v in subset[label].fillna(""))]
            ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = min(
                65, max(12, max(len(v) for v in values) + 2)
            )

        if "provincial_wage_index" in wb.sheetnames:
            del wb["provincial_wage_index"]
        index_ws = wb.create_sheet("provincial_wage_index")
        index_columns = list(index_subset.columns)
        for col, label in enumerate(index_columns, start=1):
            cell = index_ws.cell(1, col, label)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        record = index_subset.iloc[0].to_dict()
        for col, label in enumerate(index_columns, start=1):
            index_ws.cell(2, col, record[label])
            values = [str(label), str(record[label])]
            index_ws.column_dimensions[
                openpyxl.utils.get_column_letter(col)
            ].width = min(65, max(12, max(len(v) for v in values) + 2))
        index_ws.freeze_panes = "A2"
        index_ws.auto_filter.ref = index_ws.dimensions
        wb.save(path)
        wb.close()
        written += 1
    return written


def merge_nameplate() -> tuple[pd.DataFrame, list[dict]]:
    us = pd.read_csv(NAMEPLATE_SOURCE)
    patch = pd.read_csv(NAMEPLATE_PATCH)

    skipped = []
    filled = patch[patch["value_mw"].notna()].copy()
    blank = patch[patch["value_mw"].isna()]
    for row in blank.to_dict("records"):
        skipped.append(
            {
                "file": "canada_nameplate_capacity_patch.csv",
                "province": row["province"],
                "tech": row["tech"],
                "scenario": row.get("scenario", ""),
                "reason": "value_mw is blank",
            }
        )

    canada = filled.rename(columns={"province": "state", "value_mw": "value"})[
        ["state", "tech", "scenario", "value"]
    ]
    canada["value"] = canada["value"].astype(float)

    combined = pd.concat([us, canada], ignore_index=True)
    combined = combined.drop_duplicates(subset=["state", "tech", "scenario"], keep="last")
    combined = combined.sort_values(["tech", "scenario", "state"]).reset_index(drop=True)
    return combined, skipped


def merge_share_table(source_xlsx: Path, patch_csv: Path, value_col: str, file_label: str) -> tuple[pd.DataFrame, list[dict]]:
    us = pd.read_excel(source_xlsx)
    latest_year_col = us.columns[-1]
    patch = pd.read_csv(patch_csv)

    skipped = []
    filled = patch[patch[value_col].notna()].copy()
    blank = patch[patch[value_col].isna()]
    for row in blank.to_dict("records"):
        skipped.append(
            {
                "file": patch_csv.name,
                "province": row["province"],
                "tech": "",
                "scenario": "",
                "reason": f"{value_col} is blank",
            }
        )

    # case_construction_jedi.py's loader always reads columns[-1] as "the" share value,
    # whatever its header happens to be. The US columns are real calendar years (e.g. "2020"
    # for both files today) -- every value in that column is genuinely from that year. Canada's
    # per-province values come from different StatCan reference years (see source_year in the
    # patch CSV; coal in particular ranges from 2008 to 2024 depending on province, because
    # StatCan stopped publishing some provinces' production figures at different times). Writing
    # those mixed-vintage Canada values directly into the "2020" column would mislabel them as
    # 2020 data for every row. Instead, append a new trailing "value_latest_available" column:
    # US rows get the same number they already have in latest_year_col (still genuinely their
    # latest available year), Canada rows get their (possibly older, see source_year) value, and
    # the loader's columns[-1] now points at this honestly-named column for both.
    value_column_name = "value_latest_available"
    us_with_value_col = us.copy()
    us_with_value_col[value_column_name] = us_with_value_col[latest_year_col]

    canada_rows = pd.DataFrame(
        {
            "State": filled["province_name"],
            "Abbr": filled["province"],
            "Caps": filled["province_name"].str.upper(),
            value_column_name: filled[value_col].astype(float),
        }
    )
    canada_rows = canada_rows.reindex(columns=us_with_value_col.columns)

    combined = pd.concat([us_with_value_col, canada_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Abbr"], keep="last")
    combined = combined.sort_values("Abbr").reset_index(drop=True)
    return combined, skipped


def main() -> None:
    RUNTIME_INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    nameplate, nameplate_skipped = merge_nameplate()
    nameplate.to_csv(NAMEPLATE_OUTPUT, index=False)

    gas_share, gas_skipped = merge_share_table(GAS_SHARE_SOURCE, GAS_SHARE_PATCH, "local_gas_share_pct", "gas")
    gas_share.to_excel(GAS_SHARE_OUTPUT, index=False)

    coal_share, coal_skipped = merge_share_table(COAL_SHARE_SOURCE, COAL_SHARE_PATCH, "local_coal_share_pct", "coal")
    coal_share.to_excel(COAL_SHARE_OUTPUT, index=False)

    wage_template_count = write_transmission_wages_to_canada_templates()

    all_skipped = nameplate_skipped + gas_skipped + coal_skipped
    if all_skipped:
        pd.DataFrame(all_skipped).to_csv(SKIPPED_ROWS_OUTPUT, index=False)

    canada_provinces = {"AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE", "QC", "SK"}
    nameplate_can_rows = nameplate[nameplate["state"].isin(canada_provinces)]
    gas_can_rows = gas_share[gas_share["Abbr"].isin(canada_provinces)]
    coal_can_rows = coal_share[coal_share["Abbr"].isin(canada_provinces)]

    print(f"Wrote {NAMEPLATE_OUTPUT} ({len(nameplate_can_rows)} Canada rows out of {len(nameplate)} total)")
    print(f"Wrote {GAS_SHARE_OUTPUT} ({len(gas_can_rows)} Canada rows out of {len(gas_share)} total)")
    print(f"Wrote {COAL_SHARE_OUTPUT} ({len(coal_can_rows)} Canada rows out of {len(coal_share)} total)")
    print(
        f"Wrote Canadian transmission wages into {wage_template_count} CA_*.xlsx templates"
    )
    if all_skipped:
        print(
            f"Skipped {len(all_skipped)} blank patch rows (still falling back to old behavior for these); "
            f"see {SKIPPED_ROWS_OUTPUT}"
        )
    else:
        print("No blank patch rows skipped.")


if __name__ == "__main__":
    main()
