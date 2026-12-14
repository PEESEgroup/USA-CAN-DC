#!/usr/bin/env python3
"""Build auditable StatCan-to-JEDI fills for Canada province templates."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
import yaml


BASE_DIR = Path(__file__).resolve().parent
CANADA_DATA_DIR = BASE_DIR.parent
OUTPUT_DIR = BASE_DIR / "filled"
STATCAN_MULTIPLIER_PATH = BASE_DIR / "statcan_36100595" / "36100595.csv"
STATCAN_SUT_PATH = BASE_DIR / "statcan_36100478" / "36100478.csv"
MULTIPLIER_MAPPING_PATH = BASE_DIR / "jedi_statcan_multiplier_mapping.yaml"
HOUSEHOLD_MAPPING_PATH = BASE_DIR / "jedi_statcan_household_mapping.yaml"

MULTIPLIER_ROW_RE = re.compile(
    r"^(?P<metric>Jobs|Earnings|Output|Value Added)\s+"
    r"(?P<effect>Direct|Indirect|Induced)\s+Multipliers\s+::\s+"
    r"(?P<industry>.+)$"
)
CODE_RE = re.compile(r"\[([A-Z]{2,3}\d[A-Z0-9]+)\]$")

METRIC_TO_STATCAN = {
    "Jobs": "Jobs",
    "Earnings": "Labour income",
    "Output": "Output",
    "Value Added": "Gross domestic product (GDP) at basic prices",
}
EFFECT_TO_STATCAN = {
    "Direct": "Direct multiplier",
    "Indirect": "Indirect multiplier",
    "Induced": "Induced multiplier",
}
GAP_DEFAULTS = {
    "needs_ioic_concordance": (
        "36-10-0595-01 / IOIC concordance",
        "Statistics Canada",
        "Use the detailed IOIC member list and NAICS-to-IOIC concordance to refine the mapping.",
    ),
    "needs_household_commodity_to_industry_mapping": (
        "36-10-0478-01",
        "Statistics Canada",
        "A commodity-to-industry household allocation is still required before this row can be written.",
    ),
    "needs_finer_industry_split_than_36100595_provides": (
        "36-10-0595-01 and IOIC member documentation",
        "Statistics Canada",
        "The current local table does not expose a sufficiently narrow industry split for this JEDI row.",
    ),
    "needs_proxy_decision": (
        "Wind workbook proxy selection",
        "Analyst decision",
        "This field is a proxy decision rather than a StatCan statistic.",
    ),
    "data_not_found_in_local_statcan_download": (
        "36-10-0595-01 / 36-10-0478-01",
        "Statistics Canada",
        "The requested slice was not found in the local StatCan downloads.",
    ),
}


@dataclass
class ProvinceTemplate:
    abbr: str
    path: Path
    province_name: str
    workbook: openpyxl.Workbook
    row_maps: dict[str, dict[str, int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build StatCan-based Canada JEDI fill audit outputs and workbook previews."
    )
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--province", help="Province abbreviation, for example ON.")
    scope.add_argument("--all-provinces", action="store_true", help="Process every CA_*.xlsx workbook.")
    parser.add_argument("--year", type=int, default=2022, help="Reference year. Default: 2022.")
    parser.add_argument(
        "--cad-per-usd",
        type=float,
        default=1.30,
        help=(
            "CAD/USD annual average exchange rate for the reference year (Bank of Canada; "
            "~1.30 for 2022). Used only to rescale the 'Jobs' multiplier, which 36-10-0595-01 "
            "reports as jobs per $1,000,000 CAD of output, to a per-$1,000,000-USD basis so it "
            "is consistent with the USD-denominated project costs used downstream in the JEDI "
            ".xlsm models. Output/Earnings/Value Added multipliers are dimensionless dollar "
            "ratios and do not need this adjustment."
        ),
    )
    parser.add_argument("--write-workbook", action="store_true", help="Write workbook preview files.")
    parser.add_argument("--output-audit", action="store_true", help="Write audit CSV and JSON outputs.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Audit output directory.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def extract_code(industry_name: str) -> str | None:
    match = CODE_RE.search(industry_name)
    return match.group(1) if match else None


def normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())


def read_filtered_csv(
    path: Path,
    *,
    usecols: list[str],
    filters: dict[str, Any],
    chunksize: int = 200_000,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        mask = pd.Series(True, index=chunk.index)
        for col, expected in filters.items():
            mask &= chunk[col] == expected
        filtered = chunk.loc[mask].copy()
        if not filtered.empty:
            chunks.append(filtered)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    return pd.concat(chunks, ignore_index=True)


def load_template(path: Path) -> ProvinceTemplate:
    workbook = openpyxl.load_workbook(path)
    meta_ws = workbook["meta"]
    meta = {
        str(meta_ws.cell(row, 1).value).strip(): meta_ws.cell(row, 2).value
        for row in range(2, meta_ws.max_row + 1)
        if meta_ws.cell(row, 1).value
    }
    row_maps: dict[str, dict[str, int]] = {}
    for sheet_name in (
        "standard_multipliers",
        "standard_household_exp",
        "pv_multipliers",
        "pv_household_exp",
        "onwind_multipliers",
        "onwind_household_exp",
    ):
        ws = workbook[sheet_name]
        row_maps[sheet_name] = {
            str(ws.cell(row, 1).value).strip(): row
            for row in range(2, ws.max_row + 1)
            if ws.cell(row, 1).value
        }
    return ProvinceTemplate(
        abbr=str(meta["province_abbr"]).strip(),
        path=path,
        province_name=str(meta["province_name"]).strip(),
        workbook=workbook,
        row_maps=row_maps,
    )


def discover_templates(args: argparse.Namespace) -> list[Path]:
    if args.all_provinces:
        return sorted(CANADA_DATA_DIR.glob("CA_*.xlsx"))
    return [CANADA_DATA_DIR / f"CA_{args.province.upper()}.xlsx"]


def ensure_supported_sheet_names(mapping: dict[str, Any], valid_names: set[str]) -> None:
    invalid = set(mapping) - valid_names
    if invalid:
        raise ValueError(f"Unsupported sheet names in config: {sorted(invalid)}")


def validate_duplicate_multiplier_industries(mapping: dict[str, Any]) -> None:
    for sheet_name, sheet_config in mapping.items():
        industries = sheet_config.get("industries", {})
        if len(industries) != len(set(industries)):
            raise ValueError(f"Duplicate industry keys found in {sheet_name}")


def build_multiplier_frames(province_name: str, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    mult = read_filtered_csv(
        STATCAN_MULTIPLIER_PATH,
        usecols=[
            "REF_DATE",
            "GEO",
            "Multiplier type",
            "Variable",
            "Geographical coverage",
            "Industry",
            "VALUE",
        ],
        filters={"REF_DATE": year, "GEO": province_name},
    )
    if mult.empty:
        raise ValueError(f"No multiplier rows found for {province_name} in {year}")
    mult["code"] = mult["Industry"].map(extract_code)

    sut = read_filtered_csv(
        STATCAN_SUT_PATH,
        usecols=[
            "REF_DATE",
            "GEO",
            "Supply and use",
            "Valuation",
            "Industry",
            "Product",
            "VALUE",
        ],
        filters={"REF_DATE": year, "GEO": province_name},
    )
    if sut.empty:
        raise ValueError(f"No SUT rows found for {province_name} in {year}")
    sut = sut[
        (sut["Supply and use"] == "Supply")
        & (sut["Valuation"] == "Basic price")
        & (sut["Product"] == "Total products")
    ].copy()
    sut["code"] = sut["Industry"].map(extract_code)
    return mult, sut


def select_rows(
    df: pd.DataFrame,
    selector: dict[str, Any] | None,
    *,
    code_column: str = "code",
    text_column: str = "Industry",
) -> pd.DataFrame:
    if not selector:
        return df.iloc[0:0].copy()
    selected = pd.Series(False, index=df.index)
    codes = df[code_column].fillna("")
    industries = df[text_column].fillna("")

    for prefix in selector.get("code_prefixes", []) or []:
        selected |= codes.str.startswith(prefix)
    for code in selector.get("exact_codes", []) or []:
        selected |= codes == code
    for name in selector.get("exact_industries", []) or []:
        selected |= industries == name

    for prefix in selector.get("exclude_prefixes", []) or []:
        selected &= ~codes.str.startswith(prefix)
    for code in selector.get("exclude_exact_codes", []) or []:
        selected &= ~(codes == code)
    for name in selector.get("exclude_exact_industries", []) or []:
        selected &= ~(industries == name)
    return df.loc[selected].copy()


def make_gap_row(
    *,
    sheet_name: str,
    row_key: str,
    status: str,
    reason: str,
    missing_input: str,
    notes: str = "",
) -> dict[str, Any]:
    source_table, source_org, default_notes = GAP_DEFAULTS[reason]
    return {
        "sheet_name": sheet_name,
        "row_key": row_key,
        "status": status,
        "reason": reason,
        "missing_input": missing_input,
        "recommended_source_table": source_table,
        "recommended_source_org": source_org,
        "notes": notes or default_notes,
    }


def aggregate_multiplier_value(
    mult_rows: pd.DataFrame,
    sut_rows: pd.DataFrame,
) -> tuple[float | None, str, bool]:
    if mult_rows.empty:
        return None, "No multiplier rows matched the selector.", False
    if mult_rows["Industry"].nunique() == 1:
        return float(mult_rows["VALUE"].iloc[0]), "", True
    if sut_rows.empty:
        return None, "No SUT output rows matched the selector.", False
    merged = mult_rows.merge(sut_rows[["Industry", "VALUE"]], on="Industry", how="inner", suffixes=("_mult", "_weight"))
    if merged.empty:
        return None, "Matched multiplier rows could not be aligned with SUT weights.", False
    weight_sum = float(merged["VALUE_weight"].sum())
    if math.isclose(weight_sum, 0.0, abs_tol=1e-12):
        return None, "Matched SUT weights sum to zero.", False
    value = float((merged["VALUE_mult"] * merged["VALUE_weight"]).sum() / weight_sum)
    return value, "", False


def fill_multiplier_sheet(
    *,
    sheet_name: str,
    row_map: dict[str, int],
    mapping: dict[str, Any],
    mult_df: pd.DataFrame,
    sut_df: pd.DataFrame,
    cad_per_usd: float,
    fill_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
) -> None:
    for row_key in row_map:
        match = MULTIPLIER_ROW_RE.match(row_key)
        if not match:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason="data_not_found_in_local_statcan_download",
                    missing_input="Could not parse multiplier row_key format.",
                )
            )
            continue

        base_industry = normalize_whitespace(match.group("industry"))
        metric = match.group("metric")
        effect = match.group("effect")
        industry_mapping = mapping.get(sheet_name, {}).get("industries", {}).get(base_industry)
        if not industry_mapping:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason="needs_ioic_concordance",
                    missing_input=f"Missing multiplier mapping config for '{base_industry}'.",
                )
            )
            continue

        if industry_mapping.get("status") not in {"mapped", "proxy_mapped"}:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason=industry_mapping.get("reason", "needs_ioic_concordance"),
                    missing_input=industry_mapping.get("missing_input", f"Missing resolved mapping for '{base_industry}'."),
                )
            )
            continue

        selector = industry_mapping.get("selector", {})
        target_mult = mult_df[
            (mult_df["Multiplier type"] == EFFECT_TO_STATCAN[effect])
            & (mult_df["Variable"] == METRIC_TO_STATCAN[metric])
            & (mult_df["Geographical coverage"] == industry_mapping.get("geographical_coverage", "Within province"))
        ].copy()
        mult_rows = select_rows(target_mult, selector)
        sut_rows = select_rows(sut_df, selector)
        value, error, direct_fill = aggregate_multiplier_value(mult_rows, sut_rows)
        if value is None:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason="data_not_found_in_local_statcan_download",
                    missing_input=error,
                )
            )
            continue

        fx_applied = False
        if metric == "Jobs":
            # 36-10-0595-01 reports Jobs multipliers as "per million dollars of output"
            # in CAD. Downstream JEDI .xlsm project-cost inputs are USD-denominated, so
            # rescale to a per-$1,000,000-USD basis: jobs/$1M USD = jobs/$1M CAD * (CAD/USD).
            value *= cad_per_usd
            fx_applied = True

        fill_rows.append(
            {
                "sheet_name": sheet_name,
                "row_key": row_key,
                "status": "proxy_filled" if industry_mapping.get("status") == "proxy_mapped" else "strictly_filled",
                "value": value,
                "source_table": "36-10-0595-01",
                "weight_source_table": "" if direct_fill else "36-10-0478-01",
                "metric": metric,
                "effect": effect,
                "base_industry": base_industry,
                "matched_multiplier_industries": json.dumps(sorted(mult_rows["Industry"].unique().tolist()), ensure_ascii=False),
                "matched_weight_industries": json.dumps(sorted(sut_rows["Industry"].unique().tolist()), ensure_ascii=False),
                "fx_cad_per_usd_applied": cad_per_usd if fx_applied else "",
            }
        )


def build_household_frames(province_name: str, year: int) -> pd.DataFrame:
    """Build the exact basic-price decomposition of household final consumption.

    36-10-0478-01 reports each household ([PEC...]) row at both Purchaser price
    (one "Total products" total) and Basic price (a detailed product-level
    breakdown). The Basic-price detail rows (excluding the redundant "Total
    products" line) sum exactly to the Purchaser-price total and decompose it
    into: the underlying good at basic/producer price, retail and wholesale
    trade margins, transportation margins, and taxes on products. This lets
    margins and taxes be allocated to the correct JEDI sector (Retail/Wholesale
    Trade, TCPU) directly from StatCan data, with no approximation and no
    separate tax-rate lookup needed (taxes appear as their own line and are
    simply not matched by any sector selector).
    """
    household = read_filtered_csv(
        STATCAN_SUT_PATH,
        usecols=[
            "REF_DATE",
            "GEO",
            "Supply and use",
            "Valuation",
            "Industry",
            "Product",
            "VALUE",
        ],
        filters={"REF_DATE": year, "GEO": province_name},
    )
    household = household[
        (household["Supply and use"] == "Use")
        & (household["Valuation"] == "Basic price")
        & household["Industry"].fillna("").str.contains(r"\[PEC", regex=True)
        & (household["Product"] != "Total products")
    ].copy()
    household["product_code"] = household["Product"].map(extract_code)
    return household


def fill_household_sheet(
    *,
    sheet_name: str,
    row_map: dict[str, int],
    mapping: dict[str, Any],
    household_df: pd.DataFrame,
    candidate_rows: list[dict[str, Any]],
    fill_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
) -> None:
    sheet_rows = mapping.get(sheet_name, {}).get("rows", {})
    staged_rows: list[dict[str, Any]] = []
    for row_key in row_map:
        row_config = sheet_rows.get(row_key)
        if not row_config:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason="needs_household_commodity_to_industry_mapping",
                    missing_input=f"Missing household mapping config for '{row_key}'.",
                )
            )
            continue

        status = row_config.get("status")
        if status not in {"mapped", "proxy_mapped"}:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason=row_config.get("reason", "needs_household_commodity_to_industry_mapping"),
                    missing_input=row_config.get("missing_input", f"No strict household mapping is defined for '{row_key}'."),
                )
            )
            candidate_rows.append(
                {
                    "sheet_name": sheet_name,
                    "row_key": row_key,
                    "status": "unresolved",
                    "candidate_value": "",
                    "candidate_basis": "No strict commodity-to-industry mapping configured.",
                    "household_row_count": len(household_df),
                }
            )
            continue

        selected = select_rows(
            household_df,
            row_config.get("selector"),
            code_column="product_code",
            text_column="Product",
        )
        if selected.empty and row_config.get("zero_if_no_match"):
            raw_value = 0.0
            matched_products: list[str] = []
        elif selected.empty:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row_key,
                    status="unresolved",
                    reason="data_not_found_in_local_statcan_download",
                    missing_input="No household product rows matched the selector.",
                )
            )
            candidate_rows.append(
                {
                    "sheet_name": sheet_name,
                    "row_key": row_key,
                    "status": "unresolved",
                    "candidate_value": "",
                    "candidate_basis": "No household product rows matched the configured selector.",
                    "household_row_count": len(household_df),
                }
            )
            continue

        raw_value = float(selected["VALUE"].sum()) if not selected.empty else 0.0
        matched_products = sorted(selected["Product"].drop_duplicates().tolist()) if not selected.empty else []
        staged_rows.append(
            {
                "sheet_name": sheet_name,
                "row_key": row_key,
                "status": "proxy_filled" if status == "proxy_mapped" else "strictly_filled",
                "raw_value": raw_value,
                "matched_products": matched_products,
            }
        )
        candidate_rows.append(
            {
                "sheet_name": sheet_name,
                "row_key": row_key,
                "status": "candidate_built",
                "candidate_value": raw_value,
                "candidate_basis": "Exact basic-price household use from 36-10-0478-01 (margins and taxes itemized separately, no approximation).",
                "household_row_count": len(household_df),
                "matched_products": json.dumps(matched_products, ensure_ascii=False),
            }
        )

    total_raw = sum(row["raw_value"] for row in staged_rows)
    if math.isclose(total_raw, 0.0, abs_tol=1e-12):
        for row in staged_rows:
            gap_rows.append(
                make_gap_row(
                    sheet_name=sheet_name,
                    row_key=row["row_key"],
                    status="unresolved",
                    reason="data_not_found_in_local_statcan_download",
                    missing_input="Household row totals sum to zero after applying configured selectors.",
                )
            )
        return

    for row in staged_rows:
        fill_rows.append(
            {
                "sheet_name": row["sheet_name"],
                "row_key": row["row_key"],
                "status": row["status"],
                "value": row["raw_value"] / total_raw,
                "raw_value": row["raw_value"],
                "source_table": "36-10-0478-01",
                "matched_products": json.dumps(row["matched_products"], ensure_ascii=False),
            }
        )


def write_audit_outputs(
    *,
    province_abbr: str,
    output_dir: Path,
    fill_rows: list[dict[str, Any]],
    gap_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fill_columns = [
        "sheet_name",
        "row_key",
        "status",
        "value",
        "source_table",
        "weight_source_table",
        "metric",
        "effect",
        "base_industry",
        "matched_multiplier_industries",
        "matched_weight_industries",
        "raw_value",
        "matched_products",
        "fx_cad_per_usd_applied",
    ]
    gap_columns = [
        "sheet_name",
        "row_key",
        "status",
        "reason",
        "missing_input",
        "recommended_source_table",
        "recommended_source_org",
        "notes",
    ]
    candidate_columns = [
        "sheet_name",
        "row_key",
        "status",
        "candidate_value",
        "candidate_basis",
        "household_row_count",
        "matched_products",
    ]

    fill_df = pd.DataFrame(fill_rows)
    if not fill_df.empty:
        fill_df = fill_df.sort_values(["sheet_name", "row_key"])
    else:
        fill_df = pd.DataFrame(columns=fill_columns)
    fill_df.to_csv(output_dir / f"{province_abbr}_fill_values.csv", index=False)

    gap_df = pd.DataFrame(gap_rows)
    if not gap_df.empty:
        gap_df = gap_df.sort_values(["sheet_name", "row_key"])
    else:
        gap_df = pd.DataFrame(columns=gap_columns)
    gap_df.to_csv(output_dir / f"{province_abbr}_gap_report.csv", index=False)

    candidate_df = pd.DataFrame(candidate_rows)
    if not candidate_df.empty:
        candidate_df = candidate_df.sort_values(["sheet_name", "row_key"])
    else:
        candidate_df = pd.DataFrame(columns=candidate_columns)
    candidate_df.to_csv(output_dir / f"{province_abbr}_household_candidate_allocations.csv", index=False)


def apply_workbook_preview(
    *,
    template: ProvinceTemplate,
    province_output_dir: Path,
    fill_rows: list[dict[str, Any]],
    unresolved_count: int,
    year: int,
    cad_per_usd: float,
) -> Path:
    province_output_dir.mkdir(parents=True, exist_ok=True)
    preview_path = province_output_dir / f"CA_{template.abbr}_filled_preview.xlsx"
    shutil.copy2(template.path, preview_path)
    workbook = openpyxl.load_workbook(preview_path)

    for sheet_name in (
        "standard_multipliers",
        "standard_household_exp",
        "pv_multipliers",
        "pv_household_exp",
        "onwind_multipliers",
        "onwind_household_exp",
    ):
        ws = workbook[sheet_name]
        for row in range(2, ws.max_row + 1):
            ws.cell(row, 2).value = None

    for row in fill_rows:
        ws = workbook[row["sheet_name"]]
        row_idx = template.row_maps[row["sheet_name"]][row["row_key"]]
        ws.cell(row_idx, 2).value = float(row["value"])

    meta_ws = workbook["meta"]
    existing_notes = meta_ws["B8"].value or ""
    appended = (
        f"StatCan-based fill attempt; reference_year={year}; "
        "source_tables=36-10-0595-01,36-10-0478-01; "
        f"jobs_multiplier_cad_per_usd={cad_per_usd}; "
        f"unresolved_rows={unresolved_count}; "
        "onwind_multipliers/onwind_household_exp now StatCan-filled; "
        "onwind_state_defaults (wind-resource region/LandBOSSE cost proxy) retained."
    )
    meta_ws["B8"] = f"{existing_notes} | {appended}".strip(" |")
    meta_ws["B7"] = "false"

    wind_ws = workbook["onwind_state_defaults"]
    wind_ws["G2"] = (
        "Wind-resource region and LandBOSSE cost defaults only; not a StatCan statistic. "
        "Economic multipliers for this technology now come from onwind_multipliers/onwind_household_exp."
    )

    workbook.save(preview_path)
    workbook.close()
    return preview_path


def process_template(
    *,
    template_path: Path,
    args: argparse.Namespace,
    multiplier_mapping: dict[str, Any],
    household_mapping: dict[str, Any],
) -> dict[str, Any]:
    template = load_template(template_path)
    mult_df, sut_df = build_multiplier_frames(template.province_name, args.year)
    household_df = build_household_frames(template.province_name, args.year)

    fill_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    fill_multiplier_sheet(
        sheet_name="standard_multipliers",
        row_map=template.row_maps["standard_multipliers"],
        mapping=multiplier_mapping,
        mult_df=mult_df,
        sut_df=sut_df,
        cad_per_usd=args.cad_per_usd,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )
    fill_multiplier_sheet(
        sheet_name="pv_multipliers",
        row_map=template.row_maps["pv_multipliers"],
        mapping=multiplier_mapping,
        mult_df=mult_df,
        sut_df=sut_df,
        cad_per_usd=args.cad_per_usd,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )
    fill_household_sheet(
        sheet_name="standard_household_exp",
        row_map=template.row_maps["standard_household_exp"],
        mapping=household_mapping,
        household_df=household_df,
        candidate_rows=candidate_rows,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )
    fill_household_sheet(
        sheet_name="pv_household_exp",
        row_map=template.row_maps["pv_household_exp"],
        mapping=household_mapping,
        household_df=household_df,
        candidate_rows=candidate_rows,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )
    fill_multiplier_sheet(
        sheet_name="onwind_multipliers",
        row_map=template.row_maps["onwind_multipliers"],
        mapping=multiplier_mapping,
        mult_df=mult_df,
        sut_df=sut_df,
        cad_per_usd=args.cad_per_usd,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )
    fill_household_sheet(
        sheet_name="onwind_household_exp",
        row_map=template.row_maps["onwind_household_exp"],
        mapping=household_mapping,
        household_df=household_df,
        candidate_rows=candidate_rows,
        fill_rows=fill_rows,
        gap_rows=gap_rows,
    )

    province_output_dir = args.output_dir / template.abbr
    preview_path = None
    if args.output_audit:
        write_audit_outputs(
            province_abbr=template.abbr,
            output_dir=province_output_dir,
            fill_rows=fill_rows,
            gap_rows=gap_rows,
            candidate_rows=candidate_rows,
        )
    if args.write_workbook:
        preview_path = apply_workbook_preview(
            template=template,
            province_output_dir=province_output_dir,
            fill_rows=fill_rows,
            unresolved_count=len(gap_rows),
            year=args.year,
            cad_per_usd=args.cad_per_usd,
        )

    return {
        "province_abbr": template.abbr,
        "province_name": template.province_name,
        "filled_rows": len(fill_rows),
        "gap_rows": len(gap_rows),
        "preview_path": str(preview_path) if preview_path else "",
        "audit_dir": str(province_output_dir) if args.output_audit else "",
    }


def validate_config_references(multiplier_mapping: dict[str, Any], household_mapping: dict[str, Any]) -> None:
    ensure_supported_sheet_names(
        multiplier_mapping,
        {"standard_multipliers", "pv_multipliers", "onwind_multipliers"},
    )
    ensure_supported_sheet_names(
        household_mapping,
        {"standard_household_exp", "pv_household_exp", "onwind_household_exp"},
    )
    validate_duplicate_multiplier_industries(multiplier_mapping)


def main() -> None:
    args = parse_args()
    if not args.output_audit and not args.write_workbook:
        raise ValueError("Specify at least one of --output-audit or --write-workbook.")

    print(
        f"[build_canada_statcan_fill] reference_year={args.year}; "
        f"jobs_multiplier_cad_per_usd={args.cad_per_usd} "
        "(only the 'Jobs' multiplier needs FX conversion; other multipliers are dollar-per-dollar ratios)",
        flush=True,
    )

    multiplier_mapping = load_yaml(MULTIPLIER_MAPPING_PATH)
    household_mapping = load_yaml(HOUSEHOLD_MAPPING_PATH)
    validate_config_references(multiplier_mapping, household_mapping)

    templates = discover_templates(args)
    summaries: list[dict[str, Any]] = []
    errors: list[str] = []

    for template_path in templates:
        if not template_path.exists():
            message = f"Template workbook not found: {template_path}"
            if args.all_provinces:
                errors.append(message)
                continue
            raise FileNotFoundError(message)
        try:
            summaries.append(
                process_template(
                    template_path=template_path,
                    args=args,
                    multiplier_mapping=multiplier_mapping,
                    household_mapping=household_mapping,
                )
            )
        except Exception as exc:  # noqa: BLE001
            message = f"{template_path.name}: {exc}"
            if args.all_provinces:
                errors.append(message)
                continue
            raise

    if args.output_audit:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summaries).sort_values(["province_abbr"]).to_csv(
            args.output_dir / "fill_summary.csv", index=False
        )
        if errors:
            with (args.output_dir / "fill_errors.txt").open("w", encoding="utf-8") as handle:
                handle.write("\n".join(errors))

    if errors:
        raise SystemExit("Completed with errors. See fill_errors.txt for details.")


if __name__ == "__main__":
    main()
