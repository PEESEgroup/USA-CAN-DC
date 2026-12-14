#!/usr/bin/env python3
"""Extract state/province-level JEDI I-O multipliers for AIDC use.

Reads the JEDI standard-family .xlsm Multipliers sheet (US states via IMPLAN) and, if
available, StatCan-based province fill CSVs (Canadian provinces), then writes two standardized
CSVs under employment/shared_data/:

    jedi_state_io_multipliers_us.csv
    jedi_province_io_multipliers_can.csv
    jedi_purchaser_to_producer_margins.csv
    canada_datacenter_operating_input_shares.csv

Column schema (both files):
    region                  -- state/province abbreviation (e.g. "VA", "ON")
    industry                -- one of the 14 standard JEDI aggregate industries
    pce_share               -- regional household-consumption share for the industry
    direct_mult             -- direct jobs per $1M direct expenditure
    indirect_mult           -- indirect jobs per $1M direct expenditure
    induced_mult            -- induced jobs per $1M direct expenditure
    total_to_direct         -- (direct + indirect + induced) / direct
    direct_earnings_mult    -- direct earnings (USD) per $1M direct expenditure
    indirect_earnings_mult  -- indirect earnings per $1M direct expenditure
    induced_earnings_mult   -- induced earnings per $1M direct expenditure
    direct_output_mult      -- direct economic output (USD) per $1M direct expenditure
    indirect_output_mult    -- indirect output per $1M direct expenditure
    induced_output_mult     -- induced output per $1M direct expenditure
    *_value_added_mult      -- value added per $1M direct expenditure
    source                  -- citation string

Note: earnings/output/value-added multipliers from StatCan are dimensionless dollar ratios (no FX
conversion needed). Only jobs multipliers need CAD→USD rescaling (handled in
build_canada_statcan_fill.py).

Usage (from repo root or employment/JEDI_postprocess/):
    python employment/JEDI_postprocess/extract_io_multipliers.py
    python employment/JEDI_postprocess/extract_io_multipliers.py --workbook jedi-pv-model.xlsm
    python employment/JEDI_postprocess/extract_io_multipliers.py --no-canada
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from employment.monetary import DEFAULT_DEFLATOR_PATH  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
EMPLOYMENT_ROOT = SCRIPT_DIR.parent
JEDI_US_DIR = SCRIPT_DIR / "jedi_us"
CANADA_DATA_DIR = SCRIPT_DIR / "Canada_data"
SHARED_DATA_DIR = EMPLOYMENT_ROOT / "shared_data"

# Default source workbook for US multipliers.  All standard-family JEDI workbooks share the
# same underlying IMPLAN state I-O tables; the choice of workbook only affects how the
# model distributes spending across industries, not the I-O multiplier values themselves.
DEFAULT_US_WORKBOOK = "jedi-ngas-model.xlsm"
# The archived workbook was renamed locally; retain its original published filename in provenance
# so regenerating the CSV does not rewrite otherwise unchanged source labels.
DEFAULT_US_SOURCE_WORKBOOK = "jedi-ngas-model_rel-ng4-17-17.xlsm"

# Known (region, industry) gaps in DEFAULT_US_WORKBOOK where the Direct Jobs multiplier cell is
# 0/non-numeric (verified against every other US workbook: 2026-07 audit found NV/TCPU is 0 in
# all 9 of the DEFAULT_US_WORKBOOK-family workbooks -- ngas, coal, biopower, chydro, mhydro,
# petroleum, csp-trough, geothermal, transmission-line -- which otherwise agree closely with each
# other on every other region x industry cell, so this is a genuine IMPLAN data gap for Nevada's
# TCPU sector in that data vintage, not an extraction bug). jedi-onwind-model/jedi-lbw-model-w2020
# is a newer IMPLAN vintage (its Construction/Professional Services multipliers differ ~15-30%
# from the DEFAULT_US_WORKBOOK family) that does carry a valid NV/TCPU value, so it is used here
# as an explicit, narrowly-scoped fallback for this one cell only -- not a general substitute for
# DEFAULT_US_WORKBOOK, since mixing vintages elsewhere would introduce inconsistency instead of
# fixing it.
KNOWN_GAP_FALLBACKS: list[tuple[str, str, str, str]] = [
    (
        "NV",
        "tcpu",
        "jedi-onwind-model/jedi-lbw-model.xlsm",
        "jedi-onwind-model/jedi-lbw-model-w2020.xlsm",
    ),
]


def _is_numeric_cell(value: object) -> bool:
    """True for int/float cell values; excludes bool, which is an int subclass in Python."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# AIDC industry key → JEDI Multipliers-sheet industry label
# Canonical industry keys used by the runtime I-O engine.  Keep these labels aligned with both
# the JEDI Multipliers/Household Exp sheets and the StatCan standard fill audit.
AIDC_INDUSTRY_MAP: dict[str, str] = {
    "agriculture": "Agriculture",
    "mining": "Mining",
    "construction": "Construction",
    "manufacturing": "Manufacturing",
    "fabricated_metals": "Fabricated Metals",
    "machinery": "Machinery",
    "electrical_equipment": "Electrical Equipment",
    "tcpu": "TCPU",
    "wholesale_trade": "Wholesale Trade",
    "retail_trade": "Retail Trade",
    "fire": "FIRE",
    "misc_services": "Misc. Services",
    "professional_services": "Professional Services",
    "government": "Government",
}

MARGIN_INDUSTRY_MAP: dict[str, str] = {
    **{label: key for key, label in AIDC_INDUSTRY_MAP.items()},
    "Other Manufacturing": "manufacturing",
    "Other Services": "misc_services",
}

# Public, data-center-specific US employment impacts.  The two official state evaluations use
# IMPLAN 2023 and publish direct / indirect / induced Employment, Labor Income, and Value-Added
# from the same run, separately for construction and operations (Tables 3-4 of each source). They
# are more sector-matched than the broad JEDI TCPU/Professional Services proxy. MN and GA retain
# their own ratios; all other states receive the direct-job-weighted pooled benchmark.
# `source_price_year` is each table's own reporting year (MN construction: Table 3, $346.8M in
# 2013 dollars; MN operations: Table 4, $58.8M in 2024 dollars; GA construction/operations: Tables
# 3-4, $3.3B/$715M in 2025 dollars) -- these differ across tables and must be deflated to a common
# basis before MN and GA are pooled. Output multipliers are not included: GA operations' Output
# column is misaligned in the PDF-to-text extraction (`sources/txt/
# Georgia_Audit_DataCenter_TaxExemption_2025.txt`) and could not be verified against the source
# PDF (password-protected); Employment/Labor Income/Value-Added were verified instead by checking
# that each table's own direct+indirect+induced sums match its reported total exactly.
_US_PUBLIC_AUDIT_IMPACTS: dict[str, dict[str, dict[str, object]]] = {
    "MN": {
        "datacenter_construction": {
            "jobs": (2292.0, 507.0, 776.0),
            "earnings_usd": (223_307_000.0, 49_160_000.0, 47_204_000.0),
            "value_added_usd": (303_808_000.0, 73_496_000.0, 93_510_000.0),
            "source_price_year": 2013,
        },
        "datacenter_operations": {
            "jobs": (677.0, 315.0, 385.0),
            "earnings_usd": (57_134_000.0, 25_540_000.0, 25_905_000.0),
            "value_added_usd": (75_698_000.0, 40_819_000.0, 47_784_000.0),
            "source_price_year": 2024,
        },
    },
    "GA": {
        "datacenter_construction": {
            "jobs": (15809.0, 4954.0, 7587.0),
            "earnings_usd": (1_231_869_099.0, 412_242_265.0, 444_499_037.0),
            "value_added_usd": (1_711_951_079.0, 746_365_809.0, 893_176_707.0),
            "source_price_year": 2025,
        },
        "datacenter_operations": {
            "jobs": (1873.0, 1815.0, 1783.0),
            "earnings_usd": (262_314_298.0, 125_838_075.0, 104_443_068.0),
            "value_added_usd": (392_407_516.0, 220_972_405.0, 209_967_071.0),
            "source_price_year": 2025,
        },
    },
}
_US_PUBLIC_AUDIT_SOURCE = (
    "Public data-center industry benchmark: Minnesota LBO Data Center Equipment Exemption "
    "evaluation, Tables 3-4, and Georgia DOAA High-Tech Data Center Equipment Exemption "
    "evaluation, Tables 3-4; both report IMPLAN 2023 direct/indirect/induced Employment, Labor "
    "Income, and Value-Added"
)


def _source_year_to_2022_factor(source_year: int) -> float:
    """Deflator factor from `source_year` USD to the AIDC pipeline's 2022 USD intermediate basis.

    `inputs/financials/deflator.csv` only has entries through 2024; a source year beyond that (GA's
    2025 projected dollars) is treated as 2024 USD -- a <3%/yr approximation immaterial next to the
    multi-fold gap this fallback fixes (the alternative -- leaving GA's monetary fields NaN because
    2025 isn't in the table -- would forfeit the fix entirely for GA's larger, more current audit).
    """
    deflator = pd.read_csv(DEFAULT_DEFLATOR_PATH)
    year_col = "*Dollar.Year" if "*Dollar.Year" in deflator.columns else "Dollar.Year"
    factors = deflator.set_index(pd.to_numeric(deflator[year_col], errors="raise"))["Deflator"]
    lookup_year = min(int(source_year), int(factors.index.max()))
    return float(factors.loc[lookup_year]) / float(factors.loc[2022])


def _append_us_public_datacenter_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Append free, sector-specific data-center job/earnings/value-added ratios for every US
    state/DC (see `_US_PUBLIC_AUDIT_IMPACTS` for sourcing and the 2022-USD deflation this applies
    before MN and GA are pooled for every other state)."""
    regions = sorted(df["region"].astype(str).unique())

    def _deflated_2022(state: str, phase: str, field: str) -> tuple[float, float, float]:
        audit = _US_PUBLIC_AUDIT_IMPACTS[state][phase]
        factor = _source_year_to_2022_factor(audit["source_price_year"])
        return tuple(value * factor for value in audit[field])

    records: list[dict] = []
    for phase in ("datacenter_construction", "datacenter_operations"):
        pooled_jobs = tuple(
            sum(_US_PUBLIC_AUDIT_IMPACTS[state][phase]["jobs"][i] for state in ("MN", "GA"))
            for i in range(3)
        )
        pooled_earnings_2022 = tuple(
            sum(_deflated_2022(state, phase, "earnings_usd")[i] for state in ("MN", "GA"))
            for i in range(3)
        )
        pooled_value_added_2022 = tuple(
            sum(_deflated_2022(state, phase, "value_added_usd")[i] for state in ("MN", "GA"))
            for i in range(3)
        )
        for region in regions:
            if region in _US_PUBLIC_AUDIT_IMPACTS:
                anchor = region
                direct, indirect, induced = _US_PUBLIC_AUDIT_IMPACTS[region][phase]["jobs"]
                earnings_2022 = _deflated_2022(region, phase, "earnings_usd")
                value_added_2022 = _deflated_2022(region, phase, "value_added_usd")
            else:
                anchor = "MN+GA pooled"
                direct, indirect, induced = pooled_jobs
                earnings_2022 = pooled_earnings_2022
                value_added_2022 = pooled_value_added_2022
            records.append(
                {
                    "region": region,
                    "industry": phase,
                    "direct_mult": direct,
                    "indirect_mult": indirect,
                    "induced_mult": induced,
                    "total_to_direct": (direct + indirect + induced) / direct,
                    # These rows' jobs fields are raw reported counts, not per-$1M-spend ratios
                    # (see module docstring). `_metric_per_direct_job`'s `monetary * 1e6 /
                    # direct_jobs` still recovers the correct $/job as long as `monetary` (here,
                    # $M) and `direct_jobs` share this same raw basis, so earnings/value_added are
                    # stored as 2022-USD millions rather than a genuine per-$1M-spend ratio.
                    "direct_earnings_mult": earnings_2022[0] / 1e6,
                    "indirect_earnings_mult": earnings_2022[1] / 1e6,
                    "induced_earnings_mult": earnings_2022[2] / 1e6,
                    "direct_output_mult": float("nan"),
                    "indirect_output_mult": float("nan"),
                    "induced_output_mult": float("nan"),
                    "direct_value_added_mult": value_added_2022[0] / 1e6,
                    "indirect_value_added_mult": value_added_2022[1] / 1e6,
                    "induced_value_added_mult": value_added_2022[2] / 1e6,
                    "multiplier_data_year": 2023,
                    "deflator_source": (
                        "not applicable to job ratios; earnings/value_added deflated via ReEDS "
                        "inputs/financials/deflator.csv to 2022 USD (output still NaN -- GA "
                        "operations' Output column is unverified, see comment above)"
                    ),
                    # Earnings/value_added are pre-deflated to 2022 USD above, so no further
                    # 2022-basis adjustment applies here.
                    "target_2022_factor": 1.0,
                    "pce_share": float("nan"),
                    "pce_source": float("nan"),
                    "source": f"{_US_PUBLIC_AUDIT_SOURCE}; anchor={anchor}",
                }
            )
    return pd.concat([df, pd.DataFrame(records)], ignore_index=True)


# US state full names → two-letter abbreviations (all 50 states + DC)
US_STATE_NAMES: dict[str, str] = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}

# Regex matching the row_key format produced by make_multiplier_row_entries:
#   "Jobs Direct Multipliers :: Construction"
#   "Earnings Direct Multipliers :: Construction"
#   "Output Direct Multipliers :: Construction"
_MULT_ROW_RE = re.compile(
    r"^(?P<metric>Jobs|Earnings|Output|Value Added)\s+"
    r"(?P<effect>Direct|Indirect|Induced)\s+"
    r"Multipliers\s+::\s+(?P<industry>.+)$"
)


# ---------------------------------------------------------------------------
# Low-level XLSM helpers
# ---------------------------------------------------------------------------


def _normalize(text: object) -> str:
    if text is None:
        return ""
    return " ".join(str(text).split())


def _find_header_row(ws, max_scan: int = 30) -> int | None:
    """Return the 1-based row index whose cells contain 'Alabama' and 'United States'."""
    max_col = min(ws.max_column, 100)
    for row in range(1, min(max_scan, ws.max_row) + 1):
        vals = {_normalize(ws.cell(row, col).value) for col in range(1, max_col + 1)}
        if "Alabama" in vals and "United States" in vals:
            return row
    return None


def _state_col_map(ws, header_row: int) -> dict[str, int]:
    """Return {state_abbr: col_index} for every US state found in the header row."""
    mapping: dict[str, int] = {}
    for col in range(1, ws.max_column + 1):
        name = _normalize(ws.cell(header_row, col).value)
        if name in US_STATE_NAMES:
            mapping[US_STATE_NAMES[name]] = col
    return mapping


def _collect_mult_rows(ws) -> dict[tuple[str, str, str], int]:
    """Return {(metric, effect, jedi_industry_name): sheet_row} for Jobs/Earnings/Output rows.

    Scans column 3 for section headers (containing "Multipliers") and industry labels,
    matching the structure produced by canada_workbook_utils.make_multiplier_row_entries.
    """
    rows: dict[tuple[str, str, str], int] = {}
    current_section = ""
    for row in range(1, ws.max_row + 1):
        label = _normalize(ws.cell(row, 3).value)
        if not label:
            continue
        if "Multipliers" in label:
            current_section = label
            continue
        if not current_section:
            continue
        # Skip rows whose column-4 cell is not numeric (sub-headers, blank separators, etc.)
        if not _is_numeric_cell(ws.cell(row, 4).value):
            continue
        row_key = f"{current_section} :: {label}"
        m = _MULT_ROW_RE.match(row_key)
        if m:
            rows[(m.group("metric"), m.group("effect"), m.group("industry"))] = row
    return rows


def _extract_us_pce(wb) -> dict[tuple[str, str], float]:
    """Return {(state_abbr, industry_key): PCE share} from Household Exp."""
    if "Household Exp" not in wb.sheetnames:
        raise ValueError("JEDI workbook has no Household Exp sheet")
    ws = wb["Household Exp"]
    header_row = _find_header_row(ws)
    if header_row is None:
        raise ValueError("Could not locate state headers on Household Exp sheet")
    state_cols = _state_col_map(ws, header_row)
    label_to_key = {label: key for key, label in AIDC_INDUSTRY_MAP.items()}
    values: dict[tuple[str, str], float] = {}
    for row in range(header_row + 1, ws.max_row + 1):
        industry_key = label_to_key.get(_normalize(ws.cell(row, 3).value))
        if industry_key is None:
            continue
        for region, col in state_cols.items():
            value = ws.cell(row, col).value
            if _is_numeric_cell(value):
                values[(region, industry_key)] = float(value)
    return values


def extract_margin_matrix(workbook_path: Path) -> pd.DataFrame:
    """Extract JEDI purchaser-price to producer-industry margins.

    Canada rows intentionally duplicate the public US JEDI matrix and carry an explicit proxy
    quality flag until a Canadian purchaser-to-producer margin source is added.
    """
    wb = openpyxl.load_workbook(
        workbook_path, keep_vba=True, data_only=True, read_only=True
    )
    try:
        if "DefaultData" not in wb.sheetnames:
            raise ValueError("JEDI workbook has no DefaultData sheet")
        ws = wb["DefaultData"]
        marker_row = next(
            row
            for row in range(1, ws.max_row + 1)
            if _normalize(ws.cell(row, 3).value) == "Margins"
        )
        header_row = marker_row + 1
        producer_cols = {
            MARGIN_INDUSTRY_MAP[_normalize(ws.cell(header_row, col).value)]: col
            for col in range(4, ws.max_column + 1)
            if _normalize(ws.cell(header_row, col).value) in MARGIN_INDUSTRY_MAP
        }
        rows: list[dict] = []
        for row in range(header_row + 1, header_row + 15):
            purchaser_label = _normalize(ws.cell(row, 3).value)
            purchaser_key = MARGIN_INDUSTRY_MAP.get(purchaser_label)
            if purchaser_key is None:
                continue
            for producer_key, col in producer_cols.items():
                value = ws.cell(row, col).value
                share = float(value) if _is_numeric_cell(value) else 0.0
                if share == 0.0:
                    continue
                for country, quality in (("USA", "source"), ("CAN", "us_proxy")):
                    rows.append(
                        {
                            "country": country,
                            "purchaser_industry": purchaser_key,
                            "producer_industry": producer_key,
                            "margin_share": share,
                            "source_year": 2014,
                            "quality_flag": quality,
                            "source": (
                                f"JEDI {workbook_path.name} DefaultData margin matrix"
                                + ("; US proxy for Canada" if country == "CAN" else "")
                            ),
                        }
                    )
        result = pd.DataFrame(rows)
        sums = result.groupby(["country", "purchaser_industry"])["margin_share"].sum()
        if not sums.between(0.99999, 1.00001).all():
            raise ValueError(
                f"Margin rows do not sum to 1: {sums[~sums.between(0.99999, 1.00001)]}"
            )
        return result
    finally:
        wb.close()


def _workbook_monetary_basis(wb) -> tuple[int, float, str]:
    """Read multiplier vintage and the exact factor to 2022 from a JEDI workbook."""
    if "Deflators" not in wb.sheetnames:
        raise ValueError("JEDI workbook has no Deflators sheet")
    ws = wb["Deflators"]
    multiplier_year = int(ws["E4"].value)
    target_col = next(
        col for col in range(1, ws.max_column + 1) if ws.cell(11, col).value == 2022
    )
    source_row = next(
        row
        for row in range(12, ws.max_row + 1)
        if _normalize(ws.cell(row, 3).value) == f"{multiplier_year}$"
    )
    factor = float(ws.cell(source_row, target_col).value)
    return (
        multiplier_year,
        factor,
        f"JEDI {wb.properties.title or 'workbook'} Deflators sheet",
    )


def _extract_one_region_industry(
    workbook_path: Path, region: str, industry_key: str, source_label: str
) -> dict | None:
    """Extract a single (region, industry) multiplier record from a fallback workbook.

    Returns None if the workbook, industry rows, or region column can't be resolved, or if the
    Direct Jobs multiplier cell is itself 0/non-numeric there too.
    """
    jedi_name = AIDC_INDUSTRY_MAP[industry_key]
    wb = openpyxl.load_workbook(
        workbook_path, keep_vba=True, data_only=True, read_only=True
    )
    try:
        if "Multipliers" not in wb.sheetnames:
            return None
        ws = wb["Multipliers"]
        multiplier_year, target_factor, deflator_source = _workbook_monetary_basis(wb)
        mult_rows = _collect_mult_rows(ws)
        header_row = _find_header_row(ws)
        if header_row is None:
            return None
        state_cols = _state_col_map(ws, header_row)
        col = state_cols.get(region)
        if col is None:
            return None

        d_row = mult_rows.get(("Jobs", "Direct", jedi_name))
        nd_row = mult_rows.get(("Jobs", "Indirect", jedi_name))
        ni_row = mult_rows.get(("Jobs", "Induced", jedi_name))
        de_row = mult_rows.get(("Earnings", "Direct", jedi_name))
        nde_row = mult_rows.get(("Earnings", "Indirect", jedi_name))
        nie_row = mult_rows.get(("Earnings", "Induced", jedi_name))
        do_row = mult_rows.get(("Output", "Direct", jedi_name))
        ndo_row = mult_rows.get(("Output", "Indirect", jedi_name))
        nio_row = mult_rows.get(("Output", "Induced", jedi_name))
        dva_row = mult_rows.get(("Value Added", "Direct", jedi_name))
        ndva_row = mult_rows.get(("Value Added", "Indirect", jedi_name))
        niva_row = mult_rows.get(("Value Added", "Induced", jedi_name))
        if d_row is None:
            return None

        d_val = ws.cell(d_row, col).value
        if not _is_numeric_cell(d_val) or d_val <= 0:
            return None
        d_val = float(d_val)

        def _cf(row_num: int | None) -> float:
            if row_num is None:
                return float("nan")
            v = ws.cell(row_num, col).value
            return float(v) if _is_numeric_cell(v) else float("nan")

        def _jv(row_num: int | None) -> float:
            if row_num is None:
                return 0.0
            v = ws.cell(row_num, col).value
            return float(v) if _is_numeric_cell(v) else 0.0

        nd_val = _jv(nd_row)
        ni_val = _jv(ni_row)
        return {
            "region": region,
            "industry": industry_key,
            "direct_mult": d_val,
            "indirect_mult": nd_val,
            "induced_mult": ni_val,
            "total_to_direct": (d_val + nd_val + ni_val) / d_val,
            "direct_earnings_mult": _cf(de_row),
            "indirect_earnings_mult": _cf(nde_row),
            "induced_earnings_mult": _cf(nie_row),
            "direct_output_mult": _cf(do_row),
            "indirect_output_mult": _cf(ndo_row),
            "induced_output_mult": _cf(nio_row),
            "direct_value_added_mult": _cf(dva_row),
            "indirect_value_added_mult": _cf(ndva_row),
            "induced_value_added_mult": _cf(niva_row),
            "multiplier_data_year": multiplier_year,
            "deflator_source": deflator_source,
            "target_2022_factor": target_factor,
            "pce_share": float("nan"),
            "pce_source": float("nan"),
            "source": source_label,
        }
    finally:
        wb.close()


def _apply_known_gap_fallbacks(records: list[dict], workbook_dir: Path) -> None:
    """Fill KNOWN_GAP_FALLBACKS entries not already present in *records*, in place."""
    have = {(r["region"], r["industry"]) for r in records}
    for (
        region,
        industry_key,
        fallback_rel_path,
        fallback_source_name,
    ) in KNOWN_GAP_FALLBACKS:
        if (region, industry_key) in have:
            continue
        fallback_path = workbook_dir / fallback_rel_path
        if not fallback_path.exists():
            print(f"  WARNING: known-gap fallback workbook not found: {fallback_path}")
            continue
        source_label = (
            f"JEDI IMPLAN state I-O fallback ({fallback_source_name}) -- "
            f"{DEFAULT_US_SOURCE_WORKBOOK} has a 0/non-numeric Direct Jobs multiplier for "
            f"region={region!r}, industry={industry_key!r}"
        )
        record = _extract_one_region_industry(
            fallback_path, region, industry_key, source_label
        )
        if record is None:
            print(
                f"  WARNING: fallback workbook {fallback_rel_path} also has no usable "
                f"multiplier for region={region!r}, industry={industry_key!r}"
            )
            continue
        print(
            f"  Filled known gap region={region!r}, industry={industry_key!r} from "
            f"{fallback_rel_path}"
        )
        records.append(record)


# ---------------------------------------------------------------------------
# US extraction
# ---------------------------------------------------------------------------


def extract_us_multipliers(workbook_path: Path) -> pd.DataFrame:
    """Extract state-by-state Jobs/Earnings/Output multipliers from a JEDI standard-family XLSM.

    Returns a DataFrame with columns:
        region, industry,
        direct_mult, indirect_mult, induced_mult, total_to_direct,
        direct_earnings_mult, indirect_earnings_mult, induced_earnings_mult,
        direct_output_mult, indirect_output_mult, induced_output_mult,
        source
    """
    print(f"  Loading {workbook_path.name} (data_only=True) ...")
    wb = openpyxl.load_workbook(
        workbook_path, keep_vba=True, data_only=True, read_only=False
    )
    if "Multipliers" not in wb.sheetnames:
        raise ValueError(f"'Multipliers' sheet not found in {workbook_path.name}")
    ws = wb["Multipliers"]
    multiplier_year, target_factor, deflator_source = _workbook_monetary_basis(wb)
    pce_values = _extract_us_pce(wb)

    mult_rows = _collect_mult_rows(ws)
    jobs_rows = {
        (eff, ind): row for (met, eff, ind), row in mult_rows.items() if met == "Jobs"
    }
    if not jobs_rows:
        raise ValueError(
            f"No 'Jobs ... Multipliers :: ...' rows found in {workbook_path.name}"
        )

    header_row = _find_header_row(ws)
    if header_row is None:
        raise ValueError(
            f"Could not find a row containing 'Alabama' and 'United States' "
            f"in the first 30 rows of {workbook_path.name}::Multipliers"
        )

    state_cols = _state_col_map(ws, header_row)
    if not state_cols:
        raise ValueError(
            f"No US state columns found in row {header_row} of {workbook_path.name}"
        )
    earnings_count = sum(1 for (m, _, _) in mult_rows if m == "Earnings")
    output_count = sum(1 for (m, _, _) in mult_rows if m == "Output")
    print(
        f"  Found {len(state_cols)} state columns, {len(jobs_rows)} Jobs rows, "
        f"{earnings_count} Earnings rows, {output_count} Output rows."
    )

    source_name = (
        DEFAULT_US_SOURCE_WORKBOOK
        if workbook_path.name == DEFAULT_US_WORKBOOK
        else workbook_path.name
    )
    source_label = f"JEDI IMPLAN state I-O ({source_name})"
    records: list[dict] = []

    def _cell_float(row_num: int | None, col: int) -> float:
        """Read a cell as float; returns nan when row absent or non-numeric."""
        if row_num is None:
            return float("nan")
        v = ws.cell(row_num, col).value
        return float(v) if _is_numeric_cell(v) else float("nan")

    def _jobs_val(row_num: int | None, col: int) -> float:
        """Read a jobs multiplier cell; defaults to 0.0 when row absent or non-numeric."""
        if row_num is None:
            return 0.0
        v = ws.cell(row_num, col).value
        return float(v) if _is_numeric_cell(v) else 0.0

    for industry_key, jedi_name in AIDC_INDUSTRY_MAP.items():
        d_row = mult_rows.get(("Jobs", "Direct", jedi_name))
        nd_row = mult_rows.get(("Jobs", "Indirect", jedi_name))
        ni_row = mult_rows.get(("Jobs", "Induced", jedi_name))
        de_row = mult_rows.get(("Earnings", "Direct", jedi_name))
        nde_row = mult_rows.get(("Earnings", "Indirect", jedi_name))
        nie_row = mult_rows.get(("Earnings", "Induced", jedi_name))
        do_row = mult_rows.get(("Output", "Direct", jedi_name))
        ndo_row = mult_rows.get(("Output", "Indirect", jedi_name))
        nio_row = mult_rows.get(("Output", "Induced", jedi_name))
        dva_row = mult_rows.get(("Value Added", "Direct", jedi_name))
        ndva_row = mult_rows.get(("Value Added", "Indirect", jedi_name))
        niva_row = mult_rows.get(("Value Added", "Induced", jedi_name))

        if d_row is None:
            print(
                f"  WARNING: 'Jobs Direct Multipliers :: {jedi_name}' not found; "
                f"skipping industry '{industry_key}'"
            )
            continue
        if nd_row is None:
            print(
                f"  WARNING: Indirect row missing for '{jedi_name}'; indirect_mult set to 0"
            )
        if ni_row is None:
            print(
                f"  WARNING: Induced row missing for '{jedi_name}'; induced_mult set to 0"
            )

        for abbr, col in sorted(state_cols.items()):
            d_val = ws.cell(d_row, col).value
            known_gap = any(
                region == abbr and key == industry_key
                for region, key, _, _ in KNOWN_GAP_FALLBACKS
            )
            if (not _is_numeric_cell(d_val) or float(d_val) <= 0) and known_gap:
                continue
            # Retain genuine zero-direct sectors so every state has a complete 14-industry
            # schema.  IOSystem safely returns zero direct effects for these structurally tiny
            # sectors; they remain auditable instead of disappearing from coverage checks.
            d_val = (
                float(d_val) if _is_numeric_cell(d_val) and float(d_val) > 0 else 0.0
            )
            nd_val = _jobs_val(nd_row, col)
            ni_val = _jobs_val(ni_row, col)

            records.append(
                {
                    "region": abbr,
                    "industry": industry_key,
                    "direct_mult": d_val,
                    "indirect_mult": nd_val,
                    "induced_mult": ni_val,
                    "total_to_direct": (
                        (d_val + nd_val + ni_val) / d_val if d_val > 0 else float("nan")
                    ),
                    "direct_earnings_mult": _cell_float(de_row, col),
                    "indirect_earnings_mult": _cell_float(nde_row, col),
                    "induced_earnings_mult": _cell_float(nie_row, col),
                    "direct_output_mult": _cell_float(do_row, col),
                    "indirect_output_mult": _cell_float(ndo_row, col),
                    "induced_output_mult": _cell_float(nio_row, col),
                    "direct_value_added_mult": _cell_float(dva_row, col),
                    "indirect_value_added_mult": _cell_float(ndva_row, col),
                    "induced_value_added_mult": _cell_float(niva_row, col),
                    "multiplier_data_year": multiplier_year,
                    "deflator_source": deflator_source,
                    "target_2022_factor": target_factor,
                    "pce_share": pce_values.get((abbr, industry_key), float("nan")),
                    "pce_source": (
                        f"JEDI {source_name} Household Exp sheet; 2014 IMPLAN state PCE"
                    ),
                    "source": source_label,
                }
            )

    wb.close()
    if not records:
        raise ValueError("No valid multiplier records extracted from the US workbook.")
    _apply_known_gap_fallbacks(records, workbook_path.parent)
    result = pd.DataFrame(records)
    # A narrowly scoped fallback row may come from a different workbook; PCE remains sourced from
    # the primary, internally consistent Household Exp table.
    result["pce_share"] = [
        pce_values.get((str(row.region), str(row.industry)), row.pce_share)
        for row in result.itertuples()
    ]
    result["pce_source"] = result["pce_source"].fillna(
        f"JEDI {source_name} Household Exp sheet; 2014 IMPLAN state PCE"
    )
    return _append_us_public_datacenter_rows(result)


# ---------------------------------------------------------------------------
# Canada extraction
# ---------------------------------------------------------------------------


def extract_canada_multipliers() -> pd.DataFrame:
    """Read province-level Jobs/Earnings/Output multipliers from StatCan fill audit CSVs.

    Expects CSVs under:
        JEDI_postprocess/Canada_data/can_source_data/filled/<ABBR>/<ABBR>_fill_values.csv

    Returns empty DataFrame if the filled/ directory is missing (with a guidance message).
    The CSV columns used: sheet_name, row_key, status, value, metric, effect, base_industry.
    """
    filled_dir = CANADA_DATA_DIR / "can_source_data" / "filled"
    if not filled_dir.exists():
        print(
            "  WARNING: Canada filled/ directory not found:\n"
            f"    {filled_dir}\n"
            "  Run Canada_data/can_source_data/build_canada_statcan_fill.py "
            "--all-provinces --output-audit first.\n"
            "  Skipping Canada province multipliers."
        )
        return pd.DataFrame()

    jedi_to_key: dict[str, str] = {v: k for k, v in AIDC_INDUSTRY_MAP.items()}
    records: list[dict] = []

    for prov_dir in sorted(filled_dir.iterdir()):
        if not prov_dir.is_dir():
            continue
        abbr = prov_dir.name
        # Province dirs are exactly two uppercase letters (AB, BC, ON, …)
        if len(abbr) != 2 or not abbr.isupper() or not abbr.isalpha():
            continue
        fill_csv = prov_dir / f"{abbr}_fill_values.csv"
        if not fill_csv.exists():
            print(
                f"  WARNING: {fill_csv.name} not found in {prov_dir}; skipping {abbr}"
            )
            continue

        df = pd.read_csv(fill_csv)
        pce_df = pd.read_csv(fill_csv)
        pce_mask = (
            pce_df.get("sheet_name", pd.Series()) == "standard_household_exp"
        ) & (
            pce_df.get("status", pd.Series()).isin(["strictly_filled", "proxy_filled"])
        )
        pce_by_industry = {
            jedi_to_key[str(row["row_key"]).strip()]: float(row["value"])
            for _, row in pce_df.loc[pce_mask].iterrows()
            if str(row.get("row_key", "")).strip() in jedi_to_key
        }
        # Keep Jobs/Earnings/Output multipliers from the standard sheet with a resolved status
        mask = (
            (df.get("sheet_name", pd.Series()) == "standard_multipliers")
            & (
                df.get("metric", pd.Series()).isin(
                    ["Jobs", "Earnings", "Output", "Value Added"]
                )
            )
            & (df.get("effect", pd.Series()).isin(["Direct", "Indirect", "Induced"]))
            & (df.get("status", pd.Series()).isin(["strictly_filled", "proxy_filled"]))
        )
        df = df[mask].copy()
        if df.empty:
            print(
                f"  WARNING: No usable multiplier rows in {fill_csv.name}; skipping {abbr}"
            )
            continue

        # Pivot to {(metric, industry, effect): value}
        by_triplet: dict[tuple[str, str, str], float] = {}
        for _, row in df.iterrows():
            met = str(row.get("metric", "")).strip()
            ind = str(row.get("base_industry", "")).strip()
            eff = str(row.get("effect", "")).strip()
            if (
                met in ("Jobs", "Earnings", "Output", "Value Added")
                and ind in jedi_to_key
                and eff in ("Direct", "Indirect", "Induced")
            ):
                by_triplet[(met, ind, eff)] = float(row["value"])

        # Collect per industry
        for jedi_name, industry_key in jedi_to_key.items():
            d_val = by_triplet.get(("Jobs", jedi_name, "Direct"))
            if d_val is None or d_val <= 0:
                continue
            nd_val = by_triplet.get(("Jobs", jedi_name, "Indirect"), 0.0)
            ni_val = by_triplet.get(("Jobs", jedi_name, "Induced"), 0.0)
            records.append(
                {
                    "region": abbr,
                    "industry": industry_key,
                    "direct_mult": d_val,
                    "indirect_mult": nd_val,
                    "induced_mult": ni_val,
                    "total_to_direct": (d_val + nd_val + ni_val) / d_val,
                    "direct_earnings_mult": by_triplet.get(
                        ("Earnings", jedi_name, "Direct"), float("nan")
                    ),
                    "indirect_earnings_mult": by_triplet.get(
                        ("Earnings", jedi_name, "Indirect"), float("nan")
                    ),
                    "induced_earnings_mult": by_triplet.get(
                        ("Earnings", jedi_name, "Induced"), float("nan")
                    ),
                    "direct_output_mult": by_triplet.get(
                        ("Output", jedi_name, "Direct"), float("nan")
                    ),
                    "indirect_output_mult": by_triplet.get(
                        ("Output", jedi_name, "Indirect"), float("nan")
                    ),
                    "induced_output_mult": by_triplet.get(
                        ("Output", jedi_name, "Induced"), float("nan")
                    ),
                    "direct_value_added_mult": by_triplet.get(
                        ("Value Added", jedi_name, "Direct"), float("nan")
                    ),
                    "indirect_value_added_mult": by_triplet.get(
                        ("Value Added", jedi_name, "Indirect"), float("nan")
                    ),
                    "induced_value_added_mult": by_triplet.get(
                        ("Value Added", jedi_name, "Induced"), float("nan")
                    ),
                    "multiplier_data_year": 2022,
                    "deflator_source": "Statistics Canada 2022 input-output multipliers",
                    "target_2022_factor": 1.0,
                    "pce_share": pce_by_industry.get(industry_key, float("nan")),
                    "pce_source": (
                        "Statistics Canada Table 36-10-0478-01 via "
                        "build_canada_statcan_fill.py"
                    ),
                    "source": "StatCan 36-10-0595-01 via build_canada_statcan_fill.py",
                }
            )

    detail = _extract_canada_datacenter_detail_rows()
    if not detail.empty:
        records.extend(detail.to_dict("records"))

    if not records:
        print("  No Canada province records extracted.")
    return pd.DataFrame(records)


_CAN_PROVINCE_ABBR = {
    "Alberta": "AB",
    "British Columbia": "BC",
    "Manitoba": "MB",
    "New Brunswick": "NB",
    "Newfoundland and Labrador": "NL",
    "Nova Scotia": "NS",
    "Ontario": "ON",
    "Prince Edward Island": "PE",
    "Quebec": "QC",
    "Saskatchewan": "SK",
}
_CAN_DATACENTER_INDUSTRIES = {
    "Non-residential building construction [BS23B000]": "datacenter_construction",
    (
        "Computing infrastructure providers, data processing, web hosting, and related "
        "services [BS518000]"
    ): "datacenter_operations",
}
_CAN_DETAIL_VARIABLES = {
    "Jobs": "jobs",
    "Labour income": "earnings",
    "Output": "output",
    "Gross domestic product (GDP) at basic prices": "value_added",
}
_CAN_EFFECTS = {
    "Direct multiplier": "direct",
    "Indirect multiplier": "indirect",
    "Induced multiplier": "induced",
}


def _statcan_product_to_jedi_industry(product: object) -> str | None:
    """Map a StatCan product code to the standard 14-industry JEDI aggregation."""
    match = re.search(r"\[([A-Z0-9]+)\]$", str(product))
    if not match:
        return None
    code = match.group(1)
    if code.startswith("PRM") or code == "ENE221100":
        return None
    base = code[3:] if code.startswith(("MPS", "MPG")) else code
    rules = (
        ("fabricated_metals", ("332",)),
        ("machinery", ("333",)),
        ("electrical_equipment", ("335",)),
        ("agriculture", ("111", "112", "113", "114", "115")),
        ("mining", ("211", "212", "213")),
        ("construction", ("23",)),
        ("wholesale_trade", ("41",)),
        ("retail_trade", ("44", "45")),
        ("tcpu", ("22", "48", "49", "51")),
        ("fire", ("52", "53", "55")),
        ("professional_services", ("54",)),
        ("misc_services", ("56", "61", "71", "72", "81")),
        ("government", ("91",)),
        ("manufacturing", ("31", "32", "33")),
    )
    for industry, prefixes in rules:
        if any(base.startswith(prefix) for prefix in prefixes):
            return industry
    if code.startswith("ENE"):
        return "mining"
    return None


def extract_canada_datacenter_operating_profile() -> pd.DataFrame:
    """Derive the non-electric BS518000 input mix used by the Canada spend profile."""
    source_csv = (
        CANADA_DATA_DIR / "can_source_data" / "statcan_36100478" / "36100478.csv"
    )
    if not source_csv.exists():
        print(f"  WARNING: StatCan supply-use file missing: {source_csv}")
        return pd.DataFrame()
    usecols = [
        "REF_DATE",
        "GEO",
        "Supply and use",
        "Valuation",
        "Industry",
        "Product",
        "VALUE",
    ]
    selected = []
    industry_label = (
        "Computing infrastructure providers, data processing, web hosting, and related "
        "services [BS518000]"
    )
    for chunk in pd.read_csv(source_csv, usecols=usecols, chunksize=250_000):
        mask = (
            chunk["REF_DATE"].eq(2022)
            & chunk["GEO"].eq("Canada")
            & chunk["Supply and use"].eq("Use")
            & chunk["Valuation"].eq("Purchaser price")
            & chunk["Industry"].eq(industry_label)
        )
        selected.append(chunk.loc[mask])
    data = pd.concat(selected, ignore_index=True)
    data = data[data["VALUE"].fillna(0).gt(0)].copy()
    data["jedi_industry"] = data["Product"].map(_statcan_product_to_jedi_industry)
    excluded_labels = {"Total products", "Gross value-added at basic prices"}
    eligible = data[~data["Product"].isin(excluded_labels)].copy()
    primary = eligible["Product"].astype(str).str.contains(r"\[PRM", regex=True)
    electricity = eligible["Product"].astype(str).str.endswith("[ENE221100]")
    intermediate = eligible[~primary & ~electricity]
    mapped = intermediate.dropna(subset=["jedi_industry"])
    grouped = mapped.groupby("jedi_industry", as_index=False)["VALUE"].sum()
    mapped_total = float(grouped["VALUE"].sum())
    unmapped_total = float(
        intermediate.loc[intermediate["jedi_industry"].isna(), "VALUE"].sum()
    )
    grouped["input_value_cad_thousands"] = grouped.pop("VALUE")
    grouped["non_electric_input_share"] = (
        grouped["input_value_cad_thousands"] / mapped_total
    )
    grouped["cost_share_of_total_operating"] = (
        grouped["non_electric_input_share"] * 0.45
    )
    grouped["mapped_input_total_cad_thousands"] = mapped_total
    grouped["unmapped_excluded_cad_thousands"] = unmapped_total
    grouped["source_year"] = 2022
    grouped["quality_flag"] = "statcan_national_proxy"
    grouped["source"] = (
        "Statistics Canada Table 36-10-0478-01, Canada, 2022, BS518000, Use at "
        "purchaser prices; excludes primary inputs, electricity, and unmapped imputed services"
    )
    return grouped.sort_values("jedi_industry").reset_index(drop=True)


def _extract_canada_datacenter_detail_rows() -> pd.DataFrame:
    """Extract free 2022 StatCan data-center-specific province multipliers.

    The raw public table is already archived by the Canada JEDI build.  Reading in chunks avoids
    loading the full multi-year detail cube into memory.
    """
    source_csv = (
        CANADA_DATA_DIR / "can_source_data" / "statcan_36100595" / "36100595.csv"
    )
    if not source_csv.exists():
        print(f"  WARNING: StatCan detail multiplier file missing: {source_csv}")
        return pd.DataFrame()

    usecols = [
        "REF_DATE",
        "GEO",
        "Multiplier type",
        "Variable",
        "Geographical coverage",
        "Industry",
        "VALUE",
    ]
    selected = []
    for chunk in pd.read_csv(source_csv, usecols=usecols, chunksize=300_000):
        mask = (
            chunk["REF_DATE"].eq(2022)
            & chunk["GEO"].isin(_CAN_PROVINCE_ABBR)
            & chunk["Geographical coverage"].eq("Within province")
            & chunk["Industry"].isin(_CAN_DATACENTER_INDUSTRIES)
            & chunk["Variable"].isin(_CAN_DETAIL_VARIABLES)
            & chunk["Multiplier type"].isin(_CAN_EFFECTS)
        )
        selected.append(chunk.loc[mask])
    data = pd.concat(selected, ignore_index=True)
    records = []
    for (province, industry_label), group in data.groupby(["GEO", "Industry"]):
        values = {
            (
                _CAN_DETAIL_VARIABLES[str(row["Variable"])],
                _CAN_EFFECTS[str(row["Multiplier type"])],
            ): float(row["VALUE"])
            for _, row in group.iterrows()
        }
        direct = values.get(("jobs", "direct"))
        if direct is None or direct <= 0:
            continue
        indirect = values.get(("jobs", "indirect"), 0.0)
        induced = values.get(("jobs", "induced"), 0.0)
        record = {
            "region": _CAN_PROVINCE_ABBR[province],
            "industry": _CAN_DATACENTER_INDUSTRIES[industry_label],
            "direct_mult": direct,
            "indirect_mult": indirect,
            "induced_mult": induced,
            "total_to_direct": (direct + indirect + induced) / direct,
            "multiplier_data_year": 2022,
            "deflator_source": "Statistics Canada 2022 input-output multipliers",
            "target_2022_factor": 1.0,
            "pce_share": float("nan"),
            "pce_source": float("nan"),
            "source": (
                "Statistics Canada Table 36-10-0595-01, 2022, within-province, "
                f"{industry_label}"
            ),
        }
        for metric in ("earnings", "output", "value_added"):
            for effect in ("direct", "indirect", "induced"):
                record[f"{effect}_{metric}_mult"] = values.get(
                    (metric, effect), float("nan")
                )
        records.append(record)
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--workbook",
        default=DEFAULT_US_WORKBOOK,
        help=f"JEDI US workbook filename under jedi_us/ (default: {DEFAULT_US_WORKBOOK})",
    )
    p.add_argument(
        "--no-canada",
        action="store_true",
        help="Skip Canada province extraction (useful when filled/ CSVs are not yet available).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=SHARED_DATA_DIR,
        help=f"Directory for output CSVs (default: {SHARED_DATA_DIR})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wb_path = JEDI_US_DIR / args.workbook
    if not wb_path.exists():
        raise FileNotFoundError(f"US workbook not found: {wb_path}")

    # --- US ---
    print("Extracting US state multipliers ...")
    us_df = extract_us_multipliers(wb_path)
    us_out = args.output_dir / "jedi_state_io_multipliers_us.csv"
    us_df.to_csv(us_out, index=False)
    print(f"  Wrote {len(us_df)} rows -> {us_out}")

    margin_df = extract_margin_matrix(wb_path)
    margin_out = args.output_dir / "jedi_purchaser_to_producer_margins.csv"
    margin_df.to_csv(margin_out, index=False)
    print(f"  Wrote {len(margin_df)} rows -> {margin_out}")

    # --- Canada ---
    if not args.no_canada:
        print("Extracting Canada province multipliers ...")
        can_df = extract_canada_multipliers()
        can_out = args.output_dir / "jedi_province_io_multipliers_can.csv"
        can_df.to_csv(can_out, index=False)
        print(f"  Wrote {len(can_df)} rows -> {can_out}")
        can_ops_profile = extract_canada_datacenter_operating_profile()
        can_ops_out = args.output_dir / "canada_datacenter_operating_input_shares.csv"
        can_ops_profile.to_csv(can_ops_out, index=False)
        print(f"  Wrote {len(can_ops_profile)} rows -> {can_ops_out}")

    print("Done.")


if __name__ == "__main__":
    main()
