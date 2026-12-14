"""Compute Canadian local_gas_share_pct / local_coal_share_pct from StatCan Table 25-10-0030-01
and write the results into canada_local_gas_share_patch.csv / canada_local_coal_share_patch.csv.

Methodology (the "LocalSourceShare" / pool-mix approach recommended in gpt_response.md, section
五 / 指标1): for each province and fuel, treat the whole provincial fuel pool as a mix of
in-province production, imports, and net inflows, and use the production share of that pool as
a proxy for the share of power-plant fuel that is locally sourced (proportional-pooling
assumption -- StatCan does not publish a power-sector-only breakdown of fuel origin):

    LocalShare = Production / (Production + Imports + max(Inter-regional transfers, 0)
                                + max(-Stock variation, 0))

For each province/fuel this script picks the most recent year (going back from 2024) where the
denominator is computable and > 0, so a temporary zero-production year does not wipe out an
otherwise-valid recent estimate. Source data: JEDI_postprocess/Canada_data_patch/can_source_data/
statcan_25100030/25100030.csv, downloaded via download_statcan_25100030.py
(StatCan Table 25-10-0030-01, "Supply and demand of primary and secondary energy in natural
units, annual").

Known data-quality issues called out in gpt_response.md that this script overrides manually
rather than trusting the raw pool-mix formula:

- Newfoundland and Labrador, natural gas: the province's only "production" is offshore
  associated gas that is reinjected/flared at the platform and never enters NL's gas market
  (no in-province gas pipeline network). Forced to 0% regardless of the raw Production figure.
- Provinces with no natural gas or coal system at all (StatCan reports no data in any supply/
  demand row for that fuel, e.g. Prince Edward Island for both fuels): forced to 0% (there is no
  way to be supplied locally because there is no local fuel system), flagged in notes.

This script does not modify LoCaTED/ (kept read-only as a reference project); it only edits the
two patch CSVs in this directory. Re-run after re-downloading 25100030.csv to refresh the
estimates.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PATCH_DIR = Path(__file__).resolve().parent
SOURCE_CSV = PATCH_DIR / "can_source_data" / "statcan_25100030" / "25100030.csv"

GAS_PATCH = PATCH_DIR / "canada_local_gas_share_patch.csv"
COAL_PATCH = PATCH_DIR / "canada_local_coal_share_patch.csv"

PROVINCES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
}

POOL_CHARACTERISTICS = ["Production", "Imports", "Inter-regional transfers", "Stock variation"]

# Forced overrides: (province_abbr) -> (share_pct, reason). These take priority over the
# computed pool-mix value. See module docstring / gpt_response.md for the rationale.
GAS_OVERRIDES = {
    "NL": (
        0.0,
        "StatCan 'Production' for NL natural gas is offshore associated gas that is reinjected "
        "or flared at the platform; it never enters a provincial gas market (NL has no natural "
        "gas pipeline distribution network), so the raw pool-mix figure is not usable. Forced to 0% "
        "per gpt_response.md guidance.",
    ),
}
COAL_OVERRIDES: dict[str, tuple[float, str]] = {}

# Extra context appended to the auto-generated note for specific (fuel, province) pairs where
# the raw pool-mix number, while numerically computed correctly, needs domain context to
# interpret (see gpt_response.md section 四 "省份与替代假设建议"). These do NOT change the
# computed value, only the notes column.
EXTRA_NOTES = {
    ("Total coal, primary energy", "BC"): (
        "StatCan stopped reporting a province-level 'Production' figure for BC total coal in this "
        "table after 2010 (likely confidentiality suppression with few reporters), so this value "
        "is computed from 2010 data, not a recent year -- treat as stale. Also note BC's coal "
        "output is overwhelmingly metallurgical (export-grade) coal, not thermal coal for BC's own "
        "(very limited) power generation, so a high pool-mix share here does not necessarily mean "
        "BC power plants actually burn locally mined coal; verify against current BC coal-fired "
        "generation (if any) before using this number for an active build event."
    ),
    ("Total coal, primary energy", "SK"): (
        "Computed from 2010 data because StatCan stopped reporting SK 'Production' for total coal "
        "after 2010 in this table -- treat as stale, though directionally it matches public "
        "knowledge that SaskPower's lignite coal plants (Boundary Dam, Shand, Poplar River) are "
        "mine-mouth facilities supplied directly by adjacent Estevan/Coronach-area lignite mines, "
        "so a high local share is plausible. Re-verify with StatCan Table 25-10-0046-01 (coal "
        "production) if a current-year estimate is needed."
    ),
    ("Total coal, primary energy", "NB"): (
        "Computed from 2009 data (last year with a reported NB coal 'Production' figure). NB's "
        "Minto coal mine closed around 2010, so this share should NOT be applied to years after "
        "the mine closure; for those years the local share is effectively 0%."
    ),
    ("Total coal, primary energy", "NS"): (
        "Computed from 2015 data (last year with a reported NS coal 'Production' figure in this "
        "table). Nova Scotia has continued to have small-scale local coal production since "
        "(e.g. Stellarton supplying the Trenton station) per gpt_response.md, so 100% local share "
        "for years with active NS coal generation is plausible but should be re-verified for the "
        "specific build year, since this table's reporting gap means more recent NS-specific "
        "production data was not available to this script."
    ),
}


def latest_pool_share(df: pd.DataFrame, province_name: str, fuel_type: str) -> tuple[float | None, int | None, str]:
    sub = df[(df["GEO"] == province_name) & (df["Fuel type"] == fuel_type)]
    if sub.empty:
        return None, None, "no_data_in_table"

    piv = sub[sub["Supply and demand characteristics"].isin(POOL_CHARACTERISTICS)].pivot_table(
        index="REF_DATE", columns="Supply and demand characteristics", values="VALUE"
    )
    for col in POOL_CHARACTERISTICS:
        if col not in piv.columns:
            piv[col] = float("nan")
    production_reported = piv["Production"].notna()
    piv = piv.fillna(0.0)

    piv["denominator"] = (
        piv["Production"]
        + piv["Imports"]
        + piv["Inter-regional transfers"].clip(lower=0.0)
        + (-piv["Stock variation"]).clip(lower=0.0)
    )

    valid = piv[piv["denominator"] > 0]
    if valid.empty:
        return None, None, "zero_production_and_zero_net_inflows_all_years"

    # Some provinces/fuels (e.g. BC, SK total coal) stop having StatCan report a "Production"
    # figure in recent years (likely confidentiality suppression with few reporters), even
    # though the fuel pool itself is still active via imports/transfers. Picking the most recent
    # such year would silently read as "0% local" for the wrong reason (missing data, not zero
    # production). Prefer the most recent year that actually has a reported Production value;
    # only fall back to a year with no reported Production if none exists at all.
    with_production = valid[production_reported.reindex(valid.index, fill_value=False)]
    candidates = with_production if not with_production.empty else valid
    candidates = candidates.sort_index(ascending=False)

    latest_year = int(candidates.index[0])
    row = candidates.iloc[0]
    share_pct = float(row["Production"] / row["denominator"] * 100.0)
    share_pct = max(0.0, min(100.0, share_pct))
    basis = "statcan_25100030_pool_mix" if not with_production.empty else "statcan_25100030_pool_mix_zero_recorded_production"
    return share_pct, latest_year, basis


def build_rows(df: pd.DataFrame, fuel_type: str, overrides: dict[str, tuple[float, str]], value_col: str) -> list[dict]:
    rows = []
    for province, province_name in PROVINCES.items():
        if province in overrides:
            share_pct, reason = overrides[province]
            rows.append(
                {
                    "province": province,
                    "province_name": province_name,
                    value_col: round(share_pct, 3),
                    "data_basis": "manual_override",
                    "source_year": "",
                    "notes": reason,
                }
            )
            continue

        share_pct, year, basis = latest_pool_share(df, province_name, fuel_type)
        if share_pct is None:
            rows.append(
                {
                    "province": province,
                    "province_name": province_name,
                    value_col: 0.0,
                    "data_basis": basis,
                    "source_year": "",
                    "notes": (
                        f"StatCan Table 25-10-0030-01 has no usable Production/Imports/transfers "
                        f"data for {fuel_type} in {province_name} in any year (no local fuel system "
                        "or production never reported); set to 0%."
                    ),
                }
            )
            continue

        note = (
            f"StatCan Table 25-10-0030-01, {province_name}, {fuel_type}, REF_DATE={year}: "
            "LocalShare = Production / (Production + Imports + max(transfers,0) + "
            "max(-stock_variation,0)), the province-wide fuel-pool proxy recommended in "
            "gpt_response.md (proportional-pooling assumption; StatCan does not publish a "
            "power-sector-only fuel-origin breakdown). Review before treating as final."
        )
        extra = EXTRA_NOTES.get((fuel_type, province))
        if extra:
            note = f"{note} {extra}"

        rows.append(
            {
                "province": province,
                "province_name": province_name,
                value_col: round(share_pct, 3),
                "data_basis": basis,
                "source_year": year,
                "notes": note,
            }
        )
    return rows


def main() -> None:
    df = pd.read_csv(SOURCE_CSV)

    gas_rows = build_rows(df, "Natural gas, primary energy", GAS_OVERRIDES, "local_gas_share_pct")
    pd.DataFrame(gas_rows).to_csv(GAS_PATCH, index=False)

    coal_rows = build_rows(df, "Total coal, primary energy", COAL_OVERRIDES, "local_coal_share_pct")
    pd.DataFrame(coal_rows).to_csv(COAL_PATCH, index=False)

    print(f"Wrote {GAS_PATCH}")
    print(pd.DataFrame(gas_rows)[["province", "local_gas_share_pct", "data_basis", "source_year"]])
    print()
    print(f"Wrote {COAL_PATCH}")
    print(pd.DataFrame(coal_rows)[["province", "local_coal_share_pct", "data_basis", "source_year"]])


if __name__ == "__main__":
    main()
