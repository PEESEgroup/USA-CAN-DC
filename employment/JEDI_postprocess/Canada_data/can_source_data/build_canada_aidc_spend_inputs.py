#!/usr/bin/env python3
"""Build compact, province-specific Canada AIDC spending inputs from public data.

Inputs are archived StatCan cubes plus the published Hydro-Quebec large-power comparison.
Outputs are deterministic runtime CSVs under ``employment/shared_data``.  No Excel or network
access is required by the AIDC runtime.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


HERE = Path(__file__).resolve().parent
EMPLOYMENT = HERE.parents[2]
SHARED = EMPLOYMENT / "shared_data"
PROVINCES = {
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
BS518 = (
    "Computing infrastructure providers, data processing, web hosting, and related "
    "services [BS518000]"
)
SUPPLY_SUMMARIES = {
    "Total supply at purchasers' prices",
    "Trade margins",
    "Transportation, gas and storage margins",
    "Taxes on products",
    "Total supply at basic prices",
    "Total industries",
    "International imports [INTIM000]",
    "Interprovincial imports [IPTIM000]",
}
QUALITY_ORDER = {
    "capacity_anchor": 0,
    "province_exact": 0,
    "province_modelled": 1,
    "canada_proxy": 2,
    "unresolved": 3,
}
FX_CAD_PER_USD_2022 = 1.3013
HYDRO_QUEBEC_2024_BILLS = {
    "AB": [3_190_710.87, 3_400_335.12],
    "BC": [1_994_755.42],
    "MB": [1_558_715.04],
    "NB": [2_860_940.00],
    "NL": [2_073_232.00],
    "NS": [3_885_701.83],
    "ON": [3_243_464.14, 3_291_629.55],
    "PE": [3_362_720.00],
    "QC": [1_661_515.50],
    "SK": [2_461_848.10],
}
LARGE_POWER_MONTHLY_MWH = 30_600.0
DC_EQUIPMENT_TO_CONSTRUCTION = 3.40


def extract_code(label: object) -> str | None:
    match = re.search(r"\[([A-Z0-9]+)\]$", str(label))
    return match.group(1) if match else None


def load_mapping(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def map_product(code: str | None, mapping: dict) -> str | None:
    if not isinstance(code, str) or not code or code.startswith("PRM"):
        return None
    for prefix, industry in mapping["product_prefix_to_jedi"].items():
        if code.startswith(prefix):
            return industry
    return None


def read_supply_use(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    usecols = [
        "REF_DATE",
        "GEO",
        "Supply and use",
        "Valuation",
        "Industry",
        "Product",
        "VALUE",
        "STATUS",
    ]
    supply_parts: list[pd.DataFrame] = []
    operations_parts: list[pd.DataFrame] = []
    geos = set(PROVINCES) | {"Canada"}
    for chunk in pd.read_csv(
        path, usecols=usecols, chunksize=250_000, low_memory=False
    ):
        base = chunk["REF_DATE"].eq(2022) & chunk["GEO"].isin(geos)
        supply = (
            base
            & chunk["Supply and use"].eq("Supply")
            & chunk["Valuation"].eq("Basic price")
            & chunk["Industry"].isin(SUPPLY_SUMMARIES)
        )
        operations = (
            base
            & chunk["Supply and use"].eq("Use")
            & chunk["Valuation"].eq("Basic price")
            & chunk["Industry"].eq(BS518)
        )
        if supply.any():
            supply_parts.append(chunk.loc[supply])
        if operations.any():
            operations_parts.append(chunk.loc[operations])
    return (
        pd.concat(supply_parts, ignore_index=True),
        pd.concat(operations_parts, ignore_index=True),
    )


def supply_pivot(supply: pd.DataFrame) -> pd.DataFrame:
    data = supply.copy()
    data["statcan_product"] = data["Product"].map(extract_code)
    pivot = data.pivot_table(
        index=["GEO", "statcan_product", "Product"],
        columns="Industry",
        values="VALUE",
        aggfunc="sum",
    ).reset_index()
    pivot.columns.name = None
    return pivot


def build_local_shares(
    supply: pd.DataFrame, trade_path: Path, mapping: dict
) -> tuple[pd.DataFrame, list[dict]]:
    trade = pd.read_csv(trade_path, low_memory=False)
    trade = trade[
        trade["REF_DATE"].eq(2022) & trade["Prices"].eq("Current prices")
    ].copy()
    trade["statcan_product"] = trade["Product"].map(extract_code)
    trade["exporter"] = trade["GEO"].str.replace(", exporting", "", regex=False)
    trade["importer"] = trade["Geography, importing"].str.replace(
        ", importing", "", regex=False
    )
    supply = supply_pivot(supply)
    records: list[dict] = []
    gaps: list[dict] = []
    for province, region in PROVINCES.items():
        province_supply = supply[supply["GEO"].eq(province)]
        for row in province_supply.itertuples(index=False):
            code = row.statcan_product
            product_trade = trade[trade["statcan_product"].eq(code)]
            imports = float(
                product_trade.loc[product_trade["importer"].eq(province), "VALUE"].sum()
            )
            exports = float(
                product_trade.loc[product_trade["exporter"].eq(province), "VALUE"].sum()
            )
            output = (
                float(getattr(row, "Total_industries", np.nan))
                if hasattr(row, "Total_industries")
                else np.nan
            )
            basic = (
                float(getattr(row, "Total_supply_at_basic_prices", np.nan))
                if hasattr(row, "Total_supply_at_basic_prices")
                else np.nan
            )
            # itertuples sanitizes spaces unpredictably; retrieve by the original columns.
            source_row = province_supply[
                province_supply["statcan_product"].eq(code)
            ].iloc[0]
            output = float(source_row.get("Total industries", np.nan))
            basic = float(source_row.get("Total supply at basic prices", np.nan))
            has_trade = not product_trade.empty
            if has_trade and np.isfinite(output):
                local_absorption = max(output - exports, 0.0)
                denominator = local_absorption + imports
                if denominator > 0:
                    share = local_absorption / denominator
                    quality = (
                        "province_exact" if output >= exports else "province_modelled"
                    )
                    method = "output_minus_exports_over_absorption"
                else:
                    share = np.nan
                    quality = "unresolved"
                    method = "zero_destination_supply"
            elif np.isfinite(output) and np.isfinite(basic) and basic > 0:
                local_absorption = output
                denominator = basic
                share = min(max(output / basic, 0.0), 1.0)
                quality = "province_modelled"
                method = "sut_local_output_over_basic_supply"
            else:
                local_absorption = np.nan
                denominator = np.nan
                share = np.nan
                quality = "unresolved"
                method = "unresolved"
                gaps.append(
                    {
                        "region": region,
                        "data_element": "local_share",
                        "key": code,
                        "quality_flag": quality,
                        "reason": "No usable provincial supply or trade-flow denominator",
                    }
                )
            if quality == "unresolved" and not any(
                gap["region"] == region and gap["key"] == code for gap in gaps[-1:]
            ):
                gaps.append(
                    {
                        "region": region,
                        "data_element": "local_share",
                        "key": code,
                        "quality_flag": quality,
                        "reason": "Provincial destination supply is zero",
                    }
                )
            records.append(
                {
                    "region": region,
                    "statcan_product": code,
                    "product": source_row["Product"],
                    "jedi_industry": map_product(code, mapping),
                    "local_share": share,
                    "local_absorption_cad_thousands": local_absorption,
                    "destination_supply_cad_thousands": denominator,
                    "imports_cad_thousands": imports,
                    "exports_cad_thousands": exports,
                    "source_year": 2022,
                    "quality_flag": quality,
                    "method": method,
                    "source": "StatCan 36-10-0478-01 and 36-10-0709-01",
                }
            )
    result = pd.DataFrame(records)
    usable = result.dropna(subset=["jedi_industry", "local_share"]).copy()
    usable["weight"] = (
        usable["destination_supply_cad_thousands"].fillna(0).clip(lower=0)
    )
    aggregates = []
    for (region, industry), group in usable.groupby(["region", "jedi_industry"]):
        if group["weight"].sum() > 0:
            share = np.average(group["local_share"], weights=group["weight"])
        else:
            share = group["local_share"].mean()
        aggregates.append(
            {
                "region": region,
                "statcan_product": "__JEDI_AGGREGATE__",
                "product": f"JEDI aggregate {industry}",
                "jedi_industry": industry,
                "local_share": share,
                "local_absorption_cad_thousands": group[
                    "local_absorption_cad_thousands"
                ].sum(),
                "destination_supply_cad_thousands": group[
                    "destination_supply_cad_thousands"
                ].sum(),
                "imports_cad_thousands": group["imports_cad_thousands"].sum(),
                "exports_cad_thousands": group["exports_cad_thousands"].sum(),
                "source_year": 2022,
                "quality_flag": "province_modelled",
                "method": "destination_supply_weighted_product_average",
                "source": "StatCan 36-10-0478-01 and 36-10-0709-01",
            }
        )
    return pd.concat([result, pd.DataFrame(aggregates)], ignore_index=True), gaps


def build_margins(supply: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    pivot = supply_pivot(supply)
    records = []
    margin_map = mapping["margin_industries"]
    for row in pivot[pivot["GEO"].isin(PROVINCES)].to_dict("records"):
        purchaser_value = row.get("Total supply at purchasers' prices", 0)
        purchaser = (
            float(purchaser_value)
            if pd.notna(purchaser_value) and np.isfinite(purchaser_value)
            else 0.0
        )
        if purchaser <= 0:
            continue
        code = row["statcan_product"]

        def finite_value(name: str) -> float:
            value = row.get(name, 0)
            return float(value) if pd.notna(value) and np.isfinite(value) else 0.0

        base_industry = map_product(code, mapping) or "unmapped_excluded"
        factors = [
            (
                base_industry,
                finite_value("Total supply at basic prices"),
                "basic_price",
            ),
            (
                margin_map["Trade margins"],
                finite_value("Trade margins"),
                "trade_margin",
            ),
            (
                margin_map["Transportation, gas and storage margins"],
                finite_value("Transportation, gas and storage margins"),
                "transport_margin",
            ),
            (
                "tax_excluded",
                finite_value("Taxes on products"),
                "product_tax",
            ),
        ]
        factor_total = sum(value for _, value, _ in factors)
        residual = purchaser - factor_total
        if abs(residual) > max(1.0, abs(purchaser) * 1e-9):
            factors.append(
                ("statistical_discrepancy_excluded", residual, "balancing_residual")
            )
        for industry, value, factor_type in factors:
            if value == 0:
                continue
            records.append(
                {
                    "region": PROVINCES[row["GEO"]],
                    "statcan_product": code,
                    "product": row["Product"],
                    "producer_industry": industry,
                    "factor_type": factor_type,
                    "factor_share": value / purchaser,
                    "source_year": 2022,
                    "quality_flag": "province_exact",
                    "source": "StatCan 36-10-0478-01 Supply at basic price",
                }
            )
    return pd.DataFrame(records)


def local_share_lookup(
    local: pd.DataFrame, region: str, code: str | None, industry: str
) -> tuple[float, str]:
    if code is not None:
        exact = local[local["region"].eq(region) & local["statcan_product"].eq(code)]
        if not exact.empty and np.isfinite(exact.iloc[0]["local_share"]):
            return float(exact.iloc[0]["local_share"]), str(
                exact.iloc[0]["quality_flag"]
            )
    aggregate = local[
        local["region"].eq(region)
        & local["statcan_product"].eq("__JEDI_AGGREGATE__")
        & local["jedi_industry"].eq(industry)
    ]
    if not aggregate.empty:
        return float(aggregate.iloc[0]["local_share"]), "province_modelled"
    if code is not None:
        national = local[
            local["statcan_product"].eq(code) & local["local_share"].notna()
        ]
        if not national.empty:
            return float(national["local_share"].mean()), "canada_proxy"
    return 0.0, "unresolved"


def margin_rows(
    margins: pd.DataFrame,
    local: pd.DataFrame,
    region: str,
    code: str,
    purchased_industry: str,
) -> list[dict]:
    selected = margins[
        margins["region"].eq(region) & margins["statcan_product"].eq(code)
    ]
    if selected.empty:
        share, quality = local_share_lookup(local, region, code, purchased_industry)
        return [
            {
                "producer_industry": purchased_industry,
                "margin_share": 1.0,
                "local_share": share,
                "quality_flag": quality,
            }
        ]
    rows = []
    for factor in selected.itertuples(index=False):
        if str(factor.producer_industry).endswith("_excluded"):
            local_value = 0.0
        else:
            lookup_code = code if factor.factor_type == "basic_price" else None
            local_value, _ = local_share_lookup(
                local, region, lookup_code, factor.producer_industry
            )
        rows.append(
            {
                "producer_industry": factor.producer_industry,
                "margin_share": float(factor.factor_share),
                "local_share": local_value,
                "quality_flag": str(factor.quality_flag),
            }
        )
    return rows


def operating_margin_rows(
    margins: pd.DataFrame,
    local: pd.DataFrame,
    region: str,
    code: str,
    purchased_industry: str,
) -> list[dict]:
    """Apply distribution margins to goods, not to margin/service products themselves."""
    goods_industries = {
        "agriculture",
        "mining",
        "manufacturing",
        "fabricated_metals",
        "machinery",
        "electrical_equipment",
    }
    if purchased_industry in goods_industries:
        return margin_rows(margins, local, region, code, purchased_industry)
    share, quality = local_share_lookup(local, region, code, purchased_industry)
    return [
        {
            "producer_industry": purchased_industry,
            "margin_share": 1.0,
            "local_share": share,
            "quality_flag": quality,
        }
    ]


def equipment_asset_shares(assets: pd.DataFrame) -> dict[str, float]:
    industry = "Information and cultural industries [51]"
    data = assets[
        assets["REF_DATE"].eq(2022)
        & assets["North American Industry Classification System (NAICS)"].eq(industry)
    ].set_index("Type of asset")["VALUE"]
    values = {
        "computers": float(
            data.get("Computers and office equipment, excluding software", 0)
        ),
        "telecommunications": float(
            data.get("Telecommunications, cable and broadcasting", 0)
        ),
        "other_machinery": float(data.get("Other machinery and equipment", 0)),
        "transportation_equipment": float(
            data.get("Passengers cars and light trucks", 0)
            + data.get("Medium and heavy trucks, buses and other motor vehicles", 0)
            + data.get("Other transportation equipment", 0)
        ),
    }
    total = sum(values.values())
    return {key: value / total for key, value in values.items()}


def household_consumption_factors(
    accounts: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Build provincial DPI/PI and PCE/DPI factors with Canada fallback."""
    data = accounts[
        accounts["REF_DATE"].eq(2022)
        & accounts["GEO"].isin(set(PROVINCES) | {"Canada"})
    ].copy()
    labels = {
        "personal_income": "Household income",
        "disposable_income": "Divided by: household disposable income",
        "pce": "Household final consumption expenditure",
    }

    def values_for(geo: str) -> dict[str, float]:
        rows = data[data["GEO"].eq(geo)]
        result = {}
        for key, label in labels.items():
            exact = rows[rows["Estimates"].astype(str).str.strip().eq(label)]
            result[key] = (
                float(pd.to_numeric(exact["VALUE"], errors="coerce").sum())
                if not exact.empty
                else np.nan
            )
        return result

    national = values_for("Canada")
    if any(not np.isfinite(value) or value <= 0 for value in national.values()):
        raise ValueError("StatCan household accounts lack positive 2022 Canada totals")
    factors: dict[str, dict[str, object]] = {}
    for province, region in PROVINCES.items():
        values = values_for(province)
        fallback = "none"
        if any(not np.isfinite(value) or value <= 0 for value in values.values()):
            values = national
            fallback = "canada_2022"
        dpi_to_income = values["disposable_income"] / values["personal_income"]
        pce_to_dpi = values["pce"] / values["disposable_income"]
        if not (0 < dpi_to_income <= 1 and 0 < pce_to_dpi <= 1.25):
            raise ValueError(f"Invalid StatCan household factors for {region}")
        factors[region] = {
            "dpi_to_personal_income": dpi_to_income,
            "pce_to_dpi": pce_to_dpi,
            "negative_household_saving": pce_to_dpi > 1.0,
            "household_factor_fallback": fallback,
        }
    return factors


def build_regional_profiles(
    operations: pd.DataFrame,
    assets: pd.DataFrame,
    household_accounts: pd.DataFrame,
    local: pd.DataFrame,
    margins: pd.DataFrame,
    mapping: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    asset_shares = equipment_asset_shares(assets)
    records: list[dict] = []
    payroll_records: list[dict] = []
    gaps: list[dict] = []
    household_factors = household_consumption_factors(household_accounts)
    operations = operations.copy()
    operations["statcan_product"] = operations["Product"].map(extract_code)
    for province, region in PROVINCES.items():
        records.append(
            {
                "profile_id": "statcan_regional_v2",
                "region": region,
                "phase": "construction",
                "component": "building_and_site",
                "statcan_product": "MPS23B000",
                "producer_industry": "construction",
                "scale_method": "per_local_construction_dollar",
                "purchaser_amount_per_anchor": 1.0,
                "margin_share": 1.0,
                "local_share": 1.0,
                "amount_per_anchor": 1.0,
                "include_in_campus_total": True,
                "electricity_flag": False,
                "source_year": 2022,
                "quality_flag": "capacity_anchor",
                "source": "Capacity-anchored local construction final demand",
            }
        )
        equipment_per_anchor = DC_EQUIPMENT_TO_CONSTRUCTION
        for component, asset_share in asset_shares.items():
            config = mapping["construction_assets"][component]
            products = config["statcan_products"]
            product_weight = 1.0 / len(products)
            for code in products:
                purchaser_amount = equipment_per_anchor * asset_share * product_weight
                for factor in margin_rows(
                    margins, local, region, code, config["jedi_industry"]
                ):
                    records.append(
                        {
                            "profile_id": "statcan_regional_v2",
                            "region": region,
                            "phase": "construction",
                            "component": component,
                            "statcan_product": code,
                            "producer_industry": factor["producer_industry"],
                            "scale_method": "per_local_construction_dollar",
                            "purchaser_amount_per_anchor": purchaser_amount,
                            "margin_share": factor["margin_share"],
                            "local_share": factor["local_share"],
                            "amount_per_anchor": purchaser_amount
                            * factor["margin_share"]
                            * factor["local_share"],
                            "include_in_campus_total": not str(
                                factor["producer_industry"]
                            ).endswith("_excluded"),
                            "electricity_flag": False,
                            "source_year": 2022,
                            "quality_flag": max(
                                ["province_exact", factor["quality_flag"]],
                                key=QUALITY_ORDER.get,
                            ),
                            "source": (
                                "Data-center calibrated equipment scale; StatCan "
                                "34-10-0039-01 composition and regional margins/LPS"
                            ),
                        }
                    )
        province_ops = operations[operations["GEO"].eq(province)].copy()
        national_ops = operations[operations["GEO"].eq("Canada")].copy()
        wages = float(
            province_ops.loc[
                province_ops["statcan_product"].eq("PRM500000"), "VALUE"
            ].sum()
        )
        social = float(
            province_ops.loc[
                province_ops["statcan_product"].eq("PRM600000"), "VALUE"
            ].sum()
        )
        quality = "province_exact"
        if wages + social <= 0:
            province_ops = national_ops
            wages = float(
                national_ops.loc[
                    national_ops["statcan_product"].eq("PRM500000"), "VALUE"
                ].sum()
            )
            social = float(
                national_ops.loc[
                    national_ops["statcan_product"].eq("PRM600000"), "VALUE"
                ].sum()
            )
            quality = "canada_proxy"
            gaps.append(
                {
                    "region": region,
                    "data_element": "payroll_parameters",
                    "key": "BS518000",
                    "quality_flag": quality,
                    "reason": "Provincial labour compensation unavailable; used Canada BS518000",
                }
            )
        compensation = wages + social
        coded_use = province_ops[province_ops["statcan_product"].notna()]
        industry_output = float(coded_use["VALUE"].sum())
        if industry_output <= 0 or compensation > industry_output:
            raise ValueError(
                f"Invalid BS518000 compensation/output account for {region}"
            )
        compensation_per_output = compensation / industry_output
        wage_share = wages / compensation
        household = household_factors[region]
        eta = (
            wage_share
            * float(household["dpi_to_personal_income"])
            * float(household["pce_to_dpi"])
        )
        if not 0 < eta <= 1:
            raise ValueError(
                f"Invalid employee-compensation consumption factor for {region}"
            )
        payroll_records.append(
            {
                "region": region,
                "employee_wage_share": wage_share,
                "wage_salary_share": wage_share,
                "dpi_to_personal_income": household["dpi_to_personal_income"],
                "pce_to_dpi": household["pce_to_dpi"],
                "employee_compensation_to_consumption": eta,
                "negative_household_saving": household["negative_household_saving"],
                "household_factor_fallback": household["household_factor_fallback"],
                "wages_cad_thousands": wages,
                "employer_social_contributions_cad_thousands": social,
                "employee_compensation_per_output": compensation_per_output,
                "source_year": 2022,
                "quality_flag": quality,
                "source": "StatCan 36-10-0478-01 BS518000 and 36-10-0226-01",
            }
        )
        excluded = {
            "PRM500000",
            "PRM600000",
            "ENE221100",
        }
        eligible_ops = province_ops.copy()
        eligible_ops["producer_industry"] = eligible_ops["statcan_product"].map(
            lambda code: map_product(code, mapping)
        )
        eligible_ops = eligible_ops[
            eligible_ops["statcan_product"].notna()
            & ~eligible_ops["statcan_product"].isin(excluded)
            & ~eligible_ops["statcan_product"].astype(str).str.startswith("PRM")
            & eligible_ops["producer_industry"].notna()
            & pd.to_numeric(eligible_ops["VALUE"], errors="coerce").gt(0)
        ].copy()
        composition_total = float(eligible_ops["VALUE"].sum())
        if composition_total <= 0:
            raise ValueError(f"No mapped BS518000 non-electric inputs for {region}")
        for row in eligible_ops.itertuples(index=False):
            code = row.statcan_product
            industry = row.producer_industry
            composition_share = float(row.VALUE) / composition_total
            for factor in operating_margin_rows(margins, local, region, code, industry):
                records.append(
                    {
                        "profile_id": "statcan_regional_v2",
                        "region": region,
                        "phase": "operations",
                        "component": "bs518_non_electric_input",
                        "statcan_product": code,
                        "producer_industry": factor["producer_industry"],
                        "scale_method": "non_electric_composition_share",
                        "purchaser_amount_per_anchor": composition_share,
                        "margin_share": factor["margin_share"],
                        "local_share": factor["local_share"],
                        "amount_per_anchor": composition_share
                        * factor["margin_share"]
                        * factor["local_share"],
                        "include_in_campus_total": not str(
                            factor["producer_industry"]
                        ).endswith("_excluded"),
                        "electricity_flag": False,
                        "source_year": 2022,
                        "quality_flag": max(
                            ["province_modelled", quality, factor["quality_flag"]],
                            key=QUALITY_ORDER.get,
                        ),
                        "source": (
                            "StatCan 36-10-0478-01 BS518000 normalized composition; "
                            "36-10-0478-01/36-10-0709-01 margins and LPS"
                        ),
                    }
                )
    return pd.DataFrame(records), pd.DataFrame(payroll_records), gaps


def build_electricity_prices(index_path: Path) -> pd.DataFrame:
    index = pd.read_csv(index_path, low_memory=False)
    selected = index[
        index["Index"].eq("Electric power selling price over 5000kw")
        & index["REF_DATE"].astype(str).str[:4].isin(["2022", "2024"])
    ].copy()
    selected["year"] = selected["REF_DATE"].astype(str).str[:4].astype(int)
    annual = selected.groupby(["GEO", "year"])["VALUE"].mean().unstack()
    records = []
    for province, region in PROVINCES.items():
        nominal = (
            float(np.mean(HYDRO_QUEBEC_2024_BILLS[region])) / LARGE_POWER_MONTHLY_MWH
        )
        if province in annual.index and {2022, 2024}.issubset(annual.columns):
            factor = float(annual.loc[province, 2024] / annual.loc[province, 2022])
            quality = (
                "province_exact"
                if len(HYDRO_QUEBEC_2024_BILLS[region]) == 1
                else "province_modelled"
            )
        else:
            region_name = (
                "Atlantic Region"
                if region in {"NB", "NL", "NS", "PE"}
                else "Prairie Region"
            )
            factor = float(
                annual.loc[region_name, 2024] / annual.loc[region_name, 2022]
            )
            quality = "province_modelled"
        real_cad = nominal / factor
        records.append(
            {
                "region": region,
                "nominal_2024_cad_per_mwh": nominal,
                "electricity_price_2022_cad_per_mwh": real_cad,
                "cad_per_usd_2022": FX_CAD_PER_USD_2022,
                "electricity_price_2022_usd_per_mwh": real_cad / FX_CAD_PER_USD_2022,
                "source_year": 2024,
                "price_basis_year": 2022,
                "quality_flag": quality,
                "source": (
                    "Hydro-Quebec Comparison of Electricity Prices in Major North American "
                    "Cities 2024; StatCan 18-10-0204-01; Bank of Canada annual FX"
                ),
            }
        )
    return pd.DataFrame(records)


def build_wage_validation(
    seph_path: Path, multiplier_path: Path
) -> tuple[pd.DataFrame, list[dict]]:
    """Compare IO earnings/job with province SEPH wages, using NAICS 51 if 518 is suppressed."""
    columns = [
        "REF_DATE",
        "GEO",
        "Type of employees",
        "Overtime",
        "North American Industry Classification System (NAICS)",
        "VALUE",
        "STATUS",
    ]
    parts = []
    for chunk in pd.read_csv(
        seph_path, usecols=columns, chunksize=200_000, low_memory=False
    ):
        selected = (
            chunk["REF_DATE"].eq(2022)
            & chunk["GEO"].isin(set(PROVINCES) | {"Canada"})
            & chunk["Type of employees"].eq("All employees")
            & chunk["Overtime"].eq("Including overtime")
            & chunk[
                "North American Industry Classification System (NAICS)"
            ].str.contains(r"\[(?:518,5182|51)\]$", regex=True, na=False)
        )
        if selected.any():
            parts.append(chunk.loc[selected])
    seph = pd.concat(parts, ignore_index=True)
    multipliers = pd.read_csv(multiplier_path)
    exact_io = multipliers[
        multipliers["industry"].eq("datacenter_operations")
    ].set_index("region")
    records = []
    warnings = []
    exact_label = (
        "Computing infrastructure providers, data processing, web hosting, and related "
        "services [518,5182]"
    )
    broad_label = "Information and cultural industries [51]"
    for province, region in PROVINCES.items():
        rows = seph[seph["GEO"].eq(province)]
        exact = rows[
            rows["North American Industry Classification System (NAICS)"].eq(
                exact_label
            )
            & rows["VALUE"].notna()
        ]
        if not exact.empty:
            selected = exact.iloc[0]
            quality = "province_exact"
        else:
            broad = rows[
                rows["North American Industry Classification System (NAICS)"].eq(
                    broad_label
                )
                & rows["VALUE"].notna()
            ]
            if not broad.empty:
                selected = broad.iloc[0]
                quality = "province_modelled"
            else:
                national = seph[
                    seph["GEO"].eq("Canada")
                    & seph["North American Industry Classification System (NAICS)"].eq(
                        exact_label
                    )
                    & seph["VALUE"].notna()
                ]
                if national.empty:
                    national = seph[
                        seph["GEO"].eq("Canada")
                        & seph[
                            "North American Industry Classification System (NAICS)"
                        ].eq(broad_label)
                        & seph["VALUE"].notna()
                    ]
                if national.empty:
                    continue
                selected = national.iloc[0]
                quality = "canada_proxy"
        io = exact_io.loc[region]
        io_earnings = (
            float(io["direct_earnings_mult"]) * 1_000_000.0 / float(io["direct_mult"])
        )
        seph_earnings = float(selected["VALUE"]) * 52.0 / FX_CAD_PER_USD_2022
        ratio = io_earnings / seph_earnings
        records.append(
            {
                "region": region,
                "seph_naics": selected[
                    "North American Industry Classification System (NAICS)"
                ],
                "seph_weekly_earnings_cad": float(selected["VALUE"]),
                "seph_annual_earnings_2022_usd": seph_earnings,
                "io_earnings_per_job_2022_usd": io_earnings,
                "io_to_seph_ratio": ratio,
                "warning": not 0.75 <= ratio <= 1.25,
                "source_year": 2022,
                "quality_flag": quality,
                "source": "StatCan 14-10-0204-01 and 36-10-0595-01",
            }
        )
        if not 0.75 <= ratio <= 1.25:
            warnings.append(
                {
                    "region": region,
                    "data_element": "direct_earnings_per_job_validation",
                    "key": "BS518000_vs_SEPH",
                    "quality_flag": quality,
                    "reason": f"IO/SEPH earnings ratio {ratio:.3f} outside 0.75-1.25",
                }
            )
    return pd.DataFrame(records), warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--supply-use",
        type=Path,
        default=HERE / "statcan_36100478" / "36100478.csv",
    )
    for pid in (
        "14100204",
        "18100204",
        "34100039",
        "34100040",
        "36100226",
        "36100709",
    ):
        parser.add_argument(
            f"--table-{pid}",
            dest=f"table_{pid}",
            type=Path,
            default=HERE / f"statcan_{pid}" / f"{pid}.csv",
        )
    parser.add_argument(
        "--mapping", type=Path, default=HERE / "aidc_statcan_product_mapping.yaml"
    )
    parser.add_argument("--output-dir", type=Path, default=SHARED)
    parser.add_argument(
        "--multiplier-csv",
        type=Path,
        default=SHARED / "jedi_province_io_multipliers_can.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mapping = load_mapping(args.mapping)
    supply, operations = read_supply_use(args.supply_use)
    local, gaps = build_local_shares(supply, args.table_36100709, mapping)
    margins = build_margins(supply, mapping)
    assets = pd.read_csv(args.table_34100039, low_memory=False)
    household = pd.read_csv(args.table_36100226, low_memory=False)
    profiles, payroll, profile_gaps = build_regional_profiles(
        operations, assets, household, local, margins, mapping
    )
    electricity = build_electricity_prices(args.table_18100204)
    wage_validation, wage_warnings = build_wage_validation(
        args.table_14100204, args.multiplier_csv
    )
    gaps.extend(profile_gaps)
    gaps.extend(wage_warnings)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "canada_regional_spend_profiles.csv": profiles,
        "canada_product_local_shares.csv": local,
        "canada_product_margin_factors.csv": margins,
        "canada_large_power_prices.csv": electricity,
        "canada_payroll_parameters.csv": payroll,
        "canada_wage_validation.csv": wage_validation,
        "canada_spend_data_gap_report.csv": pd.DataFrame(
            gaps,
            columns=["region", "data_element", "key", "quality_flag", "reason"],
        ),
    }
    for name, frame in outputs.items():
        path = args.output_dir / name
        frame.to_csv(path, index=False)
        print(f"Wrote {len(frame):,} rows: {path}")


if __name__ == "__main__":
    main()
