#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BASELINE_YEAR = 2020
START_YEAR = 2010
END_YEAR = 2050
PJ_TO_MWH = 1_000_000 / 3.6

REGION_TO_PROVINCE = {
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


def _load_end_use_electricity_pj(end_use_path: Path) -> pd.DataFrame:
    df = pd.read_csv(end_use_path)

    required_cols = {"Scenario", "Region", "Variable", "Year", "Value", "Sector"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    mask = (
        df["Scenario"].eq("Current Measures")
        & df["Variable"].eq("Electricity")
        & df["Sector"].eq("Total End-Use")
        & df["Year"].between(START_YEAR, END_YEAR)
    )
    df = df.loc[mask, ["Region", "Year", "Value"]].copy()
    df["province"] = df["Region"].map(REGION_TO_PROVINCE)
    df = df[df["province"].notna()].copy()
    df["year"] = df["Year"].astype(int)
    df["target_load_pj"] = pd.to_numeric(df["Value"], errors="raise")
    df = df.loc[:, ["province", "year", "target_load_pj"]]

    duplicate_count = int(df.duplicated(["province", "year"]).sum())
    if duplicate_count > 0:
        raise ValueError(f"Found duplicate province-year rows: {duplicate_count}")

    return df


def build_multiplier(end_use_path: Path, output_path: Path | None = None) -> pd.DataFrame:
    df = _load_end_use_electricity_pj(end_use_path).rename(
        columns={"target_load_pj": "value"}
    )

    baseline = (
        df.loc[df["year"] == BASELINE_YEAR, ["province", "value"]]
        .drop_duplicates(subset=["province"])
        .rename(columns={"value": "baseline_value"})
    )

    missing_baseline = sorted(set(df["province"]) - set(baseline["province"]))
    if missing_baseline:
        raise ValueError(
            f"Missing baseline year {BASELINE_YEAR} data for provinces: {missing_baseline}"
        )

    if (baseline["baseline_value"] == 0).any():
        bad = baseline.loc[baseline["baseline_value"] == 0, "province"].tolist()
        raise ValueError(f"Baseline demand is zero for provinces: {bad}")

    df = df.merge(baseline, on="province", how="left", validate="many_to_one")
    df["multiplier"] = df["value"] / df["baseline_value"]

    out = (
        df.loc[:, ["province", "year", "multiplier"]]
        .sort_values(["province", "year"])
        .reset_index(drop=True)
    )
    if output_path is not None:
        out.to_csv(output_path, index=False)
    return out


def _remove_feb29(df: pd.DataFrame) -> pd.DataFrame:
    ts = pd.to_datetime(df["local_time"])
    mask = ~((ts.dt.month == 2) & (ts.dt.day == 29))
    return df.loc[mask].copy()


def build_hourly_supplement(
    hourly_src: Path | pd.DataFrame,
    multiplier_src: Path | pd.DataFrame,
    output_path: Path | None = None,
) -> pd.DataFrame:
    hourly = hourly_src.copy() if isinstance(hourly_src, pd.DataFrame) else pd.read_parquet(hourly_src)
    multiplier = multiplier_src.copy() if isinstance(multiplier_src, pd.DataFrame) else pd.read_csv(multiplier_src)

    hourly_required = {
        "local_time",
        "province",
        "daily_hour_ending",
        "annual_hour_ending",
        "demand_MWh",
        "year",
    }
    mult_required = {"province", "year", "multiplier"}
    miss_hourly = hourly_required - set(hourly.columns)
    miss_mult = mult_required - set(multiplier.columns)
    if miss_hourly:
        raise ValueError(f"Hourly file missing required columns: {sorted(miss_hourly)}")
    if miss_mult:
        raise ValueError(f"Multiplier file missing required columns: {sorted(miss_mult)}")

    hourly["local_time"] = pd.to_datetime(hourly["local_time"])
    hourly["year"] = hourly["year"].astype(int)
    hourly["demand_MWh"] = pd.to_numeric(hourly["demand_MWh"], errors="raise")
    multiplier["year"] = multiplier["year"].astype(int)
    multiplier["multiplier"] = pd.to_numeric(multiplier["multiplier"], errors="raise")

    existing_keys = set(zip(hourly["province"], hourly["year"]))
    generated_frames = []

    for province, group in multiplier.groupby("province", sort=True):
        province_hourly = hourly[hourly["province"] == province].copy()
        if province_hourly.empty:
            raise ValueError(f"No hourly data found for province: {province}")

        province_mult = group.sort_values("year").copy()
        mult_by_year = province_mult.set_index("year")["multiplier"].to_dict()

        existing_years = sorted(province_hourly["year"].unique())
        missing_years_for_existing = [y for y in existing_years if y not in mult_by_year]
        if missing_years_for_existing:
            raise ValueError(
                f"Missing multiplier for existing hourly years in {province}: {missing_years_for_existing}"
            )

        province_hourly["multiplier"] = province_hourly["year"].map(mult_by_year)
        if province_hourly["multiplier"].isna().any():
            raise ValueError(f"Found NA multiplier while preparing normalized load for {province}")

        province_hourly["normalized_demand"] = (
            province_hourly["demand_MWh"] / province_hourly["multiplier"]
        )
        province_hourly = _remove_feb29(province_hourly).copy()
        province_hourly["month"] = province_hourly["local_time"].dt.month
        province_hourly["day"] = province_hourly["local_time"].dt.day
        province_hourly["hour"] = province_hourly["local_time"].dt.hour

        hourly_profile = (
            province_hourly.groupby(["month", "day", "hour"], as_index=False)["normalized_demand"]
            .mean()
            .sort_values(["month", "day", "hour"])
            .reset_index(drop=True)
        )
        if len(hourly_profile) != 8760:
            raise ValueError(
                f"Province {province} averaged hourly profile has {len(hourly_profile)} rows, expected 8760"
            )

        for _, row in province_mult.iterrows():
            year = int(row["year"])
            key = (province, year)
            if key in existing_keys:
                continue

            mult = float(row["multiplier"])
            new = hourly_profile.copy()
            new["local_time"] = pd.to_datetime(
                {
                    "year": year,
                    "month": new["month"].astype(int),
                    "day": new["day"].astype(int),
                    "hour": new["hour"].astype(int),
                }
            )
            new["province"] = province
            new["year"] = year
            new["demand_MWh"] = new["normalized_demand"].to_numpy(dtype=float) * mult
            new["daily_hour_ending"] = new["hour"].astype(int) + 1
            new = new.sort_values("local_time").reset_index(drop=True)
            new["annual_hour_ending"] = np.arange(1, len(new) + 1, dtype=int)
            new = new.loc[
                :,
                [
                    "local_time",
                    "province",
                    "daily_hour_ending",
                    "annual_hour_ending",
                    "demand_MWh",
                    "year",
                ],
            ]
            generated_frames.append(new)

    if generated_frames:
        generated = pd.concat(generated_frames, ignore_index=True)
        out = pd.concat([hourly, generated], ignore_index=True)
    else:
        out = hourly

    out = out.sort_values(["province", "year", "annual_hour_ending"]).reset_index(drop=True)
    if output_path is not None:
        out.to_parquet(output_path, index=False)
    return out


def calibrate_hourly_to_annual_end_use(
    hourly_src: Path | pd.DataFrame,
    end_use_path: Path,
    coefficient_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    hourly = hourly_src.copy() if isinstance(hourly_src, pd.DataFrame) else pd.read_parquet(hourly_src)
    target = _load_end_use_electricity_pj(end_use_path)

    hourly_required = {
        "local_time",
        "province",
        "daily_hour_ending",
        "annual_hour_ending",
        "demand_MWh",
        "year",
    }
    missing = hourly_required - set(hourly.columns)
    if missing:
        raise ValueError(f"Hourly file missing required columns: {sorted(missing)}")

    hourly["local_time"] = pd.to_datetime(hourly["local_time"])
    hourly = _remove_feb29(hourly).copy()
    hourly["year"] = hourly["year"].astype(int)
    hourly["demand_MWh"] = pd.to_numeric(hourly["demand_MWh"], errors="raise")
    target["target_load_mwh"] = target["target_load_pj"] * PJ_TO_MWH

    annual = (
        hourly.groupby(["province", "year"], as_index=False)["demand_MWh"]
        .sum()
        .rename(columns={"demand_MWh": "hourly_load_mwh_before"})
    )
    coeff = target.merge(annual, on=["province", "year"], how="left", validate="one_to_one")

    missing_hourly = coeff[coeff["hourly_load_mwh_before"].isna()]
    if not missing_hourly.empty:
        bad = missing_hourly.loc[:, ["province", "year"]].to_dict("records")
        raise ValueError(f"Missing hourly load for target province-years: {bad}")
    if (coeff["hourly_load_mwh_before"] == 0).any():
        bad = coeff.loc[
            coeff["hourly_load_mwh_before"] == 0, ["province", "year"]
        ].to_dict("records")
        raise ValueError(f"Hourly annual load is zero for province-years: {bad}")

    coeff["correction_factor"] = coeff["target_load_mwh"] / coeff["hourly_load_mwh_before"]
    coeff["hourly_load_mwh_after"] = (
        coeff["hourly_load_mwh_before"] * coeff["correction_factor"]
    )
    coeff["after_minus_target_mwh"] = coeff["hourly_load_mwh_after"] - coeff["target_load_mwh"]

    coeff_out = (
        coeff.loc[
            :,
            [
                "province",
                "year",
                "target_load_pj",
                "target_load_mwh",
                "hourly_load_mwh_before",
                "correction_factor",
                "hourly_load_mwh_after",
                "after_minus_target_mwh",
            ],
        ]
        .sort_values(["province", "year"])
        .reset_index(drop=True)
    )
    if coefficient_path is not None:
        coeff_out.to_csv(coefficient_path, index=False)

    hourly = hourly.merge(
        coeff_out.loc[:, ["province", "year", "correction_factor"]],
        on=["province", "year"],
        how="left",
        validate="many_to_one",
    )
    if hourly["correction_factor"].isna().any():
        missing = (
            hourly.loc[hourly["correction_factor"].isna(), ["province", "year"]]
            .drop_duplicates()
            .to_dict("records")
        )
        raise ValueError(f"Missing correction factor for hourly rows: {missing}")

    hourly["demand_MWh"] = hourly["demand_MWh"] * hourly["correction_factor"]
    hourly = hourly.drop(columns=["correction_factor"])
    hourly = hourly.sort_values(["province", "year", "annual_hour_ending"]).reset_index(drop=True)
    if output_path is not None:
        hourly.to_parquet(output_path, index=False)
    return hourly


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    end_use_path = script_dir / "end-use-demand-2026.csv"
    multiplier_path = script_dir / "can-provincial-load-agg-multiplier.csv"
    hourly_path = script_dir / "can-provincial-load-hourly.parquet"
    supplement_path = script_dir / "can-provincial-load-hourly-supplement.parquet"
    correction_path = script_dir / "can-provincial-load-annual-correction-factor.csv"
    corrected_path = script_dir / "can-provincial-load-hourly-corrected.parquet"

    if not end_use_path.exists():
        raise FileNotFoundError(f"Input file not found: {end_use_path}")
    if not hourly_path.exists():
        raise FileNotFoundError(f"Input file not found: {hourly_path}")

    mult = build_multiplier(end_use_path, multiplier_path)
    print(f"Wrote {len(mult)} rows to: {multiplier_path}")

    supplemented = build_hourly_supplement(hourly_path, multiplier_path, supplement_path)
    print(f"Wrote {len(supplemented)} rows to: {supplement_path}")

    corrected = calibrate_hourly_to_annual_end_use(
        supplement_path, end_use_path, correction_path, corrected_path
    )
    print(f"Wrote annual correction factors to: {correction_path}")
    print(f"Wrote {len(corrected)} rows to: {corrected_path}")


if __name__ == "__main__":
    main()
