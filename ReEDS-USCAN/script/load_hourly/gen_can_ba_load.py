#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import datetime
from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd


BA_MIN = 137
BA_MAX = 156
TARGET_UTC_OFFSET = -6


def _build_expected_datatime_index() -> pd.DatetimeIndex:
    idx = pd.date_range(
        start="2010-01-01 00:00:00",
        end="2050-12-31 23:00:00",
        freq="h",
        tz=timezone(timedelta(hours=TARGET_UTC_OFFSET)),
    )
    return idx[~((idx.month == 2) & (idx.day == 29))]


def _convert_one_ba_to_utc_minus_6(df_ba: pd.DataFrame, tz_offset: int) -> pd.DataFrame:
    local_tz = timezone(timedelta(hours=int(tz_offset)))
    target_tz = timezone(timedelta(hours=TARGET_UTC_OFFSET))
    expected_idx = _build_expected_datatime_index()

    out = df_ba.copy()
    out["local_time"] = pd.to_datetime(out["local_time"])
    out["datatime"] = out["local_time"].dt.tz_localize(local_tz).dt.tz_convert(target_tz)
    out = out.sort_values("datatime")

    st_value = out["st"].iloc[0]
    reindexed = (
        out.set_index("datatime")[["demand_MWh"]]
        .reindex(expected_idx)
        .rename_axis("datatime")
        .reset_index()
    )
    reindexed["ba"] = str(df_ba["ba"].iloc[0])
    reindexed["st"] = st_value

    first_valid = reindexed["demand_MWh"].first_valid_index()
    if first_valid is None:
        raise ValueError(f"No valid demand data left after timezone conversion for BA={reindexed['ba'].iloc[0]}")
    # Fill gaps using repeated boundary values (no interpolation).
    reindexed["demand_MWh"] = reindexed["demand_MWh"].ffill().bfill()

    reindexed["year"] = reindexed["datatime"].dt.year.astype(int)
    reindexed["local_time"] = reindexed["datatime"].dt.tz_localize(None)
    reindexed["daily_hour_ending"] = reindexed["datatime"].dt.hour.astype(int) + 1
    reindexed["annual_hour_ending"] = reindexed.groupby("year").cumcount() + 1

    return reindexed.loc[
        :,
        [
            "local_time",
            "datatime",
            "ba",
            "st",
            "daily_hour_ending",
            "annual_hour_ending",
            "demand_MWh",
            "year",
        ],
    ]


def _load_eue_dates(eue_csv_path: Path) -> dict[str, set[tuple[int, int]]]:
    """Read stress-period (month, day) pairs by province from CSV."""
    df = pd.read_csv(eue_csv_path, usecols=["province", "month", "day"])
    result: dict[str, set[tuple[int, int]]] = {}
    for province, group in df.groupby("province"):
        result[str(province)] = set(
            zip(group["month"].astype(int), group["day"].astype(int))
        )
    return result


def _replace_eue_days(
    df_ba: pd.DataFrame,
    province: str,
    eue_dates: dict[str, set[tuple[int, int]]],
) -> pd.DataFrame:
    """Replace hourly load on EUE-problematic days with the nearest clean day in the same year."""
    bad_month_days = eue_dates[province]
    df = df_ba.copy()
    df["_cal_date"] = df["local_time"].dt.date

    result_frames = []
    for year, year_df in df.groupby("year"):
        year_df = year_df.copy().sort_values("annual_hour_ending")
        all_dates: list[datetime.date] = sorted(year_df["_cal_date"].unique())

        good_dates = [d for d in all_dates if (d.month, d.day) not in bad_month_days]
        bad_dates = [d for d in all_dates if (d.month, d.day) in bad_month_days]

        if not bad_dates or not good_dates:
            result_frames.append(year_df)
            continue

        # For each bad date find the nearest good date (tie → earlier date)
        replacements: dict[datetime.date, datetime.date] = {}
        for bad_date in bad_dates:
            replacements[bad_date] = min(
                good_dates, key=lambda d: (abs((d - bad_date).days), d)
            )

        # Build demand profiles for required good dates
        good_profiles: dict[datetime.date, pd.Series] = {}
        for good_date in set(replacements.values()):
            good_profiles[good_date] = (
                year_df[year_df["_cal_date"] == good_date]
                .sort_values("daily_hour_ending")
                .set_index("daily_hour_ending")["demand_MWh"]
            )

        # Overwrite demand on bad dates hour-by-hour
        for bad_date, good_date in replacements.items():
            profile = good_profiles[good_date]
            mask = year_df["_cal_date"] == bad_date
            year_df.loc[mask, "demand_MWh"] = (
                year_df.loc[mask, "daily_hour_ending"].map(profile).to_numpy()
            )

        result_frames.append(year_df)

    out = pd.concat(result_frames, ignore_index=True)
    out = out.drop(columns=["_cal_date"])
    return out.sort_values(["year", "annual_hour_ending"]).reset_index(drop=True)


def build_can_ba_hourly_load(
    provincial_src: Path | pd.DataFrame,
    load_factors_path: Path,
    timezone_path: Path,
    output_path: Path | None = None,
    eue_dates_path: Path | None = None,
) -> pd.DataFrame:
    provincial = provincial_src.copy() if isinstance(provincial_src, pd.DataFrame) else pd.read_parquet(provincial_src)
    factors = pd.read_csv(load_factors_path).copy()
    tz_df = pd.read_csv(timezone_path).copy()

    prov_required = {
        "local_time",
        "province",
        "daily_hour_ending",
        "annual_hour_ending",
        "demand_MWh",
        "year",
    }
    factor_required = {"ba", "st", "load_factor"}
    miss_prov = prov_required - set(provincial.columns)
    miss_factor = factor_required - set(factors.columns)
    if miss_prov:
        raise ValueError(
            f"Provincial hourly file missing required columns: {sorted(miss_prov)}"
        )
    if miss_factor:
        raise ValueError(f"Load factor file missing required columns: {sorted(miss_factor)}")

    factors["ba_num"] = factors["ba"].astype(str).str.extract(r"p(\d+)", expand=False)
    factors = factors[factors["ba_num"].notna()].copy()
    factors["ba_num"] = factors["ba_num"].astype(int)
    factors = factors[factors["ba_num"].between(BA_MIN, BA_MAX)].copy()
    factors["load_factor"] = pd.to_numeric(factors["load_factor"], errors="raise")

    expected_bas = [f"p{i}" for i in range(BA_MIN, BA_MAX + 1)]
    existing_bas = sorted(factors["ba"].unique(), key=lambda s: int(str(s)[1:]))
    if existing_bas != expected_bas:
        raise ValueError(
            f"Expected BA list {expected_bas}, but got {existing_bas} in load_factors.csv"
        )

    provinces = sorted(provincial["province"].astype(str).unique())
    provinces_with_factor = sorted(factors["st"].astype(str).unique())
    missing_factors = sorted(set(provinces) - set(provinces_with_factor))
    if missing_factors:
        raise ValueError(f"Missing load factor mapping for provinces: {missing_factors}")

    merged = provincial.merge(
        factors[["ba", "st", "load_factor"]],
        left_on="province",
        right_on="st",
        how="inner",
        validate="many_to_many",
    )
    merged["demand_MWh"] = pd.to_numeric(merged["demand_MWh"], errors="raise")
    merged["demand_MWh"] = merged["demand_MWh"] * merged["load_factor"]

    base = merged.loc[
        :,
        [
            "local_time",
            "ba",
            "st",
            "daily_hour_ending",
            "annual_hour_ending",
            "demand_MWh",
            "year",
        ],
    ].copy()
    base = base.sort_values(["ba", "year", "annual_hour_ending"]).reset_index(drop=True)

    tz_required = {"ba", "timezone"}
    miss_tz = tz_required - set(tz_df.columns)
    if miss_tz:
        raise ValueError(f"Timezone file missing required columns: {sorted(miss_tz)}")
    tz_df["timezone"] = pd.to_numeric(tz_df["timezone"], errors="raise").astype(int)

    ba_list = sorted(base["ba"].unique(), key=lambda s: int(str(s)[1:]))
    tz_map = tz_df[tz_df["ba"].isin(ba_list)].drop_duplicates(subset=["ba"]).set_index("ba")["timezone"]
    missing_tz = [ba for ba in ba_list if ba not in tz_map.index]
    if missing_tz:
        raise ValueError(f"Missing timezone mapping for BAs: {missing_tz}")

    eue_dates: dict[str, set[tuple[int, int]]] = {}
    if eue_dates_path is not None and eue_dates_path.exists():
        eue_dates = _load_eue_dates(eue_dates_path)

    corrected_frames = []
    for ba, group in base.groupby("ba", sort=True):
        converted = _convert_one_ba_to_utc_minus_6(group, int(tz_map.loc[ba]))
        if eue_dates:
            province = str(converted["st"].iloc[0])
            if province in eue_dates:
                converted = _replace_eue_days(converted, province, eue_dates)
        corrected_frames.append(converted)

    out = pd.concat(corrected_frames, ignore_index=True)
    out = out.sort_values(["ba", "year", "annual_hour_ending"]).reset_index(drop=True)
    if output_path is not None:
        out.to_parquet(output_path, index=False)
    return out


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    provincial_hourly_path = script_dir / "can-provincial-load-hourly-corrected.parquet"
    load_factors_path = script_dir / "load_factors.csv"
    timezone_path = script_dir / "ba_timezone.csv"
    output_path = script_dir / "can-ba-load-hourly.parquet"
    eue_dates_path = script_dir / "AB_SK_stress_periods.csv"

    for p in [provincial_hourly_path, load_factors_path, timezone_path]:
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {p}")

    out = build_can_ba_hourly_load(
        provincial_hourly_path, load_factors_path, timezone_path, output_path,
        eue_dates_path=eue_dates_path if eue_dates_path.exists() else None,
    )
    print(f"Wrote {len(out)} rows to: {output_path}")


if __name__ == "__main__":
    main()
