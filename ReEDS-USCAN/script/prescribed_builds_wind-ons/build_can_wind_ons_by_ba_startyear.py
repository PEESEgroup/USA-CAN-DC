#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd


def normalize_fips_to_p5(val: object) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    s = s.lower()
    if s.startswith("p"):
        digits = s[1:]
    else:
        digits = s
    if not digits.isdigit():
        return None
    return f"p{int(digits):05d}"


def load_county_to_ba_map(path: Path) -> pd.DataFrame:
    try:
        c2z = pd.read_csv(path, dtype={"FIPS": "string", "ba": "string"}, encoding="utf-8")
    except UnicodeDecodeError:
        c2z = pd.read_csv(path, dtype={"FIPS": "string", "ba": "string"}, encoding="latin1")
    if not {"FIPS", "ba"}.issubset(c2z.columns):
        raise ValueError("county2zone.csv must contain FIPS and ba columns.")

    c2z["FIPS_norm"] = c2z["FIPS"].apply(normalize_fips_to_p5)
    c2z["ba"] = c2z["ba"].astype("string").str.strip()
    mapping = c2z.loc[c2z["FIPS_norm"].notna() & c2z["ba"].notna(), ["FIPS_norm", "ba"]].drop_duplicates()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter wind-ons with Canadian-style FIPS (>p90000), map ba, aggregate by ba and StartYear."
    )
    parser.add_argument(
        "--generator-db",
        default="ReEDS_generator_database_final_EIA-NEMS_with_can.csv",
        help="Path to ReEDS_generator_database_final_EIA-NEMS_with_can.csv",
    )
    parser.add_argument(
        "--county2zone",
        default="county2zone.csv",
        help="Path to county2zone.csv",
    )
    parser.add_argument(
        "--output",
        default="df_can_wind_ba_startyear_agg.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    gen_path = Path(args.generator_db)
    c2z_path = Path(args.county2zone)
    out_path = Path(args.output)

    use_cols = ["tech", "FIPS", "StartYear", "summer_power_capacity_MW"]
    df = pd.read_csv(gen_path, usecols=use_cols, dtype={"tech": "string", "FIPS": "string"})
    df["tech"] = df["tech"].astype("string").str.strip()
    df["FIPS_norm"] = df["FIPS"].apply(normalize_fips_to_p5)
    df["FIPS_num"] = pd.to_numeric(df["FIPS_norm"].str.replace("p", "", regex=False), errors="coerce")

    df_can_wind = df.loc[(df["tech"] == "wind-ons") & (df["FIPS_num"] > 90000)].copy()

    mapping = load_county_to_ba_map(c2z_path)
    df_can_wind = df_can_wind.merge(mapping, how="left", on="FIPS_norm")

    missing = df_can_wind.loc[df_can_wind["ba"].isna(), "FIPS_norm"].dropna().unique().tolist()
    if missing:
        raise ValueError(f"Unmapped FIPS in filtered data: {missing}")

    df_can_wind["StartYear"] = pd.to_numeric(df_can_wind["StartYear"], errors="coerce")
    df_can_wind["summer_power_capacity_MW"] = pd.to_numeric(
        df_can_wind["summer_power_capacity_MW"], errors="coerce"
    )

    out = (
        df_can_wind.groupby(["ba", "StartYear"], as_index=False)["summer_power_capacity_MW"]
        .sum()
        .sort_values(["ba", "StartYear"])
    )
    out.to_csv(out_path, index=False)

    print(f"Filtered rows (df_can_wind): {len(df_can_wind)}")
    print(f"Output rows: {len(out)}")
    print(f"Wrote: {out_path.resolve()}")


if __name__ == "__main__":
    main()
