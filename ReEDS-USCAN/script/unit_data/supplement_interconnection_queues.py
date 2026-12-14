from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
UNIT_PATH = BASE_DIR / "ReEDS_generator_database_final_EIA-NEMS_with_can.csv"
QUEUE_PATH = BASE_DIR / "interconnection_queues.csv"
OUTPUT_PATH = BASE_DIR / "interconnection_queues_with_can.csv"

YEARS = [2026, 2027, 2028, 2029, 2030]

TECH_TO_TG = {
    "battery_li": "battery",
    "biopower": "biomass",
    "coal-igcc": "coal",
    "coal-new": "coal",
    "coaloldscr": "coal",
    "coalolduns": "coal",
    "csp-ns": "csp",
    "dupv": "pv",
    "gas-cc": "gas",
    "gas-ct": "gas",
    "geohydro_allkm": "geothermal",
    "hydED": "hydro",
    "hydEND": "hydro",
    "hydND": "hydro",
    "hydNPND": "hydro",
    "lfill-gas": "gas",
    "nuclear": "nuclear",
    "o-g-s": "gas",
    "pumped-hydro": "pumped-hydro",
    "pvb_battery": "battery",
    "pvb_pv": "pv",
    "upv": "pv",
    "wind-ofs": "wind-ofs",
    "wind-ons": "wind-ons",
}


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("encoding", b"", 0, 0, f"Unable to decode {path}")


def parse_fips_numeric(series: pd.Series) -> pd.Series:
    clean = series.astype(str).str.strip().str.replace(r"^p", "", regex=True)
    return pd.to_numeric(clean, errors="coerce")


def main() -> None:
    df_unit = read_csv(UNIT_PATH)
    df_que = read_csv(QUEUE_PATH)

    required_unit_cols = {"tech", "FIPS", "StartYear", "summer_power_capacity_MW"}
    required_que_cols = {"r", "tg", "2026", "2027", "2028", "2029", "2030"}

    missing_unit = required_unit_cols - set(df_unit.columns)
    missing_que = required_que_cols - set(df_que.columns)
    if missing_unit:
        raise ValueError(f"Missing required columns in unit file: {sorted(missing_unit)}")
    if missing_que:
        raise ValueError(f"Missing required columns in queue file: {sorted(missing_que)}")

    df_unit = df_unit.copy()
    df_que = df_que.copy()

    df_unit["tech"] = df_unit["tech"].astype(str).str.strip()
    df_unit["tg"] = df_unit["tech"].map(TECH_TO_TG)

    unknown_tech = sorted(df_unit.loc[df_unit["tg"].isna(), "tech"].dropna().unique())
    if unknown_tech:
        print(f"Warning: {len(unknown_tech)} unmapped tech values were ignored: {unknown_tech}")

    df_unit["FIPS_num"] = parse_fips_numeric(df_unit["FIPS"])
    df_unit["StartYear"] = pd.to_numeric(df_unit["StartYear"], errors="coerce")
    df_unit["summer_power_capacity_MW"] = pd.to_numeric(df_unit["summer_power_capacity_MW"], errors="coerce").fillna(0.0)

    filtered = df_unit[
        (df_unit["FIPS_num"] > 90000)
        & (df_unit["StartYear"].isin(YEARS))
        & (df_unit["tg"].notna())
    ].copy()

    if filtered.empty:
        print("No matching rows in unit data for FIPS > p90000 and StartYear 2026-2030.")
        df_que.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
        print(f"Saved: {OUTPUT_PATH}")
        return

    grouped = (
        filtered.groupby(["FIPS", "tg", "StartYear"], as_index=False)["summer_power_capacity_MW"]
        .sum()
        .rename(columns={"FIPS": "r", "StartYear": "year", "summer_power_capacity_MW": "cap_mw"})
    )

    year_pivot = (
        grouped.pivot_table(index=["r", "tg"], columns="year", values="cap_mw", aggfunc="sum", fill_value=0.0)
        .reindex(columns=YEARS, fill_value=0.0)
        .reset_index()
    )
    year_pivot.columns = [str(c) if isinstance(c, int) else c for c in year_pivot.columns]

    # Ensure every tg in queue has an explicit value (0 if missing) for each canadian r.
    tg_values = sorted(df_que["tg"].astype(str).str.strip().unique())
    r_values = sorted(year_pivot["r"].astype(str).str.strip().unique())
    full_index = pd.MultiIndex.from_product([r_values, tg_values], names=["r", "tg"])

    expanded = (
        year_pivot.set_index(["r", "tg"])
        .reindex(full_index, fill_value=0.0)
        .reset_index()
    )

    for y in YEARS:
        y_str = str(y)
        df_que[y_str] = pd.to_numeric(df_que[y_str], errors="coerce").fillna(0.0)

    merged = df_que.merge(expanded, on=["r", "tg"], how="left", suffixes=("", "_add"))

    for y in YEARS:
        y_str = str(y)
        add_col = f"{y_str}_add"
        if add_col in merged.columns:
            merged[y_str] = merged[y_str] + pd.to_numeric(merged[add_col], errors="coerce").fillna(0.0)
            merged.drop(columns=[add_col], inplace=True)

    existing_pairs = df_que[["r", "tg"]].copy()
    new_pairs = expanded.merge(existing_pairs, on=["r", "tg"], how="left", indicator=True)
    new_rows = new_pairs[new_pairs["_merge"] == "left_only"].drop(columns=["_merge"])

    final_df = pd.concat([merged, new_rows], ignore_index=True, sort=False)
    final_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Filtered unit rows: {len(filtered)}")
    print(f"Canadian r count added: {len(r_values)}")
    print(f"New (r,tg) rows appended: {len(new_rows)}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
