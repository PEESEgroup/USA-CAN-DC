from pathlib import Path

import pandas as pd


def build_historical_year_factors(distpv_profile_path: Path) -> pd.Series:
    """Build normalized annual factors for 2010-2020 with 2020 as baseline=1."""
    profile = pd.read_csv(distpv_profile_path)

    # Keep year-like numeric columns only.
    year_cols = []
    for col in profile.columns:
        if str(col).isdigit():
            year_cols.append(int(col))

    if 2020 not in year_cols:
        raise ValueError("Column '2020' is required in distpvcap_stscen2023_mid_case.csv")

    totals = profile[[str(y) for y in year_cols]].sum(axis=0)
    totals.index = [int(c) for c in totals.index]
    totals = totals.sort_index()

    normalized = totals / totals.loc[2020]

    target_years = list(range(2010, 2021))
    annual = normalized.reindex(target_years).interpolate(method="linear", limit_direction="both")
    return annual


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    census_path = base_dir / "Canada_Census_with_ba_stx.csv"
    capacity_path = base_dir / "electricity-capacity-technology-2023.csv"
    distpv_profile_path = base_dir / "distpvcap_stscen2023_mid_case.csv"
    output_path = base_dir / "distpv_capacity_allocated_by_fips.csv"

    census = pd.read_csv(census_path, usecols=["FIPS", "population_ratio", "st_full"])
    census = census.dropna(subset=["FIPS", "population_ratio", "st_full"]).copy()

    capacity = pd.read_csv(capacity_path, usecols=["Scenario", "Region", "Variable", "Year", "Value"])
    capacity = capacity[
        (capacity["Scenario"] == "Current Measures")
        & (capacity["Variable"] == "Solar (Distributed)")
    ].copy()

    province_year_capacity = (
        capacity.groupby(["Region", "Year"], as_index=False)["Value"].sum()
        .rename(columns={"Region": "st_full", "Value": "capacity_mw"})
    )

    merged = census.merge(province_year_capacity, on="st_full", how="inner")
    merged["allocated_capacity_mw"] = merged["population_ratio"] * merged["capacity_mw"]

    out = (
        merged.pivot_table(
            index="FIPS",
            columns="Year",
            values="allocated_capacity_mw",
            aggfunc="sum",
            fill_value=0.0,
        )
        .sort_index()
        .sort_index(axis=1)
        .reset_index()
    )

    # Fill historical 2010-2019 using normalized annual profile and each FIPS 2020 value.
    factors = build_historical_year_factors(distpv_profile_path)
    if 2020 not in out.columns:
        raise ValueError("Output table does not contain year 2020; cannot backfill 2010-2019.")

    baseline_2020 = out[2020]
    for year in range(2010, 2020):
        out[year] = baseline_2020 * factors.loc[year]

    ordered_cols = ["FIPS"] + [y for y in range(2010, 2051) if y % 2 == 0]
    keep_cols = [c for c in ordered_cols if c in out.columns]
    out = out[keep_cols]

    out.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    print(f"Rows: {len(out)}, Years: {len(out.columns) - 1}")


if __name__ == "__main__":
    main()
