from pathlib import Path

import pandas as pd


def read_year_region_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_numeric(df.index, errors="coerce")
    df = df[~df.index.isna()].copy()
    df.index = df.index.astype(int)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_index()


def read_slope_csv(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df = df.rename(columns={"*cendiv": "region", "value": "slope"})
    df["slope"] = pd.to_numeric(df["slope"], errors="coerce")
    return df.set_index("region")["slope"]


def compute_intercept_from_slope(
    price_df: pd.DataFrame, demand_df: pd.DataFrame, slope_series: pd.Series
) -> pd.DataFrame:
    common_years = sorted(set(price_df.index).intersection(demand_df.index))
    common_regions = sorted(set(price_df.columns).intersection(demand_df.columns).intersection(slope_series.index))

    price = price_df.loc[common_years, common_regions].copy()
    demand = demand_df.loc[common_years, common_regions].copy()
    slopes = slope_series.loc[common_regions]

    return price.subtract(demand.mul(slopes, axis=1))


def main() -> None:
    base_dir = Path(__file__).resolve().parent

    price_path = base_dir / "natural_gas_weighted_price_current_measures_usd2004_per_mmbtu.csv"
    demand_primary_path = base_dir / "natural_gas_demand_primary_current_measures_quads.csv"
    demand_power_path = base_dir / "natural_gas_demand_primary_minus_end_use_current_measures_quads.csv"

    slope_primary_path = base_dir / "source_data" / "cd_beta0_allsector.csv"
    slope_power_path = base_dir / "source_data" / "cd_beta0.csv"
    intercept_primary_output = base_dir / "natural_gas_price_intercept_all_sector_usd2004_per_mmbtu.csv"
    intercept_power_output = base_dir / "natural_gas_price_intercept_power_usd2004_per_mmbtu.csv"

    price_df = read_year_region_csv(price_path)
    primary_demand_df = read_year_region_csv(demand_primary_path)
    power_demand_df = read_year_region_csv(demand_power_path)
    slope_primary = read_slope_csv(slope_primary_path)
    slope_power = read_slope_csv(slope_power_path)

    intercept_primary = compute_intercept_from_slope(price_df, primary_demand_df, slope_primary)
    intercept_power = compute_intercept_from_slope(price_df, power_demand_df, slope_power)

    # Intercept output: rows are years, columns are regions.
    intercept_primary.to_csv(intercept_primary_output, index=True)
    intercept_power.to_csv(intercept_power_output, index=True)

    print(f"Saved: {intercept_primary_output}")
    print(f"Saved: {intercept_power_output}")


if __name__ == "__main__":
    main()
