from pathlib import Path

import pandas as pd

# Assumption: 2022 average FX rate (USD per CAD).
USD_PER_CAD_2022 = 0.7686
# Energy conversion: 1 MMBtu = 1.05505585262 GJ.
GJ_PER_MMBTU = 1.05505585262
REGION_MAP = {
    "British Columbia": "British_Columbia",
    "Alberta": "Alberta",
    "Saskatchewan": "Saskatchewan",
    "Manitoba": "Manitoba",
    "Ontario": "Ontario",
    "Quebec": "Quebec",
    "New Brunswick": "New_Brunswick",
    "Nova Scotia": "Nova_Scotia",
    "Newfoundland and Labrador": "Newfoundland",
    "Prince Edward Island": "Prince_Edward",
}
REGION_ORDER = [
    "British_Columbia",
    "Alberta",
    "Saskatchewan",
    "Manitoba",
    "Ontario",
    "Quebec",
    "New_Brunswick",
    "Nova_Scotia",
    "Newfoundland",
    "Prince_Edward",
]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    source_dir = base_dir / "source_data"
    deflator_path = base_dir.parent.parent / "inputs" / "financials" / "deflator.csv"

    demand_path = source_dir / "end-use-demand-2023.csv"
    price_path = source_dir / "end-use-prices-2023.csv"
    output_path = base_dir / "natural_gas_weighted_price_current_measures_usd2004_per_mmbtu.csv"

    demand = pd.read_csv(demand_path)
    price = pd.read_csv(price_path)

    keys = ["Scenario", "Region", "Variable", "Year", "Sector"]
    demand = demand.loc[:, keys + ["Value"]].rename(columns={"Value": "Demand_PJ"})
    price = price.loc[:, keys + ["Value"]].rename(columns={"Value": "Price_CAD_per_GJ_2022"})

    mask_demand = (demand["Scenario"] == "Current Measures") & (demand["Variable"] == "Natural Gas")
    mask_price = (price["Scenario"] == "Current Measures") & (price["Variable"] == "Natural Gas")
    demand = demand.loc[mask_demand].copy()
    price = price.loc[mask_price].copy()

    merged = demand.merge(
        price,
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    merged = merged[merged["Region"].isin(REGION_MAP)].copy()
    merged["Region"] = merged["Region"].map(REGION_MAP)

    deflator = pd.read_csv(deflator_path).rename(columns={"*Dollar.Year": "Dollar.Year"})
    usd2004_per_usd2022 = float(
        deflator.loc[deflator["Dollar.Year"] == 2022, "Deflator"].iloc[0]
    )

    merged = merged[merged["Demand_PJ"] > 0].copy()
    merged["Price_USD2004_per_MMBtu"] = (
        merged["Price_CAD_per_GJ_2022"]
        * USD_PER_CAD_2022
        * usd2004_per_usd2022
        * GJ_PER_MMBTU
    )
    merged["WeightedPrice"] = merged["Demand_PJ"] * merged["Price_USD2004_per_MMBtu"]

    result = (
        merged.groupby(["Region", "Year"], as_index=False)
        .agg(
            total_demand_pj=("Demand_PJ", "sum"),
            weighted_price_sum=("WeightedPrice", "sum"),
        )
    )
    result["avg_price_usd2004_per_mmbtu"] = result["weighted_price_sum"] / result["total_demand_pj"]
    result = result[["Year", "Region", "avg_price_usd2004_per_mmbtu"]]

    pivot_result = (
        result.pivot(index="Year", columns="Region", values="avg_price_usd2004_per_mmbtu")
        .sort_index()
        .reindex(columns=REGION_ORDER)
    )
    pivot_result.to_csv(output_path, index=True)
    print(f"Saved: {output_path}")
    print(f"Rows (years): {len(pivot_result)}")


if __name__ == "__main__":
    main()
