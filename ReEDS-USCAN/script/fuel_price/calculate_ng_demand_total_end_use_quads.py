from pathlib import Path

import pandas as pd

# 1 PJ = 0.0009478171203133172 Quads.
QUADS_PER_PJ = 1.0 / 1055.05585262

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


def aggregate_demand_quads(demand_df: pd.DataFrame) -> pd.DataFrame:
    filtered = demand_df[
        (demand_df["Scenario"] == "Current Measures")
        & (demand_df["Variable"] == "Natural Gas")
    ].copy()
    if "Sector" in filtered.columns:
        filtered = filtered[filtered["Sector"] == "Total End-Use"].copy()

    filtered = filtered[filtered["Region"].isin(REGION_MAP)].copy()
    filtered["Region"] = filtered["Region"].map(REGION_MAP)

    result = (
        filtered.groupby(["Year", "Region"], as_index=False)
        .agg(demand_pj=("Value", "sum"))
    )
    result["demand_quads"] = result["demand_pj"] * QUADS_PER_PJ

    return (
        result.pivot(index="Year", columns="Region", values="demand_quads")
        .sort_index()
        .reindex(columns=REGION_ORDER)
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    source_dir = base_dir / "source_data"

    primary_path = source_dir / "primary-demand-2023.csv"
    end_use_path = source_dir / "end-use-demand-2023.csv"
    primary_output_path = base_dir / "natural_gas_demand_primary_current_measures_quads.csv"
    end_use_output_path = base_dir / "natural_gas_demand_end_use_current_measures_quads.csv"
    diff_output_path = base_dir / "natural_gas_demand_primary_minus_end_use_current_measures_quads.csv"

    primary_demand = pd.read_csv(primary_path)
    end_use_demand = pd.read_csv(end_use_path)

    primary_pivot = aggregate_demand_quads(primary_demand)
    end_use_pivot = aggregate_demand_quads(end_use_demand)

    primary_pivot.to_csv(primary_output_path, index=True)
    end_use_pivot.to_csv(end_use_output_path, index=True)

    diff_pivot = primary_pivot.subtract(end_use_pivot, fill_value=0.0).sort_index()
    diff_pivot = diff_pivot.reindex(columns=REGION_ORDER)
    diff_pivot.to_csv(diff_output_path, index=True)

    print(f"Saved: {primary_output_path}")
    print(f"Saved: {end_use_output_path}")
    print(f"Saved: {diff_output_path}")
    print(f"Rows (years): {len(primary_pivot)}")


if __name__ == "__main__":
    main()
