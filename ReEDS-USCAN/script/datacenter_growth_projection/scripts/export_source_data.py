from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def export_stock_source_data() -> Path:
    source = pd.read_csv(RESULTS / "us_canada_capacity_2022_2035.csv")

    panel_specs = {
        "FigS6a": {
            "us_low_year_end_rated_it_capacity_gw": "low_year_end_rated_it_capacity_gw",
            "us_mid_year_end_rated_it_capacity_gw": "mid_year_end_rated_it_capacity_gw",
            "us_high_year_end_rated_it_capacity_gw": "high_year_end_rated_it_capacity_gw",
        },
        "FigS6b": {
            "canada_low_year_end_rated_it_capacity_gw": "low_year_end_rated_it_capacity_gw",
            "canada_mid_year_end_rated_it_capacity_gw": "mid_year_end_rated_it_capacity_gw",
            "canada_high_year_end_rated_it_capacity_gw": "high_year_end_rated_it_capacity_gw",
        },
    }

    out_path = RESULTS / "FigS6.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, columns in panel_specs.items():
            panel = source[["year", *columns.keys()]].rename(columns=columns)
            panel.to_excel(writer, sheet_name=sheet_name, index=False)

    return out_path


if __name__ == "__main__":
    print(export_stock_source_data())
