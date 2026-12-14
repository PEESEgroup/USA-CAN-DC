from pathlib import Path

import pandas as pd


def main() -> None:
    input_csv_path = Path(__file__).with_name("cappayments_ba.csv")
    output_csv_path = Path(__file__).with_name("cappayments_ba_filled.csv")
    df = pd.read_csv(input_csv_path)

    years = list(range(2010, 2071))
    target_regions = [f"p{i}" for i in range(137, 157)]

    source_df = df[~df["*r"].isin(target_regions)]
    year_median = source_df[source_df["t"].isin(years)].groupby("t")["value"].median()
    missing_years = sorted(set(years) - set(year_median.index.tolist()))
    if missing_years:
        raise ValueError(f"Cannot calculate medians for years: {missing_years}")

    full_index = pd.MultiIndex.from_product(
        [target_regions, years], names=["*r", "t"]
    )
    target_df = (
        df[df["*r"].isin(target_regions)][["*r", "t", "value"]]
        .set_index(["*r", "t"])
        .reindex(full_index)
        .reset_index()
    )

    fill_values = target_df["t"].map(year_median)
    target_df["value"] = target_df["value"].fillna(fill_values)

    df_other = df[~df["*r"].isin(target_regions)][["*r", "t", "value"]]
    merged = pd.concat([df_other, target_df], ignore_index=True)
    merged["r_num"] = merged["*r"].str.extract(r"^p(\d+)$").astype(int)
    merged = merged.sort_values(["r_num", "t"]).drop(columns=["r_num"]).reset_index(drop=True)
    merged.to_csv(output_csv_path, index=False, float_format="%.14g")


if __name__ == "__main__":
    main()
