from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


US_GLOBAL_CAPACITY_SHARE = 0.53
SERVER_UTILIZATION = 0.484
DEFAULT_OUTPUT_FILE = "st-ai-server-it-load.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate AI server IT load by US state and Canadian province for all scenarios."
        )
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the input CSV files.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_FILE,
        help="Output CSV file name.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output CSV if it already exists.",
    )
    return parser.parse_args()


def load_inputs(workdir: Path) -> dict[str, pd.DataFrame]:
    return {
        "global_capacity": pd.read_csv(workdir / "global-ai-server-capacity-projection.csv"),
        "us_allocation": pd.read_csv(workdir / "US-States-AllocationRatio.csv"),
        "canada_capacity": pd.read_csv(workdir / "Canada-Provinces-AI-Capacity.csv"),
    }


def validate_inputs(inputs: dict[str, pd.DataFrame]) -> None:
    global_scenarios = set(inputs["global_capacity"]["scenario"].unique())
    canada_scenarios = set(inputs["canada_capacity"]["scenario"].unique())
    if global_scenarios != canada_scenarios:
        missing_in_global = sorted(canada_scenarios - global_scenarios)
        missing_in_canada = sorted(global_scenarios - canada_scenarios)
        raise ValueError(
            "Scenario mismatch between global and Canada capacity files. "
            f"Missing in global={missing_in_global}, missing in Canada={missing_in_canada}"
        )

    ratio_sum = inputs["us_allocation"]["Allocation Ratio"].sum()
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"US allocation ratios must sum to 1.0, found {ratio_sum}")


def build_us_capacity(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    global_capacity = inputs["global_capacity"][
        ["scenario", "year", "accumulative_capacity_gw"]
    ].rename(columns={"accumulative_capacity_gw": "global_capacity_gw"})
    us_allocation = inputs["us_allocation"].rename(
        columns={"States": "region", "Allocation Ratio": "allocation_ratio"}
    )

    us_capacity = (
        global_capacity.assign(key=1)
        .merge(us_allocation.assign(key=1), on="key", how="inner")
        .drop(columns="key")
    )
    us_capacity["country"] = "USA"
    us_capacity["capacity_gw"] = (
        us_capacity["global_capacity_gw"] * US_GLOBAL_CAPACITY_SHARE * us_capacity["allocation_ratio"]
    )
    return us_capacity[["scenario", "year", "country", "region", "capacity_gw"]]


def build_canada_capacity(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    canada_capacity = inputs["canada_capacity"][
        ["scenario", "year", "Province", "province_capacity_gw"]
    ].rename(columns={"Province": "region", "province_capacity_gw": "capacity_gw"})
    canada_capacity["country"] = "CAN"
    return canada_capacity[["scenario", "year", "country", "region", "capacity_gw"]]


def build_state_it_load(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    capacity = pd.concat(
        [build_us_capacity(inputs), build_canada_capacity(inputs)],
        ignore_index=True,
    )
    capacity["it_load_gw"] = capacity["capacity_gw"] * SERVER_UTILIZATION
    capacity = capacity.sort_values(
        by=["scenario", "year", "country", "region"],
        kind="stable",
    ).reset_index(drop=True)
    return capacity


def run() -> None:
    args = parse_args()
    workdir = args.workdir.resolve()
    output_path = workdir / args.output

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output file already exists: {output_path}")

    inputs = load_inputs(workdir)
    validate_inputs(inputs)
    state_it_load = build_state_it_load(inputs)
    state_it_load.to_csv(output_path, index=False, float_format="%.9f")
    print(f"Wrote {output_path.name} with {len(state_it_load)} rows.")


if __name__ == "__main__":
    run()
