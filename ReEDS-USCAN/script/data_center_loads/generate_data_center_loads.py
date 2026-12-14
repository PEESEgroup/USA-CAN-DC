from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


US_GLOBAL_CAPACITY_SHARE = 0.53
SERVER_UTILIZATION = 0.484
GW_TO_MW = 1000.0
H5_CHUNK_ROWS = 10000
DEFAULT_MAX_OUTPUT_YEAR = 2035
DEFAULT_SCENARIOS = [
    # "high-application",
    "high-demand",
    "low-demand",
    # "low-power",
    "mid-case",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate scenario-specific BA data center loads and inject them into "
            "a ReEDS hourly load HDF5 file."
        )
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the input CSV/H5 files.",
    )
    parser.add_argument(
        "--input-h5",
        default="EER_IRAlow_uscan_load_hourly.h5",
        help="Source hourly load HDF5 file name.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        help="Optional scenario subset. Default is all scenarios found in the inputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    parser.add_argument(
        "--write-h5",
        action="store_true",
        help="Also generate scenario-specific hourly load HDF5 files.",
    )
    parser.add_argument(
        "--max-output-year",
        type=int,
        default=DEFAULT_MAX_OUTPUT_YEAR,
        help="Drop all rows whose modeled year is greater than this value in the output files.",
    )
    return parser.parse_args()


def load_inputs(workdir: Path) -> dict[str, pd.DataFrame]:
    return {
        "global_capacity": pd.read_csv(workdir / "global-ai-server-capacity-projection.csv"),
        "us_allocation": pd.read_csv(workdir / "US-States-AllocationRatio.csv"),
        "canada_capacity": pd.read_csv(workdir / "Canada-Provinces-AI-Capacity.csv"),
        "pue": pd.read_csv(workdir / "PUEWUE-USACAN.csv"),
        "ba_ratio": pd.read_csv(workdir / "ba_st_load_ratio.csv"),
    }


def validate_inputs(inputs: dict[str, pd.DataFrame]) -> list[str]:
    warnings: list[str] = []

    global_scenarios = set(inputs["global_capacity"]["scenario"].unique())
    canada_scenarios = set(inputs["canada_capacity"]["scenario"].unique())
    if global_scenarios != canada_scenarios:
        missing_in_global = sorted(canada_scenarios - global_scenarios)
        missing_in_canada = sorted(global_scenarios - canada_scenarios)
        raise ValueError(
            "Scenario mismatch between global and Canada capacity files. "
            f"Missing in global={missing_in_global}, missing in Canada={missing_in_canada}"
        )

    ratio_sums = inputs["ba_ratio"].groupby("st")["ratio"].sum()
    bad_ratio_sums = ratio_sums[~np.isclose(ratio_sums, 1.0, atol=1e-6)]
    if not bad_ratio_sums.empty:
        raise ValueError(
            "BA allocation ratios must sum to 1 by state/province. "
            f"Violations: {bad_ratio_sums.to_dict()}"
        )

    pue_regions = set(inputs["pue"]["State/Province"])
    ba_regions = set(inputs["ba_ratio"]["st"])

    pue_without_ba = sorted(pue_regions - ba_regions)
    if pue_without_ba:
        warnings.append(
            "PUE entries without BA mapping will not contribute load: "
            + ", ".join(pue_without_ba)
        )

    allocation_states = set(inputs["us_allocation"]["States"])
    us_states_in_ba = sorted((ba_regions & pue_regions) - set(inputs["canada_capacity"]["Province"]))
    missing_us_allocation = sorted(set(us_states_in_ba) - allocation_states)
    if missing_us_allocation:
        warnings.append(
            "US states in BA mapping but missing in US allocation table will be treated as zero: "
            + ", ".join(missing_us_allocation)
        )

    missing_pue_for_ba = sorted(ba_regions - pue_regions)
    if missing_pue_for_ba:
        warnings.append(
            "States/provinces in BA mapping but missing PUE values will only be allowed if they "
            "receive zero capacity from the scenario inputs: " + ", ".join(missing_pue_for_ba)
        )

    return warnings


def get_h5_metadata(h5_path: Path, max_output_year: int) -> tuple[list[str], list[int]]:
    with h5py.File(h5_path, "r") as f:
        columns = pd.Series(f["columns"][:]).map(lambda x: x.decode("utf-8")).tolist()
        years = (
            pd.Series(f["index_0"][:])
            .astype(int)
            .loc[lambda s: s <= max_output_year]
            .drop_duplicates()
            .tolist()
        )
    return columns, years


def build_state_capacity(inputs: dict[str, pd.DataFrame], scenario: str) -> pd.DataFrame:
    global_capacity = (
        inputs["global_capacity"]
        .loc[inputs["global_capacity"]["scenario"] == scenario, ["year", "accumulative_capacity_gw"]]
        .rename(columns={"accumulative_capacity_gw": "global_capacity_gw"})
    )
    if global_capacity.empty:
        raise ValueError(f"Scenario {scenario} not found in global capacity file.")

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
    us_capacity = us_capacity[["year", "region", "country", "capacity_gw"]]

    canada_capacity = (
        inputs["canada_capacity"]
        .loc[
            inputs["canada_capacity"]["scenario"] == scenario,
            ["year", "Province", "province_capacity_gw"],
        ]
        .rename(columns={"Province": "region", "province_capacity_gw": "capacity_gw"})
    )
    canada_capacity["country"] = "CAN"
    canada_capacity = canada_capacity[["year", "region", "country", "capacity_gw"]]

    capacity = pd.concat([us_capacity, canada_capacity], ignore_index=True)
    pue = inputs["pue"][["State/Province", "PUE"]].rename(columns={"State/Province": "region"})
    capacity = capacity.merge(pue, on="region", how="left", validate="many_to_one")
    missing_pue = sorted(capacity.loc[capacity["PUE"].isna(), "region"].unique().tolist())
    if missing_pue:
        raise ValueError(f"Missing PUE values for scenario {scenario}: {missing_pue}")

    capacity["server_load_mw"] = (
        capacity["capacity_gw"] * SERVER_UTILIZATION * capacity["PUE"] * GW_TO_MW
    )
    return capacity


def build_ba_loads(
    inputs: dict[str, pd.DataFrame],
    scenario: str,
    h5_ba_columns: list[str],
    h5_years: list[int],
) -> pd.DataFrame:
    capacity = build_state_capacity(inputs, scenario)
    ba_ratio = inputs["ba_ratio"].rename(columns={"st": "region"})
    ba_load = capacity.merge(ba_ratio, on="region", how="inner", validate="many_to_many")
    ba_load["ba_server_load_mw"] = ba_load["server_load_mw"] * ba_load["ratio"]

    scenario_years = sorted(capacity["year"].unique().tolist())
    ba_load_wide = (
        ba_load.pivot_table(
            index="ba",
            columns="year",
            values="ba_server_load_mw",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=h5_ba_columns, fill_value=0.0)
        .reindex(columns=h5_years, fill_value=0.0)
    )

    if scenario_years:
        non_scenario_years = [year for year in h5_years if year not in scenario_years]
        if non_scenario_years:
            ba_load_wide.loc[:, non_scenario_years] = 0.0

    return ba_load_wide.astype(np.float64)


def build_year_to_vector(ba_load_wide: pd.DataFrame) -> dict[int, np.ndarray]:
    return {
        int(year): ba_load_wide[year].to_numpy(dtype=np.float64)
        for year in ba_load_wide.columns
        if not np.isclose(ba_load_wide[year].to_numpy(dtype=np.float64), 0.0).all()
    }


def iter_year_ranges(years: np.ndarray) -> list[tuple[int, int, int]]:
    years = years.astype(np.int32, copy=False)
    breaks = np.flatnonzero(np.diff(years)) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(years)]))
    return [(int(years[start]), int(start), int(end)) for start, end in zip(starts, ends)]


def apply_ba_loads_to_h5(
    src_h5: Path,
    dst_h5: Path,
    year_to_vector: dict[int, np.ndarray],
    overwrite: bool,
    max_output_year: int,
) -> None:
    if dst_h5.exists():
        if not overwrite:
            raise FileExistsError(f"Output file already exists: {dst_h5}")
        dst_h5.unlink()

    with h5py.File(src_h5, "r") as src, h5py.File(dst_h5, "w") as dst:
        src_years = src["index_0"][:].astype(np.int32, copy=False)
        keep_mask = src_years <= max_output_year
        kept_rows = int(keep_mask.sum())
        if kept_rows == 0:
            raise ValueError(
                f"No rows remain after filtering {src_h5.name} to years <= {max_output_year}."
            )

        for key in src.keys():
            if key in {"data", "index_0", "index_1"}:
                continue
            src.copy(key, dst, name=key)

        dst.create_dataset("index_0", data=src["index_0"][:][keep_mask], dtype=src["index_0"].dtype)
        dst.create_dataset("index_1", data=src["index_1"][:][keep_mask], dtype=src["index_1"].dtype)

        src_data = src["data"]
        chunk_shape = src_data.chunks
        data_kwargs = {
            "shape": (kept_rows, src_data.shape[1]),
            "dtype": src_data.dtype,
        }
        if chunk_shape is not None:
            data_kwargs["chunks"] = (min(chunk_shape[0], kept_rows), chunk_shape[1])
        if src_data.compression is not None:
            data_kwargs["compression"] = src_data.compression
            data_kwargs["compression_opts"] = src_data.compression_opts
        dst_data = dst.create_dataset("data", **data_kwargs)

        out_row = 0
        for year, start, end in iter_year_ranges(src_years):
            if year > max_output_year:
                continue
            add_vector = year_to_vector.get(year)
            for chunk_start in range(start, end, H5_CHUNK_ROWS):
                chunk_end = min(chunk_start + H5_CHUNK_ROWS, end)
                chunk = src_data[chunk_start:chunk_end, :]
                if add_vector is not None:
                    chunk += add_vector
                next_out_row = out_row + (chunk_end - chunk_start)
                dst_data[out_row:next_out_row, :] = chunk
                out_row = next_out_row

        if out_row != kept_rows:
            raise RuntimeError(
                f"Wrote {out_row} rows to {dst_h5.name}, expected {kept_rows} after year filtering."
            )


def scenario_output_h5_name(input_h5_name: str, scenario: str) -> str:
    stem = Path(input_h5_name).stem
    if stem.endswith("_load_hourly"):
        prefix = stem[: -len("_load_hourly")]
    else:
        prefix = stem
    return f"{prefix}_{scenario}_load_hourly.h5"


def run() -> None:
    args = parse_args()
    workdir = args.workdir.resolve()
    input_h5 = workdir / args.input_h5

    if args.write_h5 and h5py is None:
        raise ImportError("h5py is required when --write-h5 is enabled.")

    if args.write_h5 and not input_h5.exists():
        raise FileNotFoundError(f"Input HDF5 file not found: {input_h5}")

    inputs = load_inputs(workdir)
    warnings = validate_inputs(inputs)
    for warning in warnings:
        print(f"Warning: {warning}")

    all_scenarios = sorted(inputs["global_capacity"]["scenario"].unique().tolist())
    scenarios = args.scenarios if args.scenarios else DEFAULT_SCENARIOS

    invalid_scenarios = sorted(set(scenarios) - set(all_scenarios))
    if invalid_scenarios:
        raise ValueError(f"Unknown scenarios requested: {invalid_scenarios}")

    if args.write_h5:
        h5_ba_columns, h5_years = get_h5_metadata(input_h5, args.max_output_year)
    else:
        h5_ba_columns = sorted(inputs["ba_ratio"]["ba"].astype(str).unique().tolist())
        scenario_years = sorted(
            pd.Index(inputs["global_capacity"]["year"])
            .union(inputs["canada_capacity"]["year"])
            .astype(int)
            .unique()
            .tolist()
        )
        h5_years = [year for year in scenario_years if year <= args.max_output_year]

    for scenario in scenarios:
        print(f"Processing scenario: {scenario}")
        ba_load_wide = build_ba_loads(inputs, scenario, h5_ba_columns, h5_years)
        ba_load_wide = ba_load_wide.loc[:, [year for year in ba_load_wide.columns if year <= args.max_output_year]]

        csv_path = workdir / f"ba_server_load_{scenario}.csv"
        if csv_path.exists() and not args.overwrite:
            raise FileExistsError(f"Output file already exists: {csv_path}")
        ba_load_wide.to_csv(csv_path, index_label="ba")

        if args.write_h5:
            output_h5 = workdir / scenario_output_h5_name(args.input_h5, scenario)
            apply_ba_loads_to_h5(
                src_h5=input_h5,
                dst_h5=output_h5,
                year_to_vector=build_year_to_vector(ba_load_wide),
                overwrite=args.overwrite,
                max_output_year=args.max_output_year,
            )
            print(f"  Wrote {csv_path.name} and {output_h5.name}")
        else:
            print(f"  Wrote {csv_path.name}")


if __name__ == "__main__":
    run()
