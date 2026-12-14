"""Run the public, harmonized AIDC-only I-O accounting for one ReEDS case.

This is intentionally a sibling of ``campus_employment.py``.  It writes new
files only and never alters legacy campus/JEDI outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .assumptions import AssumptionRegister
from .calibration import DataCenterCalibration
from .construction_model import (
    compute_construction_job_years_from_intensity,
    spread_construction_job_years,
)
from .harmonized_capex import build_capex_benchmark
from .harmonized_io import HarmonizedRegionalIO, RegionalResponse
from .io_loaders import load_datacenter_outputs
from .operations_model import compute_operating_jobs
from .public_bea_lq_io import DEFAULT_NORMALIZED_DIR, PublicBEALQIO


METHOD_VERSION = "harmonized_public_regional_io_v1"

DEFAULT_CANADA_CONSTRUCTION_EQUIPMENT_FIX_PATH = (
    DEFAULT_NORMALIZED_DIR / "harmonized_aidc_canada_construction_equipment_fix.csv"
)


def _apply_canada_construction_equipment_fix(
    responses: dict[tuple[str, str], RegionalResponse],
    path: Path = DEFAULT_CANADA_CONSTRUCTION_EQUIPMENT_FIX_PATH,
) -> None:
    """Overwrite each Canadian province's construction-phase indirect/induced
    coefficients in place, mirroring the correction already applied to the
    sibling `campus_employment.py` pipeline (`spend_io.py`'s
    `_zero_equipment_local_share` and `_recalibrate_canada_construction_retention`).

    The raw StatCan 36-10-0595-01 "datacenter_construction" multiplier used to
    build `harmonized_aidc_regional_responses.csv` keeps a genuine local share
    on the wholesale-trade/transportation margin of imported IT hardware, so
    it reads as indirect-plus-equipment-margin rather than indirect-only, the
    same equipment-margin artifact found and corrected in the spend-IO
    pipeline. The override table's indirect component additionally carries
    that pipeline's US-northern-border-state retention re-benchmark; induced
    keeps the equipment-fix-only value (matching the spend-IO pipeline's own
    scope, which does not re-benchmark induced). Direct is untouched. See
    `build_canada_construction_retention_recalibration.py` for the equipment-
    fix and retention-recalibration derivation this override table reuses.
    """
    overrides = pd.read_csv(path)
    for row in overrides.itertuples(index=False):
        key = (str(row.region), "construction")
        if key not in responses:
            continue
        coeff = responses[key].coefficients
        coeff[(str(row.effect), "jobs")] = float(row.jobs_per_2024_usd)
        coeff[(str(row.effect), "earnings_usd")] = float(row.earnings_usd_per_2024_usd)
        coeff[(str(row.effect), "value_added_usd")] = float(
            row.value_added_usd_per_2024_usd
        )


def _responses(path: Path) -> dict[tuple[str, str], RegionalResponse]:
    frame = pd.read_csv(path)
    required = {
        "region",
        "country",
        "phase",
        "effect",
        "jobs_per_2024_usd",
        "earnings_usd_per_2024_usd",
        "value_added_usd_per_2024_usd",
        "source_data_vintages",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Harmonized response file missing columns: {sorted(missing)}")
    result: dict[tuple[str, str], RegionalResponse] = {}
    for (region, phase), group in frame.groupby(["region", "phase"], sort=False):
        if (
            set(group["effect"]) != {"direct", "indirect", "induced"}
            or group["country"].nunique() != 1
        ):
            raise ValueError(f"Incomplete response for {region}/{phase}")
        coeff: dict[tuple[str, str], float] = {}
        for row in group.itertuples(index=False):
            coeff[(str(row.effect), "jobs")] = float(row.jobs_per_2024_usd)
            coeff[(str(row.effect), "earnings_usd")] = float(
                row.earnings_usd_per_2024_usd
            )
            coeff[(str(row.effect), "value_added_usd")] = float(
                row.value_added_usd_per_2024_usd
            )
        result[(str(region), str(phase))] = RegionalResponse(
            str(region),
            str(group["country"].iloc[0]),
            str(phase),
            coeff,
            str(group["source_data_vintages"].iloc[0]),
        )
    return result


def _common_operating_output_per_fte(
    model: PublicBEALQIO, calibration: DataCenterCalibration
) -> float:
    rows = model.regional.loc[
        model.regional["bea_industry"].astype(str).eq("518200")
    ].copy()
    compensation = rows["earnings_per_output_2024"] / rows["jobs_per_output_2024"]
    if compensation.empty or compensation.isna().any() or (compensation <= 0).any():
        raise ValueError("Cannot derive public common operating compensation benchmark")
    return float(compensation.median() / calibration.operating_employee_comp_share)


def _country(frame: pd.DataFrame, hierarchy: pd.DataFrame) -> pd.DataFrame:
    output = frame.merge(
        hierarchy[["st", "country"]], on="st", how="left", validate="many_to_one"
    )
    output["country"] = output["country"].replace({"US": "USA", "Canada": "CAN"})
    if output["country"].isna().any() or not set(output["country"]).issubset(
        {"USA", "CAN"}
    ):
        raise ValueError("AIDC rows cannot be mapped to USA/CAN")
    return output


def build_case(
    case_dir: Path,
    output_dir: Path | None = None,
    normalized_dir: Path = DEFAULT_NORMALIZED_DIR,
    scenario: str = "base",
) -> tuple[Path, Path, Path]:
    """Create annual, demand-detail, and provenance outputs for one case."""
    case = load_datacenter_outputs(case_dir)
    output_dir = output_dir or (
        Path(case_dir).parent.parent / "employment" / "results" / case.case_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    assumptions = AssumptionRegister.load()
    if scenario not in {"low", "base", "high"}:
        raise ValueError(f"Unknown AIDC employment scenario: {scenario}")
    calibration = DataCenterCalibration.from_assumptions(assumptions)
    benchmark, observations = build_capex_benchmark()
    model = PublicBEALQIO.load(normalized_dir)
    responses = _responses(normalized_dir / "harmonized_aidc_regional_responses.csv")
    _apply_canada_construction_equipment_fix(responses)

    construction = compute_construction_job_years_from_intensity(
        case.it_inv,
        case.modeled_years,
        float(getattr(assumptions.triplet("direct_construction_job_years_per_mw_it"), scenario)),
        float(getattr(assumptions.triplet("construction_duration_years"), scenario)),
    )
    construction["gross_capex_per_mw_it_2024_usd"] = benchmark
    construction["construction_final_demand_total_2024_usd"] = (
        construction["mw_increment"] * benchmark * calibration.capex_share_construction
    )
    construction = spread_construction_job_years(construction)
    if not construction.empty:
        construction = _country(construction, case.hierarchy)
        construction["region"] = construction["st"]
        construction["phase"] = "construction"
        construction["final_demand_2024_usd"] = (
            construction["construction_final_demand_total_2024_usd"]
            * construction["construction_allocation_fraction"]
        )
        construction["direct_operating_fte"] = 0.0
        construction["direct_construction_job_years"] = construction[
            "direct_construction_job_years"
        ]

    operating = compute_operating_jobs(
        case.it_cap,
        case.modeled_years,
        float(getattr(assumptions.triplet("direct_jobs_per_mw_operating"), scenario)),
    )
    operating = _country(operating, case.hierarchy)
    common_output_per_fte = _common_operating_output_per_fte(model, calibration)
    operating["region"] = operating["st"]
    operating["phase"] = "operations"
    # `dc_operating_electricity_share` (config/assumptions.yml) is documented as
    # "retained as accounting but excluded from the campus supplier shock": the
    # regional I-O response should only be triggered by the facility's
    # non-electric output, since the generation/transmission activity serving
    # that electricity demand is reported separately through JEDI/ReEDS
    # (see the electricity-diagnostic block below). `total_operating_output_2024_usd`
    # keeps the pre-exclusion total so that diagnostic can still report the
    # excluded electricity share on the correct (undivided) base.
    operating["total_operating_output_2024_usd"] = (
        operating["direct_operating_jobs"] * common_output_per_fte
    )
    operating["final_demand_2024_usd"] = operating[
        "total_operating_output_2024_usd"
    ] * (1.0 - calibration.operating_electricity_share)
    operating["direct_operating_fte"] = operating["direct_operating_jobs"]
    operating["direct_construction_job_years"] = 0.0
    operating["case_name"] = case.case_name

    demand = pd.concat([construction, operating], ignore_index=True, sort=False)
    demand = demand.loc[demand["final_demand_2024_usd"].notna()].copy()
    demand["case_name"] = case.case_name
    demand["excluded_from_aidc_total"] = False
    demand_detail = demand[
        [
            "case_name",
            "impact_year",
            "st",
            "region",
            "country",
            "phase",
            "final_demand_2024_usd",
            "direct_construction_job_years",
            "direct_operating_fte",
            "excluded_from_aidc_total",
        ]
    ].copy()
    electricity = operating[
        ["case_name", "impact_year", "st", "region", "country", "direct_operating_fte"]
    ].copy()
    electricity["phase"] = "electricity_diagnostic"
    electricity["final_demand_2024_usd"] = (
        operating["total_operating_output_2024_usd"]
        * calibration.operating_electricity_share
    )
    electricity["direct_construction_job_years"] = 0.0
    electricity["excluded_from_aidc_total"] = True
    demand_detail = pd.concat(
        [demand_detail, electricity[demand_detail.columns]], ignore_index=True
    )

    io_demand = demand.drop(
        columns=["direct_construction_job_years", "direct_operating_fte"],
        errors="ignore",
    )
    annual = HarmonizedRegionalIO().apply(io_demand, responses)
    # A no-data-center counterfactual is a valid zero-impact case.  Preserve
    # the annual schema so downstream staging can remove (zero) legacy AIDC
    # rows without treating the absence of demand as a failed model run.
    if annual.empty and "region" not in annual.columns:
        annual = pd.DataFrame(
            columns=[
                "region",
                "country",
                "phase",
                "impact_year",
                "effect",
                "jobs",
                "earnings_usd",
                "value_added_usd",
                "type_i_total_jobs",
                "type_i_total_earnings_usd",
                "type_i_total_value_added_usd",
                "type_ii_total_jobs",
                "type_ii_total_earnings_usd",
                "type_ii_total_value_added_usd",
                "source_data_vintages",
            ]
        )
    annual["case_name"] = case.case_name
    annual["scenario"] = scenario
    annual["st"] = annual["region"]
    direct_employment = demand.groupby(
        ["region", "impact_year", "phase"], as_index=False
    )[["direct_construction_job_years", "direct_operating_fte"]].sum()
    annual = annual.merge(
        direct_employment,
        on=["region", "impact_year", "phase"],
        how="left",
        validate="many_to_one",
    )
    annual["employment_unit"] = (
        "annual_jobs_or_job_years; direct operating value is FTE"
    )
    annual_path = output_dir / "aidc_harmonized_impacts_annual.csv"
    detail_path = output_dir / "aidc_harmonized_impacts_detail.csv"
    provenance_path = output_dir / "aidc_harmonized_provenance.json"
    annual.to_csv(annual_path, index=False)
    demand_detail.to_csv(detail_path, index=False)
    provenance_path.write_text(
        json.dumps(
            {
                "method_version": METHOD_VERSION,
                "scenario": scenario,
                "currency": "USD",
                "price_year": 2024,
                "type_i": "direct + indirect",
                "type_ii": "direct + indirect + induced",
                "capex_per_mw_it_2024_usd": benchmark,
                "common_operating_output_per_fte_2024_usd": common_output_per_fte,
                "electricity_excluded_from_aidc_total": True,
                "capex_observations": observations.to_dict("records"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return annual_path, detail_path, provenance_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--normalized-dir", type=Path, default=DEFAULT_NORMALIZED_DIR)
    parser.add_argument("--scenario", choices=("low", "base", "high"), default="base")
    args = parser.parse_args(argv)
    outputs = build_case(args.case_dir, args.output_dir, args.normalized_dir, args.scenario)
    print("Wrote " + ", ".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()
