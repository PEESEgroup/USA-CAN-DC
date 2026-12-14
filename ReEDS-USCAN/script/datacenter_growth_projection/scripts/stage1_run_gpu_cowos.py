#!/usr/bin/env python3
"""CoWoS-based AI-accelerator capacity and U.S. national allocation model.

Scope implemented (merged, capacity-only edition):
  IV. GPU capacity module: CoWoS supply-chain model
  V.  Global-to-U.S. geographic allocation (national share only)

This is the Final-package edition of the first-stage model. Relative to the
original stage-one deliverable, the U.S.-to-state spatial disaggregation has
been removed: it was never consumed by the downstream device-stock or
capacity-scenario stages and falls outside the country-level (U.S., Canada)
capacity deliverable produced by this package. The CoWoS supply-chain
reconstruction, generation-level shipment resolution, and the national
(53%, with 30%/70% sensitivity) allocation are unchanged from the original
stage-one implementation.

The script reproduces the source paper's annual Eq. (1) structure and writes
fully auditable intermediate tables. It uses only the Python standard library.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

TOL = 1e-9

# Single source of truth for the three primary global-SI deployment scenarios.
# The server-power dimension is retained explicitly but fixed at Moderate.
PRIMARY_SCENARIO_CONFIG = {
    "low": {
        "scenario_id": "low_demand", "scenario_cn": "低",
        "cowos": "low", "power": "moderate", "adoption": "standard",
    },
    "medium": {
        "scenario_id": "mid_case", "scenario_cn": "中",
        "cowos": "medium", "power": "moderate", "adoption": "standard",
    },
    "high": {
        "scenario_id": "high_demand", "scenario_cn": "高",
        "cowos": "high", "power": "moderate", "adoption": "accelerated",
    },
}


class ModelInputError(ValueError):
    """Raised when an input table violates a model invariant."""


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        raise ModelInputError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: object, label: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ModelInputError(f"Invalid numeric value for {label}: {value!r}") from exc


def as_int(value: object, label: str) -> int:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError) as exc:
        raise ModelInputError(f"Invalid integer value for {label}: {value!r}") from exc


def as_bool(value: object, label: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ModelInputError(f"Invalid boolean value for {label}: {value!r}")


@dataclass(frozen=True)
class Generation:
    generation_id: str
    platform: str
    release_year: int
    units_per_wafer: float
    rated_power_kw: float
    accelerators_per_server: float


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    scenario_cn: str
    cowos_path: str
    power_path: str
    adoption_path: str


def load_config(input_dir: Path) -> Dict[str, str]:
    rows = read_csv(input_dir / "model_config.csv")
    return {row["parameter"].strip(): row["value"].strip() for row in rows}


def load_cowos(input_dir: Path) -> Dict[int, Dict[str, float]]:
    rows = read_csv(input_dir / "cowos_capacity_annual.csv")
    data: Dict[int, Dict[str, float]] = {}
    for row in rows:
        year = as_int(row["year"], "CoWoS year")
        data[year] = {
            "low": as_float(row["low_avg_wafer_per_month"], f"{year} low CoWoS"),
            "medium": as_float(row["medium_avg_wafer_per_month"], f"{year} medium CoWoS"),
            "high": as_float(row["high_avg_wafer_per_month"], f"{year} high CoWoS"),
        }
    return data


def load_ai_allocation(input_dir: Path) -> Dict[int, float]:
    rows = read_csv(input_dir / "cowos_ai_allocation.csv")
    return {as_int(r["year"], "allocation year"): as_float(r["ai_allocation_share"], "AI allocation share") for r in rows}


def load_generations(input_dir: Path) -> Dict[str, Generation]:
    rows = read_csv(input_dir / "gpu_generations.csv")
    generations: Dict[str, Generation] = {}
    for row in rows:
        gid = row["generation_id"].strip()
        generations[gid] = Generation(
            generation_id=gid,
            platform=row["platform"].strip(),
            release_year=as_int(row["release_year"], f"{gid} release year"),
            units_per_wafer=as_float(row["units_per_wafer"], f"{gid} units per wafer"),
            rated_power_kw=as_float(row["rated_power_kw"], f"{gid} Moderate rated power"),
            accelerators_per_server=as_float(row["accelerators_per_server"], f"{gid} accelerators/server"),
        )
    return generations


def load_scenarios() -> List[Scenario]:
    return [Scenario(
        scenario_id=str(config["scenario_id"]),
        scenario_cn=str(config["scenario_cn"]),
        cowos_path=str(config["cowos"]),
        power_path=str(config["power"]),
        adoption_path=str(config["adoption"]),
    ) for config in PRIMARY_SCENARIO_CONFIG.values()]


def load_adoption(input_dir: Path, generation_ids: Iterable[str]) -> Dict[Tuple[str, int], Dict[str, float]]:
    gids = list(generation_ids)
    rows = read_csv(input_dir / "adoption_shares.csv")
    result: Dict[Tuple[str, int], Dict[str, float]] = {}
    for row in rows:
        key = (row["adoption_path"].strip(), as_int(row["year"], "adoption year"))
        result[key] = {gid: as_float(row[f"{gid}_share"], f"{key} {gid} share") for gid in gids}
    return result


def load_low_end(input_dir: Path) -> Dict[str, float]:
    rows = read_csv(input_dir / "low_end_gpu.csv")
    return {r["parameter"].strip(): as_float(r["value"], f"low-end {r['parameter']}") for r in rows}


def load_us_allocations(input_dir: Path) -> Dict[str, float]:
    rows = read_csv(input_dir / "us_country_allocation.csv")
    return {r["allocation_case"].strip(): as_float(r["us_share"], f"U.S. share {r['allocation_case']}") for r in rows}


def validate_inputs(
    years: Sequence[int], cowos: Mapping[int, Mapping[str, float]], ai_alloc: Mapping[int, float],
    generations: Mapping[str, Generation], scenarios: Sequence[Scenario],
    adoption: Mapping[Tuple[str, int], Mapping[str, float]], us_allocations: Mapping[str, float],
) -> List[dict]:
    checks: List[dict] = []

    def record(check: str, passed: bool, value: object, criterion: str) -> None:
        checks.append({"check": check, "passed": int(passed), "value": value, "criterion": criterion})
        if not passed:
            raise ModelInputError(f"Audit check failed: {check}; value={value}; criterion={criterion}")

    record("CoWoS year coverage", all(y in cowos for y in years), sorted(cowos), f"contains every year {years[0]}-{years[-1]}")
    record("AI allocation year coverage", all(y in ai_alloc for y in years), sorted(ai_alloc), f"contains every year {years[0]}-{years[-1]}")
    record("CoWoS nonnegative", all(cowos[y][p] >= 0 for y in years for p in ("low", "medium", "high")), "all", ">= 0")
    record("CoWoS pathway ordering", all(cowos[y]["low"] <= cowos[y]["medium"] <= cowos[y]["high"] for y in years), "all", "low <= medium <= high")
    record("CoWoS annual-average quarterly grid", all(abs(cowos[y][p] / 250.0 - round(cowos[y][p] / 250.0)) <= TOL for y in years for p in ("low", "medium", "high")), "all", "multiples of 250 wafers/month, consistent with four-quarter arithmetic means")
    record("AI allocation bounds", all(0 <= ai_alloc[y] <= 1 for y in years), "all", "0 <= share <= 1")

    valid_cowos = {"low", "medium", "high"}
    valid_adoption = {path for path, _ in adoption}
    record("Scenario CoWoS references", all(s.cowos_path in valid_cowos for s in scenarios), [s.cowos_path for s in scenarios], str(valid_cowos))
    record("Primary scenario configuration", [(s.cowos_path, s.power_path, s.adoption_path) for s in scenarios] == [("low", "moderate", "standard"), ("medium", "moderate", "standard"), ("high", "moderate", "accelerated")], [(s.cowos_path, s.power_path, s.adoption_path) for s in scenarios], "global-SI low/medium/high mapping")
    record("Scenario power pathway fixed", all(s.power_path == "moderate" for s in scenarios), [s.power_path for s in scenarios], "all primary scenarios use moderate")
    record("Scenario adoption references", all(s.adoption_path in valid_adoption for s in scenarios), [s.adoption_path for s in scenarios], str(valid_adoption))

    for path in valid_adoption:
        for year in years:
            shares = adoption.get((path, year))
            record(f"Adoption coverage {path} {year}", shares is not None, shares, "row exists")
            total = sum(shares.values()) if shares else math.nan
            record(f"Adoption sum {path} {year}", abs(total - 1.0) <= 1e-8, total, "= 1.0")
            record(f"Adoption bounds {path} {year}", all(-TOL <= v <= 1 + TOL for v in shares.values()), shares, "0 <= share <= 1")

    record("Generation technical parameters", all(g.units_per_wafer > 0 and g.accelerators_per_server > 0 and g.rated_power_kw > 0 for g in generations.values()), "all", "> 0")
    active_power_by_generation = {"G2022": 10.2, "G2024": 14.3, "G2026": 16.5, "G2028": 21.2}
    record("Moderate rated-power parameters", {gid: generations[gid].rated_power_kw for gid in active_power_by_generation} == active_power_by_generation, {gid: generations[gid].rated_power_kw for gid in active_power_by_generation}, str(active_power_by_generation))
    record("U.S. allocation bounds", all(0 <= v <= 1 for v in us_allocations.values()), us_allocations, "0 <= share <= 1")
    return checks


def rolling_sum(values: Mapping[int, float], year: int, lifetime_years: int) -> float:
    return sum(v for cohort, v in values.items() if year - lifetime_years + 1 <= cohort <= year)


def run_model(input_dir: Path, output_dir: Path) -> None:
    config = load_config(input_dir)
    start_year = as_int(config["analysis_start_year"], "analysis_start_year")
    end_year = as_int(config["analysis_end_year"], "analysis_end_year")
    lifetime_years = as_int(config["source_reproduction_lifetime_years"], "source_reproduction_lifetime_years")
    include_low_end = as_bool(config["include_low_end_gpu"], "include_low_end_gpu")
    primary_us_case = config["primary_us_allocation_case"]
    years = list(range(start_year, end_year + 1))

    cowos = load_cowos(input_dir)
    ai_alloc = load_ai_allocation(input_dir)
    generations = load_generations(input_dir)
    scenarios = load_scenarios()
    adoption = load_adoption(input_dir, generations)
    low_end = load_low_end(input_dir)
    us_allocations = load_us_allocations(input_dir)

    audit_rows = validate_inputs(years, cowos, ai_alloc, generations, scenarios, adoption, us_allocations)
    if primary_us_case not in us_allocations:
        raise ModelInputError(f"primary_us_allocation_case {primary_us_case!r} not found")

    low_end_server_power_kw = low_end["rack_rated_power"] * low_end["accelerators_per_server"] / low_end["accelerators_per_rack"]
    low_end_shipment_capacity_gw = low_end["annual_server_shipments"] * low_end_server_power_kw / 1e6 if include_low_end else 0.0

    generation_rows: List[dict] = []
    summary_rows: List[dict] = []
    scenario_shipments: Dict[str, Dict[int, float]] = defaultdict(dict)

    for scenario in scenarios:
        for year in years:
            avg_monthly = cowos[year][scenario.cowos_path]
            annual_cowos_wafers = avg_monthly * 12.0
            ai_wafers = annual_cowos_wafers * ai_alloc[year]
            shares = adoption[(scenario.adoption_path, year)]

            weighted_units_per_wafer = sum(shares[gid] * generations[gid].units_per_wafer for gid in generations)
            weighted_rated_power_kw = sum(shares[gid] * generations[gid].rated_power_kw for gid in generations)
            source_equation_server_units = ai_wafers * weighted_units_per_wafer / generations[next(iter(generations))].accelerators_per_server
            source_equation_top_capacity_gw = source_equation_server_units * weighted_rated_power_kw / 1e6

            generation_resolved_server_units = 0.0
            generation_resolved_capacity_gw = 0.0
            for gid, gen in generations.items():
                share = shares[gid]
                accelerator_units = ai_wafers * share * gen.units_per_wafer
                server_units = accelerator_units / gen.accelerators_per_server
                rated_power_kw = gen.rated_power_kw
                capacity_gw = server_units * rated_power_kw / 1e6
                generation_resolved_server_units += server_units
                generation_resolved_capacity_gw += capacity_gw
                generation_rows.append({
                    "scenario_id": scenario.scenario_id,
                    "scenario_cn": scenario.scenario_cn,
                    "year": year,
                    "cowos_path": scenario.cowos_path,
                    "power_path": scenario.power_path,
                    "adoption_path": scenario.adoption_path,
                    "cowos_avg_wafer_per_month": round(avg_monthly, 6),
                    "annual_cowos_wafers": round(annual_cowos_wafers, 6),
                    "ai_allocation_share": round(ai_alloc[year], 6),
                    "ai_allocated_wafers": round(ai_wafers, 6),
                    "generation_id": gid,
                    "platform": gen.platform,
                    "adoption_share": round(share, 9),
                    "units_per_wafer": gen.units_per_wafer,
                    "accelerator_units": round(accelerator_units, 6),
                    "accelerators_per_server": gen.accelerators_per_server,
                    "server_units_generation_resolved": round(server_units, 6),
                    "rated_power_kw": rated_power_kw,
                    "shipment_capacity_generation_resolved_gw": round(capacity_gw, 9),
                })

            # The methodology's capacity equation is generation resolved: sum the
            # product of adoption share, yield and power within each generation.
            # A product of separately weighted means introduces cross terms in
            # mixed-generation years and is retained above only as a diagnostic.
            total_global_shipment_capacity_gw = generation_resolved_capacity_gw + low_end_shipment_capacity_gw
            scenario_shipments[scenario.scenario_id][year] = total_global_shipment_capacity_gw
            summary_rows.append({
                "scenario_id": scenario.scenario_id,
                "scenario_cn": scenario.scenario_cn,
                "year": year,
                "cowos_path": scenario.cowos_path,
                "power_path": scenario.power_path,
                "adoption_path": scenario.adoption_path,
                "cowos_avg_wafer_per_month": round(avg_monthly, 3),
                "annual_cowos_wafers": round(annual_cowos_wafers, 3),
                "ai_allocation_share": round(ai_alloc[year], 6),
                "weighted_units_per_wafer": round(weighted_units_per_wafer, 6),
                "weighted_rated_power_kw": round(weighted_rated_power_kw, 6),
                "top_tier_server_shipments_source_equation": round(source_equation_server_units, 3),
                "top_tier_shipment_capacity_source_equation_gw": round(source_equation_top_capacity_gw, 9),
                "top_tier_server_shipments_generation_resolved": round(generation_resolved_server_units, 3),
                "top_tier_shipment_capacity_generation_resolved_gw": round(generation_resolved_capacity_gw, 9),
                "source_equation_minus_generation_resolved_gw": round(source_equation_top_capacity_gw - generation_resolved_capacity_gw, 9),
                "low_end_server_power_kw": round(low_end_server_power_kw, 9),
                "low_end_shipment_capacity_gw": round(low_end_shipment_capacity_gw, 9),
                "total_global_ai_accelerator_shipment_capacity_gw": round(total_global_shipment_capacity_gw, 9),
            })

    # Add rolling installed capacity and primary U.S. national allocation to summary rows.
    summary_index = {(r["scenario_id"], int(r["year"])): r for r in summary_rows}
    us_sensitivity_rows: List[dict] = []
    for scenario in scenarios:
        sid = scenario.scenario_id
        for year in years:
            installed_global = rolling_sum(scenario_shipments[sid], year, lifetime_years)
            row = summary_index[(sid, year)]
            row["provisional_global_installed_capacity_source_lifetime_gw"] = round(installed_global, 9)
            row["source_reproduction_lifetime_years"] = lifetime_years

            for allocation_case, share in us_allocations.items():
                us_shipment = scenario_shipments[sid][year] * share
                us_installed = installed_global * share
                us_sensitivity_rows.append({
                    "scenario_id": sid,
                    "scenario_cn": scenario.scenario_cn,
                    "year": year,
                    "allocation_case": allocation_case,
                    "us_share": share,
                    "global_shipment_capacity_gw": round(scenario_shipments[sid][year], 9),
                    "us_shipment_capacity_gw": round(us_shipment, 9),
                    "provisional_global_installed_capacity_gw": round(installed_global, 9),
                    "provisional_us_installed_capacity_gw": round(us_installed, 9),
                })
                if allocation_case == primary_us_case:
                    row["primary_us_allocation_case"] = primary_us_case
                    row["primary_us_share"] = share
                    row["us_ai_accelerator_shipment_capacity_gw"] = round(us_shipment, 9)
                    row["provisional_us_installed_capacity_source_lifetime_gw"] = round(us_installed, 9)

    # Reproduction comparison against the source companion code.
    validation_targets = read_csv(input_dir / "validation_targets.csv")
    target_map = {(r["scenario_id"].strip(), as_int(r["year"], "validation year")): as_float(r["source_capacity_gw"], "validation capacity") for r in validation_targets}
    validation_rows: List[dict] = []
    for scenario in scenarios:
        for year in years:
            key = (scenario.scenario_id, year)
            if key not in target_map:
                continue
            model_value = rolling_sum(scenario_shipments[scenario.scenario_id], year, lifetime_years)
            target = target_map[key]
            diff = model_value - target
            pct = diff / target * 100 if target else math.nan
            validation_rows.append({
                "scenario_id": scenario.scenario_id,
                "scenario_cn": scenario.scenario_cn,
                "year": year,
                "model_provisional_installed_capacity_gw": round(model_value, 9),
                "source_companion_code_capacity_gw": round(target, 9),
                "difference_gw": round(diff, 9),
                "difference_percent": round(pct, 6),
                "interpretation": "Expected residual from figure digitization, rounded inputs, and incomplete disclosure of the source's internal quarterly data.",
            })

    # Additional audit checks on outputs.
    low_id = str(PRIMARY_SCENARIO_CONFIG["low"]["scenario_id"])
    medium_id = str(PRIMARY_SCENARIO_CONFIG["medium"]["scenario_id"])
    high_id = str(PRIMARY_SCENARIO_CONFIG["high"]["scenario_id"])
    low_medium_equal_through_2026 = all(
        abs(float(summary_index[(low_id, year)]["top_tier_shipment_capacity_generation_resolved_gw"])
            - float(summary_index[(medium_id, year)]["top_tier_shipment_capacity_generation_resolved_gw"])) <= TOL
        and abs(scenario_shipments[low_id][year] - scenario_shipments[medium_id][year]) <= TOL
        for year in range(2022, 2027)
    )
    audit_rows.append({"check": "Low-Medium equality through 2026", "passed": int(low_medium_equal_through_2026), "value": "2022-2026", "criterion": "identical high-end and total additions under identical CoWoS, power and adoption inputs"})
    high_equal_through_2023 = all(abs(scenario_shipments[high_id][year] - scenario_shipments[low_id][year]) <= TOL for year in (2022, 2023))
    audit_rows.append({"check": "High equality through 2023", "passed": int(high_equal_through_2023), "value": "2022-2023", "criterion": "identical additions before adoption paths diverge"})
    high_adoption_effect = all(abs(scenario_shipments[high_id][year] - scenario_shipments[low_id][year]) > TOL for year in (2024, 2026))
    audit_rows.append({"check": "Accelerated-adoption effect", "passed": int(high_adoption_effect), "value": "2024,2026", "criterion": "High differs from Low when accelerated generation shares differ"})
    all_capacity_nonnegative = all(value >= -TOL for values in scenario_shipments.values() for value in values.values())
    audit_rows.append({"check": "All shipment capacities nonnegative", "passed": int(all_capacity_nonnegative), "value": "all", "criterion": ">= 0"})
    max_abs_diff_2028_2030 = max(abs(r["difference_percent"]) for r in validation_rows if int(r["year"]) >= 2028)
    audit_rows.append({"check": "Reproduction fit 2028-2030", "passed": int(max_abs_diff_2028_2030 <= 15.0), "value": round(max_abs_diff_2028_2030, 6), "criterion": "maximum absolute difference <= 15% after replacing the annual-average CoWoS pathways"})

    write_csv(output_dir / "gpu_shipments_by_generation.csv", generation_rows)
    write_csv(output_dir / "gpu_capacity_summary.csv", summary_rows)
    write_csv(output_dir / "us_allocation_sensitivity.csv", us_sensitivity_rows)
    write_csv(output_dir / "validation_comparison.csv", validation_rows)
    write_csv(output_dir / "audit_checks.csv", audit_rows)

    run_manifest = {
        "model": "AIDC_AI_accelerator_CoWoS_US_allocation (architecture-neutral edition)",
        "input_dir": str(input_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "analysis_years": [start_year, end_year],
        "source_reproduction_lifetime_years": lifetime_years,
        "primary_us_allocation_case": primary_us_case,
        "include_low_end_gpu": include_low_end,
        "low_end_server_power_kw": low_end_server_power_kw,
        "low_end_annual_shipment_capacity_gw": low_end_shipment_capacity_gw,
        "outputs": [p.name for p in sorted(output_dir.glob("*.csv"))],
        "audit_passed": all(int(r["passed"]) == 1 for r in audit_rows),
        "notes": [
            "U.S.-to-state spatial disaggregation has been removed relative to the original stage-one "
            "package: it was never consumed by the downstream device-stock or capacity-scenario stages.",
        ],
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps(run_manifest, ensure_ascii=False, indent=2))
    if not run_manifest["audit_passed"]:
        raise SystemExit(2)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CoWoS GPU capacity and U.S. national allocation module.")
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent.parent / "input_csv" / "stage1_gpu_cowos")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "stage1_gpu_cowos")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        run_model(args.input_dir, args.output_dir)
    except ModelInputError as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
