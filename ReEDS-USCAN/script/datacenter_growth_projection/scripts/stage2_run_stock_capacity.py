#!/usr/bin/env python3
"""Architecture-neutral AI-accelerator shipment and in-service stock model.

The CoWoS-derived high-end capacity is treated as an equivalent capacity envelope
for GPU and custom-ASIC systems together.  No architecture-share conversion and no
separate ASIC term are added.  Annual additions are split only into high-end and
lower-end accelerator-server segments and are passed through monthly retirement
queues, as specified in methodology-ai-accelerators.tex.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

EPS = 1e-12


class InputError(ValueError):
    pass


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        raise InputError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fnum(value: object, label: str) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise InputError(f"Invalid number for {label}: {value!r}") from exc


def inum(value: object, label: str) -> int:
    return int(round(fnum(value, label)))


def config_map(path: Path) -> Dict[str, str]:
    return {r["parameter"].strip(): r["value"].strip() for r in read_csv(path)}


@dataclass(frozen=True)
class Cohort:
    equipment_type: str
    install_time: float
    capacity_gw: float
    server_units: float
    accelerator_units: float


def monthly_cohorts(
    year: int,
    equipment_type: str,
    capacity_gw: float,
    server_units: float,
    accelerator_units: float,
    months: int,
) -> Iterable[Cohort]:
    for month in range(1, months + 1):
        yield Cohort(
            equipment_type=equipment_type,
            install_time=year + (month - 0.5) / months,
            capacity_gw=capacity_gw / months,
            server_units=server_units / months,
            accelerator_units=accelerator_units / months,
        )


def stock_at(cohorts: Sequence[Cohort], evaluation_time: float, lifetime: float) -> Tuple[float, float, float]:
    active = [c for c in cohorts if -EPS <= evaluation_time - c.install_time < lifetime - EPS]
    return (
        sum(c.capacity_gw for c in active),
        sum(c.server_units for c in active),
        sum(c.accelerator_units for c in active),
    )


def annual_average_stock(cohorts: Sequence[Cohort], year: int, lifetime: float, months: int) -> Tuple[float, float, float]:
    observations = [stock_at(cohorts, year + (m - 0.5) / months, lifetime) for m in range(1, months + 1)]
    return tuple(sum(values) / months for values in zip(*observations))


def year_end_stock(cohorts: Sequence[Cohort], year: int, lifetime: float) -> Tuple[float, float, float]:
    return stock_at(cohorts, year + 1.0 - 1e-9, lifetime)


def audit(rows: List[dict], check_id: str, passed: bool, value: object, criterion: str) -> None:
    rows.append({"check_id": check_id, "passed": int(passed), "value": value, "criterion": criterion, "severity": "error"})
    if not passed:
        raise InputError(f"Audit failed: {check_id}; value={value}; criterion={criterion}")


def run(input_dir: Path, output_dir: Path) -> None:
    cfg = config_map(input_dir / "model_config.csv")
    start_year = inum(cfg["analysis_start_year"], "analysis_start_year")
    end_year = inum(cfg["analysis_end_year"], "analysis_end_year")
    months = inum(cfg["months_per_year"], "months_per_year")
    years = list(range(start_year, end_year + 1))

    summary_rows = read_csv(input_dir / "upstream_gpu_capacity_summary.csv")
    generation_rows = read_csv(input_dir / "upstream_gpu_shipments_by_generation.csv")
    summaries = {(r["scenario_id"].strip(), inum(r["year"], "summary year")): r for r in summary_rows}
    generation_agg: Dict[Tuple[str, int], dict] = defaultdict(lambda: {"units": 0.0, "servers": 0.0, "capacity": 0.0})
    for row in generation_rows:
        key = (row["scenario_id"].strip(), inum(row["year"], "generation year"))
        generation_agg[key]["units"] += fnum(row["accelerator_units"], "accelerator units")
        generation_agg[key]["servers"] += fnum(row["server_units_generation_resolved"], "server units")
        generation_agg[key]["capacity"] += fnum(row["shipment_capacity_generation_resolved_gw"], "capacity")

    scenarios = read_csv(input_dir / "integrated_scenarios.csv")
    lifetime_rows = {r["lifetime_case"].strip(): r for r in read_csv(input_dir / "lifetime_scenarios.csv")}
    low_params = {r["parameter"].strip(): fnum(r["value"], r["parameter"]) for r in read_csv(input_dir / "low_end_gpu_params.csv")}
    low_power_kw = low_params["rack_rated_power"] * low_params["accelerators_per_server"] / low_params["accelerators_per_rack"]

    audits: List[dict] = []
    audit(audits, "scenario set", {r["scenario_id"] for r in scenarios} == {"low_demand", "mid_case", "high_demand"}, [r["scenario_id"] for r in scenarios], "low_demand/mid_case/high_demand")
    audit(audits, "lower-end derived power", abs(low_power_kw - 1.909090909) < 1e-6, low_power_kw, "14*3/22 kW")

    coverage_rows: List[dict] = []
    shipment_rows: List[dict] = []
    cohorts_by_scenario: Dict[str, List[Cohort]] = defaultdict(list)
    for scenario in scenarios:
        sid = scenario["scenario_id"].strip()
        upstream_id = scenario["accelerator_scenario_id"].strip()
        for year in years:
            key = (upstream_id, year)
            if key not in summaries or key not in generation_agg:
                raise InputError(f"Missing upstream data for {key}")
            source = summaries[key]
            high = generation_agg[key]
            us_share = fnum(source["primary_us_share"], "US share")
            high_capacity = high["capacity"] * us_share
            high_servers = high["servers"] * us_share
            high_units = high["units"] * us_share
            total_capacity = fnum(source["us_ai_accelerator_shipment_capacity_gw"], "US AI-accelerator capacity")
            lower_capacity = max(0.0, total_capacity - high_capacity)
            lower_servers = lower_capacity * 1e6 / low_power_kw
            lower_units = lower_servers * low_params["accelerators_per_server"]

            coverage_rows.append({
                "scenario_id": sid,
                "scenario_cn": scenario["scenario_cn"],
                "year": year,
                "accelerator_scenario_id": upstream_id,
                "us_share": us_share,
                "high_end_ai_accelerator_capacity_gw": round(high_capacity, 9),
                "lower_end_ai_accelerator_capacity_gw": round(lower_capacity, 9),
                "total_ai_accelerator_capacity_gw": round(total_capacity, 9),
                "architecture_specific_asic_addition_gw": 0.0,
                "coverage_note": "CoWoS-derived high-end capacity is architecture-neutral; no separate ASIC term is appended.",
            })

            for equipment, capacity, servers, units in (
                ("high_end_accelerator", high_capacity, high_servers, high_units),
                ("lower_end_accelerator", lower_capacity, lower_servers, lower_units),
            ):
                shipment_rows.append({
                    "scenario_id": sid,
                    "scenario_cn": scenario["scenario_cn"],
                    "year": year,
                    "equipment_type": equipment,
                    "shipment_capacity_gw": round(capacity, 9),
                    "server_shipments": round(servers, 6),
                    "accelerator_unit_shipments": round(units, 6),
                })
                cohorts_by_scenario[sid].extend(monthly_cohorts(year, equipment, capacity, servers, units, months))
            audit(audits, f"capacity identity {sid} {year}", abs(total_capacity - high_capacity - lower_capacity) < 2e-8, total_capacity - high_capacity - lower_capacity, "0")

    stock_rows: List[dict] = []
    stock_index: Dict[Tuple[str, int, str, str], dict] = {}
    equipment_types = ("high_end_accelerator", "lower_end_accelerator")
    for scenario in scenarios:
        sid = scenario["scenario_id"].strip()
        for lifetime_case, lifetime_row in lifetime_rows.items():
            lifetime = fnum(lifetime_row["lifetime_years"], "lifetime")
            for year in years:
                for equipment in equipment_types:
                    subset = [c for c in cohorts_by_scenario[sid] if c.equipment_type == equipment]
                    avg_cap, avg_servers, avg_units = annual_average_stock(subset, year, lifetime, months)
                    eoy_cap, eoy_servers, eoy_units = year_end_stock(subset, year, lifetime)
                    row = {
                        "scenario_id": sid, "scenario_cn": scenario["scenario_cn"], "year": year,
                        "lifetime_case": lifetime_case, "lifetime_years": lifetime, "equipment_type": equipment,
                        "annual_average_rated_capacity_gw": round(avg_cap, 9), "year_end_rated_capacity_gw": round(eoy_cap, 9),
                        "annual_average_server_stock": round(avg_servers, 3), "year_end_server_stock": round(eoy_servers, 3),
                        "annual_average_accelerator_stock": round(avg_units, 3), "year_end_accelerator_stock": round(eoy_units, 3),
                    }
                    stock_rows.append(row)
                    stock_index[(sid, year, lifetime_case, equipment)] = row
                components = [stock_index[(sid, year, lifetime_case, equipment)] for equipment in equipment_types]
                total = {
                    "scenario_id": sid, "scenario_cn": scenario["scenario_cn"], "year": year,
                    "lifetime_case": lifetime_case, "lifetime_years": lifetime, "equipment_type": "ai_accelerator_total",
                    "annual_average_rated_capacity_gw": round(sum(fnum(r["annual_average_rated_capacity_gw"], "average") for r in components), 9),
                    "year_end_rated_capacity_gw": round(sum(fnum(r["year_end_rated_capacity_gw"], "year end") for r in components), 9),
                    "annual_average_server_stock": round(sum(fnum(r["annual_average_server_stock"], "servers") for r in components), 3),
                    "year_end_server_stock": round(sum(fnum(r["year_end_server_stock"], "servers") for r in components), 3),
                    "annual_average_accelerator_stock": round(sum(fnum(r["annual_average_accelerator_stock"], "units") for r in components), 3),
                    "year_end_accelerator_stock": round(sum(fnum(r["year_end_accelerator_stock"], "units") for r in components), 3),
                }
                stock_rows.append(total)
                stock_index[(sid, year, lifetime_case, "ai_accelerator_total")] = total

    integrated_rows: List[dict] = []
    for scenario in scenarios:
        sid = scenario["scenario_id"].strip()
        lifetime_case = scenario["lifetime_case"].strip()
        for year in years:
            high = stock_index[(sid, year, lifetime_case, "high_end_accelerator")]
            lower = stock_index[(sid, year, lifetime_case, "lower_end_accelerator")]
            total = stock_index[(sid, year, lifetime_case, "ai_accelerator_total")]
            integrated_rows.append({
                "scenario_id": sid, "scenario_cn": scenario["scenario_cn"], "year": year, "lifetime_case": lifetime_case,
                "high_end_year_end_capacity_gw": high["year_end_rated_capacity_gw"],
                "lower_end_year_end_capacity_gw": lower["year_end_rated_capacity_gw"],
                "total_year_end_capacity_gw": total["year_end_rated_capacity_gw"],
                "high_end_annual_average_capacity_gw": high["annual_average_rated_capacity_gw"],
                "lower_end_annual_average_capacity_gw": lower["annual_average_rated_capacity_gw"],
                "total_annual_average_capacity_gw": total["annual_average_rated_capacity_gw"],
            })

    audit(audits, "no separate ASIC equipment rows", all(r["equipment_type"] != "asic" for r in shipment_rows + stock_rows), "none", "ASIC is not appended as an equipment category")
    audit(audits, "stock capacity nonnegative", all(fnum(r["year_end_rated_capacity_gw"], "stock") >= 0 for r in stock_rows), "all", ">=0")
    write_csv(output_dir / "coverage_harmonization.csv", coverage_rows)
    write_csv(output_dir / "shipment_capacity_by_type.csv", shipment_rows)
    write_csv(output_dir / "stock_capacity_by_type.csv", stock_rows)
    write_csv(output_dir / "integrated_summary.csv", integrated_rows)
    write_csv(output_dir / "audit_checks.csv", audits)

    manifest = {
        "model": "architecture-neutral AI-accelerator in-service stock",
        "analysis_years": [start_year, end_year],
        "monthly_cohort_resolution": months,
        "architecture_specific_asic_term": False,
        "equipment_segments": list(equipment_types),
        "audit_passed": all(int(r["passed"]) == 1 for r in audits),
        "output_files": [p.name for p in sorted(output_dir.glob("*.csv"))],
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent.parent / "input_csv" / "stage2_stock_capacity")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "stage2_stock_capacity")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
