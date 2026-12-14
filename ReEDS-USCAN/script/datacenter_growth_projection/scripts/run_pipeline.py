#!/usr/bin/env python3
"""End-to-end reproduction of the merged U.S./Canada AI data-center capacity model, 2022-2035.

Runs, in order:
  Stage 1 - CoWoS AI-accelerator capacity and U.S. allocation    (stage1_run_gpu_cowos.py)
  Stage 2 - Architecture-neutral accelerator stock accounting    (stage2_run_stock_capacity.py)
  Stage 3 - U.S. IT-capacity scenarios and Canada ratio          (stage3_run_capacity_scenarios.py)
  Stage 4 - Top-down 2031-2035 extension with a mid-period (2033) addition peak (stage4_run_topdown_2031_2035.py)

Between stages, this script copies the exact upstream tables each downstream stage depends on
(matching the frozen "upstream_*.csv" snapshots used throughout the original packages) so that
each stage remains independently auditable and re-runnable from its own input_csv folder, while
a single command reproduces the full chain from raw inputs to the final 2022-2035 capacity
tables.

Usage (from the Combine package root):
    python scripts/run_pipeline.py
"""
from __future__ import annotations

import csv
import runpy
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
STAGE1_IN = ROOT / "input_csv" / "stage1_gpu_cowos"
STAGE1_OUT = ROOT / "results" / "stage1_gpu_cowos"
STAGE2_IN = ROOT / "input_csv" / "stage2_stock_capacity"
STAGE2_OUT = ROOT / "results" / "stage2_stock_capacity"
STAGE3_IN = ROOT / "input_csv" / "stage3_capacity_scenarios"
STAGE3_OUT = ROOT / "results" / "stage3_capacity_scenarios"
STAGE4_IN = ROOT / "input_csv" / "stage4_topdown_2031_2035"
STAGE4_OUT = ROOT / "results" / "stage4_topdown_2031_2035"

KEEP_SCENARIOS = {"low_demand", "mid_case", "high_demand"}
KEEP_LIFETIME = "reference_5y"
KEEP_YEARS = {str(y) for y in range(2022, 2031)}
KEEP_EQUIPMENT = {"high_end_accelerator", "lower_end_accelerator"}
SHIPMENT_YEARS = {str(y) for y in range(2022, 2031)}


def run_script(script_path: Path, argv: list[str]) -> None:
    old_argv = sys.argv
    sys.argv = [str(script_path)] + argv
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = old_argv


def bridge_stage1_to_stage2() -> None:
    for name in ("upstream_gpu_capacity_summary.csv", "upstream_gpu_shipments_by_generation.csv"):
        source_name = name.replace("upstream_", "")
        source = STAGE1_OUT / source_name
        rows = list(csv.DictReader(source.open("r", encoding="utf-8-sig", newline="")))
        dest = STAGE2_IN / name
        with dest.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def bridge_stage2_to_stage3() -> None:
    source = STAGE2_OUT / "stock_capacity_by_type.csv"
    rows = list(csv.DictReader(source.open("r", encoding="utf-8-sig", newline="")))
    filtered = [
        r for r in rows
        if r["scenario_id"] in KEEP_SCENARIOS
        and r["lifetime_case"] == KEEP_LIFETIME
        and r["year"] in KEEP_YEARS
        and r["equipment_type"] in KEEP_EQUIPMENT
    ]
    dest = STAGE3_IN / "upstream_stock_capacity.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(filtered[0].keys()))
        writer.writeheader()
        writer.writerows(filtered)


def bridge_stage2_to_stage4() -> None:
    """Build the 2022-2030 gross-annual-addition table Stage 4 calibrates on.

    Pivots Stage 2's two architecture-neutral accelerator segments into one row per
    (U.S. low/mid/high scenario, year). No separate ASIC term or multiplier is applied.
    """
    scenario_defs = list(csv.DictReader((STAGE3_IN / "us_scenario_definitions.csv").open("r", encoding="utf-8-sig", newline="")))
    scenario_by_upstream = {r["upstream_scenario_id"].strip(): (r["us_scenario"].strip(), r["scenario_cn"].strip()) for r in scenario_defs}

    rows = list(csv.DictReader((STAGE2_OUT / "shipment_capacity_by_type.csv").open("r", encoding="utf-8-sig", newline="")))
    by_key: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["scenario_id"] not in scenario_by_upstream or r["year"] not in SHIPMENT_YEARS:
            continue
        by_key[(r["scenario_id"], r["year"])][r["equipment_type"]] = float(r["shipment_capacity_gw"])

    out_rows = []
    for (upstream_id, year), caps in sorted(by_key.items(), key=lambda kv: (scenario_by_upstream[kv[0][0]][0], int(kv[0][1]))):
        us_scenario, scenario_cn = scenario_by_upstream[upstream_id]
        high_end = caps["high_end_accelerator"]
        lower_end = caps["lower_end_accelerator"]
        out_rows.append({
            "scenario_id": us_scenario,
            "scenario_cn": scenario_cn,
            "year": year,
            "high_end_accelerator_new_capacity_gw": round(high_end, 12),
            "lower_end_accelerator_new_capacity_gw": round(lower_end, 12),
            "total_new_rated_it_capacity_gw": round(high_end + lower_end, 12),
            "data_status": "2022-2030 bottom-up output (Stages 1-2)",
        })

    dest = STAGE4_IN / "historical_new_capacity_2022_2030.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)


def bridge_stage3_to_stage4() -> None:
    """Build the 2030 continuity anchor Stage 4 must exactly reproduce before projecting onward,
    and hand Stage 4 the identical Canada ratio anchors Stage 3 used, so both stages compute the
    same endpoint-normalized logistic ratio path from a single source of truth (the anchor now targets 2035, i.e.
    beyond Stage 3's own 2022-2030 horizon; Stage 4 continues the same curve through 2035).
    """
    rows = list(csv.DictReader((STAGE3_OUT / "summary_2030.csv").open("r", encoding="utf-8-sig", newline="")))
    out_rows = [{
        "scenario_id": r["scenario"],
        "scenario_cn": r["scenario_cn"],
        "us_2030_year_end_rated_it_capacity_gw": r["us_year_end_rated_it_capacity_gw"],
        "canada_2030_year_end_rated_it_capacity_gw": r["canada_year_end_rated_it_capacity_gw"],
        "canada_us_ratio": r["canada_us_ratio"],
        "source": "AIDC_US_CAN_2022-2035_Combine stage3_capacity_scenarios",
    } for r in rows]
    dest = STAGE4_IN / "capacity_anchors_2030.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    shutil.copyfile(STAGE3_IN / "canada_ratio_anchors.csv", STAGE4_IN / "canada_ratio_anchors.csv")


CAPACITY_FIELDNAMES = ["year", "phase",
                       "us_low_year_end_rated_it_capacity_gw", "us_mid_year_end_rated_it_capacity_gw", "us_high_year_end_rated_it_capacity_gw",
                       "canada_low_year_end_rated_it_capacity_gw", "canada_mid_year_end_rated_it_capacity_gw", "canada_high_year_end_rated_it_capacity_gw"]


def write_combined_2022_2035_summary() -> List[dict]:
    """Stitch Stage 3 (2022-2030) and Stage 4 (2031-2035) into one flat 2022-2035 table.

    2022-2030 come from Stage 3's monthly-cohort bottom-up model; 2031-2035 come from Stage 4's
    top-down diffusion extension. The two are already cross-audited to agree at the 2030 boundary
    (both the U.S. capacity and, since the Canada ratio-anchor change, the Canada/U.S. ratio
    itself), so this step is a pure re-formatting of already-validated numbers, not a new
    calculation.
    """
    us_2022_2030 = {(r["us_scenario"], int(r["year"])): r["total_year_end_rated_it_capacity_gw"]
                     for r in csv.DictReader((STAGE3_OUT / "us_capacity_results.csv").open("r", encoding="utf-8-sig", newline=""))}
    ca_2022_2030 = {(r["combined_scenario"], int(r["year"])): r["canada_year_end_rated_it_capacity_gw"]
                     for r in csv.DictReader((STAGE3_OUT / "canada_diagonal_capacity.csv").open("r", encoding="utf-8-sig", newline=""))}
    us_2026_2035 = {(r["scenario_id"], int(r["year"])): r["active_rated_it_capacity_gw"]
                     for r in csv.DictReader((STAGE4_OUT / "us_capacity_2026_2035.csv").open("r", encoding="utf-8-sig", newline=""))}
    ca_2030_2035 = {(r["scenario_id"], int(r["year"])): r["canada_active_rated_it_capacity_gw"]
                     for r in csv.DictReader((STAGE4_OUT / "canada_capacity_2030_2035.csv").open("r", encoding="utf-8-sig", newline=""))}

    rows = []
    for year in range(2022, 2036):
        phase = "bottom-up" if year <= 2030 else "top-down"
        row = {"year": year, "phase": phase}
        for sid in ("low", "mid", "high"):
            us_val = us_2022_2030.get((sid, year)) if year <= 2030 else us_2026_2035.get((sid, year))
            ca_val = ca_2022_2030.get((sid, year)) if year <= 2030 else ca_2030_2035.get((sid, year))
            row[f"us_{sid}_year_end_rated_it_capacity_gw"] = us_val
            row[f"canada_{sid}_year_end_rated_it_capacity_gw"] = ca_val
        rows.append(row)

    dest = ROOT / "results" / "us_canada_capacity_2022_2035.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CAPACITY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_net_addition_summary(stock_rows: List[dict]) -> None:
    """Year-over-year net addition: this year's stock minus last year's stock.

    2022 is the model's first cohort year (no prior in-service stock exists before it under any
    scenario), so its net addition equals its stock outright -- i.e. the year before 2022 is
    treated as a zero-stock baseline, not left undefined.
    """
    by_year = {r["year"]: r for r in stock_rows}
    value_fields = [f for f in CAPACITY_FIELDNAMES if f not in ("year", "phase")]

    rows = []
    previous: dict | None = None
    for year in range(2022, 2036):
        current = by_year[year]
        row = {"year": year, "phase": current["phase"]}
        for field in value_fields:
            prior_value = float(previous[field]) if previous is not None else 0.0
            row[field.replace("year_end_rated_it_capacity_gw", "net_addition_rated_it_capacity_gw")] = round(float(current[field]) - prior_value, 9)
        rows.append(row)
        previous = current

    fieldnames = [f.replace("year_end_rated_it_capacity_gw", "net_addition_rated_it_capacity_gw") for f in CAPACITY_FIELDNAMES]
    dest = ROOT / "results" / "us_canada_capacity_net_addition_2022_2035.csv"
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    print("=== Stage 1: CoWoS AI-accelerator capacity and U.S. national allocation ===")
    run_script(ROOT / "scripts" / "stage1_run_gpu_cowos.py", ["--input-dir", str(STAGE1_IN), "--output-dir", str(STAGE1_OUT)])

    print("\n=== Bridging Stage 1 -> Stage 2 upstream tables ===")
    bridge_stage1_to_stage2()

    print("=== Stage 2: Architecture-neutral AI-accelerator device stock ===")
    run_script(ROOT / "scripts" / "stage2_run_stock_capacity.py", ["--input-dir", str(STAGE2_IN), "--output-dir", str(STAGE2_OUT)])

    print("\n=== Bridging Stage 2 -> Stage 3 upstream table (reference_5y, 2022-2030, low/mid/high) ===")
    bridge_stage2_to_stage3()

    print("=== Stage 3: U.S. IT-capacity scenarios and Canada ratio ===")
    run_script(ROOT / "scripts" / "stage3_run_capacity_scenarios.py", ["--input-dir", str(STAGE3_IN), "--output-dir", str(STAGE3_OUT)])

    print("\n=== Bridging Stage 2 -> Stage 4 gross annual additions (2022-2030) ===")
    bridge_stage2_to_stage4()
    print("=== Bridging Stage 3 -> Stage 4 2030 continuity anchor ===")
    bridge_stage3_to_stage4()

    print("=== Stage 4: Top-down 2031-2035 extension with a mid-period (2033) addition peak ===")
    run_script(ROOT / "scripts" / "stage4_run_topdown_2031_2035.py", ["--input-dir", str(STAGE4_IN), "--output-dir", str(STAGE4_OUT)])

    print("\n=== Writing consolidated 2022-2035 U.S./Canada capacity table ===")
    stock_rows = write_combined_2022_2035_summary()

    print("=== Writing 2022-2035 U.S./Canada net-addition table ===")
    write_net_addition_summary(stock_rows)

    print("=== Plotting consolidated U.S./Canada stock and net-addition figures ===")
    run_script(ROOT / "scripts" / "make_figures.py", [])

    print("\nPipeline complete. 2022-2030 capacity tables are in results/stage3_capacity_scenarios/;")
    print("2031-2035 top-down extension tables are in results/stage4_topdown_2031_2035/;")
    print("the full 2022-2035 U.S./Canada stock table is in results/us_canada_capacity_2022_2035.csv;")
    print("the year-over-year net-addition table is in results/us_canada_capacity_net_addition_2022_2035.csv.")
    print("the paired U.S./Canada stock and net-addition figures are in results/us_canada_*_2022_2035.png.")


if __name__ == "__main__":
    main()
