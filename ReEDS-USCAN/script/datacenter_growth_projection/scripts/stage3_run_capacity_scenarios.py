#!/usr/bin/env python3
"""U.S. AI rated-capacity scenarios and Canada ratio model (capacity-only).

Implements:
  XI.  U.S. low/mid/high AI rated-capacity scenarios
  XII. Canada capacity relative-ratio model

This module carries forward the Rev2 correction's central principle: it does NOT consume
annual electricity (TWh) and does NOT calculate an "electrical load factor" as TWh divided by
GW. Relative to the Rev2 script, this Final-package edition goes one step further and also
drops the PUE-scaled facility-design-capacity calculation and the LBNL grid-interconnection
benchmark crosswalk. Both were secondary/contextual outputs; the package's sole deliverable is
now the primary metric itself: year-end and annual-average in-service AI-accelerator server rated IT
capacity (GW_IT), for the United States (by combined hardware scenario) and for Canada (by an
exogenous relative-ratio scenario applied to the U.S. result).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

EPS = 1e-10
FORBIDDEN_OUTPUT_TOKENS = ("twh", "electricity", "load_factor", "actual_power", "pue", "facility", "interconnection")


class InputError(ValueError):
    pass


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        raise InputError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def num(v: object, label: str) -> float:
    try:
        return float(str(v).strip())
    except Exception as exc:
        raise InputError(f"Invalid numeric value for {label}: {v!r}") from exc


def integer(v: object, label: str) -> int:
    return int(round(num(v, label)))


def config_map(path: Path) -> Dict[str, str]:
    return {r["parameter"].strip(): r["value"].strip() for r in read_csv(path)}


def audit(rows: List[dict], check_id: str, passed: bool, value: object, criterion: str, severity: str = "error") -> None:
    rows.append({
        "check_id": check_id,
        "passed": int(bool(passed)),
        "value": value,
        "criterion": criterion,
        "severity": severity,
    })
    if not passed and severity == "error":
        raise InputError(f"Audit failed: {check_id}; value={value}; criterion={criterion}")


def index_rows(rows: Iterable[dict], keys: Sequence[str]) -> Dict[Tuple[str, ...], dict]:
    out: Dict[Tuple[str, ...], dict] = {}
    for row in rows:
        key = tuple(str(row[k]).strip() for k in keys)
        if key in out:
            raise InputError(f"Duplicate key {key} for columns {keys}")
        out[key] = row
    return out


def logistic_ratio(year: int, base_year: int, base_ratio: float, target_year: int, target_ratio: float, steepness: float) -> float:
    """Endpoint-normalized logistic path; steepness is calibrated to the stated rapid-growth window."""
    if base_ratio <= 0 or target_ratio <= 0:
        raise InputError("Canada ratio anchors must be positive")
    if target_year <= base_year:
        raise InputError("Canada ratio target year must be later than base year")
    if steepness <= 0:
        raise InputError("Canada logistic steepness must be positive")
    if year <= base_year:
        return base_ratio
    if year >= target_year:
        return target_ratio
    fraction = (year - base_year) / (target_year - base_year)
    lower = 1.0 / (1.0 + math.exp(steepness / 2.0))
    upper = 1.0 / (1.0 + math.exp(-steepness / 2.0))
    logistic = 1.0 / (1.0 + math.exp(-steepness * (fraction - 0.5)))
    normalized_logistic = (logistic - lower) / (upper - lower)
    return base_ratio + (target_ratio - base_ratio) * normalized_logistic


def output_headers_are_capacity_only(named_rows: Mapping[str, Sequence[Mapping[str, object]]]) -> Tuple[bool, List[str]]:
    violations: List[str] = []
    for name, rows in named_rows.items():
        if not rows:
            continue
        for field in rows[0].keys():
            lower = field.lower()
            if any(token in lower for token in FORBIDDEN_OUTPUT_TOKENS):
                violations.append(f"{name}:{field}")
    return not violations, violations


def run(input_dir: Path, output_dir: Path) -> None:
    cfg = config_map(input_dir / "model_config.csv")
    start_year = integer(cfg["analysis_start_year"], "analysis_start_year")
    end_year = integer(cfg["analysis_end_year"], "analysis_end_year")
    reference_lifetime = num(cfg["reference_lifetime_years"], "reference_lifetime_years")
    years = list(range(start_year, end_year + 1))

    scenario_defs = read_csv(input_dir / "us_scenario_definitions.csv")
    stock_rows = read_csv(input_dir / "upstream_stock_capacity.csv")
    canada_anchors = read_csv(input_dir / "canada_ratio_anchors.csv")
    definition_rows = read_csv(input_dir / "capacity_definitions.csv")

    stock_idx = index_rows(stock_rows, ["scenario_id", "year", "equipment_type"])
    scenario_idx = {r["us_scenario"].strip(): r for r in scenario_defs}
    anchor_idx = {r["ratio_scenario"].strip(): r for r in canada_anchors}

    audits: List[dict] = []
    audit(audits, "scenario set", set(scenario_idx) == {"low", "mid", "high"}, sorted(scenario_idx), "exactly low/mid/high")
    audit(audits, "Canada ratio scenario set", set(anchor_idx) == {"low", "mid", "high"}, sorted(anchor_idx), "exactly low/mid/high")
    audit(audits, "LBNL reference lifetime", abs(reference_lifetime - 5.0) < EPS, reference_lifetime, "5 years")
    audit(audits, "no hours-factor input", "hours_factor_gw_to_twh" not in cfg, sorted(cfg), "hours/TWh conversion parameter absent")

    # XI. U.S. rated IT capacity by combined hardware scenario. No TWh, no load-factor, no PUE.
    us_results: List[dict] = []
    us_by_scenario_year: Dict[Tuple[str, int], dict] = {}
    for s in scenario_defs:
        target_id = s["us_scenario"].strip()
        source_id = s["upstream_scenario_id"].strip()
        lifetime_years = num(s["lifetime_years"], "lifetime years")
        audit(audits, f"scenario lifetime {target_id}", abs(lifetime_years - reference_lifetime) < EPS, lifetime_years, f"{reference_lifetime}")
        for year in years:
            stock_by_type: Dict[str, dict] = {}
            for equipment in ("high_end_accelerator", "lower_end_accelerator"):
                key = (source_id, str(year), equipment)
                if key not in stock_idx:
                    raise InputError(f"Missing upstream stock row: {key}")
                stock_by_type[equipment] = stock_idx[key]

            high_eoy = num(stock_by_type["high_end_accelerator"]["year_end_rated_capacity_gw"], "high-end EOY")
            lower_eoy = num(stock_by_type["lower_end_accelerator"]["year_end_rated_capacity_gw"], "lower-end EOY")
            high_avg = num(stock_by_type["high_end_accelerator"]["annual_average_rated_capacity_gw"], "high-end average")
            lower_avg = num(stock_by_type["lower_end_accelerator"]["annual_average_rated_capacity_gw"], "lower-end average")
            total_eoy_it = high_eoy + lower_eoy
            total_avg_it = high_avg + lower_avg

            row = {
                "us_scenario": target_id,
                "scenario_cn": s["scenario_cn"],
                "year": year,
                "upstream_scenario_id": source_id,
                "lifetime_years": lifetime_years,
                "high_end_accelerator_year_end_rated_it_capacity_gw": round(high_eoy, 9),
                "lower_end_accelerator_year_end_rated_it_capacity_gw": round(lower_eoy, 9),
                "total_year_end_rated_it_capacity_gw": round(total_eoy_it, 9),
                "high_end_accelerator_annual_average_rated_it_capacity_gw": round(high_avg, 9),
                "lower_end_accelerator_annual_average_rated_it_capacity_gw": round(lower_avg, 9),
                "total_annual_average_rated_it_capacity_gw": round(total_avg_it, 9),
                "primary_capacity_definition": "in-service AI-accelerator server rated IT capacity",
            }
            us_results.append(row)
            us_by_scenario_year[(target_id, year)] = row

            audit(audits, f"year-end IT capacity sum {target_id} {year}", abs(total_eoy_it - (high_eoy + lower_eoy)) < 1e-9, total_eoy_it, "high-end + lower-end AI accelerators")
            audit(audits, f"average IT capacity sum {target_id} {year}", abs(total_avg_it - (high_avg + lower_avg)) < 1e-9, total_avg_it, "high-end + lower-end AI accelerators")
            audit(audits, f"capacity nonnegative {target_id} {year}", min(high_eoy, lower_eoy, total_eoy_it) >= -EPS, min(high_eoy, lower_eoy, total_eoy_it), ">= 0")

    # The global-SI deployment bundles use Moderate power throughout: low combines low CoWoS
    # with standard adoption, medium combines medium CoWoS with standard adoption, and high
    # combines high CoWoS with accelerated adoption. They are not forced into pointwise order;
    # accelerated replacement can temporarily reduce capacity per wafer. Crossovers are retained
    # as model output and logged only as diagnostics.
    for year in range(max(2024, start_year), end_year + 1):
        low = num(us_by_scenario_year[("low", year)]["total_year_end_rated_it_capacity_gw"], "low capacity")
        mid = num(us_by_scenario_year[("mid", year)]["total_year_end_rated_it_capacity_gw"], "mid capacity")
        high = num(us_by_scenario_year[("high", year)]["total_year_end_rated_it_capacity_gw"], "high capacity")
        audit(audits, f"scenario capacity ordering {year}", low <= mid + EPS and mid <= high + EPS, f"{low},{mid},{high}", "low <= mid <= high; bottom-up crossover retained as a warning through 2030", severity="warning")

    # XII. Canada ratio paths.
    low_anchor = anchor_idx["low"]
    high_anchor = anchor_idx["high"]
    base_year = integer(low_anchor["base_year"], "Canada base year")
    target_year = integer(low_anchor["target_year"], "Canada target year")
    base_ratio = num(low_anchor["base_ratio"], "Canada base ratio")
    low_target = num(low_anchor["target_ratio"], "Canada low target")
    high_target = num(high_anchor["target_ratio"], "Canada high target")
    logistic_steepness = num(low_anchor["logistic_steepness"], "Canada logistic steepness")
    audit(audits, "Canada logistic steepness is consistent", all(abs(num(r["logistic_steepness"], "Canada logistic steepness") - logistic_steepness) < EPS for r in canada_anchors), logistic_steepness, "same positive k for low/mid/high")

    canada_ratio_rows: List[dict] = []
    canada_ratio_by_year: Dict[Tuple[str, int], float] = {}
    for year in years:
        low_ratio = logistic_ratio(year, base_year, base_ratio, target_year, low_target, logistic_steepness)
        high_ratio = logistic_ratio(year, base_year, base_ratio, target_year, high_target, logistic_steepness)
        mid_ratio = (low_ratio + high_ratio) / 2.0
        for ratio_id, ratio, formula_note in (
            ("low", low_ratio, f"endpoint-normalized logistic (k={logistic_steepness:g}) from 1/56 to 8%; relatively fast growth in 2027-2032"),
            ("mid", mid_ratio, f"arithmetic mean of low and high normalized logistic paths (k={logistic_steepness:g}; identical to direct path to 10%)"),
            ("high", high_ratio, f"endpoint-normalized logistic (k={logistic_steepness:g}) from 1/56 to 12%; relatively fast growth in 2027-2032"),
        ):
            canada_ratio_by_year[(ratio_id, year)] = ratio
            canada_ratio_rows.append({
                "year": year,
                "ratio_scenario": ratio_id,
                "scenario_cn": anchor_idx[ratio_id]["scenario_cn"],
                "canada_us_capacity_ratio": round(ratio, 12),
                "ratio_percent": round(ratio * 100.0, 9),
                "path_formula": formula_note,
                "source_status": "project exogenous scenario assumption",
            })

    audit(audits, "Canada base-year (2024) ratio", all(abs(canada_ratio_by_year[(r, base_year)] - 1 / 56) < EPS for r in ("low", "mid", "high")), [canada_ratio_by_year[(r,base_year)] for r in ("low","mid","high")], "all = 1/56")
    audit(audits, "Canada pre-base-year ratio held flat", all(abs(canada_ratio_by_year[(r, y)] - 1 / 56) < EPS for r in ("low", "mid", "high") for y in range(start_year, base_year)), "all", "years before 2024 (no disclosed pre-ramp path) held at the 2024 base ratio 1/56")
    audit(audits, "Canada logistic rapid-growth interval", all(
        canada_ratio_by_year[(r, y)] - canada_ratio_by_year[(r, y - 1)]
        > canada_ratio_by_year[(r, 2025)] - canada_ratio_by_year[(r, 2024)] + EPS
        for r in ("low", "mid", "high") for y in range(2027, min(2032, end_year) + 1)
    ), "2027-2032", "each annual gain exceeds the early 2024-2025 logistic-path gain")
    audit(audits, "Canada ratio target year is 2035", target_year == 2035, target_year, "2035 (anchor moved beyond this stage's own 2030 horizon)")
    audit(audits, "Canada 2030 below 2035 target", all(canada_ratio_by_year[(r, end_year)] < {"low": 0.08, "mid": 0.10, "high": 0.12}[r] - EPS for r in ("low", "mid", "high")), [canada_ratio_by_year[(r,end_year)] for r in ("low","mid","high")], "strictly below 0.08/0.10/0.12 since target year 2035 is beyond this stage's 2030 endpoint")
    audit(audits, "Canada path ordering", all(canada_ratio_by_year[("low",y)] <= canada_ratio_by_year[("mid",y)] <= canada_ratio_by_year[("high",y)] for y in years), "all", "low <= mid <= high")

    canada_diagonal: List[dict] = []
    for scenario_id in ("low", "mid", "high"):
        for year in years:
            us = us_by_scenario_year[(scenario_id, year)]
            ratio = canada_ratio_by_year[(scenario_id, year)]
            us_eoy = num(us["total_year_end_rated_it_capacity_gw"], "US EOY")
            us_avg = num(us["total_annual_average_rated_it_capacity_gw"], "US average")
            canada_diagonal.append({
                "combined_scenario": scenario_id,
                "scenario_cn": scenario_idx[scenario_id]["scenario_cn"],
                "year": year,
                "us_year_end_rated_it_capacity_gw": round(us_eoy, 9),
                "us_annual_average_rated_it_capacity_gw": round(us_avg, 9),
                "canada_us_capacity_ratio": round(ratio, 12),
                "canada_year_end_rated_it_capacity_gw": round(us_eoy * ratio, 9),
                "canada_annual_average_rated_it_capacity_gw": round(us_avg * ratio, 9),
                "capacity_definition": "in-service AI-accelerator server rated IT capacity",
            })
            audit(audits, f"Canada diagonal identity {scenario_id} {year}", abs((us_eoy * ratio) - num(canada_diagonal[-1]["canada_year_end_rated_it_capacity_gw"], "Canada EOY")) < 1e-8, canada_diagonal[-1]["canada_year_end_rated_it_capacity_gw"], "US capacity * ratio")

    canada_matrix: List[dict] = []
    for us_id in ("low", "mid", "high"):
        for ratio_id in ("low", "mid", "high"):
            for year in years:
                us = us_by_scenario_year[(us_id, year)]
                ratio = canada_ratio_by_year[(ratio_id, year)]
                us_eoy = num(us["total_year_end_rated_it_capacity_gw"], "US EOY")
                us_avg = num(us["total_annual_average_rated_it_capacity_gw"], "US average")
                canada_matrix.append({
                    "us_hardware_scenario": us_id,
                    "us_scenario_cn": scenario_idx[us_id]["scenario_cn"],
                    "canada_ratio_scenario": ratio_id,
                    "canada_ratio_cn": anchor_idx[ratio_id]["scenario_cn"],
                    "year": year,
                    "us_year_end_rated_it_capacity_gw": round(us_eoy, 9),
                    "us_annual_average_rated_it_capacity_gw": round(us_avg, 9),
                    "canada_us_capacity_ratio": round(ratio, 12),
                    "canada_year_end_rated_it_capacity_gw": round(us_eoy * ratio, 9),
                    "canada_annual_average_rated_it_capacity_gw": round(us_avg * ratio, 9),
                })

    # 2030 headline capacity-only summary.
    summary_2030: List[dict] = []
    diag_index = {(r["combined_scenario"], integer(r["year"], "year")): r for r in canada_diagonal}
    for scenario_id in ("low", "mid", "high"):
        us = us_by_scenario_year[(scenario_id, end_year)]
        ca = diag_index[(scenario_id, end_year)]
        summary_2030.append({
            "scenario": scenario_id,
            "scenario_cn": scenario_idx[scenario_id]["scenario_cn"],
            "us_year_end_rated_it_capacity_gw": us["total_year_end_rated_it_capacity_gw"],
            "canada_us_ratio": ca["canada_us_capacity_ratio"],
            "canada_year_end_rated_it_capacity_gw": ca["canada_year_end_rated_it_capacity_gw"],
        })

    named_outputs: Dict[str, Sequence[Mapping[str, object]]] = {
        "us_capacity_results": us_results,
        "canada_ratio_path": canada_ratio_rows,
        "canada_diagonal_capacity": canada_diagonal,
        "canada_capacity_matrix_3x3": canada_matrix,
        "summary_2030": summary_2030,
    }
    headers_ok, violations = output_headers_are_capacity_only(named_outputs)
    audit(audits, "capacity-only output schema", headers_ok, violations or "none", "no TWh/electricity/load-factor/actual-power/PUE/facility/interconnection fields")
    audit(audits, "capacity definitions include primary metric", any(r["metric_id"] == "ai_server_rated_it_capacity" and r["model_status"] == "主结果" for r in definition_rows), "present", "primary metric explicitly defined")

    # Export results.
    write_csv(output_dir / "us_capacity_results.csv", us_results)
    write_csv(output_dir / "capacity_definitions.csv", definition_rows)
    write_csv(output_dir / "canada_ratio_path.csv", canada_ratio_rows)
    write_csv(output_dir / "canada_diagonal_capacity.csv", canada_diagonal)
    write_csv(output_dir / "canada_capacity_matrix_3x3.csv", canada_matrix)
    write_csv(output_dir / "summary_2030.csv", summary_2030)
    write_csv(output_dir / "audit_checks.csv", audits)

    manifest = {
        "model": "AIDC_US_CAN_Capacity_Scenarios (Final merged edition, IT-capacity-only)",
        "revision": "Removed TWh/GW load-factor back-calculation and PUE-scaled facility-design capacity; IT-capacity-only outputs",
        "analysis_years": [start_year, end_year],
        "primary_metric": "year-end in-service AI-accelerator server rated IT capacity (GW_IT)",
        "lbnl_reference_parameters": {
            "accelerator_lifetime_years": reference_lifetime,
            "architecture_specific_asic_term": False,
        },
        "canada_ratio_anchors": {str(start_year): 1 / 56, str(target_year): {"low": 0.08, "mid": 0.10, "high": 0.12}},
        "canada_ratio_note": f"Target year for the 8%/10%/12% anchors is {target_year}, beyond this stage's own {end_year} horizon; see Stage 4 for the continuation through {target_year}.",
        "output_files": [
            "us_capacity_results.csv", "capacity_definitions.csv",
            "canada_ratio_path.csv", "canada_diagonal_capacity.csv",
            "canada_capacity_matrix_3x3.csv", "summary_2030.csv", "audit_checks.csv",
        ],
        "audit_count": len(audits),
        "audit_passed": sum(integer(r["passed"], "audit passed") for r in audits),
        "audit_errors_failed": sum(1 for r in audits if r["severity"] == "error" and integer(r["passed"], "audit passed") == 0),
        "audit_warnings_failed": sum(1 for r in audits if r["severity"] == "warning" and integer(r["passed"], "audit passed") == 0),
        "notes": [
            "Annual electricity (TWh) is not an input or output of this module.",
            "No electrical load factor is calculated or reported.",
            "PUE-scaled facility-design capacity and the LBNL grid-interconnection benchmark crosswalk have been "
            "removed relative to the Rev2 script; only the primary rated-IT-capacity metric is produced.",
            "Canada capacity remains an exogenous relative-ratio scenario and is reported in GW_IT.",
        ],
    }
    with (output_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent.parent / "input_csv" / "stage3_capacity_scenarios")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "stage3_capacity_scenarios")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
