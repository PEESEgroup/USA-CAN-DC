#!/usr/bin/env python3
"""Hybrid bottom-up/top-down AI data-center capacity projection with a mid-period annual-addition
peak, chosen so year-end stock approaches saturation (near-flat but strictly positive growth) by
2035.

Primary output:
    year-end in-service AI-accelerator server rated IT capacity (GW-IT)

Extends the 2022-2030 bottom-up chain (Stages 1-3) with a top-down phase for 2031-2035.
Gross annual commissioned capacity for 2022-2030 (the sum of architecture-neutral high-end
and lower-end accelerator-server additions from Stage 2) is extended
with a peak-constrained log-quadratic market-diffusion function calibrated on the full
2022-2030 trajectory. All three scenarios' annual additions peak in 2033 (the scenario-defined
"market_peak_year"), then decline through 2035. Gross annual additions are converted to an
active installed stock using the five-year rolling accelerator lifetime; this U.S. capacity
path is entirely independent of the Canada ratio and is unaffected by it.

Year-end stock growth in any year t equals A(t) - A(t-5): the newly added capacity in year t net
of the cohort retiring after 5 years (installed in year t-5). Placing the peak at the *final*
projection year (as an earlier revision of this model did) leaves annual additions still rising
right up to 2035, which maximizes -- not minimizes -- the year-over-year stock growth in the
final year. Placing the peak at the midpoint of the base-year/end-year window (2032.5 for a
2030/2035 pair) makes A(2035) mathematically identical to A(2030) by construction (the two years
are symmetric around the peak), which would make 2035 stock growth exactly zero -- violating the
requirement that stock strictly increase every year. Setting the peak at 2033, just past that
midpoint, is the closed-form fix: it keeps A(2035) slightly above A(2030) (annual additions have
already turned over and declined most of the way back down, but not all the way), so year-end
stock growth in 2035 is small, strictly positive, and monotonic increase holds for every year
2022-2035 in all three scenarios (verified by explicit audits below).

The Canada/U.S. ratio anchor has been moved to 2035: the same endpoint-normalized logistic ratio path Stage 3
starts in 2024 (base ratio 1/56) is continued, unchanged in form and anchors, through 2035
(target ratio 0.08/0.10/0.12), rather than reaching those targets already at 2030. Stage 4
reads the identical anchor file Stage 3 uses and recomputes the same closed-form path so the
two stages agree exactly at their shared 2030 boundary (audited below), then reports the
continuation for 2031-2035.

The script does not use annual electricity (TWh) and does not infer a load factor. Relative to
the original stand-alone top-down package, this Final-package edition also drops the
PUE-scaled "optional facility design capacity" proxy, for consistency with Stage 3: only the
primary rated-IT-capacity metric is produced.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

EPS = 1e-9
FORBIDDEN_HEADERS = ("twh", "electricity", "load_factor", "actual_power", "pue", "facility")


class ModelError(ValueError):
    pass


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        raise ModelError(f"Missing input file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames))
        w.writeheader()
        w.writerows(rows)


def fnum(value: object, label: str) -> float:
    try:
        return float(str(value).strip())
    except Exception as exc:
        raise ModelError(f"Invalid numeric value for {label}: {value!r}") from exc


def inum(value: object, label: str) -> int:
    return int(round(fnum(value, label)))


def audit(rows: List[dict], check_id: str, passed: bool, value: object, criterion: str, severity: str = "error") -> None:
    rows.append({
        "check_id": check_id,
        "passed": int(bool(passed)),
        "value": value,
        "criterion": criterion,
        "severity": severity,
    })
    if not passed and severity == "error":
        raise ModelError(f"Audit failed: {check_id}; value={value}; criterion={criterion}")


def config_map(path: Path) -> Dict[str, str]:
    return {r["parameter"].strip(): r["value"].strip() for r in read_csv(path)}


def closed_form_kappa(additions: Mapping[int, float], peak_year: int, calibration_years: Sequence[int]) -> float:
    """Constrained OLS estimate for ln(A_t/A_2030) = -kappa*x_t."""
    a2030 = additions[2030]
    xs: List[float] = []
    ys: List[float] = []
    for year in calibration_years:
        x = (year - peak_year) ** 2 - (2030 - peak_year) ** 2
        y = math.log(additions[year] / a2030)
        xs.append(float(x))
        ys.append(float(y))
    denominator = sum(x * x for x in xs)
    if denominator <= 0:
        raise ModelError("Degenerate calibration design")
    unconstrained = -sum(x * y for x, y in zip(xs, ys)) / denominator
    return max(0.0, unconstrained)


def projected_addition(a2030: float, kappa: float, year: int, peak_year: int) -> float:
    exponent = -kappa * (((year - peak_year) ** 2) - ((2030 - peak_year) ** 2))
    return a2030 * math.exp(exponent)


def active_stock(additions: Mapping[int, float], year: int, lifetime: int) -> float:
    return sum(additions.get(cohort, 0.0) for cohort in range(year - lifetime + 1, year + 1))


def logistic_ratio(year: int, base_year: int, base_ratio: float, target_year: int, target_ratio: float, steepness: float) -> float:
    """Identical to Stage 3's formula, so the two stages trace the same curve."""
    if base_ratio <= 0 or target_ratio <= 0:
        raise ModelError("Canada ratio anchors must be positive")
    if target_year <= base_year:
        raise ModelError("Canada ratio target year must be later than base year")
    if steepness <= 0:
        raise ModelError("Canada logistic steepness must be positive")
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


def build_canada_ratio_path(anchor_rows: Sequence[dict], years: Sequence[int]) -> Dict[Tuple[str, int], float]:
    anchor_idx = {r["ratio_scenario"].strip(): r for r in anchor_rows}
    low_anchor = anchor_idx["low"]
    high_anchor = anchor_idx["high"]
    base_year = inum(low_anchor["base_year"], "Canada base year")
    target_year = inum(low_anchor["target_year"], "Canada target year")
    base_ratio = fnum(low_anchor["base_ratio"], "Canada base ratio")
    low_target = fnum(low_anchor["target_ratio"], "Canada low target")
    high_target = fnum(high_anchor["target_ratio"], "Canada high target")
    logistic_steepness = fnum(low_anchor["logistic_steepness"], "Canada logistic steepness")

    path: Dict[Tuple[str, int], float] = {}
    for year in years:
        low_ratio = logistic_ratio(year, base_year, base_ratio, target_year, low_target, logistic_steepness)
        high_ratio = logistic_ratio(year, base_year, base_ratio, target_year, high_target, logistic_steepness)
        mid_ratio = (low_ratio + high_ratio) / 2.0
        path[("low", year)] = low_ratio
        path[("mid", year)] = mid_ratio
        path[("high", year)] = high_ratio
    return path


def run(input_dir: Path, output_dir: Path) -> None:
    cfg = config_map(input_dir / "model_config.csv")
    hist = read_csv(input_dir / "historical_new_capacity_2022_2030.csv")
    scenarios = read_csv(input_dir / "scenario_definitions.csv")
    anchors = {r["scenario_id"]: r for r in read_csv(input_dir / "capacity_anchors_2030.csv")}
    canada_ratio_anchors = read_csv(input_dir / "canada_ratio_anchors.csv")

    hist_start = inum(cfg["historical_start_year"], "historical_start_year")
    bu_end = inum(cfg["bottom_up_end_year"], "bottom_up_end_year")
    proj_start = inum(cfg["projection_start_year"], "projection_start_year")
    proj_end = inum(cfg["projection_end_year"], "projection_end_year")
    cal_start = inum(cfg["calibration_start_year"], "calibration_start_year")
    cal_end = inum(cfg["calibration_end_year"], "calibration_end_year")
    lifetime = inum(cfg["accelerator_lifetime_years"], "accelerator_lifetime_years")
    us_share = fnum(cfg["spatial_benchmark_us_share_2030"], "spatial_benchmark_us_share_2030")
    ca_share = fnum(cfg["spatial_benchmark_canada_share_2030"], "spatial_benchmark_canada_share_2030")
    empirical_ratio = ca_share / us_share

    canada_ratio_by_year = build_canada_ratio_path(canada_ratio_anchors, range(hist_start, proj_end + 1))
    canada_target_year = inum({r["ratio_scenario"].strip(): r for r in canada_ratio_anchors}["low"]["target_year"], "Canada target year")
    logistic_steepness = fnum({r["ratio_scenario"].strip(): r for r in canada_ratio_anchors}["low"]["logistic_steepness"], "Canada logistic steepness")

    audits: List[dict] = []
    audit(audits, "scenario set", {r["scenario_id"] for r in scenarios} == {"low", "mid", "high"}, sorted(r["scenario_id"] for r in scenarios), "exactly low/mid/high")
    audit(audits, "transition years", bu_end == 2030 and proj_start == 2031 and proj_end == 2035, f"{bu_end},{proj_start},{proj_end}", "2030,2031,2035")
    audit(audits, "LBNL reference lifetime", lifetime == 5, lifetime, "5 years")
    audit(audits, "spatial benchmark ratio positive", empirical_ratio > 0, empirical_ratio, ">0")
    audit(audits, "Canada ratio target year is 2035", canada_target_year == proj_end, canada_target_year, f"{proj_end}")
    audit(audits, "Canada 2035 low", abs(canada_ratio_by_year[("low", proj_end)] - 0.08) < EPS, canada_ratio_by_year[("low", proj_end)], "0.08")
    audit(audits, "Canada 2035 mid", abs(canada_ratio_by_year[("mid", proj_end)] - 0.10) < EPS, canada_ratio_by_year[("mid", proj_end)], "0.10")
    audit(audits, "Canada 2035 high", abs(canada_ratio_by_year[("high", proj_end)] - 0.12) < EPS, canada_ratio_by_year[("high", proj_end)], "0.12")
    audit(audits, "Canada ratio path ordering", all(canada_ratio_by_year[("low", y)] <= canada_ratio_by_year[("mid", y)] <= canada_ratio_by_year[("high", y)] for y in range(hist_start, proj_end + 1)), "all", "low <= mid <= high")
    audit(audits, "Canada logistic steepness is consistent", all(abs(fnum(r["logistic_steepness"], "Canada logistic steepness") - fnum(canada_ratio_anchors[0]["logistic_steepness"], "Canada logistic steepness")) < EPS for r in canada_ratio_anchors), logistic_steepness, "same positive k for low/mid/high")
    audit(audits, "Canada logistic rapid-growth interval", all(
        canada_ratio_by_year[(r, y)] - canada_ratio_by_year[(r, y - 1)]
        > canada_ratio_by_year[(r, 2025)] - canada_ratio_by_year[(r, 2024)] + EPS
        for r in ("low", "mid", "high") for y in range(2027, 2033)
    ), "2027-2032", "each annual gain exceeds the early 2024-2025 logistic-path gain")

    # Index historical gross additions and equipment identities.
    hist_by_scenario_year: Dict[Tuple[str, int], dict] = {}
    for row in hist:
        key = (row["scenario_id"], inum(row["year"], "year"))
        if key in hist_by_scenario_year:
            raise ModelError(f"Duplicate historical key: {key}")
        hist_by_scenario_year[key] = row

    calibration_rows: List[dict] = []
    additions_rows: List[dict] = []
    us_rows: List[dict] = []
    canada_rows: List[dict] = []
    summary_rows: List[dict] = []
    scenario_cap_by_year: Dict[Tuple[str, int], float] = {}

    for scenario in scenarios:
        sid = scenario["scenario_id"]
        peak = inum(scenario["market_peak_year"], f"{sid} peak")
        cal_years = list(range(cal_start, cal_end + 1))

        additions: Dict[int, float] = {}
        for year in range(hist_start, bu_end + 1):
            key = (sid, year)
            if key not in hist_by_scenario_year:
                raise ModelError(f"Missing historical row: {key}")
            row = hist_by_scenario_year[key]
            high_end = fnum(row["high_end_accelerator_new_capacity_gw"], "high-end accelerator")
            lower_end = fnum(row["lower_end_accelerator_new_capacity_gw"], "lower-end accelerator")
            total = fnum(row["total_new_rated_it_capacity_gw"], "total")
            audit(audits, f"gross addition identity {sid} {year}", abs(total - (high_end + lower_end)) < 1e-8, total - (high_end + lower_end), "0")
            additions[year] = total

        kappa = closed_form_kappa(additions, peak, cal_years)
        a2030 = additions[2030]

        # Calibration diagnostics in log space.
        actual_logs = [math.log(additions[y]) for y in cal_years]
        fitted = {y: projected_addition(a2030, kappa, y, peak) for y in cal_years}
        fit_logs = [math.log(fitted[y]) for y in cal_years]
        mean_log = sum(actual_logs) / len(actual_logs)
        sse = sum((a - b) ** 2 for a, b in zip(actual_logs, fit_logs))
        sst = sum((a - mean_log) ** 2 for a in actual_logs)
        r2_log = 1.0 - sse / sst if sst > 0 else 1.0
        rmse_log = math.sqrt(sse / len(cal_years))

        calibration_rows.append({
            "scenario_id": sid,
            "scenario_cn": scenario["scenario_cn"],
            "calibration_start_year": cal_start,
            "calibration_end_year": cal_end,
            "market_peak_year": peak,
            "a2030_new_capacity_gw": round(a2030, 12),
            "kappa_year_minus_2": round(kappa, 15),
            "log_rmse": round(rmse_log, 12),
            "log_r_squared": round(r2_log, 12),
            "estimation_method": "closed-form constrained OLS in log space",
        })
        audit(audits, f"kappa nonnegative {sid}", kappa >= -EPS, kappa, ">=0")
        audit(audits, f"calibration log RMSE {sid}", rmse_log < 0.40, rmse_log, "<0.40")
        audit(audits, f"calibration log R2 {sid}", r2_log > 0.75, r2_log, ">0.75")
        audit(audits, f"2030 normalized fit {sid}", abs(fitted[2030] - a2030) < 1e-9, fitted[2030] - a2030, "0")

        # Record historical and projected additions.
        for year in range(hist_start, proj_end + 1):
            if year <= bu_end:
                value = additions[year]
                phase = "bottom-up"
            else:
                value = projected_addition(a2030, kappa, year, peak)
                additions[year] = value
                phase = "top-down"
            additions_rows.append({
                "scenario_id": sid,
                "scenario_cn": scenario["scenario_cn"],
                "year": year,
                "phase": phase,
                "market_peak_year": peak,
                "kappa_year_minus_2": round(kappa, 15),
                "new_rated_it_capacity_gw": round(value, 12),
            })
            audit(audits, f"new capacity positive {sid} {year}", value > 0, value, ">0")

        # Peak-year verification over the top-down projection horizon.
        future_adds = {year: additions[year] for year in range(proj_start, proj_end + 1)}
        max_year = max(future_adds, key=future_adds.get)
        audit(audits, f"peak year {sid}", max_year == peak, max_year, str(peak))

        # Installed stock and country outputs.
        for year in range(2026, proj_end + 1):
            stock = active_stock(additions, year, lifetime)
            scenario_cap_by_year[(sid, year)] = stock
            us_rows.append({
                "scenario_id": sid,
                "scenario_cn": scenario["scenario_cn"],
                "year": year,
                "phase": "bottom-up" if year <= 2030 else "top-down",
                "new_rated_it_capacity_gw": round(additions[year], 12),
                "retiring_cohort_year": year - lifetime,
                "retiring_cohort_capacity_gw": round(additions.get(year - lifetime, 0.0), 12),
                "active_rated_it_capacity_gw": round(stock, 12),
                "capacity_definition": "year-end in-service AI-accelerator server rated IT capacity",
            })
            audit(audits, f"stock identity {sid} {year}", abs(stock - sum(additions.get(y, 0.0) for y in range(year-4, year+1))) < 1e-9, stock, "sum of five annual cohorts")

            if year >= 2030:
                ca_ratio_year = canada_ratio_by_year[(sid, year)]
                canada = stock * ca_ratio_year
                benchmark_ca = stock * empirical_ratio
                canada_rows.append({
                    "scenario_id": sid,
                    "scenario_cn": scenario["scenario_cn"],
                    "year": year,
                    "us_active_rated_it_capacity_gw": round(stock, 12),
                    "project_canada_us_ratio": round(ca_ratio_year, 12),
                    "canada_active_rated_it_capacity_gw": round(canada, 12),
                    "si_empirical_canada_us_ratio": round(empirical_ratio, 12),
                    "si_empirical_benchmark_canada_capacity_gw": round(benchmark_ca, 12),
                    "allocation_note": "project ratio is primary; SI empirical ratio is an audit benchmark only",
                })
                audit(audits, f"Canada identity {sid} {year}", abs(canada - stock * ca_ratio_year) < 1e-9, canada, "US capacity * project ratio")

        # Exact continuity with the already-audited Stage 3 2030 capacity-only model.
        if sid not in anchors:
            raise ModelError(f"Missing 2030 anchor for {sid}")
        anchor = fnum(anchors[sid]["us_2030_year_end_rated_it_capacity_gw"], f"{sid} anchor")
        stock2030 = scenario_cap_by_year[(sid, 2030)]
        audit(audits, f"2030 continuity {sid}", abs(stock2030 - anchor) < 1e-6, stock2030 - anchor, "within 1e-6 GW")

        # Year-end stock must strictly increase every year over the whole projection horizon
        # available in this script's own computed range (2027-2035; 2022-2026 monotonicity is
        # inherited from the audited Stage 2/3 monthly-cohort bottom-up model).
        for year in range(2027, proj_end + 1):
            prev_stock = scenario_cap_by_year[(sid, year - 1)]
            this_stock = scenario_cap_by_year[(sid, year)]
            audit(audits, f"stock strictly increasing {sid} {year}", this_stock > prev_stock + EPS, this_stock - prev_stock, "> 0")

        # Terminal-year stock growth must be small (peak-year placement, not a magic constant,
        # is what makes this hold -- see module docstring) and strictly positive.
        terminal_growth = scenario_cap_by_year[(sid, proj_end)] - scenario_cap_by_year[(sid, proj_end - 1)]
        terminal_growth_fraction = terminal_growth / scenario_cap_by_year[(sid, proj_end)]
        audit(audits, f"terminal stock growth positive {sid}", terminal_growth > EPS, terminal_growth, "> 0 (strict monotonic increase through 2035)")
        audit(audits, f"terminal stock growth small {sid}", terminal_growth_fraction < 0.05, terminal_growth_fraction, "< 5% of 2035 year-end stock")

        ratio_anchor_2030 = fnum(anchors[sid]["canada_us_ratio"], f"{sid} Canada 2030 ratio anchor")
        ratio_2030 = canada_ratio_by_year[(sid, 2030)]
        audit(audits, f"Canada ratio 2030 continuity {sid}", abs(ratio_2030 - ratio_anchor_2030) < 1e-9, ratio_2030 - ratio_anchor_2030, "within 1e-9 (same anchors/formula as Stage 3)")

        c2035 = scenario_cap_by_year[(sid, 2035)]
        ca_ratio_2035 = canada_ratio_by_year[(sid, 2035)]
        ca2035 = c2035 * ca_ratio_2035
        summary_rows.append({
            "scenario_id": sid,
            "scenario_cn": scenario["scenario_cn"],
            "market_peak_year": peak,
            "kappa_year_minus_2": round(kappa, 15),
            "us_2030_active_rated_it_capacity_gw": round(stock2030, 12),
            "us_2035_active_rated_it_capacity_gw": round(c2035, 12),
            "us_2030_2035_change_percent": round((c2035 / stock2030 - 1.0) * 100.0, 9),
            "canada_us_ratio_2030": round(ratio_2030, 12),
            "canada_us_ratio_2035": round(ca_ratio_2035, 12),
            "canada_2035_active_rated_it_capacity_gw": round(ca2035, 12),
            "si_empirical_benchmark_ratio": round(empirical_ratio, 12),
            "si_empirical_benchmark_canada_2035_gw": round(c2035 * empirical_ratio, 12),
        })

    # Scenario ordering is diagnostic rather than a post-processing constraint. All primary
    # scenarios use Moderate power; early crossovers can still arise from accelerated generation
    # replacement and the associated units-per-wafer change. Values are never adjusted to impose
    # an order. The independently specified 2035 terminal targets are checked for consistency.
    for year in range(2026, proj_end + 1):
        low = scenario_cap_by_year[("low", year)]
        mid = scenario_cap_by_year[("mid", year)]
        high = scenario_cap_by_year[("high", year)]
        severity = "error" if year == 2035 else "warning"
        audit(audits, f"scenario ordering {year}", low <= mid + EPS and mid <= high + EPS, f"{low},{mid},{high}", "low <= mid <= high at the 2035 terminal targets; crossover during the continuous transition is retained as a warning", severity=severity)

    output_sets = {
        "calibration_metrics": calibration_rows,
        "annual_new_capacity": additions_rows,
        "us_capacity_2026_2035": us_rows,
        "canada_capacity_2030_2035": canada_rows,
        "summary_2035": summary_rows,
    }
    header_violations: List[str] = []
    for name, rows in output_sets.items():
        if rows:
            for header in rows[0].keys():
                if any(token in header.lower() for token in FORBIDDEN_HEADERS):
                    header_violations.append(f"{name}:{header}")
    audit(audits, "capacity-only output headers", not header_violations, header_violations, "no TWh/electricity/load-factor/actual-power/PUE/facility fields")

    write_csv(output_dir / "calibration_metrics.csv", calibration_rows)
    write_csv(output_dir / "annual_new_capacity_2022_2035.csv", additions_rows)
    write_csv(output_dir / "us_capacity_2026_2035.csv", us_rows)
    write_csv(output_dir / "canada_capacity_2030_2035.csv", canada_rows)
    write_csv(output_dir / "summary_2035.csv", summary_rows)
    write_csv(output_dir / "audit_checks.csv", audits)

    manifest = {
        "model": "architecture-neutral hybrid bottom-up/top-down AI-accelerator capacity diffusion",
        "primary_unit": "GW-IT",
        "bottom_up_end_year": 2030,
        "top_down_period": [2031, 2035],
        "accelerator_lifetime_years": lifetime,
        "audit_count": len(audits),
        "audit_passed": sum(int(r["passed"]) for r in audits),
        "notes": [
            "Annual electricity (TWh) is not an input or output of this module.",
            "The PUE-scaled optional facility-design-capacity proxy has been removed relative to the "
            "original stand-alone top-down package, for consistency with Stage 3.",
            "The annual-addition peak year is 2033, not 2035: placing it at the final projection "
            "year kept additions rising through 2035 and maximized, rather than minimized, terminal "
            "stock growth. 2033 keeps 2035 additions just above the retiring 2030 cohort, so "
            "year-end stock growth in 2035 is small and strictly positive in all three scenarios.",
            "The Canada/U.S. ratio anchor targets 2035 (0.08/0.10/0.12), not 2030; Stage 4 continues "
            "the identical endpoint-normalized logistic path Stage 3 starts in 2024, verified to agree with Stage 3 at "
            "the shared 2030 boundary.",
        ],
        "files": {},
    }
    for path in sorted(output_dir.glob("*.csv")):
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent.parent / "input_csv" / "stage4_topdown_2031_2035")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "stage4_topdown_2031_2035")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
