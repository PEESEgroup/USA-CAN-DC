#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

from gen_can_ba_load import build_can_ba_hourly_load
from gen_can_load import (
    build_hourly_supplement,
    build_multiplier,
    calibrate_hourly_to_annual_end_use,
)
from supplement_ba_load_hourly_to_h5 import supplement_h5


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Build calibrated Canadian provincial load, allocate to Canadian BAs, "
            "and supplement p137-p156 into the EER load hourly H5."
        )
    )
    parser.add_argument(
        "--end-use",
        type=Path,
        default=script_dir / "end-use-demand-2026.csv",
        help="End-use demand CSV. Current Measures/Electricity/Total End-Use values are in PJ.",
    )
    parser.add_argument(
        "--provincial-hourly",
        type=Path,
        default=script_dir / "can-provincial-load-hourly.parquet",
        help="Base Canadian provincial hourly load parquet.",
    )
    parser.add_argument(
        "--load-factors",
        type=Path,
        default=script_dir / "load_factors.csv",
        help="Province-to-BA load factor CSV.",
    )
    parser.add_argument(
        "--ba-timezone",
        type=Path,
        default=script_dir / "ba_timezone.csv",
        help="BA timezone CSV.",
    )
    parser.add_argument(
        "--h5",
        type=Path,
        default=script_dir / "EER_IRAlow_load_hourly.h5",
        help="Input EER hourly load H5.",
    )
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=script_dir / "EER_IRAlow_uscan_load_hourly.h5",
        help="Output H5 with Canadian BA load supplemented.",
    )
    parser.add_argument(
        "--eue-dates",
        type=Path,
        default=script_dir / "AB_SK_stress_periods.csv",
        help="CSV with stress-period (month, day) dates by province for AB and SK.",
    )
    args = parser.parse_args()

    required_inputs = [args.end_use, args.provincial_hourly, args.load_factors, args.ba_timezone, args.h5]
    if args.eue_dates is not None:
        required_inputs.append(args.eue_dates)
    for path in required_inputs:
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

    print("Step 1/4: building province-year growth multipliers...")
    mult = build_multiplier(args.end_use)

    print("Step 2/4: extending provincial hourly load to 2010-2050...")
    supplemented = build_hourly_supplement(args.provincial_hourly, mult)

    print("Step 3/4: calibrating hourly load to annual end-use targets...")
    corrected = calibrate_hourly_to_annual_end_use(supplemented, args.end_use)

    print("Step 4/4: allocating to BAs, applying timezone shift and EUE replacement, writing H5...")
    ba_hourly = build_can_ba_hourly_load(
        corrected, args.load_factors, args.ba_timezone,
        eue_dates_path=args.eue_dates,
    )

    out_h5 = supplement_h5(args.h5, ba_hourly, args.output_h5)
    print(f"Done. Output H5: {out_h5}")


if __name__ == "__main__":
    main()
