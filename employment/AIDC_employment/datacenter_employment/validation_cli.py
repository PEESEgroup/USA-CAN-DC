"""Run non-paper AIDC sensitivity and compatibility calculations.

The production campus CLI defaults to ``public_bea_lq_io``.  This separate entry point keeps
the archived 14-industry spend model, ratio multipliers, and CAPEX fallback out of the academic
default while retaining reproducible historical and sensitivity checks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--indirect-method", choices=["spend_io", "legacy_ratio"], required=True
    )
    parser.add_argument(
        "--construction-method",
        choices=["lifecycle_intensity", "capex"],
        default="lifecycle_intensity",
    )
    parser.add_argument("--dollar-per-mw-construction", type=float)
    args, passthrough = parser.parse_known_args(argv)

    command = [
        sys.executable,
        "-m",
        "employment.AIDC_employment.datacenter_employment.campus_employment",
        "--case-dir",
        str(args.case_dir),
        "--output-dir",
        str(args.output_dir),
        "--indirect-method",
        args.indirect_method,
        "--construction-method",
        args.construction_method,
        *passthrough,
    ]
    if args.dollar_per_mw_construction is not None:
        command.extend(
            ["--dollar-per-mw-construction", str(args.dollar_per_mw_construction)]
        )
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
