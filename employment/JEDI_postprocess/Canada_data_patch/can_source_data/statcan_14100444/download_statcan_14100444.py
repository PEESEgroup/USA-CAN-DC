#!/usr/bin/env python3
"""Download StatCan table 14-10-0444-01 with the repository WDS helper."""

from __future__ import annotations

import sys
from pathlib import Path


HELPER_DIR = Path(__file__).resolve().parents[1] / "statcan_25100030"
sys.path.insert(0, str(HELPER_DIR))

from download_statcan_25100030 import main  # noqa: E402


if __name__ == "__main__":
    if not any(arg == "--pid" or arg.startswith("--pid=") for arg in sys.argv[1:]):
        sys.argv.extend(["--pid", "1410044401"])
    raise SystemExit(main())
