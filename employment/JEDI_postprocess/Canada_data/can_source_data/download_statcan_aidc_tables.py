#!/usr/bin/env python3
"""Download the additional public StatCan cubes used by the Canada AIDC model.

The existing Canada_data workflow keeps each Product ID (PID) in a separate directory and
records the exact download URL and timestamp.  This script applies the same convention to the
four relatively small AIDC cubes and the detailed provincial trade-flow cube.  Raw tables are
provenance inputs only; the runtime consumes the compact CSVs produced by
``build_canada_aidc_spend_inputs.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


PIDS = (
    "14100204",
    "18100204",
    "34100035",
    "34100039",
    "34100040",
    "36100709",
)
BASE_URL = "https://www150.statcan.gc.ca/n1/tbl/csv/{pid}-eng.zip"


def download_pid(pid: str, root: Path, force: bool = False) -> Path:
    target = root / f"statcan_{pid}"
    target.mkdir(parents=True, exist_ok=True)
    archive = target / f"{pid}-eng.zip"
    url = BASE_URL.format(pid=pid)
    if force or not archive.exists():
        for attempt in range(1, 6):
            try:
                with urllib.request.urlopen(url, timeout=300) as response, archive.open(
                    "wb"
                ) as out:
                    shutil.copyfileobj(response, out)
                break
            except Exception as error:
                archive.unlink(missing_ok=True)
                if attempt == 5:
                    raise RuntimeError(
                        f"Unable to download StatCan {pid} after {attempt} attempts"
                    ) from error
                time.sleep(2 * attempt)
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(target)
    info = {
        "pid": pid,
        "url": url,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "archive_bytes": archive.stat().st_size,
    }
    (target / f"download_info_{pid}.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pid", action="append", choices=PIDS)
    args = parser.parse_args()
    for pid in args.pid or PIDS:
        path = download_pid(pid, args.output_root, args.force)
        print(f"Downloaded StatCan {pid} to {path}")


if __name__ == "__main__":
    main()
