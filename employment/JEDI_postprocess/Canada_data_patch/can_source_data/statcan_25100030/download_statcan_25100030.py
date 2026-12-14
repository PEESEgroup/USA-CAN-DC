#!/usr/bin/env python3
"""Download a complete Statistics Canada data table through the WDS API.

Default table:
    25-10-0030-01 / PID 2510003001
    Supply and demand of primary and secondary energy in natural units,
    annual (covers all provinces, natural gas + coal, 1995-2024:
    Production, Imports, Exports, Inter-regional transfers, Stock variation,
    Transformed to electricity by utilities/industry, etc.)

Uses the same Statistics Canada WDS download pattern as the repo's other StatCan
download helpers, but targets a different table by default.

Examples
--------
Download and extract the complete table:
    python download_statcan_25100030.py

Specify another Statistics Canada table number or PID:
    python download_statcan_25100030.py --pid 25-10-0030-01
    python download_statcan_25100030.py --pid 2510003001
    python download_statcan_25100030.py --pid 25100030

Download the full table and additionally create an Alberta-only CSV:
    python download_statcan_25100030.py --geo Alberta
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

WDS_URL = (
    "https://www150.statcan.gc.ca/t1/wds/rest/"
    "getFullTableDownloadCSV/{cube_pid}/{language}"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent


def normalize_cube_pid(pid: str) -> str:
    """Convert a table number/view PID to the 8-digit cube PID used by WDS.

    Accepted examples:
      25-10-0030-01 -> 25100030
      2510003001    -> 25100030
      25100030      -> 25100030
    """
    digits = re.sub(r"\D", "", pid)
    if len(digits) == 10:
        return digits[:8]
    if len(digits) == 8:
        return digits
    raise ValueError(
        f"Unsupported PID/table number {pid!r}. Expected 8 digits, "
        "a 10-digit view PID, or a number such as 25-10-0030-01."
    )


def build_session() -> requests.Session:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(409, 429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers.update(
        {
            "User-Agent": "statcan-table-downloader/1.0",
            "Accept": "application/json, application/zip, */*",
        }
    )
    return session


def get_download_url(
    session: requests.Session, cube_pid: str, language: str
) -> str:
    api_url = WDS_URL.format(cube_pid=cube_pid, language=language)
    response = session.get(api_url, timeout=(20, 120))
    response.raise_for_status()

    payload = response.json()
    if payload.get("status") != "SUCCESS" or not payload.get("object"):
        raise RuntimeError(
            "Statistics Canada WDS did not return a download URL: "
            + json.dumps(payload, ensure_ascii=False)
        )
    return str(payload["object"])


def download_file(
    session: requests.Session, url: str, destination: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    with session.get(url, stream=True, timeout=(20, 600)) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0

        with temporary.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                file_handle.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded / total * 100
                    print(
                        f"\rDownloading: {downloaded / 2**20:,.1f} MiB "
                        f"of {total / 2**20:,.1f} MiB ({percent:5.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\rDownloading: {downloaded / 2**20:,.1f} MiB",
                        end="",
                        flush=True,
                    )
    print()
    temporary.replace(destination)


def safe_extract(zip_path: Path, output_dir: Path) -> list[Path]:
    """Extract a ZIP while preventing path traversal."""
    extracted: list[Path] = []
    output_root = output_dir.resolve()

    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (output_dir / member.filename).resolve()
            if output_root not in target.parents and target != output_root:
                raise RuntimeError(f"Unsafe ZIP member path: {member.filename}")
            archive.extract(member, output_dir)
            if not member.is_dir():
                extracted.append(target)
    return extracted


def locate_data_csv(files: Iterable[Path], cube_pid: str) -> Path:
    candidates = [
        path
        for path in files
        if path.suffix.lower() == ".csv"
        and "metadata" not in path.name.lower()
    ]
    exact = [path for path in candidates if path.stem == cube_pid]
    if exact:
        return exact[0]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        "Could not uniquely identify the main data CSV. Found: "
        + ", ".join(str(path) for path in candidates)
    )


def filter_csv_by_geo(source: Path, destination: Path, geo: str) -> int:
    """Create a geography-filtered CSV without loading the full table into RAM."""
    rows_written = 0
    destination.parent.mkdir(parents=True, exist_ok=True)

    with source.open("r", encoding="utf-8-sig", newline="") as src, \
            destination.open("w", encoding="utf-8-sig", newline="") as dst:
        reader = csv.DictReader(src)
        if not reader.fieldnames or "GEO" not in reader.fieldnames:
            raise RuntimeError(
                f"The downloaded CSV does not contain a GEO column: {source}"
            )
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()

        target = geo.casefold()
        for row in reader:
            if (row.get("GEO") or "").casefold() == target:
                writer.writerow(row)
                rows_written += 1

    return rows_written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract a complete Statistics Canada table."
    )
    parser.add_argument(
        "--pid",
        default="2510003001",
        help=(
            "Statistics Canada table number, 10-digit view PID, or 8-digit "
            "cube PID. Default: 2510003001 (table 25-10-0030-01)."
        ),
    )
    parser.add_argument(
        "--language",
        choices=("en", "fr"),
        default="en",
        help="Download language. Default: en.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: script directory.",
    )
    parser.add_argument(
        "--geo",
        default=None,
        help=(
            "Optionally create a second CSV containing an exact GEO match, "
            "for example --geo Alberta. The complete table is still retained."
        ),
    )
    parser.add_argument(
        "--delete-zip",
        action="store_true",
        help="Delete the ZIP after successful extraction.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        cube_pid = normalize_cube_pid(args.pid)
        output_dir = args.output_dir or DEFAULT_OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        session = build_session()
        print(f"Cube PID: {cube_pid}")
        print("Requesting the current download URL from Statistics Canada WDS...")
        download_url = get_download_url(session, cube_pid, args.language)
        print(f"Download URL: {download_url}")

        zip_path = output_dir / Path(download_url).name
        download_file(session, download_url, zip_path)

        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(
                f"The downloaded file is not a valid ZIP archive: {zip_path}"
            )

        print(f"Extracting to: {output_dir.resolve()}")
        extracted_files = safe_extract(zip_path, output_dir)
        data_csv = locate_data_csv(extracted_files, cube_pid)

        info = {
            "requested_pid": args.pid,
            "cube_pid": cube_pid,
            "language": args.language,
            "wds_endpoint": WDS_URL.format(
                cube_pid=cube_pid, language=args.language
            ),
            "download_url": download_url,
            "zip_file": str(zip_path.resolve()),
            "data_csv": str(data_csv.resolve()),
            "extracted_files": [str(path.resolve()) for path in extracted_files],
        }

        if args.geo:
            safe_geo = re.sub(r"[^A-Za-z0-9_-]+", "_", args.geo).strip("_")
            filtered_csv = output_dir / f"{cube_pid}_{safe_geo}.csv"
            count = filter_csv_by_geo(data_csv, filtered_csv, args.geo)
            info["filtered_geo"] = args.geo
            info["filtered_csv"] = str(filtered_csv.resolve())
            info["filtered_row_count"] = count
            print(f"Geography filter {args.geo!r}: wrote {count:,} rows")
            print(f"Filtered CSV: {filtered_csv.resolve()}")

        info_path = output_dir / f"download_info_{cube_pid}.json"
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if args.delete_zip:
            zip_path.unlink()
            print("Deleted ZIP archive after extraction.")

        print(f"Main data CSV: {data_csv.resolve()}")
        print(f"Download record: {info_path.resolve()}")
        return 0

    except (ValueError, requests.RequestException, OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
