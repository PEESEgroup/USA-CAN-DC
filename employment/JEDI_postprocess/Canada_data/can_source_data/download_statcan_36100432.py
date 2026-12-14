#!/usr/bin/env python3
"""Download Statistics Canada table 36-10-0432-01."""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PID = "36100432"
TABLE_NUMBER = "36-10-0432-01"
WDS_URL = (
    "https://www150.statcan.gc.ca/t1/wds/rest/"
    "getFullTableDownloadCSV/{cube_pid}/{language}"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / f"statcan_{PID}"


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
            "User-Agent": f"statcan-table-downloader/{TABLE_NUMBER}",
            "Accept": "application/json, application/zip, */*",
        }
    )
    return session


def download_file(session: requests.Session, url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with session.get(url, stream=True, timeout=(20, 600)) as response:
        response.raise_for_status()
        with temporary.open("wb") as file_handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file_handle.write(chunk)
    temporary.replace(destination)


def safe_extract(zip_path: Path, output_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    root = output_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (output_dir / member.filename).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe ZIP member path: {member.filename}")
            archive.extract(member, output_dir)
            if not member.is_dir():
                extracted.append(target)
    return extracted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Download and extract Statistics Canada table {TABLE_NUMBER}.")
    parser.add_argument("--language", choices=("en", "fr"), default="en")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--delete-zip", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    session = build_session()
    try:
        api_url = WDS_URL.format(cube_pid=PID, language=args.language)
        response = session.get(api_url, timeout=(20, 120))
        response.raise_for_status()
        payload = response.json()
        if payload.get("status") != "SUCCESS" or not payload.get("object"):
            raise RuntimeError(
                "Statistics Canada WDS did not return a download URL: "
                + json.dumps(payload, ensure_ascii=False)
            )

        output_dir = args.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        download_url = str(payload["object"])
        zip_path = output_dir / Path(download_url).name
        download_file(session, download_url, zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(f"Downloaded file is not a ZIP archive: {zip_path}")
        extracted = safe_extract(zip_path, output_dir)
        info = {
            "table_number": TABLE_NUMBER,
            "cube_pid": PID,
            "language": args.language,
            "download_url": download_url,
            "zip_file": str(zip_path),
            "extracted_files": [str(path) for path in extracted],
        }
        info_path = output_dir / f"download_info_{PID}.json"
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.delete_zip:
            zip_path.unlink()
        return 0
    except (requests.RequestException, OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
