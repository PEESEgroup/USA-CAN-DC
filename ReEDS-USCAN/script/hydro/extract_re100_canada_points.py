#!/usr/bin/env python3
"""
Extract Canada point features from ANU RE100 Global Greenfield layers.

Default output:
  - target_file/re100_canada_greenfield_points.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import requests

WFS_URL = "https://re100.anu.edu.au/geoserver/global_greenfield/wfs"

# Matches the layers shown in the user-provided RE100 share URL.
LAYER_TYPENAMES = [
    "global_greenfield:2gwh_6h",
    "global_greenfield:5gwh_18h",
    "global_greenfield:15gwh_18h",
    "global_greenfield:50gwh_18h",
    "global_greenfield:150gwh_50h",
    "global_greenfield:500gwh_50h",
    "global_greenfield:1500gwh_60h",
    "global_greenfield:5000gwh_200h",
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Extract all RE100 Global Greenfield points with country=Canada."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "target_file" / "re100_canada_greenfield_points.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=10000,
        help="WFS page size for each request.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP timeout seconds.",
    )
    return parser.parse_args()


def _request_layer_page(
    session: requests.Session,
    type_name: str,
    start_index: int,
    page_size: int,
    timeout: int,
) -> dict[str, Any]:
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": type_name,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "CQL_FILTER": "country='Canada'",
        "startIndex": start_index,
        "count": page_size,
    }
    response = session.get(WFS_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if payload.get("type") != "FeatureCollection":
        raise RuntimeError(f"Unexpected WFS response for {type_name}: {payload}")
    return payload


def fetch_layer_features(
    session: requests.Session, type_name: str, page_size: int, timeout: int
) -> list[dict[str, Any]]:
    all_features: list[dict[str, Any]] = []
    start = 0

    while True:
        payload = _request_layer_page(
            session=session,
            type_name=type_name,
            start_index=start,
            page_size=page_size,
            timeout=timeout,
        )
        features = payload.get("features", [])
        if not features:
            break
        all_features.extend(features)

        returned = payload.get("numberReturned", len(features))
        if returned < page_size:
            break
        start += returned

    return all_features


def features_to_rows(type_name: str, features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in features:
        row: dict[str, Any] = {
            "layer": type_name,
            "feature_id": feature.get("id"),
        }

        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates") or [None, None]
        if isinstance(coordinates, list) and len(coordinates) >= 2:
            row["longitude"] = coordinates[0]
            row["latitude"] = coordinates[1]
        else:
            row["longitude"] = None
            row["latitude"] = None

        props = feature.get("properties") or {}
        row.update(props)
        rows.append(row)
    return rows


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    session = requests.Session()

    for type_name in LAYER_TYPENAMES:
        features = fetch_layer_features(
            session=session,
            type_name=type_name,
            page_size=args.page_size,
            timeout=args.timeout,
        )
        rows.extend(features_to_rows(type_name, features))
        print(f"{type_name}: {len(features)} Canada features")

    df = pd.DataFrame(rows)
    if not df.empty:
        # Keep identifying columns first for easier downstream use.
        leading_cols = ["layer", "feature_id", "longitude", "latitude"]
        other_cols = [c for c in df.columns if c not in leading_cols]
        df = df[leading_cols + other_cols]

    df.to_csv(args.output, index=False)
    print(f"Total rows written: {len(df)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
