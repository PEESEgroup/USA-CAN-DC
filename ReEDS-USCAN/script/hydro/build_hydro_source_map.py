#!/usr/bin/env python3
"""
Build an interactive HTML map for hydro source files.

The script reads coordinates from:
  - source_file/hydro_greenfield.csv
  - source_file/hydro_pumped_storage.csv
  - source_file/hydro_renewal.csv

It outputs an HTML map with three toggleable layers.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path


LAYER_CONFIG = [
    {
        "key": "greenfield",
        "label": "Hydro Greenfield",
        "filename": "hydro_greenfield.csv",
        "name_column": "greenfield_facility_name",
        "code_column": "greenfield_facility_code",
        "color": "#1f77b4",
    },
    {
        "key": "pumped_storage",
        "label": "Hydro Pumped Storage",
        "filename": "hydro_pumped_storage.csv",
        "name_column": "storage_facility_name",
        "code_column": "storage_facility_code",
        "color": "#2ca02c",
    },
    {
        "key": "renewal",
        "label": "Hydro Renewal",
        "filename": "hydro_renewal.csv",
        "name_column": "renewal_facility_name",
        "code_column": "renewal_facility_code",
        "color": "#d62728",
    },
]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_source_dir = root / "source_file"
    default_output_file = root / "target_file" / "hydro_source_map.html"
    parser = argparse.ArgumentParser(
        description="Build an HTML map with hydro source coordinates."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=default_source_dir,
        help=f"Directory containing input CSV files (default: {default_source_dir})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_output_file,
        help=f"Output HTML file path (default: {default_output_file})",
    )
    return parser.parse_args()


def parse_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_points(csv_path: Path, name_column: str, code_column: str) -> list[dict]:
    points: list[dict] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lat = parse_float((row.get("latitude") or "").strip())
            lon = parse_float((row.get("longitude") or "").strip())
            if lat is None or lon is None:
                continue
            points.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "name": (row.get(name_column) or "").strip(),
                    "code": (row.get(code_column) or "").strip(),
                    "province": (row.get("province") or "").strip(),
                    "location": (row.get("location") or "").strip(),
                }
            )
    return points


def map_center(layers: dict[str, list[dict]]) -> tuple[float, float]:
    all_points = [p for points in layers.values() for p in points]
    if not all_points:
        return 56.1304, -106.3468
    avg_lat = sum(p["lat"] for p in all_points) / len(all_points)
    avg_lon = sum(p["lon"] for p in all_points) / len(all_points)
    return avg_lat, avg_lon


def build_html(
    layer_payload: list[dict],
    center_lat: float,
    center_lon: float,
    title: str = "Hydro Source Map",
) -> str:
    payload_json = json.dumps(layer_payload, ensure_ascii=False)
    safe_title = html.escape(title)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY="
    crossorigin=""
  />
  <style>
    html, body {{
      margin: 0;
      height: 100%;
      font-family: "Segoe UI", Arial, sans-serif;
    }}
    #map {{
      width: 100%;
      height: 100%;
    }}
  </style>
</head>
<body>
  <div id="map"></div>

  <script
    src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="
    crossorigin=""
  ></script>
  <script>
    const layersData = {payload_json};

    const map = L.map('map').setView([{center_lat:.6f}, {center_lon:.6f}], 4);
    L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
      maxZoom: 19,
      attribution: '&copy; OpenStreetMap contributors'
    }}).addTo(map);

    const overlayLayers = {{}};

    for (const layer of layersData) {{
      const group = L.layerGroup();
      for (const p of layer.points) {{
        const marker = L.circleMarker([p.lat, p.lon], {{
          radius: 5,
          color: layer.color,
          fillColor: layer.color,
          fillOpacity: 0.75,
          weight: 1,
        }});
        marker.bindPopup(
          `<b>${{p.name || '(No name)'}}<\\/b><br/>` +
          `Code: ${{p.code || '-'}}<br/>` +
          `Province: ${{p.province || '-'}}<br/>` +
          `Location: ${{p.location || '-'}}<br/>` +
          `Lat/Lon: ${{p.lat.toFixed(5)}}, ${{p.lon.toFixed(5)}}`
        );
        marker.addTo(group);
      }}
      group.addTo(map);
      overlayLayers[layer.label] = group;
    }}

    L.control.layers(null, overlayLayers, {{ collapsed: false }}).addTo(map);
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir
    output_file = args.output

    points_by_key: dict[str, list[dict]] = {}
    layer_payload: list[dict] = []
    for config in LAYER_CONFIG:
        csv_path = source_dir / config["filename"]
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing file: {csv_path}")
        points = read_points(
            csv_path=csv_path,
            name_column=config["name_column"],
            code_column=config["code_column"],
        )
        points_by_key[config["key"]] = points
        layer_payload.append(
            {
                "label": config["label"],
                "color": config["color"],
                "points": points,
            }
        )

    center_lat, center_lon = map_center(points_by_key)
    html_content = build_html(layer_payload, center_lat, center_lon)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html_content, encoding="utf-8")

    for layer in layer_payload:
        print(f"{layer['label']}: {len(layer['points'])} points")
    print(f"Map written to: {output_file}")


if __name__ == "__main__":
    main()
