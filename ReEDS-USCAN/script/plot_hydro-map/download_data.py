from pathlib import Path
import textwrap
import py_compile
import subprocess
import sys

script = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download all feature layers from an ArcGIS REST MapServer as GeoJSON.

Default service:
https://maps-cartes.services.geo.ca/server_serveur/rest/services/
NRCan/Low_Head_Hydro_Database_en/MapServer

Outputs:
  <output>/
    layers/
      01_Yukon_Territory_YT.geojson
      ...
    low_head_hydro_all.geojson
    manifest.json

Dependency:
    pip install requests
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DEFAULT_SERVICE_URL = (
    "https://maps-cartes.services.geo.ca/server_serveur/rest/services/"
    "NRCan/Low_Head_Hydro_Database_en/MapServer"
)


class ArcGISError(RuntimeError):
    """Raised when an ArcGIS REST endpoint returns an error payload."""


def build_session(retries: int, timeout: float) -> requests.Session:
    retry_policy = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry_policy)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "ArcGIS-GeoJSON-Downloader/1.0",
            "Accept": "application/json, application/geo+json;q=0.9, */*;q=0.1",
        }
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    # Store the timeout on the session for use by request_json().
    session.request_timeout = timeout  # type: ignore[attr-defined]
    return session


def request_json(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    timeout = getattr(session, "request_timeout", 60.0)
    response = session.get(url, params=params, timeout=timeout)
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as exc:
        preview = response.text[:500]
        raise ArcGISError(
            f"服务器未返回有效 JSON：{response.url}\n响应片段：{preview}"
        ) from exc

    if not isinstance(payload, dict):
        raise ArcGISError(f"服务器返回了非对象 JSON：{response.url}")

    if "error" in payload:
        error = payload["error"]
        code = error.get("code", "unknown") if isinstance(error, dict) else "unknown"
        message = (
            error.get("message", str(error))
            if isinstance(error, dict)
            else str(error)
        )
        details = error.get("details", []) if isinstance(error, dict) else []
        detail_text = "; ".join(str(item) for item in details if item)
        suffix = f"；{detail_text}" if detail_text else ""
        raise ArcGISError(f"ArcGIS 错误 {code}：{message}{suffix}")

    return payload


def safe_filename(name: str) -> str:
    """Create a filesystem-safe ASCII-ish filename."""
    value = re.sub(r"[^\w.-]+", "_", name, flags=re.UNICODE)
    value = re.sub(r"_+", "_", value).strip("._")
    return value or "layer"


def find_oid_field(layer_info: Dict[str, Any]) -> Optional[str]:
    object_id_field = layer_info.get("objectIdField")
    if object_id_field:
        return str(object_id_field)

    for field in layer_info.get("fields", []):
        if field.get("type") == "esriFieldTypeOID":
            return str(field.get("name"))
    return None


def get_feature_layers(
    session: requests.Session,
    service_url: str,
) -> List[Dict[str, Any]]:
    service_info = request_json(session, service_url, {"f": "json"})
    layers = service_info.get("layers", [])
    feature_layers: List[Dict[str, Any]] = []

    for summary in layers:
        layer_id = summary.get("id")
        if layer_id is None:
            continue

        layer_url = f"{service_url.rstrip('/')}/{layer_id}"
        layer_info = request_json(session, layer_url, {"f": "json"})

        if layer_info.get("type") != "Feature Layer":
            continue

        capabilities = str(layer_info.get("capabilities", ""))
        if capabilities and "Query" not in capabilities:
            print(
                f"[跳过] 图层 {layer_id} 不支持 Query："
                f"{layer_info.get('name', summary.get('name', ''))}",
                file=sys.stderr,
            )
            continue

        layer_info["_url"] = layer_url
        feature_layers.append(layer_info)

    return feature_layers


def get_feature_count(
    session: requests.Session,
    layer_url: str,
    where: str,
) -> int:
    payload = request_json(
        session,
        f"{layer_url}/query",
        {
            "f": "json",
            "where": where,
            "returnCountOnly": "true",
        },
    )
    return int(payload.get("count", 0))


def download_layer_geojson(
    session: requests.Session,
    layer_info: Dict[str, Any],
    where: str,
    requested_page_size: int,
    sleep_seconds: float,
) -> Dict[str, Any]:
    layer_url = str(layer_info["_url"])
    layer_id = int(layer_info["id"])
    layer_name = str(layer_info.get("name", f"layer_{layer_id}"))
    oid_field = find_oid_field(layer_info)

    max_record_count = int(layer_info.get("maxRecordCount") or requested_page_size)
    page_size = max(1, min(requested_page_size, max_record_count))
    expected_count = get_feature_count(session, layer_url, where)

    print(
        f"[下载] 图层 {layer_id}: {layer_name} "
        f"（{expected_count} 条，分页大小 {page_size}）"
    )

    all_features: List[Dict[str, Any]] = []
    offset = 0

    while offset < expected_count:
        params: Dict[str, Any] = {
            "f": "geojson",
            "where": where,
            "outFields": "*",
            "returnGeometry": "true",
            # Convert the source coordinates to longitude/latitude WGS84.
            "outSR": "4326",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        if oid_field:
            params["orderByFields"] = f"{oid_field} ASC"

        page = request_json(session, f"{layer_url}/query", params)
        features = page.get("features", [])
        if not isinstance(features, list):
            raise ArcGISError(
                f"图层 {layer_id} 的 GeoJSON 响应中 features 不是数组"
            )

        if not features:
            break

        for feature in features:
            properties = feature.setdefault("properties", {})
            if isinstance(properties, dict):
                # Prefix with underscores to reduce collision risk.
                properties["_source_layer_id"] = layer_id
                properties["_source_layer_name"] = layer_name

        all_features.extend(features)
        offset += len(features)
        print(f"         已接收 {len(all_features)}/{expected_count}")

        if len(features) < page_size:
            break
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    if len(all_features) != expected_count:
        print(
            f"[警告] 图层 {layer_id} 预计 {expected_count} 条，"
            f"实际下载 {len(all_features)} 条。",
            file=sys.stderr,
        )

    return {
        "type": "FeatureCollection",
        "features": all_features,
    }


def write_json(path: Path, data: Any, pretty: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".part")

    with temp_path.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        file.write("\n")

    temp_path.replace(path)


def parse_layer_ids(raw_values: Optional[Iterable[str]]) -> Optional[set[int]]:
    if not raw_values:
        return None

    result: set[int] = set()
    for raw in raw_values:
        for item in raw.split(","):
            item = item.strip()
            if item:
                result.add(int(item))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "从 ArcGIS REST MapServer 自动发现并下载所有 Feature Layer，"
            "保存为分图层 GeoJSON 和合并 GeoJSON。"
        )
    )
    parser.add_argument(
        "--service-url",
        default=DEFAULT_SERVICE_URL,
        help="MapServer REST 地址。",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="low_head_hydro_data",
        help="输出目录，默认：low_head_hydro_data",
    )
    parser.add_argument(
        "--layer-ids",
        nargs="+",
        help="只下载指定图层，例如：--layer-ids 3 5 12 或 --layer-ids 3,5,12",
    )
    parser.add_argument(
        "--where",
        default="1=1",
        help='ArcGIS SQL 筛选条件，默认："1=1"（全部记录）。',
    )
    parser.add_argument(
        "--page-size",
        type=int,
        default=2000,
        help="每次请求的最大记录数，默认：2000。",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="单次 HTTP 请求超时秒数，默认：60。",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="网络请求重试次数，默认：5。",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="分页请求之间暂停秒数，默认：0。",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="以缩进格式写入 JSON；文件会更大。",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="只保存各图层文件，不生成合并文件。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.page_size <= 0:
        print("--page-size 必须大于 0", file=sys.stderr)
        return 2
    if args.timeout <= 0:
        print("--timeout 必须大于 0", file=sys.stderr)
        return 2
    if args.retries < 0:
        print("--retries 不能小于 0", file=sys.stderr)
        return 2
    if args.sleep < 0:
        print("--sleep 不能小于 0", file=sys.stderr)
        return 2

    output_dir = Path(args.output).expanduser().resolve()
    layers_dir = output_dir / "layers"
    output_dir.mkdir(parents=True, exist_ok=True)
    layers_dir.mkdir(parents=True, exist_ok=True)

    selected_layer_ids = parse_layer_ids(args.layer_ids)
    service_url = args.service_url.rstrip("/")
    session = build_session(args.retries, args.timeout)

    print(f"[服务] {service_url}")
    print(f"[输出] {output_dir}")

    feature_layers = get_feature_layers(session, service_url)
    if selected_layer_ids is not None:
        feature_layers = [
            layer
            for layer in feature_layers
            if int(layer["id"]) in selected_layer_ids
        ]

    if not feature_layers:
        print("没有找到符合条件且支持查询的 Feature Layer。", file=sys.stderr)
        return 1

    combined_features: List[Dict[str, Any]] = []
    manifest_layers: List[Dict[str, Any]] = []

    for layer_info in feature_layers:
        layer_id = int(layer_info["id"])
        layer_name = str(layer_info.get("name", f"layer_{layer_id}"))

        collection = download_layer_geojson(
            session=session,
            layer_info=layer_info,
            where=args.where,
            requested_page_size=args.page_size,
            sleep_seconds=args.sleep,
        )

        filename = f"{layer_id:02d}_{safe_filename(layer_name)}.geojson"
        layer_path = layers_dir / filename
        write_json(layer_path, collection, pretty=args.pretty)

        feature_count = len(collection["features"])
        combined_features.extend(collection["features"])
        manifest_layers.append(
            {
                "id": layer_id,
                "name": layer_name,
                "feature_count": feature_count,
                "file": str(layer_path.relative_to(output_dir)),
                "source_url": str(layer_info["_url"]),
                "source_spatial_reference": layer_info.get("extent", {}).get(
                    "spatialReference"
                ),
                "output_spatial_reference": "EPSG:4326",
            }
        )
        print(f"[完成] {layer_path}（{feature_count} 条）")

    merged_file: Optional[str] = None
    if not args.no_merge:
        merged_path = output_dir / "low_head_hydro_all.geojson"
        write_json(
            merged_path,
            {
                "type": "FeatureCollection",
                "features": combined_features,
            },
            pretty=args.pretty,
        )
        merged_file = merged_path.name
        print(f"[合并] {merged_path}（{len(combined_features)} 条）")

    manifest = {
        "service_url": service_url,
        "where": args.where,
        "output_spatial_reference": "EPSG:4326",
        "total_feature_count": len(combined_features),
        "merged_file": merged_file,
        "layers": manifest_layers,
    }
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, manifest, pretty=True)
    print(f"[清单] {manifest_path}")
    print("[成功] 数据下载完成。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户中止。", file=sys.stderr)
        raise SystemExit(130)
    except (requests.RequestException, ArcGISError, OSError, ValueError) as exc:
        print(f"\n下载失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
'''

path = Path(__file__).with_name("download_low_head_hydro.py")
path.write_text(script, encoding="utf-8")

# Syntax validation.
py_compile.compile(str(path), doraise=True)

# Capture --help output as an extra sanity check. It will fail import if requests is absent.
result = subprocess.run(
    [sys.executable, str(path), "--help"],
    capture_output=True,
    text=True,
    encoding="utf-8",
    errors="replace",
    timeout=30,
)

print(f"Created: {path}")
print(f"Syntax check: OK")
print(f"--help exit code: {result.returncode}")
print(result.stdout.splitlines()[0] if result.stdout else result.stderr[:200])
