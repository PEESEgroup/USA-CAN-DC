from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SHAPEFILE = Path(
    r"D:\Sync\research\202511-DataCenter\figure_plot\1-geographical_index"
    r"\process\3-PUE_WUE\US_CAN_MEX_PCA\US_CAN_MEX_PCA.shp"
)

CANADA_ST_MAP = {
    "ab": "AB",
    "bc": "BC",
    "mb": "MB",
    "nb": "NB",
    "nfi": "NL",
    "nl": "NL",
    "ns": "NS",
    "on": "ON",
    "pei": "PE",
    "qc": "QC",
    "sk": "SK",
}

CANADA_PROVINCE_NAMES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
}

US_STATE_ABBREVIATIONS = {
    "Alabama": "AL",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "Florida": "FL",
    "Georgia": "GA",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
}


def load_geometries(shapefile: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load and dissolve source polygons into one geometry per state/province."""
    gdf = gpd.read_file(shapefile)
    required = {"country", "st", "geometry"}
    missing = required - set(gdf.columns)
    if missing:
        raise ValueError(f"Shapefile 缺少字段: {sorted(missing)}")
    if gdf.crs is None or not gdf.crs.is_projected:
        raise ValueError("Shapefile 必须使用投影坐标系，才能正确计算距离。")

    gdf = gdf.copy()
    gdf["country"] = gdf["country"].astype(str).str.lower().str.strip()
    gdf["st"] = gdf["st"].astype(str).str.lower().str.strip()

    can = gdf.loc[gdf["country"] == "can", ["st", "geometry"]].copy()
    can["st"] = can["st"].map(CANADA_ST_MAP)
    can = can.dropna(subset=["st"]).dissolve(by="st", as_index=False)

    usa = gdf.loc[gdf["country"] == "usa", ["st", "geometry"]].copy()
    usa["st"] = usa["st"].str.upper()
    usa = usa.dissolve(by="st", as_index=False)

    # Use representative points for stable distance ranking even for multipart polygons.
    can["center"] = can.geometry.centroid
    usa["center"] = usa.geometry.centroid
    return can, usa


def load_baseline(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Read the baseline and identify all columns whose populated cells are numeric."""
    baseline = pd.read_csv(csv_path)
    # Pandas names a blank CSV header "Unnamed: n"; restore it so the output
    # keeps the input table's visual separator column unchanged.
    blank_headers = [
        column
        for column in baseline.columns
        if str(column).startswith("Unnamed: ") and baseline[column].isna().all()
    ]
    if len(blank_headers) == 1:
        baseline = baseline.rename(columns={blank_headers[0]: ""})
    if "States" not in baseline.columns:
        raise ValueError("Baseline CSV 缺少 'States' 列。")

    state_names = baseline["States"].astype(str).str.strip()
    state_codes = state_names.map(US_STATE_ABBREVIATIONS)
    unknown = sorted(state_names[state_codes.isna()].unique())
    if unknown:
        raise ValueError(f"无法识别以下美国州名: {unknown}")

    metric_columns: list[str] = []
    for column in baseline.columns:
        if column == "States":
            continue
        populated = baseline[column].dropna()
        if populated.empty:
            continue  # Preserve empty separator columns without estimating them.
        numeric = pd.to_numeric(populated, errors="coerce")
        if numeric.notna().all():
            metric_columns.append(column)

    if not metric_columns:
        raise ValueError("Baseline CSV 中没有找到数值指标列。")

    metrics = baseline.loc[:, metric_columns].apply(pd.to_numeric, errors="coerce")
    if metrics.isna().any().any():
        bad = [column for column in metric_columns if metrics[column].isna().any()]
        raise ValueError(f"数值指标列含空值或无效值: {bad}")

    metrics.insert(0, "st", state_codes.to_numpy())
    if metrics["st"].duplicated().any():
        duplicates = metrics.loc[metrics["st"].duplicated(), "st"].tolist()
        raise ValueError(f"Baseline CSV 含重复州: {duplicates}")
    return baseline, metrics, metric_columns


def estimate_provinces(
    can: gpd.GeoDataFrame,
    usa: gpd.GeoDataFrame,
    us_metrics: pd.DataFrame,
    metric_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate all metrics using the reference script's geographic weighting rule."""
    usa = usa.merge(us_metrics, on="st", how="inner", validate="one_to_one")
    if usa.empty:
        raise ValueError("美国州几何与 Baseline CSV 没有可匹配的州。")

    value_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    for province in can.itertuples(index=False):
        distances = usa["center"].distance(province.center)
        adjacent_mask = usa.geometry.touches(province.geometry) | usa.geometry.intersects(
            province.geometry
        )
        selected = usa.loc[adjacent_mask].copy()

        if not selected.empty:
            selected["distance_m"] = selected["center"].distance(province.center)
            selected = selected.sort_values(["distance_m", "st"]).reset_index(drop=True)
            distance_values = selected["distance_m"].to_numpy(dtype=float)
            if np.any(distance_values == 0):
                weights = (distance_values == 0).astype(float)
                weights /= weights.sum()
            else:
                inverse = 1.0 / distance_values
                weights = inverse / inverse.sum()
            selected["weight"] = weights
            method = "adjacent_inverse_distance"
        else:
            nearest_index = distances.nsmallest(2).index
            selected = usa.loc[nearest_index].copy()
            selected["distance_m"] = distances.loc[nearest_index].to_numpy()
            selected = selected.sort_values(["distance_m", "st"]).reset_index(drop=True)
            if len(selected) < 2:
                raise ValueError(f"{province.st} 找不到两个可用的美国州。")
            distance_values = selected["distance_m"].to_numpy(dtype=float)
            if np.any(distance_values == 0):
                weights = (distance_values == 0).astype(float)
                weights /= weights.sum()
            else:
                inverse = 1.0 / distance_values
                weights = inverse / inverse.sum()
            selected["weight"] = weights
            method = "nearest_two_inverse_distance"

        result: dict[str, object] = {
            "States": CANADA_PROVINCE_NAMES[province.st],
            "province_code": province.st,
        }
        for column in metric_columns:
            result[column] = float(np.dot(selected["weight"], selected[column]))
        value_rows.append(result)
        audit_rows.append(
            {
                "province_code": province.st,
                "province": CANADA_PROVINCE_NAMES[province.st],
                "method": method,
                "us_states": ",".join(selected["st"]),
                "weights": ",".join(f"{weight:.6f}" for weight in selected["weight"]),
            }
        )

    values = pd.DataFrame(value_rows).sort_values("province_code").reset_index(drop=True)
    audit = pd.DataFrame(audit_rows).sort_values("province_code").reset_index(drop=True)
    return values, audit


def build_output(
    baseline: pd.DataFrame,
    province_values: pd.DataFrame,
    metric_columns: list[str],
) -> pd.DataFrame:
    usa_data: dict[str, object] = {
        "st": baseline["States"].astype(str).str.strip().map(US_STATE_ABBREVIATIONS),
        "country": "USA",
    }
    canada_data: dict[str, object] = {
        "st": province_values["province_code"],
        "country": "CAN",
    }
    for column in metric_columns:
        output_column = column.lower()
        usa_data[output_column] = pd.to_numeric(baseline[column])
        canada_data[output_column] = province_values[column]

    usa_rows = pd.DataFrame(usa_data)
    canada_rows = pd.DataFrame(canada_data)
    return pd.concat([usa_rows, canada_rows], ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "根据美国州的 Baseline PUE/WUE 指标，为加拿大 10 个省估算所有数值列，"
            "并追加到 CSV。"
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=SCRIPT_DIR / "Baseline_PUEWUE.csv",
        help="输入 CSV（默认：脚本目录下的 Baseline_PUEWUE.csv）",
    )
    parser.add_argument(
        "--shapefile",
        type=Path,
        default=DEFAULT_SHAPEFILE,
        help="US_CAN_MEX_PCA.shp 路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "Baseline_PUEWUE_US_CAN.csv",
        help="追加加拿大省份后的输出 CSV",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=SCRIPT_DIR / "canada_estimation_weights.csv",
        help="估算方法与权重审计 CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline, us_metrics, metric_columns = load_baseline(args.input)
    can, usa = load_geometries(args.shapefile)
    province_values, audit = estimate_provinces(can, usa, us_metrics, metric_columns)
    output = build_output(baseline, province_values, metric_columns)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, float_format="%.6f")
    audit.to_csv(args.audit_output, index=False)

    # Keep console messages ASCII-safe for Windows terminals using legacy encodings.
    print(f"[ok] Numeric columns: {', '.join(metric_columns)}")
    print(f"[ok] Appended {len(province_values)} Canadian provinces: {args.output}")
    print(f"[ok] Weight audit: {args.audit_output}")
    print(province_values.to_string(index=False))


if __name__ == "__main__":
    main()
