from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import Delaunay, cKDTree


ROOT = Path(__file__).resolve().parent
CAN_DIR = ROOT / "can_file"
SOURCE_DIR = ROOT / "source_file"
OUTPUT_DIR = ROOT / "ouputs"

SOLAR_TS_FILE = CAN_DIR / "solar_capacity_factor_2021.csv"
WIND_TS_FILE = CAN_DIR / "wind_capacity_factor_2021.csv"
GRID_INFO_FILE = CAN_DIR / "grid_cell_info.csv"

INTERCONNECTION_LAND_FILE = SOURCE_DIR / "interconnection_land.h5"
INTERCONNECTION_OFFSHORE_FILE = SOURCE_DIR / "interconnection_offshore.h5"
SUPPLYCURVE_UPV_FILE = SOURCE_DIR / "supplycurve_upv-reference.csv"
SUPPLYCURVE_WIND_ONS_FILE = SOURCE_DIR / "supplycurve_wind-ons-reference.csv"
SUPPLYCURVE_WIND_OFS_FILE = SOURCE_DIR / "supplycurve_wind-ofs-reference.csv"

MIN_SC_POINT_GID = 500000
WRITE_CHUNK_SIZE = 1000
HOUR_CHUNK_SIZE = 168
ITER_MAX = 12
ITER_TOL = 1e-6


def load_grid_cells() -> pd.DataFrame:
    grid = pd.read_csv(GRID_INFO_FILE, usecols=["grid_cell", "longitude", "latitude"])
    grid["grid_cell"] = grid["grid_cell"].astype(int)
    return grid


def load_interconnection_points(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        frame = pd.DataFrame(
            {
                "sc_point_gid": data["sc_point_gid"][:].astype(np.int64),
                "latitude": data["latitude"][:].astype(np.float64),
                "longitude": data["longitude"][:].astype(np.float64),
            }
        )
    return frame.loc[frame["sc_point_gid"] >= MIN_SC_POINT_GID].reset_index(drop=True)


def load_supplycurve_cf(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["sc_point_gid", "cf"])
    frame["sc_point_gid"] = frame["sc_point_gid"].astype(np.int64)
    return frame


def prepare_annual_cf_points(interconnection_path: Path, supplycurve_path: Path) -> pd.DataFrame:
    points = load_interconnection_points(interconnection_path)
    annual_cf = load_supplycurve_cf(supplycurve_path)
    merged = points.merge(annual_cf, on="sc_point_gid", how="inner")
    if merged.empty:
        raise ValueError(f"No matched points found for {interconnection_path.name} and {supplycurve_path.name}")
    return merged


def align_target_mean_cf(
    target_ids: np.ndarray,
    supplycurve_points: pd.DataFrame,
    fallback_mean_cf: np.ndarray,
) -> np.ndarray:
    target_cf = pd.Series(fallback_mean_cf, index=target_ids, dtype="float64")
    matched_cf = supplycurve_points.drop_duplicates("sc_point_gid").set_index("sc_point_gid")["cf"]
    target_cf.loc[target_ids] = matched_cf.reindex(target_ids).fillna(target_cf.loc[target_ids]).to_numpy()
    return target_cf.to_numpy(dtype=np.float64)


def build_spatial_weights(source_lon_lat: np.ndarray, target_lon_lat: np.ndarray) -> dict[str, np.ndarray]:
    tri = Delaunay(source_lon_lat)
    simplex = tri.find_simplex(target_lon_lat)
    nearest_idx = cKDTree(source_lon_lat).query(target_lon_lat)[1]

    vertex_indices = np.full((len(target_lon_lat), 3), -1, dtype=np.int64)
    bary_weights = np.zeros((len(target_lon_lat), 3), dtype=np.float64)
    outside = simplex < 0

    inside_idx = np.where(~outside)[0]
    if inside_idx.size:
        simplices = tri.simplices[simplex[inside_idx]]
        transforms = tri.transform[simplex[inside_idx]]
        delta = target_lon_lat[inside_idx] - transforms[:, 2]
        bary_xy = np.einsum("ijk,ik->ij", transforms[:, :2, :], delta)
        bary = np.c_[bary_xy, 1.0 - bary_xy.sum(axis=1)]
        vertex_indices[inside_idx] = simplices
        bary_weights[inside_idx] = bary

    return {
        "vertex_indices": vertex_indices,
        "bary_weights": bary_weights,
        "nearest_indices": nearest_idx.astype(np.int64),
        "outside": outside,
    }


def interpolate_values(source_values: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    result = np.empty(len(weights["outside"]), dtype=np.float64)
    inside = ~weights["outside"]

    if inside.any():
        vertices = weights["vertex_indices"][inside]
        bary = weights["bary_weights"][inside]
        result[inside] = (source_values[vertices] * bary).sum(axis=1)

    if weights["outside"].any():
        result[weights["outside"]] = source_values[weights["nearest_indices"][weights["outside"]]]

    return result


def interpolate_timeseries(source_ts: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    n_hours = source_ts.shape[0]
    result = np.empty((n_hours, len(weights["outside"])), dtype=np.float32)
    inside = ~weights["outside"]

    if inside.any():
        vertices = weights["vertex_indices"][inside]
        bary = weights["bary_weights"][inside].astype(np.float32)
        weighted = (
            source_ts[:, vertices[:, 0]] * bary[None, :, 0]
            + source_ts[:, vertices[:, 1]] * bary[None, :, 1]
            + source_ts[:, vertices[:, 2]] * bary[None, :, 2]
        )
        result[:, inside] = weighted

    if weights["outside"].any():
        result[:, weights["outside"]] = source_ts[:, weights["nearest_indices"][weights["outside"]]]

    return result


def read_capacity_factor_timeseries(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    frame = pd.read_csv(path)
    hours = frame.iloc[:, 0].to_numpy()
    columns = frame.columns[1:].tolist()
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
    return hours, values, columns


def compute_scale_factors(original_ts: np.ndarray, target_mean_cf: np.ndarray) -> np.ndarray:
    original_mean = original_ts.mean(axis=0, dtype=np.float64)
    scale = np.zeros_like(target_mean_cf, dtype=np.float64)
    nonzero = original_mean > 0
    scale[nonzero] = target_mean_cf[nonzero] / original_mean[nonzero]
    return scale.astype(np.float32)


def compute_scale_factors_from_mean(original_mean: np.ndarray, target_mean_cf: np.ndarray) -> np.ndarray:
    scale = np.zeros_like(target_mean_cf, dtype=np.float64)
    nonzero = original_mean > 0
    scale[nonzero] = target_mean_cf[nonzero] / original_mean[nonzero]
    return scale.astype(np.float32)


def compute_clipped_target_means(
    source_ts: np.ndarray,
    weights: dict[str, np.ndarray],
    point_scale: np.ndarray,
    chunk_size: int = WRITE_CHUNK_SIZE,
) -> np.ndarray:
    n_targets = len(point_scale)
    n_hours = source_ts.shape[0]
    sums = np.zeros(n_targets, dtype=np.float64)

    for hour_start in range(0, n_hours, HOUR_CHUNK_SIZE):
        hour_end = min(hour_start + HOUR_CHUNK_SIZE, n_hours)
        source_hour_chunk = source_ts[hour_start:hour_end]

        for target_start in range(0, n_targets, chunk_size):
            target_end = min(target_start + chunk_size, n_targets)
            chunk_weights = {
                "vertex_indices": weights["vertex_indices"][target_start:target_end],
                "bary_weights": weights["bary_weights"][target_start:target_end],
                "nearest_indices": weights["nearest_indices"][target_start:target_end],
                "outside": weights["outside"][target_start:target_end],
            }
            chunk_ts = interpolate_timeseries(source_hour_chunk, chunk_weights)
            chunk_ts = np.clip(chunk_ts * point_scale[target_start:target_end][None, :], 0.0, 1.0)
            sums[target_start:target_end] += chunk_ts.sum(axis=0, dtype=np.float64)

    return sums / n_hours


def solve_point_scales_with_clipping(
    source_ts: np.ndarray,
    weights: dict[str, np.ndarray],
    target_mean_cf: np.ndarray,
    chunk_size: int = WRITE_CHUNK_SIZE,
    max_iter: int = ITER_MAX,
    tol: float = ITER_TOL,
) -> np.ndarray:
    interpolated_mean = interpolate_values(source_ts.mean(axis=0, dtype=np.float64), weights)
    point_scale = compute_scale_factors_from_mean(interpolated_mean, target_mean_cf).astype(np.float64)

    for _ in range(max_iter):
        clipped_mean = compute_clipped_target_means(source_ts, weights, point_scale, chunk_size=chunk_size)
        error = np.abs(clipped_mean - target_mean_cf)
        if np.nanmax(error) <= tol:
            break

        update = np.ones_like(point_scale, dtype=np.float64)
        nonzero = clipped_mean > 0
        update[nonzero] = target_mean_cf[nonzero] / clipped_mean[nonzero]
        point_scale = point_scale * update

    return point_scale.astype(np.float32)


def write_timeseries_parquet(
    path: Path,
    hours: np.ndarray,
    target_ids: np.ndarray,
    source_ts: np.ndarray,
    weights: dict[str, np.ndarray],
    target_mean_cf: np.ndarray | None = None,
    chunk_size: int = WRITE_CHUNK_SIZE,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_targets = len(target_ids)
    n_hours = len(hours)
    target_names = target_ids.astype(str).tolist()
    writer: pq.ParquetWriter | None = None
    point_scale: np.ndarray | None = None

    if target_mean_cf is not None:
        point_scale = solve_point_scales_with_clipping(source_ts, weights, target_mean_cf, chunk_size=chunk_size)

    try:
        for hour_start in range(0, n_hours, HOUR_CHUNK_SIZE):
            hour_end = min(hour_start + HOUR_CHUNK_SIZE, n_hours)
            source_hour_chunk = source_ts[hour_start:hour_end]
            arrays: dict[str, np.ndarray] = {"h": np.asarray(hours[hour_start:hour_end])}

            for target_start in range(0, n_targets, chunk_size):
                target_end = min(target_start + chunk_size, n_targets)
                chunk_weights = {
                    "vertex_indices": weights["vertex_indices"][target_start:target_end],
                    "bary_weights": weights["bary_weights"][target_start:target_end],
                    "nearest_indices": weights["nearest_indices"][target_start:target_end],
                    "outside": weights["outside"][target_start:target_end],
                }
                chunk_ts = interpolate_timeseries(source_hour_chunk, chunk_weights)
                if point_scale is not None:
                    chunk_ts = chunk_ts * point_scale[target_start:target_end][None, :]
                chunk_ts = np.clip(chunk_ts, 0.0, 1.0)
                for col_name, col_values in zip(target_names[target_start:target_end], chunk_ts.T, strict=True):
                    arrays[col_name] = col_values

            table = pa.table(arrays)
            if writer is None:
                writer = pq.ParquetWriter(path, table.schema, compression="snappy")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()


def main() -> None:
    grid = load_grid_cells()
    grid_ids = grid["grid_cell"].to_numpy(dtype=np.int64)
    grid_points = grid[["longitude", "latitude"]].to_numpy(dtype=np.float64)

    upv_points = prepare_annual_cf_points(INTERCONNECTION_LAND_FILE, SUPPLYCURVE_UPV_FILE)
    wind_ons_points = prepare_annual_cf_points(INTERCONNECTION_LAND_FILE, SUPPLYCURVE_WIND_ONS_FILE)
    wind_ofs_points = prepare_annual_cf_points(INTERCONNECTION_OFFSHORE_FILE, SUPPLYCURVE_WIND_OFS_FILE)

    upv_grid_cf = interpolate_values(
        upv_points["cf"].to_numpy(dtype=np.float64),
        build_spatial_weights(upv_points[["longitude", "latitude"]].to_numpy(dtype=np.float64), grid_points),
    )
    wind_ons_grid_cf = interpolate_values(
        wind_ons_points["cf"].to_numpy(dtype=np.float64),
        build_spatial_weights(wind_ons_points[["longitude", "latitude"]].to_numpy(dtype=np.float64), grid_points),
    )
    wind_ofs_grid_cf = interpolate_values(
        wind_ofs_points["cf"].to_numpy(dtype=np.float64),
        build_spatial_weights(wind_ofs_points[["longitude", "latitude"]].to_numpy(dtype=np.float64), grid_points),
    )

    solar_hours, solar_grid_ts, solar_grid_cols = read_capacity_factor_timeseries(SOLAR_TS_FILE)
    wind_hours, wind_grid_ts, wind_grid_cols = read_capacity_factor_timeseries(WIND_TS_FILE)
    if not np.array_equal(solar_hours, wind_hours):
        raise ValueError("Solar and wind hourly indices do not match.")

    solar_col_ids = np.array([int(col) for col in solar_grid_cols], dtype=np.int64)
    wind_col_ids = np.array([int(col) for col in wind_grid_cols], dtype=np.int64)
    if not np.array_equal(solar_col_ids, grid_ids) or not np.array_equal(wind_col_ids, grid_ids):
        raise ValueError("Grid-cell order in timeseries files does not match grid_cell_info.csv.")

    solar_scale = compute_scale_factors(solar_grid_ts, upv_grid_cf)
    wind_ons_scale = compute_scale_factors(wind_grid_ts, wind_ons_grid_cf)
    wind_ofs_scale = compute_scale_factors(wind_grid_ts, wind_ofs_grid_cf)

    solar_grid_ts = solar_grid_ts * solar_scale[None, :]
    wind_ons_grid_ts = wind_grid_ts * wind_ons_scale[None, :]
    wind_ofs_grid_ts = wind_grid_ts * wind_ofs_scale[None, :]

    land_targets = load_interconnection_points(INTERCONNECTION_LAND_FILE)
    offshore_targets = load_interconnection_points(INTERCONNECTION_OFFSHORE_FILE)

    land_weights = build_spatial_weights(grid_points, land_targets[["longitude", "latitude"]].to_numpy(dtype=np.float64))
    offshore_weights = build_spatial_weights(
        grid_points, offshore_targets[["longitude", "latitude"]].to_numpy(dtype=np.float64)
    )
    solar_land_target_mean = align_target_mean_cf(
        land_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        upv_points[["sc_point_gid", "cf"]],
        interpolate_values(solar_grid_ts.mean(axis=0, dtype=np.float64), land_weights),
    )
    wind_ons_land_target_mean = align_target_mean_cf(
        land_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        wind_ons_points[["sc_point_gid", "cf"]],
        interpolate_values(wind_ons_grid_ts.mean(axis=0, dtype=np.float64), land_weights),
    )
    wind_ofs_offshore_target_mean = align_target_mean_cf(
        offshore_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        wind_ofs_points[["sc_point_gid", "cf"]],
        interpolate_values(wind_ofs_grid_ts.mean(axis=0, dtype=np.float64), offshore_weights),
    )

    write_timeseries_parquet(
        OUTPUT_DIR / "solar_sc_point_cf_2021.parquet",
        solar_hours,
        land_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        solar_grid_ts,
        land_weights,
        target_mean_cf=solar_land_target_mean,
    )
    write_timeseries_parquet(
        OUTPUT_DIR / "wind_ons_sc_point_cf_2021.parquet",
        wind_hours,
        land_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        wind_ons_grid_ts,
        land_weights,
        target_mean_cf=wind_ons_land_target_mean,
    )
    write_timeseries_parquet(
        OUTPUT_DIR / "wind_ofs_sc_point_cf_2021.parquet",
        wind_hours,
        offshore_targets["sc_point_gid"].to_numpy(dtype=np.int64),
        wind_ofs_grid_ts,
        offshore_weights,
        target_mean_cf=wind_ofs_offshore_target_mean,
    )

    summary = pd.DataFrame(
        {
            "grid_cell": grid_ids,
            "solar_mean_cf": upv_grid_cf,
            "wind_ons_mean_cf": wind_ons_grid_cf,
            "wind_ofs_mean_cf": wind_ofs_grid_cf,
            "solar_scale_factor": solar_scale,
            "wind_ons_scale_factor": wind_ons_scale,
            "wind_ofs_scale_factor": wind_ofs_scale,
        }
    )
    summary.to_csv(OUTPUT_DIR / "grid_cell_annual_cf_and_scale_factors.csv", index=False)


if __name__ == "__main__":
    main()
