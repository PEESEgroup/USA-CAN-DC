from __future__ import annotations

import shutil
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TEMP_DIR = ROOT / "eccc_datamart_hourly_temp_2006_2024" / "merged"
SHAPE_PATH = ROOT / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
TEMPLATE_H5 = ROOT / "target_file" / "temperature_celsius-ba.h5"
OUTPUT_H5 = ROOT / "target_file" / "temperature_celsius-ba-merged.h5"

TARGET_BAS = [f"p{i}" for i in range(137, 157)]
BA_UTC_OFFSET_HOURS = {
    "p137": -8.0,
    "p138": -8.0,
    "p139": -8.0,
    "p140": -7.0,
    "p141": -7.0,
    "p142": -6.0,
    "p143": -6.0,
    "p144": -6.0,
    "p145": -5.0,
    "p146": -5.0,
    "p147": -5.0,
    "p148": -5.0,
    "p149": -5.0,
    "p150": -5.0,
    "p151": -5.0,
    "p152": -4.0,
    "p153": -4.0,
    "p154": -4.0,
    "p155": -3.5,
    "p156": -4.0,
}
PROVINCE_FILES = {
    "AB": TEMP_DIR / "AB_hourly_temperature_2006_2024.parquet",
    "BC": TEMP_DIR / "BC_hourly_temperature_2006_2024.parquet",
    "MB": TEMP_DIR / "MB_hourly_temperature_2006_2024.parquet",
    "NB": TEMP_DIR / "NB_hourly_temperature_2006_2024.parquet",
    "NL": TEMP_DIR / "NL_hourly_temperature_2006_2024.parquet",
    "NS": TEMP_DIR / "NS_hourly_temperature_2006_2024.parquet",
    "ON": TEMP_DIR / "ON_hourly_temperature_2006_2024.parquet",
    "PE": TEMP_DIR / "PE_hourly_temperature_2006_2024.parquet",
    "QC": TEMP_DIR / "QC_hourly_temperature_2006_2024.parquet",
    "SK": TEMP_DIR / "SK_hourly_temperature_2006_2024.parquet",
}


def decode_bytes(values: np.ndarray) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def load_target_bas() -> gpd.GeoDataFrame:
    ba = gpd.read_file(SHAPE_PATH)
    ba = ba[ba["rb"].isin(TARGET_BAS)][["rb", "st", "geometry"]].copy()
    ba["utc_offset_hours"] = ba["rb"].map(BA_UTC_OFFSET_HOURS)
    if ba["utc_offset_hours"].isna().any():
        missing = ba.loc[ba["utc_offset_hours"].isna(), "rb"].tolist()
        raise ValueError(f"Missing UTC offsets for BA(s): {missing}")
    return ba


def load_station_catalog() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    cols = ["province", "climate_id", "station_name", "latitude", "longitude"]
    for province, parquet_path in PROVINCE_FILES.items():
        if not parquet_path.exists():
            raise FileNotFoundError(parquet_path)
        df = pd.read_parquet(parquet_path, columns=cols)
        df = df.dropna(subset=["latitude", "longitude"]).drop_duplicates()
        parts.append(df)

    stations = pd.concat(parts, ignore_index=True)
    stations = stations.drop_duplicates(subset=["climate_id", "latitude", "longitude"]).copy()
    stations["climate_id"] = stations["climate_id"].astype(str)
    return stations


def map_stations_to_bas(stations: pd.DataFrame, ba: gpd.GeoDataFrame) -> pd.DataFrame:
    station_gdf = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(stations["longitude"], stations["latitude"]),
        crs="EPSG:4326",
    ).to_crs(ba.crs)
    joined = gpd.sjoin(
        station_gdf,
        ba[["rb", "utc_offset_hours", "geometry"]],
        how="inner",
        predicate="within",
    )
    mapping = (
        joined[["climate_id", "rb", "utc_offset_hours"]]
        .drop_duplicates()
        .sort_values(["rb", "climate_id"])
        .reset_index(drop=True)
    )
    return mapping


def aggregate_ba_temperatures(mapping: pd.DataFrame) -> pd.DataFrame:
    climate_ids = set(mapping["climate_id"])
    map_df = mapping.copy()
    aggregated_parts: list[pd.DataFrame] = []

    for province, parquet_path in PROVINCE_FILES.items():
        use_ids = map_df.loc[map_df["climate_id"].str.startswith(""), "climate_id"]
        df = pd.read_parquet(parquet_path, columns=["climate_id", "datetime_local", "temp_c"])
        df["climate_id"] = df["climate_id"].astype(str)
        df = df[df["climate_id"].isin(climate_ids)].copy()
        if df.empty:
            continue

        df = df.merge(map_df, on="climate_id", how="inner")
        df["datetime_utc"] = df["datetime_local"] - pd.to_timedelta(df["utc_offset_hours"], unit="h")
        grouped = (
            df.groupby(["datetime_utc", "rb"], as_index=False)["temp_c"]
            .mean()
            .rename(columns={"temp_c": "temp_c_mean"})
        )
        aggregated_parts.append(grouped)

    if not aggregated_parts:
        raise RuntimeError("No station records were assigned to the target BA polygons.")

    combined = pd.concat(aggregated_parts, ignore_index=True)
    combined = (
        combined.groupby(["datetime_utc", "rb"], as_index=False)["temp_c_mean"]
        .mean()
        .pivot(index="datetime_utc", columns="rb", values="temp_c_mean")
        .sort_index()
    )
    combined = combined.reindex(columns=TARGET_BAS)
    combined.index = pd.to_datetime(combined.index)
    return combined


def fill_nearest_missing(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        series = out[col].astype(float)
        if series.notna().sum() == 0:
            continue
        if series.notna().all():
            out[col] = series
            continue

        pos = np.arange(len(series))
        prev_vals = series.ffill()
        next_vals = series.bfill()

        prev_pos = pd.Series(np.where(series.notna(), pos, np.nan), index=series.index).ffill()
        next_pos = pd.Series(np.where(series.notna(), pos, np.nan), index=series.index).bfill()

        dist_prev = pos - prev_pos.to_numpy()
        dist_next = next_pos.to_numpy() - pos
        choose_prev = np.isnan(dist_next) | ((~np.isnan(dist_prev)) & (dist_prev <= dist_next))

        filled = series.copy()
        missing_mask = filled.isna().to_numpy()
        filled_values = np.where(choose_prev, prev_vals.to_numpy(), next_vals.to_numpy())
        filled.iloc[missing_mask] = filled_values[missing_mask]
        out[col] = filled
    return out


def build_new_year_matrix(
    template_file: h5py.File,
    aggregated_utc: pd.DataFrame,
) -> dict[str, np.ndarray]:
    year_data: dict[str, np.ndarray] = {}
    for year in map(str, range(2006, 2025)):
        idx_name = f"index_{year}"
        target_index = pd.to_datetime(decode_bytes(template_file[idx_name][:]))
        year_frame = aggregated_utc.reindex(target_index)
        year_frame = fill_nearest_missing(year_frame)
        year_data[year] = year_frame.to_numpy(dtype=np.float32)
    return year_data


def write_merged_h5(new_year_data: dict[str, np.ndarray]) -> None:
    shutil.copy2(TEMPLATE_H5, OUTPUT_H5)

    with h5py.File(TEMPLATE_H5, "r") as src, h5py.File(OUTPUT_H5, "r+") as dst:
        old_columns = decode_bytes(src["columns"][:])
        new_columns = old_columns + [rb for rb in TARGET_BAS if rb not in old_columns]
        columns_dtype = src["columns"].dtype

        if "columns" in dst:
            del dst["columns"]
        dst.create_dataset("columns", data=np.array(new_columns, dtype=columns_dtype))

        for year, new_values in new_year_data.items():
            original = src[year][:]
            merged = np.full(
                (original.shape[0], len(new_columns)),
                np.nan,
                dtype=src[year].dtype,
            )
            merged[:, : original.shape[1]] = original
            merged[:, original.shape[1] :] = new_values

            source_ds = src[year]
            kwargs: dict[str, object] = {}
            if source_ds.compression is not None:
                kwargs["compression"] = source_ds.compression
                kwargs["compression_opts"] = source_ds.compression_opts
            if source_ds.chunks is not None:
                kwargs["chunks"] = source_ds.chunks

            if year in dst:
                del dst[year]
            dst.create_dataset(year, data=merged, dtype=source_ds.dtype, **kwargs)


def main() -> None:
    ba = load_target_bas()
    stations = load_station_catalog()
    mapping = map_stations_to_bas(stations, ba)

    counts = mapping.groupby("rb")["climate_id"].nunique().sort_index()
    print("Target Canadian BA IDs:", ", ".join(TARGET_BAS))
    print("Station counts per BA:")
    print(counts.to_string())

    aggregated_utc = aggregate_ba_temperatures(mapping)

    with h5py.File(TEMPLATE_H5, "r") as template_file:
        new_year_data = build_new_year_matrix(template_file, aggregated_utc)

    write_merged_h5(new_year_data)
    print(f"Wrote merged file: {OUTPUT_H5}")


if __name__ == "__main__":
    main()
