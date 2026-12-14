import os
import re
import time
import math
import shutil
import logging
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import pandas as pd
import requests

# =========================
# 配置区
# =========================

PROVINCES = ["AB", "BC", "MB", "NB", "NL", "NS", "ON", "PE", "QC", "SK"]
YEARS = list(range(2006, 2025))  # 2006–2024 inclusive

BASE_URL_TEMPLATE = "https://dd.weather.gc.ca/today/climate/observations/hourly/csv/{prov}/"
FILE_REGEX = re.compile(
    r"^climate_hourly_([A-Z]{2})_([0-9]{7})_([0-9]{4})_P1H\.csv$",
    re.IGNORECASE
)

# 输出目录
ROOT_DIR = Path("eccc_datamart_hourly_temp_2006_2024")
RAW_DIR = ROOT_DIR / "raw"
MERGED_DIR = ROOT_DIR / "merged"
PARQUET_ENGINE = "pyarrow"

# 下载设置
REQUEST_TIMEOUT = 60
SLEEP_BETWEEN_REQUESTS = 0.15
MAX_RETRIES = 4
CHUNK_SIZE = 1024 * 256  # 256 KB

# 原始数据统一保存为 parquet；CSV 只作为临时下载中间文件
KEEP_RAW_FILES = True

# 是否在合并结果中只保留核心列
KEEP_ONLY_CORE_COLUMNS = True

# 日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


# =========================
# 工具函数
# =========================

def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (compatible; ECCC-Datamart-Hourly-Downloader/1.0)"
    })
    return session


def safe_request(session: requests.Session, url: str, stream: bool = False) -> requests.Response:
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, stream=stream)
            resp.raise_for_status()
            return resp
        except Exception as e:
            last_err = e
            wait_s = min(2 ** attempt, 20)
            logger.warning("请求失败，第 %s/%s 次重试：%s | %s", attempt, MAX_RETRIES, url, e)
            time.sleep(wait_s)
    raise RuntimeError(f"请求失败: {url} | {last_err}")


def ensure_dirs() -> None:
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    for prov in PROVINCES:
        (RAW_DIR / prov).mkdir(parents=True, exist_ok=True)


def parse_directory_listing(html: str, base_url: str) -> List[str]:
    """
    从 Datamart 目录页 HTML 中提取所有 CSV 链接。
    兼容最简单的 Apache/nginx 风格目录列表。
    """
    hrefs = re.findall(r'href="([^"]+)"', html, flags=re.IGNORECASE)
    links = []
    for href in hrefs:
        if href.lower().endswith(".csv"):
            links.append(urljoin(base_url, href))
    return sorted(set(links))


def list_province_files(session: requests.Session, prov: str) -> List[str]:
    base_url = BASE_URL_TEMPLATE.format(prov=prov)
    resp = safe_request(session, base_url, stream=False)
    links = parse_directory_listing(resp.text, base_url)
    logger.info("%s 目录共发现 %s 个 CSV 文件", prov, len(links))
    return links


def filter_target_files(file_urls: List[str], prov: str, years: List[int]) -> List[Tuple[str, str, int]]:
    """
    返回 [(url, climate_id, year), ...]
    """
    target = []
    year_set = set(years)

    for url in file_urls:
        name = url.rstrip("/").split("/")[-1]
        m = FILE_REGEX.match(name)
        if not m:
            continue
        file_prov, climate_id, year_str = m.groups()
        year = int(year_str)
        if file_prov.upper() == prov and year in year_set:
            target.append((url, climate_id, year))

    target = sorted(target, key=lambda x: (x[1], x[2]))
    logger.info("%s 符合 2006–2024 的小时文件数：%s", prov, len(target))
    return target


def download_file(session: requests.Session, url: str, out_path: Path) -> None:
    if out_path.exists() and out_path.stat().st_size > 0:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    resp = safe_request(session, url, stream=True)

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    with open(tmp_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
            if chunk:
                f.write(chunk)
    tmp_path.replace(out_path)
    time.sleep(SLEEP_BETWEEN_REQUESTS)


def write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    df.to_parquet(tmp_path, index=False, engine=PARQUET_ENGINE)
    tmp_path.replace(out_path)


def raw_parquet_path(province_dir: Path, filename: str) -> Path:
    return province_dir / filename.replace(".csv", ".parquet")


def raw_legacy_csv_path(province_dir: Path, filename: str) -> Path:
    return province_dir / filename


def normalize_colname(col: str) -> str:
    col = str(col).strip().replace("\ufeff", "")
    col = re.sub(r"\s+", " ", col)
    return col


def detect_temperature_column(columns: List[str]) -> Optional[str]:
    """
    尽量识别“小时气温”列。
    常见候选可能包括：
    - Temp (°C)
    - Temp (C)
    - Temperature
    需要尽量避开 Dew Point / Wet Bulb / Humidex 等。
    """
    normalized = [normalize_colname(c) for c in columns]
    lowered = [c.lower() for c in normalized]

    # 优先级从高到低
    preferred_patterns = [
        r"^temp\b",
        r"^temp\s*\(",
        r"^temperature\b",
    ]
    exclude_patterns = [
        r"dew",
        r"point",
        r"wet",
        r"humidex",
        r"wind chill",
        r"windchill",
        r"rel hum",
        r"humidity",
        r"visibility",
    ]

    for patt in preferred_patterns:
        for orig, low in zip(normalized, lowered):
            if re.search(patt, low):
                if not any(re.search(ex, low) for ex in exclude_patterns):
                    return orig

    # 兜底：包含 temp 但不含排除词
    for orig, low in zip(normalized, lowered):
        if "temp" in low and not any(re.search(ex, low) for ex in exclude_patterns):
            return orig

    return None


def detect_datetime_column(columns: List[str]) -> Optional[str]:
    normalized = [normalize_colname(c) for c in columns]
    lowered = [c.lower() for c in normalized]

    candidates = [
        "date/time (lst)",
        "date/time",
        "datetime",
        "local date/time",
        "local date",
        "date",
    ]
    for cand in candidates:
        for orig, low in zip(normalized, lowered):
            if cand == low:
                return orig

    for orig, low in zip(normalized, lowered):
        if "date/time" in low or low == "date":
            return orig

    return None


def detect_station_name_column(columns: List[str]) -> Optional[str]:
    normalized = [normalize_colname(c) for c in columns]
    lowered = [c.lower() for c in normalized]

    for key in ["station name", "name", "station_name"]:
        for orig, low in zip(normalized, lowered):
            if low == key:
                return orig
    return None


def detect_climate_id_column(columns: List[str]) -> Optional[str]:
    normalized = [normalize_colname(c) for c in columns]
    lowered = [c.lower() for c in normalized]

    candidates = [
        "climate id",
        "climate_identifier",
        "climate identifier",
        "climateid",
    ]
    for cand in candidates:
        for orig, low in zip(normalized, lowered):
            if low == cand:
                return orig

    for orig, low in zip(normalized, lowered):
        if "climate" in low and "id" in low:
            return orig
    return None


def detect_lon_lat(columns: List[str]) -> Tuple[Optional[str], Optional[str]]:
    normalized = [normalize_colname(c) for c in columns]
    lowered = [c.lower() for c in normalized]

    lat_col = None
    lon_col = None

    for orig, low in zip(normalized, lowered):
        if low in ("latitude (y)", "latitude", "lat"):
            lat_col = orig
        if low in ("longitude (x)", "longitude", "lon", "long"):
            lon_col = orig

    return lat_col, lon_col


def read_csv_robust(csv_path: Path) -> pd.DataFrame:
    """
    尽量稳健地读取 ECCC CSV。
    先直接读取；如失败，再尝试不同编码/解析策略。
    """
    errors = []

    for encoding in ["utf-8-sig", "utf-8", "latin1"]:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            df.columns = [normalize_colname(c) for c in df.columns]
            return df
        except Exception as e:
            errors.append(f"{encoding}: {e}")

    # 最后兜底：用 python engine
    for encoding in ["utf-8-sig", "utf-8", "latin1"]:
        try:
            df = pd.read_csv(csv_path, encoding=encoding, engine="python")
            df.columns = [normalize_colname(c) for c in df.columns]
            return df
        except Exception as e:
            errors.append(f"{encoding}+python: {e}")

    raise RuntimeError(f"读取 CSV 失败: {csv_path}\n" + "\n".join(errors))


def read_table_robust(data_path: Path) -> pd.DataFrame:
    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path, engine=PARQUET_ENGINE)
        df.columns = [normalize_colname(c) for c in df.columns]
        return df
    return read_csv_robust(data_path)


def materialize_raw_parquet(
    session: requests.Session,
    url: str,
    province_dir: Path,
    filename: str
) -> Path:
    parquet_path = raw_parquet_path(province_dir, filename)
    legacy_csv_path = raw_legacy_csv_path(province_dir, filename)

    if parquet_path.exists() and parquet_path.stat().st_size > 0:
        return parquet_path

    csv_source_path = legacy_csv_path
    if not (legacy_csv_path.exists() and legacy_csv_path.stat().st_size > 0):
        download_file(session, url, legacy_csv_path)

    raw_df = read_csv_robust(csv_source_path)
    write_parquet_atomic(raw_df, parquet_path)

    if legacy_csv_path.exists():
        legacy_csv_path.unlink()

    return parquet_path


def transform_hourly_temperature(
    data_path: Path,
    prov: str,
    climate_id_from_filename: str,
    year_from_filename: int
) -> pd.DataFrame:
    """
    将原始小时 CSV 转成统一结构。
    尽量只保留与气温相关的核心列。
    """
    df = read_table_robust(data_path)

    temp_col = detect_temperature_column(df.columns.tolist())
    dt_col = detect_datetime_column(df.columns.tolist())
    station_name_col = detect_station_name_column(df.columns.tolist())
    climate_id_col = detect_climate_id_column(df.columns.tolist())
    lat_col, lon_col = detect_lon_lat(df.columns.tolist())

    if temp_col is None:
        raise RuntimeError(f"未识别到气温列: {data_path.name} | columns={list(df.columns)}")
    if dt_col is None:
        raise RuntimeError(f"未识别到时间列: {data_path.name} | columns={list(df.columns)}")

    out = pd.DataFrame(index=df.index.copy())
    out["province"] = prov
    out["climate_id"] = (
        df[climate_id_col].astype(str).str.strip()
        if climate_id_col in df.columns else climate_id_from_filename
    )
    out["year_file"] = year_from_filename

    if station_name_col in df.columns:
        out["station_name"] = df[station_name_col]
    else:
        out["station_name"] = pd.NA

    if lat_col in df.columns:
        out["latitude"] = pd.to_numeric(df[lat_col], errors="coerce")
    else:
        out["latitude"] = pd.NA

    if lon_col in df.columns:
        out["longitude"] = pd.to_numeric(df[lon_col], errors="coerce")
    else:
        out["longitude"] = pd.NA

    out["datetime_local"] = pd.to_datetime(df[dt_col], errors="coerce")
    out["temp_c"] = pd.to_numeric(df[temp_col], errors="coerce")
    out["source_file"] = data_path.name

    # 删除时间为空的行
    out = out.dropna(subset=["datetime_local"]).copy()

    # 去重
    out = out.drop_duplicates(
        subset=["province", "climate_id", "datetime_local", "source_file"]
    ).reset_index(drop=True)

    if KEEP_ONLY_CORE_COLUMNS:
        return out[
            [
                "province",
                "climate_id",
                "station_name",
                "latitude",
                "longitude",
                "datetime_local",
                "temp_c",
                "year_file",
                "source_file",
            ]
        ]

    # 如果希望保留全部原始列，可把原 df 合并回来
    df_copy = df.copy()
    df_copy["_row_id"] = range(len(df_copy))
    out["_row_id"] = range(len(out))
    out = out.merge(df_copy, on="_row_id", how="left").drop(columns=["_row_id"])
    return out


def process_province(session: requests.Session, prov: str, years: List[int]) -> None:
    logger.info("开始处理省份：%s", prov)
    province_dir = RAW_DIR / prov
    merged_out_path = MERGED_DIR / f"{prov}_hourly_temperature_2006_2024.parquet"

    file_urls = list_province_files(session, prov)
    targets = filter_target_files(file_urls, prov, years)

    if not targets:
        logger.warning("%s 未发现目标文件", prov)
        return

    frames = []
    failed = []

    for i, (url, climate_id, year) in enumerate(targets, start=1):
        filename = url.rstrip("/").split("/")[-1]

        try:
            logger.info("[%s/%s] 生成原始 parquet %s", i, len(targets), filename)
            raw_path = materialize_raw_parquet(session, url, province_dir, filename)

            logger.info("[%s/%s] 解析 %s", i, len(targets), filename)
            df = transform_hourly_temperature(raw_path, prov, climate_id, year)
            frames.append(df)

            if not KEEP_RAW_FILES:
                raw_path.unlink(missing_ok=True)

        except Exception as e:
            logger.exception("处理失败：%s | %s", filename, e)
            failed.append({"province": prov, "file": filename, "error": str(e)})

    if frames:
        province_df = pd.concat(frames, ignore_index=True)
        province_df = province_df.sort_values(["climate_id", "datetime_local"]).reset_index(drop=True)

        logger.info("%s 合并后记录数：%s", prov, len(province_df))
        write_parquet_atomic(province_df, merged_out_path)
        logger.info("已写出：%s", merged_out_path)

    if failed:
        failed_df = pd.DataFrame(failed)
        failed_path = MERGED_DIR / f"{prov}_failed_files.parquet"
        write_parquet_atomic(failed_df, failed_path)
        logger.warning("%s 有 %s 个失败文件，见 %s", prov, len(failed), failed_path)


def merge_all_provinces() -> None:
    all_files = sorted(
        f for f in MERGED_DIR.glob("*_hourly_temperature_2006_2024.parquet")
        if not f.name.startswith("CAN10_")
    )
    if not all_files:
        logger.warning("没有可合并的省级结果")
        return

    logger.info("开始合并全国 10 省结果")
    frames = [pd.read_parquet(f, engine=PARQUET_ENGINE) for f in all_files]
    all_df = pd.concat(frames, ignore_index=True)
    all_df["datetime_local"] = pd.to_datetime(all_df["datetime_local"], errors="coerce")
    all_df = all_df.sort_values(["province", "climate_id", "datetime_local"]).reset_index(drop=True)

    out_path = MERGED_DIR / "CAN10_hourly_temperature_2006_2024.parquet"
    write_parquet_atomic(all_df, out_path)
    logger.info("已写出全国合并文件：%s | 记录数=%s", out_path, len(all_df))


def main() -> None:
    ensure_dirs()
    session = make_session()

    logger.info("输出目录：%s", ROOT_DIR.resolve())
    logger.info("目标省份：%s", ", ".join(PROVINCES))
    logger.info("目标年份：%s-%s", min(YEARS), max(YEARS))

    for prov in PROVINCES:
        process_province(session, prov, YEARS)

    merge_all_provinces()
    logger.info("全部完成。")


if __name__ == "__main__":
    main()
