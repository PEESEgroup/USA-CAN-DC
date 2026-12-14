from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "source_file"
OUTPUT_DIR = ROOT / "ouputs"


def compute_parquet_column_means(path: Path) -> pd.DataFrame:
    parquet = pq.ParquetFile(path)
    column_names = [name for name in parquet.schema.names if name != "h"]
    sums = None
    row_count = 0

    for batch in parquet.iter_batches(columns=column_names, batch_size=168):
        frame = batch.to_pandas()
        values = frame.to_numpy(dtype="float64", copy=False)
        batch_sums = values.sum(axis=0)
        sums = batch_sums if sums is None else sums + batch_sums
        row_count += len(frame)

    if sums is None or row_count == 0:
        raise ValueError(f"No data rows found in {path}")

    return pd.DataFrame(
        {
            "sc_point_gid": pd.Index(column_names, dtype="int64"),
            "output_mean_cf": sums / row_count,
        }
    )


def verify_one(output_file: Path, supplycurve_file: Path, label: str) -> pd.DataFrame:
    output_means = compute_parquet_column_means(output_file)
    supplycurve = pd.read_csv(supplycurve_file, usecols=["sc_point_gid", "cf"])
    supplycurve["sc_point_gid"] = supplycurve["sc_point_gid"].astype("int64")

    merged = output_means.merge(supplycurve, on="sc_point_gid", how="left", validate="one_to_one")
    merged = merged.rename(columns={"cf": "supplycurve_cf"})
    merged["abs_error"] = (merged["output_mean_cf"] - merged["supplycurve_cf"]).abs()
    merged["signed_error"] = merged["output_mean_cf"] - merged["supplycurve_cf"]
    merged["generation_type"] = label
    return merged


def main() -> None:
    configs = [
        (
            "solar",
            OUTPUT_DIR / "solar_sc_point_cf_2021.parquet",
            SOURCE_DIR / "supplycurve_upv-reference.csv",
            OUTPUT_DIR / "solar_cf_verification.csv",
        ),
        (
            "wind_ons",
            OUTPUT_DIR / "wind_ons_sc_point_cf_2021.parquet",
            SOURCE_DIR / "supplycurve_wind-ons-reference.csv",
            OUTPUT_DIR / "wind_ons_cf_verification.csv",
        ),
        (
            "wind_ofs",
            OUTPUT_DIR / "wind_ofs_sc_point_cf_2021.parquet",
            SOURCE_DIR / "supplycurve_wind-ofs-reference.csv",
            OUTPUT_DIR / "wind_ofs_cf_verification.csv",
        ),
    ]

    summary_rows: list[dict[str, float | int | str]] = []
    for label, output_file, supplycurve_file, report_file in configs:
        merged = verify_one(output_file, supplycurve_file, label)
        merged.to_csv(report_file, index=False)

        missing_count = int(merged["supplycurve_cf"].isna().sum())
        valid = merged.dropna(subset=["supplycurve_cf"])
        summary_rows.append(
            {
                "generation_type": label,
                "output_file": output_file.name,
                "checked_points": int(len(merged)),
                "matched_points": int(len(valid)),
                "missing_supplycurve_cf": missing_count,
                "max_abs_error": float(valid["abs_error"].max()) if not valid.empty else float("nan"),
                "mean_abs_error": float(valid["abs_error"].mean()) if not valid.empty else float("nan"),
            }
        )

    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "cf_verification_summary.csv", index=False)


if __name__ == "__main__":
    main()
