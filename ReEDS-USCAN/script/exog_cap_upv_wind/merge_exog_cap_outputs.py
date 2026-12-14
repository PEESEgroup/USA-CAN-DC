#!/usr/bin/env python
"""Append output CSVs to reference CSVs and write merged files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_csv_with_fallback(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("read_csv", b"", 0, 1, f"Unable to decode {path}")


def append_and_write(reference_csv: Path, output_csv: Path, merged_csv: Path) -> None:
    ref = read_csv_with_fallback(reference_csv)
    out = read_csv_with_fallback(output_csv)

    ref_cols = list(ref.columns)
    out_cols = list(out.columns)
    if ref_cols != out_cols:
        raise ValueError(
            f"Column mismatch:\nreference={ref_cols}\noutput={out_cols}\n"
            f"reference_file={reference_csv}\noutput_file={output_csv}"
        )

    merged = pd.concat([ref, out], ignore_index=True)
    merged.to_csv(merged_csv, index=False)
    print(f"Wrote: {merged_csv} ({len(merged)} rows)")


def main() -> None:
    base = Path(__file__).resolve().parent
    merged_dir = base / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    append_and_write(
        reference_csv=base / "exog_cap_upv_reference.csv",
        output_csv=base / "output" / "exog_cap_upv_can.csv",
        merged_csv=merged_dir / "exog_cap_upv_reference.csv",
    )
    append_and_write(
        reference_csv=base / "exog_cap_wind-ons_reference.csv",
        output_csv=base / "output" / "exog_cap_wind-ons_can.csv",
        merged_csv=merged_dir / "exog_cap_wind-ons_reference.csv",
    )


if __name__ == "__main__":
    main()

