"""Compact storage of the industry-level AIDC spend detail (construction and operations).

The full detail has one row per year x state/province x scenario x country x classification x effect x
industry (about 1.3-1.6 million rows per case). Up to 2026-12-18 it was written as one plain CSV of about
0.9 GB per case, because:

* 30-35% of the rows have every measure (jobs, earnings, output, value added, spend and demand columns)
  equal to zero, for example all operating rows of 2010-2016, before any data-centre capacity;
* 41-47 of the 77-78 columns (industry title, method, source, URL, SHA-256, parameters) do not vary within
  one country x classification x effect x industry, yet were repeated on every row.

`write_spend_detail` now writes the same information in two files:

* `<stem>_nonzero.csv.xz`: the rows with at least one non-zero measure, with the row key, the measures and
  the attributes that vary by year, region or scenario (xz-compressed CSV, read with `pd.read_csv`);
* `<stem>_attributes.csv`: one row per static key with the attributes that are constant within it.

`read_spend_detail` merges them back into the full-width table. It returns exactly the rows and values of
the full detail except the all-zero rows; a missing combination means every measure is zero.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

MEASURE_SUFFIXES = (
    "jobs",
    "earnings_usd",
    "output_usd",
    "value_added_usd",
    "spend_usd",
    "demand_usd",
    "leakage_usd",
)
STATIC_KEY = ("country", "classification", "effect", "bea_industry", "producer_industry", "statcan_product")
DYNAMIC_KEY = ("impact_year", "st", "scenario")


def measure_columns(frame: pd.DataFrame) -> list[str]:
    return [
        c
        for c in frame.columns
        if c.endswith(MEASURE_SUFFIXES) and pd.api.types.is_numeric_dtype(frame[c])
    ]


def split_spend_detail(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (non-zero rows without static attributes, static attributes per static key)."""
    key = [c for c in STATIC_KEY if c in frame.columns]
    measures = measure_columns(frame)
    candidates = [c for c in frame.columns if c not in key and c not in measures and c not in DYNAMIC_KEY]
    if frame.empty or not key:
        return frame.copy(), pd.DataFrame(columns=key)
    grouped = frame.groupby(key, dropna=False, sort=False)
    static = [c for c in candidates if grouped[c].nunique(dropna=False).max() <= 1]
    attributes = frame[key + static].drop_duplicates(subset=key, ignore_index=True)
    nonzero = frame[measures].fillna(0).ne(0).any(axis=1)
    facts = frame.loc[nonzero, [c for c in frame.columns if c not in static]].reset_index(drop=True)
    return facts, attributes


def write_spend_detail(frame: pd.DataFrame, output_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write `<stem>_nonzero.csv.xz` and `<stem>_attributes.csv` in output_dir."""
    facts, attributes = split_spend_detail(frame)
    facts_path = Path(output_dir) / f"{stem}_nonzero.csv.xz"
    attributes_path = Path(output_dir) / f"{stem}_attributes.csv"
    if shutil.which("xz"):  # multithreaded; pandas' own xz writer is single-threaded and several times slower
        plain = facts_path.with_suffix("")
        facts.to_csv(plain, index=False)
        subprocess.run(["xz", "-6", "-T0", "-f", str(plain)], check=True)
    else:
        facts.to_csv(facts_path, index=False, compression={"method": "xz", "preset": 6})
    attributes.to_csv(attributes_path, index=False)
    return facts_path, attributes_path


def read_spend_detail(output_dir: Path, stem: str) -> pd.DataFrame:
    """Full-width detail (all-zero rows excluded) from the two files written by write_spend_detail."""
    kw = dict(low_memory=False, dtype={"bea_industry": str}, float_precision="round_trip")  # exact floats
    facts = pd.read_csv(Path(output_dir) / f"{stem}_nonzero.csv.xz", **kw)
    attributes = pd.read_csv(Path(output_dir) / f"{stem}_attributes.csv", **kw)
    key = [c for c in STATIC_KEY if c in attributes.columns]
    return facts.merge(attributes, on=key, how="left", validate="many_to_one")
