"""Shared paths, comparison definitions and helpers for the reinvestment technology-finance analysis."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T = Path(__file__).resolve().parents[1]
D = T.parent
import common as rr  # noqa: E402  (pairs, runs, hierarchy, weights)

DATA, SRC, AUD, FIG = T / "data", T / "sources", T / "checks", T / "figures"
pairs, hi, years, windows, runs = rr.pairs, rr.hi, rr.years, rr.windows, rr.runs
W = dict(zip(years, windows["full"]))  # calendar weights 2/2/2/1 (2029-2035)
h = rr.h  # 84 model zones -> state/province, country
st_country = rr.st
CASES = sorted(set(hi.values()))
DEFL = pd.read_csv(runs["C3"] / "inputs_case/deflator.csv", index_col=0).Deflator


def to24(year):
    """Multiplier from dollars of `year` to 2024 dollars (ReEDS GDP deflator, as everywhere in the paper)."""
    return DEFL.loc[year] / DEFL.loc[2024]


def raw(case, name, inp=False):
    return pd.read_csv(runs[case] / ("inputs_case" if inp else "outputs") / (name + ".csv"), low_memory=False)


def save(df, name):
    df.to_csv(DATA / (name + ".csv"), index=False, float_format="%.10g")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


__all__ = ["T", "D", "DATA", "SRC", "AUD", "FIG", "pairs", "hi", "years", "windows", "W", "runs", "h", "st_country",
           "CASES", "to24", "raw", "save", "sha", "np", "pd", "rr"]
