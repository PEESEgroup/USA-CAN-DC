"""Convert full-width AIDC spend detail of existing employment results to the compact form of new runs.

    python3 employment/compact_spend_detail.py [--delete] CASE_DIR [CASE_DIR ...]

For CASE_DIR/aidc/datacenter_{construction,operating}_spend_impacts_annual.csv or .csv.xz (the full-width
table written by runs before 2026-12-18), this writes <name>_nonzero.csv.xz and <name>_attributes.csv with
AIDC_employment/datacenter_employment/spend_detail.write_spend_detail, the writer that new runs use. It then
reads them back with read_spend_detail and checks that:

* every non-zero row of the full table is restored exactly (all columns, exact float values);
* every row left out has all measures equal to zero;
* the measure totals are unchanged.

Only if every check passes, and with --delete, is the full-width file deleted. Each file is logged in
employment/results/spend_detail_compaction_log.csv. A case already in compact form is skipped.
"""
import argparse
import csv
import datetime
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from employment.AIDC_employment.datacenter_employment import spend_detail as SD  # noqa: E402

STEMS = ("datacenter_construction_spend_impacts_annual", "datacenter_operating_spend_impacts_annual")
LOG = Path(__file__).resolve().parent / "results" / "spend_detail_compaction_log.csv"
FIELDS = ["time", "case", "stem", "status", "source", "source_bytes", "source_sha256", "rows_full", "rows_nonzero",
          "columns_full", "columns_nonzero", "attribute_rows", "nonzero_bytes", "nonzero_sha256", "attributes_bytes",
          "attributes_sha256", "detail"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def convert(aidc, stem, delete):
    src = next((p for p in (aidc / f"{stem}.csv", aidc / f"{stem}.csv.xz") if p.exists()), None)
    row = dict(case=aidc.parent.name, stem=stem)
    if src is None:
        if (aidc / f"{stem}_nonzero.csv.xz").exists():
            return row | dict(status="skipped, already compact")
        return row | dict(status="skipped, no detail file")
    row |= dict(source=src.name, source_bytes=src.stat().st_size, source_sha256=sha(src))
    full = pd.read_csv(src, low_memory=False, dtype={"bea_industry": str}, float_precision="round_trip")
    fp, ap = SD.write_spend_detail(full, aidc, stem)
    back = SD.read_spend_detail(aidc, stem)
    meas = SD.measure_columns(full)
    nz = full[meas].fillna(0).ne(0).any(axis=1)
    key = list(SD.DYNAMIC_KEY) + [c for c in SD.STATIC_KEY if c in full.columns]
    problems = []
    try:
        pd.testing.assert_frame_equal(
            full[nz].sort_values(key).reset_index(drop=True),
            back[full.columns].sort_values(key).reset_index(drop=True),
            check_dtype=False, check_exact=True)
    except AssertionError as e:
        problems.append(f"non-zero rows differ: {str(e)[:200]}")
    if not full.loc[~nz, meas].fillna(0).eq(0).all().all():
        problems.append("a dropped row has a non-zero measure")
    a, b = full[meas].sum(), back[meas].sum()
    if not np.allclose(a, b, rtol=1e-12, atol=1e-9):
        problems.append("measure totals differ")
    row |= dict(rows_full=len(full), rows_nonzero=len(back), columns_full=full.shape[1],
                columns_nonzero=pd.read_csv(fp, nrows=0).shape[1], attribute_rows=len(pd.read_csv(ap)),
                nonzero_bytes=fp.stat().st_size, nonzero_sha256=sha(fp), attributes_bytes=ap.stat().st_size,
                attributes_sha256=sha(ap))
    if problems:
        fp.unlink()
        ap.unlink()
        return row | dict(status="FAILED, full file kept, compact files removed", detail="; ".join(problems))
    if delete:
        src.unlink()
    return row | dict(status="ok, full file deleted" if delete else "ok, full file kept")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+", type=Path)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    failed = 0
    new = not LOG.exists()
    with open(LOG, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        for case in a.cases:
            for stem in STEMS:
                r = convert(case / "aidc", stem, a.delete)
                r["time"] = datetime.datetime.now().isoformat(timespec="seconds")
                w.writerow(r)
                fh.flush()
                failed += r["status"].startswith("FAILED")
                print(f"{r['status']}: {case.name} {stem}"
                      + (f" rows {r['rows_full']} -> {r['rows_nonzero']}, {r['source_bytes']/1e6:.1f} MB -> "
                         f"{(r['nonzero_bytes'] + r['attributes_bytes'])/1e6:.1f} MB" if "rows_full" in r else "")
                      + (f" [{r['detail']}]" if r.get("detail") else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
