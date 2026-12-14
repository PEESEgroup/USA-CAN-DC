"""Compare EWSI4 V1 (original) and V2 (corrected) results, case by case, once V2 solves exist. Read only.

Reports differences; it assumes no reproduction of the V1 pattern and calibrates nothing. A missing output file or case is listed,
not filled. Rows are by case, with region, country and year where the output has them.

    python postprocessing/ewsi4_v2_compare.py --runs D:/prgm/ReEDS-USCAN-PC/runs --out <folder>
"""

import argparse
from pathlib import Path

import pandas as pd

CASES = {
    "C0": ("E4C0_EWSI4_C0_E0_W0_Sfix", "E4V2_EWSI4V2_C0_E0_W0_Sfix"),
    "C1": ("E4W1_EWSI4_C1_E1_W0_Sfix", "E4V2_EWSI4V2_C1_E1_W0_Sfix"),
    "C2": ("E4W1_EWSI4_C2_E0_W1_Sfix", "E4V2_EWSI4V2_C2_E0_W1_Sfix"),
    "C3": ("E4W1_EWSI4_C3_E1_W1_Sfix", "E4V2_EWSI4V2_C3_E1_W1_Sfix"),
    "C4": ("E4W2_EWSI4_C4_E1_W1_Sdom", "E4V2_EWSI4V2_C4_E1_W1_Sdom"),
    "C5": ("E4W2_EWSI4_C5_E1_W1_Scb", "E4V2_EWSI4V2_C5_E1_W1_Scb"),
    "C6": ("E4W2_EWSI4_C6_E0_W1_Scb", "E4V2_EWSI4V2_C6_E0_W1_Scb"),
}
# Question from the work order -> output file. Only files the model already writes.
TOPICS = {
    "regional_resource": "cap.csv",
    "generation": "gen_ann.csv",
    "transmission": "tran_out.csv",
    "marginal_energy_price": "reqt_price.csv",
    "capacity_above_queue_limit": "cap_above_limit.csv",
    "datacenter_siting": "datacenter_sc_used.csv",
    "system_cost": "systemcost.csv",
}


def read(path):
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def compare(v1, v2):
    """Outer join on all non-value columns; absent rows count as zero and are flagged."""
    value = [c for c in v1.columns if c.lower() == "value"]
    if not value or list(v1.columns) != list(v2.columns):
        return None
    keys = [c for c in v1.columns if c != value[0]]
    m = v1.groupby(keys, as_index=False)[value[0]].sum().merge(
        v2.groupby(keys, as_index=False)[value[0]].sum(), on=keys, how="outer", suffixes=("_v1", "_v2"), indicator=True,
    )
    m["only_in"] = m.pop("_merge").map({"left_only": "v1", "right_only": "v2", "both": ""}).astype(str)
    a, b = f"{value[0]}_v1", f"{value[0]}_v2"
    m[[a, b]] = m[[a, b]].fillna(0)
    m["difference"] = m[b] - m[a]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    status = []
    for case, (old, new) in CASES.items():
        for topic, file in TOPICS.items():
            v1, v2 = read(a.runs / old / "outputs" / file), read(a.runs / new / "outputs" / file)
            if v1 is None or v2 is None:
                status.append({"case": case, "topic": topic, "file": file, "status": "missing " + " ".join(n for n, d in (("v1", v1), ("v2", v2)) if d is None)})
                continue
            m = compare(v1, v2)
            if m is None:
                status.append({"case": case, "topic": topic, "file": file, "status": "not comparable: columns differ"})
                continue
            m.insert(0, "case", case)
            m.to_csv(a.out / f"{case}_{topic}.csv", index=False)
            status.append({"case": case, "topic": topic, "file": file, "status": "compared", "rows": len(m)})
    pd.DataFrame(status).to_csv(a.out / "comparison_status.csv", index=False)
    print(pd.DataFrame(status).status.value_counts().to_string())


if __name__ == "__main__":
    main()
