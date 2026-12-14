from __future__ import annotations

import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "augmented_outputs"
VALID_TECHS = ("upv", "wind-ofs", "wind-ons")
VALID_SCENARIOS = ("reference", "open", "limited")
GID_THRESHOLD = 500000


def count_new_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or [])
        if "sc_point_gid" not in fieldnames:
            raise ValueError(f"{path.name} missing column: sc_point_gid")

        for row in reader:
            if int(row["sc_point_gid"]) >= GID_THRESHOLD:
                count += 1
    return count


def main() -> None:
    all_same = True

    for tech in VALID_TECHS:
        counts: dict[str, int] = {}
        for scenario in VALID_SCENARIOS:
            if scenario == "open":
                path = BASE_DIR / f"supplycurve_{tech}-{scenario}.csv"
            else:
                path = OUTPUT_DIR / f"supplycurve_{tech}-{scenario}.csv"
            counts[scenario] = count_new_rows(path)

        same = len(set(counts.values())) == 1
        all_same = all_same and same

        print(
            f"tech={tech}, identical_new_row_count={same}, "
            f"reference={counts['reference']}, open={counts['open']}, limited={counts['limited']}"
        )

    print(f"\nall_technologies_identical_new_row_count={all_same}")


if __name__ == "__main__":
    main()
