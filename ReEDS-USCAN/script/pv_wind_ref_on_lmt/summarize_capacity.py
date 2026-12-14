from __future__ import annotations

import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
FILE_GLOB = "supplycurve_*.csv"
OUTPUT_DIR = BASE_DIR / "augmented_outputs"
VALID_TECHS = ("upv", "wind-ofs", "wind-ons")
VALID_SCENARIOS = ("reference", "open", "limited")
TARGET_SCENARIOS = ("reference", "limited")
GID_THRESHOLD = 500000


def parse_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    prefix = "supplycurve_"
    if not stem.startswith(prefix):
        raise ValueError(f"Unexpected file name: {path.name}")

    remainder = stem[len(prefix) :]
    tech, scenario = remainder.rsplit("-", 1)
    if tech not in VALID_TECHS or scenario not in VALID_SCENARIOS:
        raise ValueError(f"Unsupported tech/scenario in file name: {path.name}")
    return tech, scenario


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        required = {"sc_point_gid", "capacity", "class", "capital_adder_per_mw", "cf"}
        missing = required - set(fieldnames)
        if missing:
            raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
        return fieldnames, list(reader)


def sum_capacity(rows: list[dict[str, str]], *, gid_lt: bool) -> float:
    total = 0.0
    for row in rows:
        gid = int(row["sc_point_gid"])
        if (gid < GID_THRESHOLD) == gid_lt:
            total += float(row["capacity"])
    return total


def format_ratio(numerator: float, denominator: float) -> str:
    if denominator == 0:
        return "NA"
    return f"{numerator / denominator:.6f}"


def scaled_row(row: dict[str, str], ratio: float) -> dict[str, str]:
    new_row = dict(row)
    new_row["capacity"] = f"{float(row['capacity']) * ratio:.6f}"
    return new_row


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    datasets: dict[str, dict[str, dict[str, object]]] = {tech: {} for tech in VALID_TECHS}
    ratios: dict[str, dict[str, float]] = {tech: {} for tech in VALID_TECHS}

    for path in sorted(BASE_DIR.glob(FILE_GLOB)):
        tech, scenario = parse_name(path)
        fieldnames, rows = read_rows(path)
        datasets[tech][scenario] = {
            "path": path,
            "fieldnames": fieldnames,
            "rows": rows,
        }

    print("Filtered capacity sums where sc_point_gid < 500000")
    print("tech,reference,open,limited,reference_to_open,limited_to_open")
    for tech in VALID_TECHS:
        reference_rows = datasets[tech]["reference"]["rows"]
        open_rows = datasets[tech]["open"]["rows"]
        limited_rows = datasets[tech]["limited"]["rows"]

        reference_sum = sum_capacity(reference_rows, gid_lt=True)
        open_sum = sum_capacity(open_rows, gid_lt=True)
        limited_sum = sum_capacity(limited_rows, gid_lt=True)

        reference_ratio = reference_sum / open_sum if open_sum else 0.0
        limited_ratio = limited_sum / open_sum if open_sum else 0.0
        ratios[tech]["reference"] = reference_ratio
        ratios[tech]["limited"] = limited_ratio

        print(
            ",".join(
                [
                    tech,
                    f"{reference_sum:.6f}",
                    f"{open_sum:.6f}",
                    f"{limited_sum:.6f}",
                    format_ratio(reference_sum, open_sum),
                    format_ratio(limited_sum, open_sum),
                ]
            )
        )

    OUTPUT_DIR.mkdir(exist_ok=True)
    print()
    print(f"Writing augmented files to: {OUTPUT_DIR}")
    print("tech,scenario,added_rows,source_file,output_file")

    for tech in VALID_TECHS:
        open_rows = datasets[tech]["open"]["rows"]
        added_base_rows = [row for row in open_rows if int(row["sc_point_gid"]) >= GID_THRESHOLD]

        for scenario in TARGET_SCENARIOS:
            fieldnames = datasets[tech][scenario]["fieldnames"]
            source_rows = datasets[tech][scenario]["rows"]
            source_path = datasets[tech][scenario]["path"]
            ratio = ratios[tech][scenario]

            augmented_rows = list(source_rows)
            augmented_rows.extend(scaled_row(row, ratio) for row in added_base_rows)

            output_path = OUTPUT_DIR / source_path.name
            write_rows(output_path, fieldnames, augmented_rows)

            print(
                ",".join(
                    [
                        tech,
                        scenario,
                        str(len(added_base_rows)),
                        source_path.name,
                        output_path.name,
                    ]
                )
            )


if __name__ == "__main__":
    main()
