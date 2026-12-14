from __future__ import annotations

import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OLD_FILE = BASE_DIR / "ReEDS_generator_database_old.csv"
NEW_FILE = BASE_DIR / "ReEDS_generator_database_new.csv"
OUTPUT_FILE = BASE_DIR / "ReEDS_generator_database_final_EIA-NEMS.csv"
CANADA_UNIQUE_ID_START = 90000

US_STATES = {
    "AL",
    "AK",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "FL",
    "GA",
    "HI",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
    "DC",
}


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def is_us_row(row: dict[str, str]) -> bool:
    return row.get("TSTATE", "") in US_STATES


def to_float(value: str) -> float:
    return float(value)


def build_fips_to_resource_regions(us_rows: list[dict[str, str]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for row in us_rows:
        mapping.setdefault(row["FIPS"], set()).add(row["resource_region"])
    return mapping


def find_nearest_resource_region(
    target_row: dict[str, str], reference_rows: list[dict[str, str]]
) -> str:
    target_lat = to_float(target_row["T_LAT"])
    target_lon = to_float(target_row["T_LONG"])
    target_state = target_row["TSTATE"]

    nearest_same_state: tuple[float, str] | None = None
    nearest_any: tuple[float, str] | None = None

    for ref_row in reference_rows:
        ref_lat = to_float(ref_row["T_LAT"])
        ref_lon = to_float(ref_row["T_LONG"])
        distance = ((ref_lat - target_lat) * 69) ** 2 + ((ref_lon - target_lon) * 53) ** 2

        if ref_row["TSTATE"] == target_state and (
            nearest_same_state is None or distance < nearest_same_state[0]
        ):
            nearest_same_state = (distance, ref_row["resource_region"])

        if nearest_any is None or distance < nearest_any[0]:
            nearest_any = (distance, ref_row["resource_region"])

    if nearest_same_state is not None:
        return nearest_same_state[1]
    if nearest_any is not None:
        return nearest_any[1]
    raise ValueError("Unable to map resource_region from reference rows.")


def assign_resource_region(
    target_row: dict[str, str],
    fips_to_regions: dict[str, set[str]],
    reference_rows: list[dict[str, str]],
) -> str:
    candidate_regions = fips_to_regions.get(target_row["FIPS"], set())
    if len(candidate_regions) == 1:
        return next(iter(candidate_regions))

    if len(candidate_regions) > 1:
        target_lat = to_float(target_row["T_LAT"])
        target_lon = to_float(target_row["T_LONG"])
        nearest: tuple[float, str] | None = None
        for ref_row in reference_rows:
            if ref_row["FIPS"] != target_row["FIPS"]:
                continue
            distance = ((to_float(ref_row["T_LAT"]) - target_lat) * 69) ** 2 + (
                (to_float(ref_row["T_LONG"]) - target_lon) * 53
            ) ** 2
            if nearest is None or distance < nearest[0]:
                nearest = (distance, ref_row["resource_region"])
        if nearest is not None:
            return nearest[1]

    return find_nearest_resource_region(target_row, reference_rows)


def main() -> None:
    old_header, old_rows = read_rows(OLD_FILE)
    new_header, new_rows = read_rows(NEW_FILE)

    if not old_header or not new_header:
        raise ValueError("Input CSV header is missing.")

    if "resource_region" not in old_header:
        raise ValueError("Old file must contain 'resource_region'.")

    old_us_rows = [row for row in old_rows if is_us_row(row)]
    old_us_ids = {row["Unique ID"] for row in old_us_rows}
    new_by_unique_id = {row["Unique ID"]: row for row in new_rows}
    fips_to_regions = build_fips_to_resource_regions(old_us_rows)
    us_output_rows: list[dict[str, str]] = []
    canada_output_rows: list[dict[str, str]] = []
    replaced_us_rows = 0
    unchanged_canada_rows = 0

    for old_row in old_rows:
        if is_us_row(old_row):
            unique_id = old_row["Unique ID"]
            if unique_id not in new_by_unique_id:
                raise KeyError(f"Missing US row in new file for Unique ID {unique_id}.")

            merged_row = old_row.copy()
            merged_row.update(new_by_unique_id[unique_id])
            us_output_rows.append(merged_row)
            replaced_us_rows += 1
        else:
            canada_output_rows.append(old_row)
            unchanged_canada_rows += 1

    extra_new_rows = [row for row in new_rows if row["Unique ID"] not in old_us_ids]
    appended_us_rows = 0
    mapped_by_fips = 0
    mapped_by_coordinates = 0

    for extra_row in extra_new_rows:
        merged_row = {column: "" for column in old_header}
        merged_row.update(extra_row)
        assigned_region = assign_resource_region(extra_row, fips_to_regions, old_us_rows)
        if len(fips_to_regions.get(extra_row["FIPS"], set())) == 1:
            mapped_by_fips += 1
        else:
            mapped_by_coordinates += 1
        merged_row["resource_region"] = assigned_region

        us_output_rows.append(merged_row)
        appended_us_rows += 1

    next_canada_unique_id = CANADA_UNIQUE_ID_START
    for canada_row in canada_output_rows:
        canada_row["Unique ID"] = str(next_canada_unique_id)
        next_canada_unique_id += 1

    output_rows = us_output_rows + canada_output_rows

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=old_header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote: {OUTPUT_FILE}")
    print(f"US rows replaced: {replaced_us_rows}")
    print(f"Canada rows kept unchanged: {unchanged_canada_rows}")
    print(f"Extra US rows appended: {appended_us_rows}")
    print(f"Extra rows mapped by unique FIPS: {mapped_by_fips}")
    print(f"Extra rows mapped by coordinates fallback: {mapped_by_coordinates}")


if __name__ == "__main__":
    main()
