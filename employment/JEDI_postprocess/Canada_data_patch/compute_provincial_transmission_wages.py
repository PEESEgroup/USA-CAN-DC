"""Create Canadian provincial transmission-wage inputs from StatCan 14-10-0444-01.

The source table reports quarterly average offered hourly wages.  JEDI needs three
construction wage roles.  Exact province/NOC observations are used when published;
suppressed cells are filled with the Canada-wide wage for the same NOC, scaled by the
province-to-Canada wage ratio for all occupations.  Thus no adjacent US state wage is
used for a Canadian province.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PATCH_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = PATCH_DIR / "can_source_data" / "statcan_14100444" / "14100444.csv"
DEFAULT_OUTPUT = PATCH_DIR / "canada_transmission_wage_patch.csv"
DEFAULT_INDEX_OUTPUT = PATCH_DIR / "canada_provincial_wage_index.csv"
DEFAULT_SHARED_INDEX_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "shared_data"
    / "canada_provincial_wage_index.csv"
)
DEFAULT_EXTRACT = (
    PATCH_DIR
    / "can_source_data"
    / "statcan_14100444"
    / "14100444_transmission_wage_extract_2022.csv"
)
REFERENCE_YEAR = 2022
CAD_PER_USD = 1.30

PROVINCES = {
    "AB": "Alberta",
    "BC": "British Columbia",
    "MB": "Manitoba",
    "NB": "New Brunswick",
    "NL": "Newfoundland and Labrador",
    "NS": "Nova Scotia",
    "ON": "Ontario",
    "PE": "Prince Edward Island",
    "QC": "Quebec",
    "SK": "Saskatchewan",
}

ROLES = {
    "install_and_repair": (
        "72203",
        "Electrical power line and cable workers [72203]",
    ),
    "substation": ("72202", "Power system electricians [72202]"),
    "civil_construction": (
        "73400",
        "Heavy equipment operators [73400]",
    ),
}
ALL_OCCUPATIONS = "Total, all occupations"
STATISTIC = "Average offered hourly wage"


def read_relevant_rows(source: Path, year: int) -> pd.DataFrame:
    usecols = [
        "REF_DATE",
        "GEO",
        "National Occupational Classification",
        "Statistics",
        "UOM",
        "VALUE",
        "STATUS",
    ]
    geographies = {"Canada", *PROVINCES.values()}
    occupations = {ALL_OCCUPATIONS, *(title for _, title in ROLES.values())}
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(source, usecols=usecols, chunksize=250_000):
        ref_date = chunk["REF_DATE"].astype(str)
        keep = (
            ref_date.str.startswith(f"{year}-")
            & chunk["GEO"].isin(geographies)
            & chunk["National Occupational Classification"].isin(occupations)
            & chunk["Statistics"].eq(STATISTIC)
        )
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise ValueError(f"No relevant {year} wage rows found in {source}")
    result = pd.concat(pieces, ignore_index=True)
    result["VALUE"] = pd.to_numeric(result["VALUE"], errors="coerce")
    return result.sort_values(
        ["GEO", "National Occupational Classification", "REF_DATE"]
    ).reset_index(drop=True)


def annual_value(rows: pd.DataFrame, geo: str, occupation: str) -> tuple[float | None, int, str]:
    selected = rows[
        rows["GEO"].eq(geo)
        & rows["National Occupational Classification"].eq(occupation)
    ]
    available = selected["VALUE"].dropna()
    statuses = sorted(
        {str(value).strip() for value in selected["STATUS"].dropna() if str(value).strip()}
    )
    if available.empty:
        return None, 0, ";".join(statuses)
    return float(available.mean()), int(available.size), ";".join(statuses)


def build_patch(rows: pd.DataFrame, *, year: int, cad_per_usd: float) -> pd.DataFrame:
    canada_all, canada_all_quarters, _ = annual_value(rows, "Canada", ALL_OCCUPATIONS)
    if canada_all is None:
        raise ValueError("Canada all-occupations wage is missing; cannot build fallbacks")

    output: list[dict[str, object]] = []
    for province, province_name in PROVINCES.items():
        province_all, province_all_quarters, _ = annual_value(
            rows, province_name, ALL_OCCUPATIONS
        )
        if province_all is None:
            raise ValueError(f"{province_name} all-occupations wage is missing")

        for role, (noc_code, noc_title) in ROLES.items():
            province_value, quarters, statuses = annual_value(
                rows, province_name, noc_title
            )
            canada_value, canada_quarters, _ = annual_value(rows, "Canada", noc_title)
            if canada_value is None:
                raise ValueError(f"Canada wage is missing for {noc_title}")

            if province_value is not None:
                wage_cad = province_value
                data_basis = "statcan_province_exact_noc"
                formula = "simple mean of available provincial quarterly observations"
            else:
                wage_cad = canada_value * province_all / canada_all
                data_basis = "statcan_canada_noc_scaled_by_province_all_occupations"
                quarters = 0
                formula = (
                    f"Canada NOC wage {canada_value:.6g} * {province_name} all-occupations "
                    f"wage {province_all:.6g} / Canada all-occupations wage {canada_all:.6g}"
                )

            output.append(
                {
                    "province": province,
                    "province_name": province_name,
                    "jedi_wage_role": role,
                    "noc_code": noc_code,
                    "noc_title": noc_title.rsplit(" [", 1)[0],
                    "hourly_wage_cad_2022": round(wage_cad, 4),
                    "hourly_wage_usd_2022": round(wage_cad / cad_per_usd, 4),
                    "canada_noc_hourly_wage_cad_2022": round(canada_value, 4),
                    "province_index_to_canada_noc": round(wage_cad / canada_value, 6),
                    "cad_per_usd": cad_per_usd,
                    "data_basis": data_basis,
                    "source_table": "Statistics Canada 14-10-0444-01",
                    "source_year": year,
                    "province_exact_quarters_used": quarters,
                    "canada_noc_quarters_used": canada_quarters,
                    "province_all_occupations_quarters_used": province_all_quarters,
                    "canada_all_occupations_quarters_used": canada_all_quarters,
                    "source_statuses": statuses,
                    "calculation_notes": formula,
                }
            )

    result = pd.DataFrame(output)
    expected = len(PROVINCES) * len(ROLES)
    if len(result) != expected or result["hourly_wage_usd_2022"].isna().any():
        raise ValueError(f"Expected {expected} complete wage rows, got {len(result)}")
    return result.sort_values(["province", "jedi_wage_role"]).reset_index(drop=True)


def build_provincial_wage_index(rows: pd.DataFrame, *, year: int) -> pd.DataFrame:
    """Build an all-occupations province/Canada wage index for other JEDI models.

    Applying this index to each model's existing occupation-specific base wage preserves
    the model's job mix and dollar year while replacing US state wage differentiation with
    a Statistics Canada provincial differential.
    """
    canada_wage, canada_quarters, canada_statuses = annual_value(
        rows, "Canada", ALL_OCCUPATIONS
    )
    if canada_wage is None:
        raise ValueError("Canada all-occupations wage is missing")
    records: list[dict[str, object]] = []
    for province, province_name in PROVINCES.items():
        province_wage, province_quarters, statuses = annual_value(
            rows, province_name, ALL_OCCUPATIONS
        )
        if province_wage is None:
            raise ValueError(f"{province_name} all-occupations wage is missing")
        records.append(
            {
                "province": province,
                "province_name": province_name,
                "province_caps": province_name.upper(),
                "hourly_wage_cad_2022": round(province_wage, 4),
                "canada_hourly_wage_cad_2022": round(canada_wage, 4),
                "province_index_to_canada": round(province_wage / canada_wage, 6),
                "source_table": "Statistics Canada 14-10-0444-01",
                "source_year": year,
                "province_quarters_used": province_quarters,
                "canada_quarters_used": canada_quarters,
                "source_statuses": statuses,
                "canada_source_statuses": canada_statuses,
                "calculation_notes": (
                    "simple mean of available provincial quarterly all-occupations wages / "
                    "simple mean of available Canada quarterly all-occupations wages"
                ),
            }
        )
    return pd.DataFrame(records).sort_values("province").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--index-output", type=Path, default=DEFAULT_INDEX_OUTPUT)
    parser.add_argument(
        "--shared-index-output", type=Path, default=DEFAULT_SHARED_INDEX_OUTPUT
    )
    parser.add_argument("--extract-output", type=Path, default=DEFAULT_EXTRACT)
    parser.add_argument("--year", type=int, default=REFERENCE_YEAR)
    parser.add_argument("--cad-per-usd", type=float, default=CAD_PER_USD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_relevant_rows(args.source, args.year)
    patch = build_patch(rows, year=args.year, cad_per_usd=args.cad_per_usd)
    wage_index = build_provincial_wage_index(rows, year=args.year)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    args.shared_index_output.parent.mkdir(parents=True, exist_ok=True)
    args.extract_output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.extract_output, index=False)
    patch.to_csv(args.output, index=False)
    wage_index.to_csv(args.index_output, index=False)
    wage_index.to_csv(args.shared_index_output, index=False)
    exact = int(patch["data_basis"].eq("statcan_province_exact_noc").sum())
    print(f"Wrote {args.output} ({len(patch)} rows: {exact} exact, {len(patch) - exact} Canadian fallbacks)")
    print(f"Wrote audit extract {args.extract_output} ({len(rows)} source rows)")
    print(f"Wrote provincial wage index {args.index_output} ({len(wage_index)} rows)")
    print(f"Wrote shared AIDC wage index {args.shared_index_output}")


if __name__ == "__main__":
    main()
