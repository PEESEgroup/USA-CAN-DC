#!/usr/bin/env python
"""Build Canada exogenous capacity stock outputs for UPV and onshore wind.

V1 pipeline, kept to reproduce V1. EWSI4 V2 removes the CER projection: see script/ewsi/ewsi4_v2_build_can_inputs.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import points
from shapely.geometry import shape
from shapely.strtree import STRtree


def read_csv_with_fallback(path: Path, **kwargs) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("read_csv", b"", 0, 1, f"Unable to decode {path}")


def read_year_bounds(reference_csv: Path) -> tuple[int, int]:
    ref = read_csv_with_fallback(reference_csv)
    years = pd.to_numeric(ref["year"], errors="coerce").dropna().astype(int)
    if years.empty:
        raise ValueError(f"No valid year values in {reference_csv}")
    return int(years.min()), int(years.max())


def load_gid_polygons(geojson_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with geojson_path.open("r", encoding="utf-8") as f:
        gj = json.load(f)

    geoms = []
    gids = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry")
        props = feat.get("properties", {})
        gid = props.get("sc_point_gid")
        if geom is None or gid is None:
            continue
        geoms.append(shape(geom))
        gids.append(int(gid))

    if not geoms:
        raise ValueError(f"No valid geometries loaded from {geojson_path}")

    return np.array(geoms, dtype=object), np.array(gids, dtype=np.int64)


def spatial_join_generators_to_gid(
    generators: pd.DataFrame,
    poly_geoms: np.ndarray,
    poly_gids: np.ndarray,
) -> pd.Series:
    tree = STRtree(poly_geoms)

    pt_geoms = points(
        pd.to_numeric(generators["longitude"], errors="coerce").to_numpy(),
        pd.to_numeric(generators["latitude"], errors="coerce").to_numpy(),
    )

    match_pairs = tree.query(pt_geoms, predicate="intersects")

    gid_by_point = np.full(len(generators), np.nan, dtype=float)
    if match_pairs.size > 0:
        # Keep first matched polygon for each point index.
        order = np.lexsort((match_pairs[1], match_pairs[0]))
        point_idx_sorted = match_pairs[0][order]
        poly_idx_sorted = match_pairs[1][order]

        unique_point_idx, first_pos = np.unique(point_idx_sorted, return_index=True)
        chosen_poly_idx = poly_idx_sorted[first_pos]
        gid_by_point[unique_point_idx] = poly_gids[chosen_poly_idx]

    return pd.Series(gid_by_point, index=generators.index, name="sc_point_gid")


def load_tech_map(path: Path) -> pd.DataFrame:
    df = read_csv_with_fallback(path)
    # Keep exact column name from source file, usually "*tech".
    tech_col = [c for c in df.columns if c.strip() == "*tech"]
    if not tech_col:
        raise ValueError(f"Missing *tech column in {path}")
    tech_col = tech_col[0]

    out = df[[tech_col, "sc_point_gid"]].copy()
    out["sc_point_gid"] = pd.to_numeric(out["sc_point_gid"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["sc_point_gid"])
    out["sc_point_gid"] = out["sc_point_gid"].astype(int)
    return out.rename(columns={tech_col: "*tech"})


def build_stock_output(
    generators: pd.DataFrame,
    tech_map: pd.DataFrame,
    gen_type: str,
    min_year: int,
    max_year: int,
) -> pd.DataFrame:
    df = generators.loc[generators["gen_type"] == gen_type].copy()
    df["start_year"] = pd.to_numeric(df["start_year"], errors="coerce")
    df["unit_installed_capacity"] = pd.to_numeric(df["unit_installed_capacity"], errors="coerce")
    df = df.dropna(subset=["start_year", "unit_installed_capacity", "sc_point_gid"])

    df["start_year"] = df["start_year"].astype(int)
    df["sc_point_gid"] = df["sc_point_gid"].astype(int)

    # 30-year lifetime: active from start_year to start_year + 29 (inclusive)
    df["end_year"] = df["start_year"] + 29

    df = df.merge(tech_map, on="sc_point_gid", how="left")
    df = df.dropna(subset=["*tech"])

    if df.empty:
        return pd.DataFrame(columns=["*tech", "year", "sc_point_gid", "capacity"])

    # Only expand stock years up to the latest commissioning year.
    max_expand_year = min(max_year, int(df["start_year"].max()))

    recs: list[pd.DataFrame] = []
    for year in range(min_year, max_expand_year + 1):
        active = df[(df["start_year"] <= year) & (df["end_year"] >= year)]
        if active.empty:
            continue
        grp = (
            active.groupby(["*tech", "sc_point_gid"], as_index=False)["unit_installed_capacity"]
            .sum()
            .rename(columns={"unit_installed_capacity": "capacity"})
        )
        grp.insert(1, "year", year)
        recs.append(grp)

    if not recs:
        return pd.DataFrame(columns=["*tech", "year", "sc_point_gid", "capacity"])

    out = pd.concat(recs, ignore_index=True)
    out = out[pd.to_numeric(out["capacity"], errors="coerce").fillna(0) > 0].copy()
    out = out[["*tech", "year", "sc_point_gid", "capacity"]]
    out = out.sort_values(["year", "*tech", "sc_point_gid"], ignore_index=True)
    return out


def apply_national_totals_projection(
    output_df: pd.DataFrame,
    totals_df: pd.DataFrame,
    variable_name: str,
    start_year: int = 2025,
    end_year: int = 2039,
    base_year: int = 2024,
) -> pd.DataFrame:
    base = output_df[output_df["year"] == base_year][["*tech", "sc_point_gid", "capacity"]].copy()
    if base.empty:
        raise ValueError(f"No base-year rows ({base_year}) available for {variable_name}")

    base_total = pd.to_numeric(base["capacity"], errors="coerce").fillna(0).sum()
    if base_total <= 0:
        raise ValueError(f"Base-year total capacity is non-positive for {variable_name}")

    base["share"] = pd.to_numeric(base["capacity"], errors="coerce").fillna(0) / base_total
    base = base[base["share"] > 0].copy()
    base = base[["*tech", "sc_point_gid", "share"]]

    tgt = totals_df[
        (totals_df["Scenario"] == "Current Measures")
        & (totals_df["Region"] == "Canada")
        & (totals_df["Variable"] == variable_name)
        & (pd.to_numeric(totals_df["Year"], errors="coerce").between(start_year, end_year))
    ].copy()

    tgt["Year"] = pd.to_numeric(tgt["Year"], errors="coerce").astype(int)
    tgt["Value"] = pd.to_numeric(tgt["Value"], errors="coerce")
    tgt = tgt.dropna(subset=["Value"]).sort_values("Year")
    if tgt.empty:
        raise ValueError(f"No target totals found for {variable_name} in {start_year}-{end_year}")

    projected_parts: list[pd.DataFrame] = []
    for _, row in tgt.iterrows():
        year = int(row["Year"])
        total = float(row["Value"])
        part = base.copy()
        part["year"] = year
        part["capacity"] = part["share"] * total
        part = part[["*tech", "year", "sc_point_gid", "capacity"]]

        # Correct floating residual so annual sum matches the target total exactly.
        residual = total - float(part["capacity"].sum())
        if not part.empty:
            idx = part["capacity"].idxmax()
            part.loc[idx, "capacity"] = float(part.loc[idx, "capacity"]) + residual

        projected_parts.append(part)

    projected = pd.concat(projected_parts, ignore_index=True)

    # Replace years in projection window with projected values.
    keep = output_df[~output_df["year"].between(start_year, end_year)].copy()
    combined = pd.concat([keep, projected], ignore_index=True)
    combined = combined[pd.to_numeric(combined["capacity"], errors="coerce").fillna(0) > 0].copy()
    combined = combined.sort_values(["year", "*tech", "sc_point_gid"], ignore_index=True)
    return combined


def main() -> None:
    base = Path(__file__).resolve().parent

    generators_csv = base / "can_generators.csv"
    geojson_path = base / "can_gid_regions_land.geojson"

    upv_ref = base / "exog_cap_upv_reference.csv"
    wind_ref = base / "exog_cap_wind-ons_reference.csv"
    national_totals_csv = base / "can-electricity-capacity-technology-2023.csv"

    upv_tech_csv = base / "tech_gid" / "upv_tech_gid.csv"
    wind_tech_csv = base / "tech_gid" / "wind_ons_tech_gid.csv"

    output_dir = base / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    generators = read_csv_with_fallback(generators_csv)
    generators = generators[generators["gen_type"].isin(["solar_PV", "wind_ons"])].copy()

    poly_geoms, poly_gids = load_gid_polygons(geojson_path)
    generators["sc_point_gid"] = spatial_join_generators_to_gid(generators, poly_geoms, poly_gids)

    upv_tech = load_tech_map(upv_tech_csv)
    wind_tech = load_tech_map(wind_tech_csv)

    upv_min_year, upv_max_year = read_year_bounds(upv_ref)
    wind_min_year, wind_max_year = read_year_bounds(wind_ref)
    national_totals = read_csv_with_fallback(national_totals_csv)

    upv_out = build_stock_output(
        generators=generators,
        tech_map=upv_tech,
        gen_type="solar_PV",
        min_year=upv_min_year,
        max_year=upv_max_year,
    )
    wind_out = build_stock_output(
        generators=generators,
        tech_map=wind_tech,
        gen_type="wind_ons",
        min_year=wind_min_year,
        max_year=wind_max_year,
    )

    upv_out = apply_national_totals_projection(
        output_df=upv_out,
        totals_df=national_totals,
        variable_name="Solar (Utility scale)",
        start_year=2025,
        end_year=2039,
        base_year=2024,
    )
    wind_out = apply_national_totals_projection(
        output_df=wind_out,
        totals_df=national_totals,
        variable_name="Onshore Wind",
        start_year=2025,
        end_year=2039,
        base_year=2024,
    )

    upv_out.to_csv(output_dir / "exog_cap_upv_can.csv", index=False)
    wind_out.to_csv(output_dir / "exog_cap_wind-ons_can.csv", index=False)

    solar_total = pd.to_numeric(
        generators.loc[generators["gen_type"] == "solar_PV", "unit_installed_capacity"],
        errors="coerce",
    ).sum()
    wind_total = pd.to_numeric(
        generators.loc[generators["gen_type"] == "wind_ons", "unit_installed_capacity"],
        errors="coerce",
    ).sum()

    print(f"Wrote: {output_dir / 'exog_cap_upv_can.csv'} ({len(upv_out)} rows)")
    print(f"Wrote: {output_dir / 'exog_cap_wind-ons_can.csv'} ({len(wind_out)} rows)")
    print(f"Input capacity totals | solar_PV={solar_total:.3f}, wind_ons={wind_total:.3f}")


if __name__ == "__main__":
    main()
