from __future__ import annotations

import argparse
import csv
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyproj import Geod
from shapely import wkt


DEFAULT_PCA_SHP = Path("inputs/shapefiles/US_CAN_MEX_PCA/US_CAN_MEX_PCA.shp")
DEFAULT_SPURLINES_CSV = Path("inputs/shapefiles/ctus_r_cs_spurlines_200mi.csv")
DEFAULT_CS_POLYGONS_CSV = Path("inputs/shapefiles/ctus_cs_polygons_BVRE.csv")
DEFAULT_CS_LIST_CSV = Path("script/ctus_data/cs.csv")
DEFAULT_CANADA_SITES_CSV = Path("script/ctus_data/canada_carbon_storage_sites.csv")
DEFAULT_DISTANCE_CSV = Path("script/ctus_data/r_cs_distance_mi.csv")
NEW_CS_SITES = [
    "Quest",
    "Bison_Meadowbrook_Phase1",
    "Aquistore",
    "Weyburn_Midale",
    "ACTL",
]


def _line_endpoint_lon_lat(wkt_text: str) -> tuple[float, float]:
    geom = wkt.loads(wkt_text)
    if geom.geom_type == "LineString":
        x, y = geom.coords[-1]
        return float(x), float(y)
    if geom.geom_type == "MultiLineString":
        x, y = list(geom.geoms)[-1].coords[-1]
        return float(x), float(y)
    raise ValueError(f"Unsupported geometry type in WKT: {geom.geom_type}")


def build_cs_points(
    cs_list_csv: Path,
    spurlines_csv: Path,
    cs_polygons_csv: Path,
    canada_sites_csv: Path,
    target_cs: list[str] | None = None,
) -> pd.DataFrame:
    cs_names = pd.read_csv(cs_list_csv, header=None, names=["cs"], dtype=str)["cs"].str.strip()
    spurs = pd.read_csv(spurlines_csv, usecols=["FmnID", "WKT"])

    endpoints = spurs["WKT"].map(_line_endpoint_lon_lat)
    spurs = spurs.assign(
        cs=spurs["FmnID"].astype(str).str.strip(),
        lon=[xy[0] for xy in endpoints],
        lat=[xy[1] for xy in endpoints],
    )
    cs_from_spurs = (
        spurs.groupby("cs", as_index=False)[["lon", "lat"]]
        .median(numeric_only=True)
        .reset_index(drop=True)
    )

    ca = pd.read_csv(canada_sites_csv)
    cs_from_canada = ca.rename(columns={"abbr": "cs", "longitude": "lon", "latitude": "lat"})[
        ["cs", "lon", "lat", "rb"]
    ]
    cs_from_canada["cs"] = cs_from_canada["cs"].astype(str).str.strip()

    merged = pd.DataFrame({"cs": cs_names}).merge(cs_from_spurs, on="cs", how="left")
    merged = merged.merge(cs_from_canada[["cs", "lon", "lat"]], on="cs", how="left", suffixes=("", "_ca"))
    merged["lon"] = merged["lon"].fillna(merged["lon_ca"])
    merged["lat"] = merged["lat"].fillna(merged["lat_ca"])
    merged = merged.drop(columns=["lon_ca", "lat_ca"])

    missing_set = set(merged.loc[merged["lon"].isna() | merged["lat"].isna(), "cs"].tolist())
    if missing_set:
        csv.field_size_limit(10**8)
        fallback_rows = []
        with open(cs_polygons_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                formation = str(row["Formation"]).strip()
                if formation not in missing_set:
                    continue
                geom = wkt.loads(row["Formation Polygon Geometry"])
                pt = geom.centroid
                fallback_rows.append({"cs": formation, "lon": float(pt.x), "lat": float(pt.y)})
        if fallback_rows:
            fallback_df = pd.DataFrame(fallback_rows).drop_duplicates(subset=["cs"], keep="first")
            merged = merged.merge(
                fallback_df.rename(columns={"lon": "lon_fallback", "lat": "lat_fallback"}),
                on="cs",
                how="left",
            )
            merged["lon"] = merged["lon"].fillna(merged["lon_fallback"])
            merged["lat"] = merged["lat"].fillna(merged["lat_fallback"])
            merged = merged.drop(columns=["lon_fallback", "lat_fallback"])

    if target_cs is not None:
        merged = merged[merged["cs"].isin(target_cs)].copy()

    missing = merged[merged["lon"].isna() | merged["lat"].isna()]["cs"].tolist()
    if missing:
        raise ValueError(f"Missing coordinates for cs: {missing}")

    if target_cs is not None:
        found = set(merged["cs"].tolist())
        missing_targets = [cs for cs in target_cs if cs not in found]
        if missing_targets:
            raise ValueError(f"Missing target cs entries: {missing_targets}")

    return merged


def compute_region_centroids(pca_shp: Path, targets: list[str]) -> pd.DataFrame:
    pca = gpd.read_file(pca_shp)
    if "rb" not in pca.columns:
        raise ValueError(f"Column 'rb' not found in shapefile: {pca_shp}")

    pca_sel = pca[pca["rb"].isin(targets)].copy()
    found = set(pca_sel["rb"].astype(str))
    missing = [r for r in targets if r not in found]
    if missing:
        raise ValueError(f"Missing rb polygons in shapefile: {missing}")

    pca_proj = pca_sel.to_crs(5070)
    cent_proj = pca_proj.geometry.centroid
    cent_ll = gpd.GeoSeries(cent_proj, crs=5070).to_crs(4326)

    return pd.DataFrame(
        {
            "*r": pca_sel["rb"].astype(str).values,
            "r_lon": cent_ll.x.values,
            "r_lat": cent_ll.y.values,
        }
    )


def assign_cs_rb(cs_points: pd.DataFrame, pca_shp: Path, canada_sites_csv: Path) -> pd.DataFrame:
    pca = gpd.read_file(pca_shp)
    points = gpd.GeoDataFrame(
        cs_points.copy(),
        geometry=gpd.points_from_xy(cs_points["lon"], cs_points["lat"]),
        crs=4326,
    ).to_crs(pca.crs)

    joined = gpd.sjoin(points, pca[["rb", "geometry"]], how="left", predicate="intersects")
    out = cs_points.copy()
    out["cs_rb"] = joined["rb"].values

    ca_rb = pd.read_csv(canada_sites_csv).rename(columns={"abbr": "cs"})[["cs", "rb"]]
    ca_rb["cs"] = ca_rb["cs"].astype(str).str.strip()
    out = out.merge(ca_rb.rename(columns={"rb": "ca_rb"}), on="cs", how="left")
    out["cs_rb"] = out["cs_rb"].fillna(out["ca_rb"])
    out = out.drop(columns=["ca_rb"])

    if out["cs_rb"].isna().any():
        miss = out.loc[out["cs_rb"].isna(), "cs"].tolist()
        raise ValueError(f"Failed to assign rb for cs sites: {miss}")

    out["cs_rb"] = out["cs_rb"].astype(str)
    return out


def extend_distance_file(
    pca_shp: Path,
    spurlines_csv: Path,
    cs_polygons_csv: Path,
    cs_list_csv: Path,
    canada_sites_csv: Path,
    distance_csv: Path,
) -> int:
    target_regions = [f"p{i}" for i in range(137, 157)]
    target_cs = NEW_CS_SITES
    geod = Geod(ellps="WGS84")

    cs_points = build_cs_points(
        cs_list_csv,
        spurlines_csv,
        cs_polygons_csv,
        canada_sites_csv,
        target_cs=target_cs,
    )
    cs_points = assign_cs_rb(cs_points, pca_shp, canada_sites_csv)
    r_points = compute_region_centroids(pca_shp, target_regions)

    combos = r_points.assign(_k=1).merge(cs_points.assign(_k=1), on="_k").drop(columns="_k")

    _, _, dist_m = geod.inv(
        combos["r_lon"].to_numpy(),
        combos["r_lat"].to_numpy(),
        combos["lon"].to_numpy(),
        combos["lat"].to_numpy(),
    )
    combos["miles"] = (dist_m / 1609.344).round(2)
    combos.loc[combos["*r"] == combos["cs_rb"], "miles"] = 0

    new_rows = combos[["*r", "cs", "miles"]].copy()
    existing = pd.read_csv(distance_csv)
    existing["*r"] = existing["*r"].astype(str)
    existing["cs"] = existing["cs"].astype(str)

    # Keep all existing rows unchanged; append only missing target (r, cs) pairs.
    merged = new_rows.merge(existing[["*r", "cs"]], on=["*r", "cs"], how="left", indicator=True)
    to_add = merged[merged["_merge"] == "left_only"][["*r", "cs", "miles"]]
    if to_add.empty:
        return 0

    out = pd.concat([existing, to_add], ignore_index=True)
    out.to_csv(distance_csv, index=False)
    return len(to_add)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append p137-p156 to r_cs_distance_mi.csv using centroid-to-site great-circle miles."
    )
    parser.add_argument("--pca-shp", type=Path, default=DEFAULT_PCA_SHP)
    parser.add_argument("--spurlines-csv", type=Path, default=DEFAULT_SPURLINES_CSV)
    parser.add_argument("--cs-polygons-csv", type=Path, default=DEFAULT_CS_POLYGONS_CSV)
    parser.add_argument("--cs-list-csv", type=Path, default=DEFAULT_CS_LIST_CSV)
    parser.add_argument("--canada-sites-csv", type=Path, default=DEFAULT_CANADA_SITES_CSV)
    parser.add_argument("--distance-csv", type=Path, default=DEFAULT_DISTANCE_CSV)
    args = parser.parse_args()

    added = extend_distance_file(
        pca_shp=args.pca_shp,
        spurlines_csv=args.spurlines_csv,
        cs_polygons_csv=args.cs_polygons_csv,
        cs_list_csv=args.cs_list_csv,
        canada_sites_csv=args.canada_sites_csv,
        distance_csv=args.distance_csv,
    )
    print(f"Added {added} rows to {args.distance_csv}")


if __name__ == "__main__":
    main()
