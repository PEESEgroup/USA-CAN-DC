from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd


AREA_CRS = "EPSG:6933"


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_region_shapes(repo_root: Path) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    shapefile = repo_root / "inputs" / "shapefiles" / "US_CAN_MEX_PCA" / "US_CAN_MEX_PCA.shp"
    hierarchy = repo_root / "inputs" / "hierarchy_usacan.csv"

    shapes = gpd.read_file(shapefile)[["rb", "geometry"]]
    mapping = pd.read_csv(hierarchy, usecols=["ba", "country", "usda_region"]).dropna()
    mapping = mapping[mapping["country"].isin(["USA", "CAN"])].drop_duplicates()

    merged = shapes.merge(mapping, left_on="rb", right_on="ba", how="inner")
    if merged.empty:
        raise RuntimeError("No matching rb/ba records were found between shapefile and hierarchy.")

    merged = gpd.GeoDataFrame(merged, geometry="geometry", crs=shapes.crs).to_crs(AREA_CRS)
    merged["area_km2"] = merged.geometry.area / 1_000_000.0

    usda_area = (
        merged.groupby(["country", "usda_region"], as_index=False)["area_km2"]
        .sum()
        .sort_values(["country", "usda_region"])
    )
    return merged, usda_area


def build_canada_to_us_weights(
    merged: gpd.GeoDataFrame,
    usda_area: pd.DataFrame,
) -> pd.DataFrame:
    regions = merged[["country", "usda_region", "geometry"]].dissolve(
        by=["country", "usda_region"], as_index=False
    )
    usa = regions[regions["country"] == "USA"].copy()
    can = regions[regions["country"] == "CAN"].copy()

    us_area = usda_area[usda_area["country"] == "USA"][["usda_region", "area_km2"]].set_index("usda_region")
    can_area = usda_area[usda_area["country"] == "CAN"][["usda_region", "area_km2"]].set_index("usda_region")

    rows: list[dict[str, object]] = []
    for can_region in can.itertuples(index=False):
        touches = usa[usa.geometry.touches(can_region.geometry)]
        neighbors = touches if not touches.empty else usa[usa.geometry.intersects(can_region.geometry)]

        # Maritime regions can be non-contiguous in this shapefile; use nearest USA region as fallback.
        if neighbors.empty:
            nearest_idx = usa.geometry.distance(can_region.geometry).idxmin()
            neighbors = usa.loc[[nearest_idx]]

        neigh_names = neighbors["usda_region"].tolist()
        neigh_areas = us_area.loc[neigh_names, "area_km2"].astype(float)
        total_area = neigh_areas.sum()
        if total_area <= 0:
            raise RuntimeError(f"Adjacent USA area is zero for CAN region: {can_region.usda_region}")

        for us_region, area in neigh_areas.items():
            rows.append(
                {
                    "can_usda_region": can_region.usda_region,
                    "usa_usda_region": us_region,
                    "usa_area_km2": float(area),
                    "adj_usa_area_share": float(area / total_area),
                    "can_area_km2": float(can_area.loc[can_region.usda_region, "area_km2"]),
                }
            )

    return pd.DataFrame(rows).sort_values(["can_usda_region", "usa_usda_region"])


def fill_canadian_cap(repo_root: Path, weights: pd.DataFrame) -> pd.DataFrame:
    bio_path = repo_root / "script" / "bio_supplycurve" / "bio_supplycurve.csv"
    hierarchy_path = repo_root / "inputs" / "hierarchy_usacan.csv"

    bio = pd.read_csv(bio_path)
    hierarchy = pd.read_csv(hierarchy_path, usecols=["country", "usda_region"]).dropna()
    can_regions = sorted(hierarchy.loc[hierarchy["country"] == "CAN", "usda_region"].unique().tolist())

    usa_caps = bio[["usda_region", "bioclass", "price", "cap"]].rename(
        columns={"usda_region": "usa_usda_region"}
    )

    can_caps = (
        weights.merge(usa_caps, on="usa_usda_region", how="left")
        .assign(
            cap_density_us=lambda x: x["cap"] / x["usa_area_km2"],
            weighted_density=lambda x: x["cap_density_us"] * x["adj_usa_area_share"],
        )
        .groupby(["can_usda_region", "bioclass", "price", "can_area_km2"], as_index=False)["weighted_density"]
        .sum(min_count=1)
        .assign(cap_filled=lambda x: x["weighted_density"] * x["can_area_km2"])
        .rename(columns={"can_usda_region": "usda_region"})
        [["usda_region", "bioclass", "price", "cap_filled"]]
    )

    out = bio.merge(can_caps, on=["usda_region", "bioclass", "price"], how="left")
    can_mask = out["usda_region"].isin(can_regions)
    out.loc[can_mask, "cap"] = out.loc[can_mask, "cap_filled"]
    out = out.drop(columns=["cap_filled"])
    out.to_csv(bio_path, index=False)
    return out


def main() -> None:
    repo_root = get_repo_root()

    merged, usda_area = load_region_shapes(repo_root)
    weights = build_canada_to_us_weights(merged, usda_area)
    filled = fill_canadian_cap(repo_root, weights)

    area_out = repo_root / "script" / "bio_supplycurve" / "usda_region_area_km2.csv"
    weights_out = repo_root / "script" / "bio_supplycurve" / "canada_usda_region_weights.csv"

    usda_area.to_csv(area_out, index=False)
    weights.to_csv(weights_out, index=False)

    can_na = int(filled.loc[filled["usda_region"].isin(weights["can_usda_region"]), "cap"].isna().sum())
    print(f"Wrote: {area_out}")
    print(f"Wrote: {weights_out}")
    print("Updated: script/bio_supplycurve/bio_supplycurve.csv")
    print(f"Remaining NA cap rows in CAN regions: {can_na}")


if __name__ == "__main__":
    main()
