from pathlib import Path

import geopandas as gpd
import pandas as pd


def assign_population_to_cd(
    census_geo: gpd.GeoDataFrame, grid_df: pd.DataFrame
) -> pd.Series:
    """Assign population from grid points to census CDUID."""
    pop_df = grid_df.loc[grid_df["population"] > 0, ["longitude", "latitude", "population"]].copy()
    points = gpd.GeoDataFrame(
        pop_df,
        geometry=gpd.points_from_xy(pop_df["longitude"], pop_df["latitude"]),
        crs="EPSG:4326",
    )

    inside = gpd.sjoin(
        points,
        census_geo[["CDUID", "geometry"]],
        how="left",
        predicate="within",
    )

    unmatched = inside["CDUID"].isna()
    if unmatched.any():
        unmatched_points = points.loc[unmatched].to_crs("EPSG:3347")
        nearest = gpd.sjoin_nearest(
            unmatched_points,
            census_geo[["CDUID", "geometry"]].to_crs("EPSG:3347"),
            how="left",
        )
        inside.loc[unmatched, "CDUID"] = nearest["CDUID"].values

    population_by_cd = inside.groupby("CDUID", dropna=False)["population"].sum()
    population_by_cd.index = population_by_cd.index.astype(str)
    return population_by_cd


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    census_csv_path = base_dir / "Canada_Census_with_ba_stx.csv"
    census_geojson_path = base_dir / "Canada_Census.geojson"
    grid_csv_path = base_dir / "grid_cell_info.csv"

    census_df = pd.read_csv(census_csv_path)
    census_df["CDUID"] = census_df["CDUID"].astype(str)

    geo_df = gpd.read_file(census_geojson_path)
    geo_df["CDUID"] = geo_df["CDUID"].astype(str)

    # Use geometry from geojson and mapping/area from the CSV as required.
    census_geo = geo_df[["CDUID", "geometry"]].merge(
        census_df[["CDUID", "st", "FIPS", "ba", "LANDAREA"]],
        on="CDUID",
        how="inner",
    )

    grid_df = pd.read_csv(grid_csv_path)
    population_by_cd = assign_population_to_cd(census_geo, grid_df)

    result = census_df.copy()
    result["population"] = result["CDUID"].map(population_by_cd).fillna(0.0)

    st_area_total = result.groupby("st")["LANDAREA"].transform("sum")
    st_pop_total = result.groupby("st")["population"].transform("sum")

    result["area_ratio"] = (result["LANDAREA"] / st_area_total).fillna(0.0)
    result["population_ratio"] = (result["population"] / st_pop_total).fillna(0.0)

    result = result.drop(columns=["population"])
    result.to_csv(census_csv_path, index=False)

    print(f"Updated: {census_csv_path}")


if __name__ == "__main__":
    main()
