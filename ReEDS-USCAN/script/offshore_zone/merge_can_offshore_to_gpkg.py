from pathlib import Path

import geopandas as gpd
import pandas as pd


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    gpkg_path = base_dir / "offshore_zones.gpkg"
    can_path = base_dir / "can_offshore.geojson"
    layer_name = "offshore_zones_20250815"

    offshore = gpd.read_file(gpkg_path, layer=layer_name)
    can_offshore = gpd.read_file(can_path)

    if "ba" not in can_offshore.columns:
        raise KeyError("can_offshore.geojson does not contain required column: ba")

    # Build centroid geometry in the target CRS to keep geometry consistent with GPKG.
    can_in_target_crs = can_offshore.to_crs(offshore.crs)
    centroid_geom = can_in_target_crs.geometry.centroid

    # Latitude/longitude are stored in WGS84.
    centroids_wgs84 = gpd.GeoSeries(centroid_geom, crs=offshore.crs).to_crs(4326)

    can_prepared = gpd.GeoDataFrame(
        {
            "zone": can_offshore["ba"].astype(str),
            "zone_old": None,
            "node_latitude": centroids_wgs84.y,
            "node_longitude": centroids_wgs84.x,
            "geometry": centroid_geom,
        },
        crs=offshore.crs,
    )

    merged = gpd.GeoDataFrame(
        offshore[["zone", "zone_old", "node_latitude", "node_longitude", "geometry"]],
        crs=offshore.crs,
    )
    merged = gpd.GeoDataFrame(
        pd.concat([merged, can_prepared], ignore_index=True),
        crs=offshore.crs,
    )

    merged.to_file(gpkg_path, layer=layer_name, driver="GPKG")
    print(f"Merged {len(can_prepared)} records into {gpkg_path} (layer: {layer_name}).")
    print(f"Total records: {len(merged)}")


if __name__ == "__main__":
    main()
