from pathlib import Path
import json
import random

import folium
import geopandas as gpd

LARGE_FILE_MB = 25
SIMPLIFY_TOLERANCE_DEG = 0.001
DEFAULT_VISIBLE_LAYERS = 5


def locate_geojson_dir(root: Path) -> Path:
    candidates = [root / "genjson", root / "geojson"]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("未找到 genjson 或 geojson 目录")


def random_color(seed_text: str) -> str:
    rng = random.Random(seed_text)
    return "#{:02x}{:02x}{:02x}".format(
        rng.randint(40, 220), rng.randint(40, 220), rng.randint(40, 220)
    )


def preprocess_gdf(gdf: gpd.GeoDataFrame, file_size_mb: float) -> gpd.GeoDataFrame:
    gdf = gdf[gdf.geometry.notna()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf[["geometry"]].copy()
    if gdf.empty:
        return gdf

    # Large layers are simplified more aggressively to keep HTML responsive.
    tolerance = SIMPLIFY_TOLERANCE_DEG * (3 if file_size_mb >= LARGE_FILE_MB else 1)
    geom_types = set(gdf.geom_type.unique())
    is_point_only = geom_types.issubset({"Point", "MultiPoint"})

    if not is_point_only:
        gdf["geometry"] = gdf.geometry.simplify(tolerance, preserve_topology=True)
        gdf = gdf[gdf.geometry.notna()].copy()
        gdf = gdf[~gdf.geometry.is_empty].copy()

    return gdf


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    geojson_dir = locate_geojson_dir(project_root)
    out_html = Path(__file__).resolve().with_name("geojson_layers_map.html")

    geojson_files = sorted(geojson_dir.rglob("*.geojson"))
    if not geojson_files:
        raise FileNotFoundError(f"{geojson_dir} 中没有 .geojson 文件")

    m = folium.Map(location=[56.0, -96.0], zoom_start=4, tiles="CartoDB positron")

    visible_count = 0
    loaded_layers = 0

    for geojson_path in geojson_files:
        layer_name = str(geojson_path.relative_to(geojson_dir)).replace("\\", "/")
        color = random_color(layer_name)
        file_size_mb = geojson_path.stat().st_size / (1024 * 1024)

        # Keep very large layers present but off by default.
        show_layer = visible_count < DEFAULT_VISIBLE_LAYERS and file_size_mb < LARGE_FILE_MB
        visible_count += 1

        try:
            gdf = gpd.read_file(geojson_path)
            # Folium/Leaflet expects lon/lat (EPSG:4326) coordinates.
            if gdf.crs is not None and gdf.crs.to_string().upper() != "EPSG:4326":
                gdf = gdf.to_crs(epsg=4326)
            gdf = preprocess_gdf(gdf, file_size_mb)
            if gdf.empty:
                print(f"[SKIP] {layer_name}: empty")
                continue
            data_obj = gdf.__geo_interface__
            feature_count = len(gdf)
            loader = "geopandas"
        except Exception:
            # Fallback for GeoJSON that OGR cannot parse reliably.
            with geojson_path.open("r", encoding="utf-8") as f:
                data_obj = json.load(f)
            feature_count = len(data_obj.get("features", []))
            loader = "json-fallback"
            show_layer = False

        folium.GeoJson(
            data=data_obj,
            name=layer_name,
            show=show_layer,
            style_function=lambda _feature, c=color: {
                "color": c,
                "weight": 1.2,
                "fillColor": c,
                "fillOpacity": 0.15,
            },
            highlight_function=lambda _feature: {
                "weight": 2.2,
                "fillOpacity": 0.28,
            },
        ).add_to(m)

        loaded_layers += 1
        print(
            f"[OK] {layer_name}: {feature_count} features, size={file_size_mb:.1f}MB, "
            f"show={show_layer}, loader={loader}"
        )

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_html))

    print(f"Generated: {out_html}")
    print(f"GeoJSON directory: {geojson_dir}")
    print(f"Loaded layer count: {loaded_layers}")


if __name__ == "__main__":
    main()
