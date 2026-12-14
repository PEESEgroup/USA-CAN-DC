import argparse
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString

EARTH_RADIUS_KM = 6371.0088


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    cos_lat = np.cos(lat)
    x = cos_lat * np.cos(lon)
    y = cos_lat * np.sin(lon)
    z = np.sin(lat)
    return np.column_stack((x, y, z))


def haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def pick_line_length_km(row: pd.Series, node_coord_map: dict) -> float:
    line_len = row.get("line_length_km", np.nan)
    seg_len = row.get("line_segment_length_km", np.nan)

    for candidate in (line_len, seg_len):
        if pd.notna(candidate):
            v = float(candidate)
            if v >= 0:
                return v

    u = row.get("network_node_code_starting")
    v = row.get("network_node_code_ending")
    if u in node_coord_map and v in node_coord_map:
        lat1, lon1 = node_coord_map[u]
        lat2, lon2 = node_coord_map[v]
        return float(haversine_km(lat1, lon1, lat2, lon2))

    return np.nan


def main():
    parser = argparse.ArgumentParser(description="Assign offshore POI and reinforcement POI")
    parser.add_argument("--gid", default="can_gid_cell_offshore_points.csv", help="Path to offshore gid csv")
    parser.add_argument("--nodes", default="can_transmission/nodes.csv", help="Path to nodes.csv")
    parser.add_argument("--lines", default="can_transmission/transmission_lines.csv", help="Path to transmission_lines.csv")
    parser.add_argument("--ba_geojson", default="geojson_ba/can_ba.geojson", help="Path to can_ba.geojson")
    parser.add_argument(
        "--output",
        default="output/can_gid_cell_offshore_points_with_transmission.csv",
        help="Output csv path",
    )
    args = parser.parse_args()

    gid_path = Path(args.gid)
    nodes_path = Path(args.nodes)
    lines_path = Path(args.lines)
    ba_geojson_path = Path(args.ba_geojson)
    output_path = Path(args.output)

    df_gid = pd.read_csv(gid_path)
    df_node = pd.read_csv(nodes_path)
    df_line = pd.read_csv(lines_path)
    gdf = gpd.read_file(ba_geojson_path)

    if gdf.empty:
        raise ValueError("can_ba.geojson is empty")
    if gdf.crs is None:
        raise ValueError("can_ba.geojson has no CRS")

    gdf_land = gdf.geometry.union_all() if hasattr(gdf.geometry, "union_all") else gdf.geometry.unary_union

    # Normalize key columns
    df_gid["trans_gid"] = df_gid["trans_gid"].astype("object")
    df_gid["dist_export_km|meshed"] = pd.to_numeric(df_gid["dist_export_km|meshed"], errors="coerce").astype(float)
    df_node["node_code"] = df_node["node_code"].astype(str)
    df_line["network_node_code_starting"] = df_line["network_node_code_starting"].astype(str)
    df_line["network_node_code_ending"] = df_line["network_node_code_ending"].astype(str)

    # Keep only valid node coordinates for nearest-node matching
    df_node["latitude"] = pd.to_numeric(df_node["latitude"], errors="coerce")
    df_node["longitude"] = pd.to_numeric(df_node["longitude"], errors="coerce")
    node_valid = df_node.dropna(subset=["latitude", "longitude", "node_code"]).copy()

    if node_valid.empty:
        raise ValueError("No valid nodes with latitude/longitude found in nodes.csv")

    # Prepare gid coordinates
    df_gid["latitude"] = pd.to_numeric(df_gid["latitude"], errors="coerce")
    df_gid["longitude"] = pd.to_numeric(df_gid["longitude"], errors="coerce")
    gid_valid_mask = df_gid["latitude"].notna() & df_gid["longitude"].notna()

    node_coord_map = {
        row.node_code: (float(row.latitude), float(row.longitude))
        for row in node_valid.itertuples(index=False)
    }

    # Build graph G: nodes=node_code, edges=transmission lines, weight=line_length_km
    df_line["voltage"] = pd.to_numeric(df_line["voltage"], errors="coerce")
    G = nx.Graph()

    for row in df_line.itertuples(index=False):
        u = row.network_node_code_starting
        v = row.network_node_code_ending

        if pd.isna(u) or pd.isna(v) or u == "nan" or v == "nan":
            continue

        weight = pick_line_length_km(pd.Series(row._asdict()), node_coord_map)
        if pd.isna(weight):
            continue

        voltage = row.voltage if pd.notna(row.voltage) else np.nan

        if G.has_edge(u, v):
            if weight < G[u][v]["weight"]:
                G[u][v]["weight"] = float(weight)
            old_voltage = G[u][v].get("voltage", np.nan)
            if pd.isna(old_voltage) or (pd.notna(voltage) and voltage > old_voltage):
                G[u][v]["voltage"] = float(voltage)
        else:
            G.add_edge(u, v, weight=float(weight), voltage=float(voltage) if pd.notna(voltage) else np.nan)

    hv_mask = df_line["voltage"] >= 200
    hv_nodes = set(df_line.loc[hv_mask, "network_node_code_starting"].astype(str))
    hv_nodes.update(df_line.loc[hv_mask, "network_node_code_ending"].astype(str))
    hv_nodes = {n for n in hv_nodes if n in G}

    dist_to_hv = {}
    path_from_hv = {}
    if hv_nodes:
        dist_to_hv, path_from_hv = nx.multi_source_dijkstra(G, sources=list(hv_nodes), weight="weight")

    # Nearest node by geodesic-friendly KD-tree on sphere unit vectors
    node_xyz = latlon_to_unit_xyz(node_valid["latitude"].to_numpy(), node_valid["longitude"].to_numpy())
    gid_xyz = latlon_to_unit_xyz(
        df_gid.loc[gid_valid_mask, "latitude"].to_numpy(),
        df_gid.loc[gid_valid_mask, "longitude"].to_numpy(),
    )

    tree = cKDTree(node_xyz)
    _, nearest_idx = tree.query(gid_xyz, k=1)
    nearest_nodes = node_valid.iloc[nearest_idx].reset_index(drop=True)
    valid_idx = df_gid.index[gid_valid_mask].to_numpy()

    # If nearest node is in a component that cannot reach any >=200kV line,
    # replace it with the nearest node that can reach >=200kV network.
    connectable_nodes = set(dist_to_hv.keys())
    replaced_count = 0
    if len(nearest_nodes) > 0 and connectable_nodes:
        nearest_codes = nearest_nodes["node_code"].astype(str).to_numpy()
        bad_mask = ~np.isin(nearest_codes, list(connectable_nodes))

        if bad_mask.any():
            node_connectable = node_valid[node_valid["node_code"].isin(connectable_nodes)].reset_index(drop=True)
            conn_xyz = latlon_to_unit_xyz(
                node_connectable["latitude"].to_numpy(),
                node_connectable["longitude"].to_numpy(),
            )
            conn_tree = cKDTree(conn_xyz)

            bad_gid_idx = valid_idx[bad_mask]
            bad_gid_xyz = latlon_to_unit_xyz(
                df_gid.loc[bad_gid_idx, "latitude"].to_numpy(),
                df_gid.loc[bad_gid_idx, "longitude"].to_numpy(),
            )
            _, conn_idx = conn_tree.query(bad_gid_xyz, k=1)
            replacement_nodes = node_connectable.iloc[conn_idx].reset_index(drop=True)

            nearest_nodes.loc[bad_mask, "node_code"] = replacement_nodes["node_code"].to_numpy()
            nearest_nodes.loc[bad_mask, "latitude"] = replacement_nodes["latitude"].to_numpy()
            nearest_nodes.loc[bad_mask, "longitude"] = replacement_nodes["longitude"].to_numpy()
            replaced_count = int(bad_mask.sum())

    # Fill nearest-node outputs
    df_gid.loc[gid_valid_mask, "trans_gid"] = nearest_nodes["node_code"].to_numpy()
    df_gid.loc[gid_valid_mask, "latitude_poi"] = nearest_nodes["latitude"].to_numpy()
    df_gid.loc[gid_valid_mask, "longitude_poi"] = nearest_nodes["longitude"].to_numpy()

    # Split straight connection distance into on-land (spur) and off-land (export meshed)
    transformer = Transformer.from_crs("EPSG:4326", gdf.crs, always_xy=True)
    gx, gy = transformer.transform(
        df_gid.loc[gid_valid_mask, "longitude"].to_numpy(),
        df_gid.loc[gid_valid_mask, "latitude"].to_numpy(),
    )
    nxp, nyp = transformer.transform(nearest_nodes["longitude"].to_numpy(), nearest_nodes["latitude"].to_numpy())

    dist_spur_km = np.full(len(nearest_nodes), np.nan, dtype=float)
    dist_export_km_meshed = np.full(len(nearest_nodes), np.nan, dtype=float)

    for i in range(len(nearest_nodes)):
        line = LineString([(gx[i], gy[i]), (nxp[i], nyp[i])])
        total_m = float(line.length)
        in_land_m = float(line.intersection(gdf_land).length)
        if in_land_m < 0:
            in_land_m = 0.0
        if in_land_m > total_m:
            in_land_m = total_m
        out_land_m = total_m - in_land_m

        dist_spur_km[i] = in_land_m / 1000.0
        dist_export_km_meshed[i] = out_land_m / 1000.0

    df_gid.loc[gid_valid_mask, "dist_spur_km"] = dist_spur_km
    df_gid.loc[gid_valid_mask, "dist_export_km|meshed"] = dist_export_km_meshed

    # Cache reinforcement result for each nearest node code
    reinforcement_cache = {}

    def get_reinforcement(node_code: str):
        if node_code in reinforcement_cache:
            return reinforcement_cache[node_code]

        if node_code in hv_nodes:
            lat_lon = node_coord_map.get(node_code, (np.nan, np.nan))
            result = (lat_lon[0], lat_lon[1], 0.0)
            reinforcement_cache[node_code] = result
            return result

        if node_code in dist_to_hv and node_code in path_from_hv and path_from_hv[node_code]:
            new_node = path_from_hv[node_code][0]
            lat_lon = node_coord_map.get(new_node, (np.nan, np.nan))
            result = (lat_lon[0], lat_lon[1], float(dist_to_hv[node_code]))
            reinforcement_cache[node_code] = result
            return result

        result = (np.nan, np.nan, np.nan)
        reinforcement_cache[node_code] = result
        return result

    if gid_valid_mask.any():
        nearest_codes = df_gid.loc[gid_valid_mask, "trans_gid"].astype(str).to_numpy()
        reinforcement_vals = np.array([get_reinforcement(code) for code in nearest_codes], dtype=float)

        df_gid.loc[gid_valid_mask, "latitude_reinforcement_poi"] = reinforcement_vals[:, 0]
        df_gid.loc[gid_valid_mask, "longitude_reinforcement_poi"] = reinforcement_vals[:, 1]
        df_gid.loc[gid_valid_mask, "dist_reinforcement_km"] = reinforcement_vals[:, 2]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_gid.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows in df_gid: {len(df_gid)}")
    print(f"Graph nodes/edges: {G.number_of_nodes()}/{G.number_of_edges()}")
    print(f"HV nodes (voltage>=200): {len(hv_nodes)}")
    print(f"Replaced nearest nodes (disconnected components): {replaced_count}")


if __name__ == "__main__":
    main()
