#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import heapq
import math
from pathlib import Path

import pandas as pd


def build_new_regions(start: int = 137, end: int = 156) -> list[str]:
    return [f"p{i}" for i in range(start, end + 1)]


def parse_connect_file(connect_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(connect_csv)
    required = {"r", "rr", "length"}
    if not required.issubset(df.columns):
        raise KeyError(f"{connect_csv} must include columns: r, rr, length")
    df = df[["r", "rr", "length"]].copy()
    df["length"] = pd.to_numeric(df["length"], errors="coerce")
    df = df.dropna(subset=["r", "rr", "length"])
    return df


def build_graph_from_matrix(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    nodes = df.index.tolist()
    graph: dict[str, dict[str, float]] = {n: {} for n in nodes}
    for r in nodes:
        row = df.loc[r]
        for rr, dist in row.items():
            if r == rr or pd.isna(dist):
                continue
            val = float(dist)
            if val <= 0:
                continue
            old = graph[r].get(rr)
            if old is None or val < old:
                graph[r][rr] = val
    return graph


def add_undirected_edge(graph: dict[str, dict[str, float]], a: str, b: str, w: float) -> None:
    graph.setdefault(a, {})
    graph.setdefault(b, {})
    cur = graph[a].get(b)
    if cur is None or w < cur:
        graph[a][b] = w
    cur = graph[b].get(a)
    if cur is None or w < cur:
        graph[b][a] = w


def dijkstra(graph: dict[str, dict[str, float]], source: str) -> dict[str, float]:
    dist: dict[str, float] = {source: 0.0}
    pq: list[tuple[float, str]] = [(0.0, source)]

    while pq:
        cur_dist, u = heapq.heappop(pq)
        if cur_dist > dist.get(u, math.inf):
            continue
        for v, w in graph.get(u, {}).items():
            nd = cur_dist + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def supplement_distance_matrix(
    raw_csv: Path,
    connect_csv: Path,
    out_csv: Path,
    new_regions: list[str],
) -> None:
    raw_df = pd.read_csv(raw_csv, index_col=0)
    raw_df.index = raw_df.index.astype(str)
    raw_df.columns = raw_df.columns.astype(str)

    base_regions = raw_df.index.tolist()
    all_regions = base_regions + [r for r in new_regions if r not in base_regions]

    matrix = pd.DataFrame(index=all_regions, columns=all_regions, dtype=float)
    matrix.loc[base_regions, base_regions] = raw_df.values
    for r in all_regions:
        matrix.loc[r, r] = 0.0

    connect_df = parse_connect_file(connect_csv)
    graph = build_graph_from_matrix(matrix)

    direct_pairs: set[tuple[str, str]] = set()
    for row in connect_df.itertuples(index=False):
        r = str(row.r)
        rr = str(row.rr)
        length = float(row.length)
        if r not in all_regions or rr not in all_regions:
            continue
        matrix.loc[r, rr] = length
        matrix.loc[rr, r] = length
        add_undirected_edge(graph, r, rr, length)
        direct_pairs.add((r, rr))
        direct_pairs.add((rr, r))

    # Fill missing distances for pairs involving at least one new region.
    unresolved = []
    for src in new_regions:
        if src not in all_regions:
            continue
        shortest = dijkstra(graph, src)
        for dst in all_regions:
            if src == dst:
                continue
            if (src, dst) in direct_pairs:
                continue
            if pd.notna(matrix.loc[src, dst]):
                continue
            val = shortest.get(dst)
            if val is None:
                unresolved.append((src, dst))
                continue
            matrix.loc[src, dst] = val
            matrix.loc[dst, src] = val

    matrix.index.name = "r"
    matrix.to_csv(out_csv)

    print(f"Input matrix: {raw_csv}")
    print(f"Connect data: {connect_csv}")
    print(f"Output matrix: {out_csv}")
    print(f"Base regions: {len(base_regions)}")
    print(f"Added new regions: {len([r for r in new_regions if r in all_regions])}")
    print(f"Output shape: {matrix.shape}")
    print(f"Direct pairs from ba_connect.csv: {len(direct_pairs) // 2}")
    print(f"Unresolved pairs (no path): {len(unresolved)}")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Supplement transmission_distance_ba_raw.csv with p137-p156 using ba_connect.csv. "
            "Direct pairs use ba_connect lengths; missing pairs use shortest-path distances."
        )
    )
    parser.add_argument(
        "--raw-csv",
        default=str(script_dir / "transmission_distance_ba_raw.csv"),
        help="Path to base distance matrix CSV.",
    )
    parser.add_argument(
        "--connect-csv",
        default=str(script_dir / "ba_connect.csv"),
        help="Path to new BA connection file (r, rr, length).",
    )
    parser.add_argument(
        "--out-csv",
        default=str(script_dir / "transmission_distance_ba_supplement.csv"),
        help="Output supplemented matrix CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_csv = Path(args.raw_csv)
    connect_csv = Path(args.connect_csv)
    out_csv = Path(args.out_csv)

    if not raw_csv.exists():
        raise FileNotFoundError(f"Base matrix CSV not found: {raw_csv}")
    if not connect_csv.exists():
        raise FileNotFoundError(f"Connect CSV not found: {connect_csv}")

    supplement_distance_matrix(
        raw_csv=raw_csv,
        connect_csv=connect_csv,
        out_csv=out_csv,
        new_regions=build_new_regions(137, 156),
    )


if __name__ == "__main__":
    main()
