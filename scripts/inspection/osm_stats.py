"""osm_stats.py

WHAT IT DOES
    Loads the existing Mumbai and Pune GraphML fixtures with osmnx and reports: graph class
    (MultiDiGraph), CRS, node/edge columns, missing-attribute counts, highway and oneway
    distributions, parallel edges, self-loops, whether edge geometry is stored, edge length
    in metres (and checks the stored `length` against the geodesic geometry length),
    weak/strong connected components and largest sizes, degree histogram, total length.
    Also tests geographic overlap with SpaceNet 5 tile footprints and compares OSM length
    per overlapping tile with the SpaceNet 5 label length.

WHY IT IS NEEDED
    Shows the graph fixtures are usable for resilience analysis and that they are current-
    date OSM data, not historical labels for the SpaceNet imagery.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/sn5_stats.py   # first, creates sn5_tiles.csv
    venv/bin/python scripts/inspection/osm_stats.py   # seconds

OUTPUT
    data/manifests/inspection/osm_summary.json
    Key results: Mumbai 960 nodes/2030 edges/162.6 km, largest strong component 877 nodes;
    Pune 1653/3836/259.7 km, largest strong 1588; lengths are metres; Pune does not overlap
    SpaceNet 5; Mumbai overlaps only a thin strip (9 tiles, ~10.9 km of OSM edges).
"""
from collections import Counter

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from shapely.geometry import LineString, box
from shapely.ops import unary_union, transform as shp_t

from common import OUT_JSON, RAW, dump_json, to_metric

q = lambda s: {k: float(v) for k, v in pd.Series(s).describe(percentiles=[.05, .5, .95]).items()}


def main():
    tiles = pd.read_csv(OUT_JSON / "sn5_tiles.csv")
    boxes = [box(r.left, r.bottom, r.right, r.top) for r in tiles.itertuples()]
    out = {}
    for f in sorted((RAW / "osm").glob("*.graphml")):
        G = ox.load_graphml(f)
        nodes, edges = ox.graph_to_gdfs(G)
        o = dict(graph_class=type(G).__name__, directed=G.is_directed(), multigraph=G.is_multigraph(),
                 graph_attrs={k: str(v) for k, v in G.graph.items()}, n_nodes=len(G), n_edges=G.number_of_edges(),
                 node_columns=list(nodes.columns), edge_columns=list(edges.columns),
                 node_crs=str(nodes.crs), bounds_lonlat=[float(x) for x in nodes.total_bounds])
        o["edge_attr_missing_counts"] = {c: int(edges[c].isna().sum()) for c in edges.columns}
        o["highway"] = edges.highway.astype(str).value_counts().to_dict()
        o["oneway"] = edges.oneway.astype(str).value_counts().to_dict()
        o["reversed"] = edges.reversed.astype(str).value_counts().to_dict() if "reversed" in edges else None
        o["edges_with_geometry_attr_in_file"] = int(sum("geometry" in d for _, _, d in G.edges(data=True)))
        o["parallel_edges_key_gt0"] = int(sum(1 for _, _, k in G.edges(keys=True) if k > 0))
        o["self_loops"] = int(nx.number_of_selfloops(G))
        o["length_attr_type"] = str(type(next(iter(G.edges(data=True)))[2].get("length")).__name__)
        o["edge_length_m"] = q(edges["length"])
        # unit check: stored 'length' vs geodesic length of the geometry
        _, fwd, _ = to_metric(*nodes.geometry.iloc[0].coords[0])
        geo = np.array([shp_t(fwd.transform, g).length for g in edges.geometry])
        o["length_attr_vs_geometry_ratio"] = q(edges["length"].values / geo)
        o["weak_components"] = nx.number_weakly_connected_components(G)
        o["strong_components"] = nx.number_strongly_connected_components(G)
        wc = sorted((len(c) for c in nx.weakly_connected_components(G)), reverse=True)
        sc = sorted((len(c) for c in nx.strongly_connected_components(G)), reverse=True)
        o["largest_weak"] = wc[:5]; o["largest_strong"] = sc[:5]
        o["largest_strong_frac_nodes"] = sc[0] / len(G)
        o["degree_hist_undirected"] = dict(sorted(Counter(dict(nx.Graph(G).degree()).values()).items()))
        o["total_length_km"] = float(edges["length"].sum() / 1000)
        # overlap with SN5
        gb = box(*nodes.total_bounds)
        hits = [i for i, b in enumerate(boxes) if b.intersects(gb)]
        e_ll = edges.geometry
        inside_len = 0.0
        per_tile = []
        for i in hits:
            clip = e_ll.intersection(boxes[i])
            L = float(sum(shp_t(fwd.transform, g).length for g in clip if not g.is_empty))
            inside_len += L
            r = tiles.iloc[i]
            per_tile.append(dict(chip=int(r.chip), osm_len_m=L, sn5_len_m=float(r.road_len_m)))
        o["sn5_overlap"] = dict(graph_bbox_overlaps_sn5_extent=bool(gb.intersects(box(*tiles[["left", "bottom"]].min(), *tiles[["right", "top"]].max()))),
                                n_sn5_tiles_intersecting_bbox=len(hits), osm_len_inside_sn5_tiles_m=inside_len,
                                osm_len_inside_frac=inside_len / float(edges["length"].sum()),
                                per_tile=per_tile)
        if per_tile:
            p = pd.DataFrame(per_tile)
            o["sn5_overlap"]["sn5_over_osm_length_ratio_overall"] = float(p.sn5_len_m.sum() / max(p.osm_len_m.sum(), 1e-9))
        out[f.name] = o
    dump_json(out, "osm_summary.json")
    print("done")


if __name__ == "__main__":
    main()
