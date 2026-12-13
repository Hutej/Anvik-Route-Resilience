"""download_osm.py

WHAT IT DOES
    Downloads two small OpenStreetMap "drive" road networks (1.5 km radius around the
    centre of Mumbai and Pune) with osmnx and saves each as GraphML (graph), GeoPackage
    (nodes/edges layers). Responses are cached under data/raw/osm/cache.
    (Header comment added later; the code itself is unchanged.)

WHY IT IS NEEDED
    These are development fixtures for the graph-theoretic route-resilience part of ANVIK
    (connectivity, shortest paths, edge removal). They are CURRENT-date OSM data, so they
    are NOT valid historical ground-truth labels for SpaceNet imagery.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/download_osm.py        # needs internet; do not re-run needlessly

OUTPUT (data/raw/osm/)
    mumbai_demo.graphml / .gpkg, pune_demo.graphml / .gpkg, cache/*.json
    (the two .png files in that folder were produced separately).
"""
from pathlib import Path

import osmnx as ox

OUTPUT_DIR = Path("data/raw/osm")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ox.settings.use_cache = True
ox.settings.cache_folder = str(OUTPUT_DIR / "cache")
ox.settings.log_console = True
ox.settings.requests_timeout = 180

LOCATIONS = {
    "mumbai_demo": (19.0760, 72.8777),
    "pune_demo": (18.5204, 73.8567),
}

for name, center in LOCATIONS.items():
    print(f"\nDownloading {name}...")

    graph = ox.graph_from_point(
        center_point=center,
        dist=1500,
        network_type="drive",
        simplify=True,
        retain_all=True,
    )

    ox.io.save_graphml(
        graph,
        filepath=OUTPUT_DIR / f"{name}.graphml",
    )

    ox.io.save_graph_geopackage(
        graph,
        filepath=OUTPUT_DIR / f"{name}.gpkg",
        directed=True,
    )

    ox.plot_graph(
        graph,
        node_size=2,
        edge_linewidth=0.8,
        show=False,
        save=True,
        filepath=OUTPUT_DIR / f"{name}.png",
        close=True,
    )

    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")
    print(f"Saved: {name}")
