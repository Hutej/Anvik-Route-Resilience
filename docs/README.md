# ANVIK

**Occlusion-Robust Road Extraction and Graph-Theoretic Route Resilience Analysis for Indian Urban Networks**

ANVIK is a BE Computer Engineering final-year project inspired by ISRO's Bharatiya Antariksh Hackathon 2026, Problem Statement 4 (Route Resilience). It is a research-oriented implementation, not a time-limited hackathon prototype.

## Problem and objectives

Roads in satellite imagery may be obscured by vegetation, shadows and urban clutter. Even accurate pixel segmentation can produce disconnected roads that are unsuitable for routing. ANVIK investigates whether occlusion-aware segmentation and conservative graph repair improve road connectivity, routing accuracy and infrastructure resilience assessment.

1. Extract visible and plausibly occluded roads from satellite imagery.
2. Convert road masks into georeferenced, weighted road graphs.
3. Repair plausible gaps while preserving valid cycles and rejecting unsupported links.
4. Identify critical roads and intersections using graph algorithms.
5. Simulate node and edge failures, calculate alternate routes and quantify network resilience.
6. Present results in an interactive geospatial dashboard.

## Proposed architecture

```mermaid
flowchart TD
    A[Satellite imagery] --> B[Geospatial preprocessing]
    B --> C[Road segmentation]
    C --> D[Probability maps and masks]
    D --> E[Skeletonization and graph construction]
    E --> F[Conservative topological healing]
    F --> G[Criticality, routing and resilience]
    G --> H[Interactive dashboard]
    I[SpaceNet reference vectors] --> J[Independent evaluation]
    F --> J
    G --> J
    K[OSMnx development fixtures] --> G
```

- **SEE:** geospatial preprocessing, baseline U-Net with a pretrained ResNet encoder, candidate SegFormer model, occlusion augmentation and connectivity-aware evaluation.
- **THINK:** skeletonization, vectorization, weighted graph construction, geometrically constrained gap repair, centrality, bridges, articulation points and shortest paths.
- **ACT:** simulated infrastructure closures, alternate routing, resilience metrics and interactive maps.

These are planned components, not completed implementations. The system will initially target distance-based routing; imagery alone does not establish road direction, legal access, speed limits or grade-separated connectivity. Inferred roads must be distinguishable from observed predictions.

## Current status — 2026-12-13

Phases 0–3 (project definition, dataset selection, acquisition/organization and exploration) are complete according to the Kiro CLI implementation reports. Phase 4 preprocessing is not yet implemented. Nine inspection tests were reported passing. Dataset anomalies and pending preprocessing decisions remain open.

| Dataset | Acquired data | Intended role |
|---|---|---|
| SpaceNet 5 Mumbai | 1,016 matched RGB/GeoJSON pairs | Primary segmentation and graph evaluation |
| SpaceNet 3 sample | 40 chips, 160 TIFFs; 38 valid GeoJSONs | Format/development fixtures |
| DeepGlobe Roads | 6,226 labeled pairs; 2,344 unlabeled images | Secondary segmentation data |
| OpenStreetMap | Mumbai and Pune demo graphs | Graph algorithm development only |

See [dataset documentation](docs/datasets.md) for provenance, download commands, inspection results and caveats. See [development record](docs/development.md) for implementation files, tests, research decisions and roadmap.

## Repository layout

```text
anvik/
├── data/
│   ├── archives/                   # original compressed downloads
│   ├── raw/                        # immutable source data
│   ├── processed/                  # future derived data (currently empty)
│   └── manifests/                  # acquisition and inspection records
├── scripts/
│   ├── build_manifest.py
│   └── inspection/
├── outputs/inspection/             # generated diagnostic figures
├── tests/test_inspection.py
├── docs/
└── README.md
```

The layout describes the reported repository plus these documentation files. Local data, archives, virtual environments, caches and generated figures should not be committed; useful manifests may be tracked after review.

## Reproduce current inspection

Run from the repository root. Use the existing Python environment (`venv/` was reported by Kiro; adapt if yours is named `.venv/`). The acquisition/inspection stack uses Python, Rasterio, geospatial libraries and OSMnx/NetworkX. Consult the actual installed environment and scripts for dependencies; a complete pinned dependency specification has not been verified.

```bash
cd ~/Projects/anvik
source venv/bin/activate
python scripts/build_manifest.py
python scripts/inspection/sn5_stats.py
python scripts/inspection/sn5_viz.py
python scripts/inspection/sn3_stats.py
python scripts/inspection/deepglobe_stats.py
python scripts/inspection/osm_stats.py
python scripts/inspection/split_feasibility.py
python -m pytest tests/test_inspection.py -q
```

The inspection scripts were reported to read raw data and write only derived JSON, CSV and PNG artifacts. Inspect their actual CLI requirements before running if the repository has changed.

## Research reference

- ISRO Bharatiya Antariksh Hackathon 2026: https://hack2skill.com/event/bah2026/
- Supplied problem statement: `isro-problem-statement.txt` (Problem Statement 4; original source supplied in the project discussion, not confirmed to be tracked in the repository).

ANVIK is an academic prototype, not an operational navigation or emergency-response system. No trained model or validated resilience prediction has been produced yet.
