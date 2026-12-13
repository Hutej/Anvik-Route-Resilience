# Datasets: provenance, acquisition and inspection

Status: 2026-12-13, after Phase 3. Numerical findings below are from the reported local acquisition and inspection runs, not provider-wide statistics. The raw data has not been modified. See [development record](development.md) for pending decisions.

## 1. Selection and provenance

| Dataset | Source | Acquired subset | Role |
|---|---|---|---|
| SpaceNet 5 Roads | [Challenge](https://spacenet.ai/sn5-challenge/), [Mumbai](https://spacenet.ai/mumbai/), [AWS registry](https://registry.opendata.aws/spacenet/) | AOI 8 Mumbai train, PS-RGB and geojson_roads_speed only | Primary georeferenced data |
| SpaceNet 3 Roads | [Dataset](https://spacenet.ai/spacenet-roads-dataset/), AWS public S3 | Four-AOI sample archive | Development and format checks |
| DeepGlobe Roads | [Kaggle distribution](https://www.kaggle.com/datasets/balraj98/deepglobe-road-extraction-dataset) | Complete distributed train/valid/test | Secondary segmentation dataset |
| OpenStreetMap | [OSM](https://www.openstreetmap.org/), [OSMnx](https://osmnx.readthedocs.io/) | Mumbai and Pune 1.5 km drive-network demos | Independent graph development |

SpaceNet was selected because the Mumbai data combines high-resolution imagery with georeferenced road vectors. DeepGlobe supplies ready-made masks. OSMnx provides a separate graph pipeline but does not replace satellite-based extraction. OpenSatMap, full external SpaceNet AOIs, Sentinel-2, LISS-IV and Cartosat-3 were considered but have not been acquired. Medium-resolution imagery cannot be assumed to support detailed narrow-road extraction; Indian high-resolution imagery access remains an open issue.

Licensing notes: SpaceNet is distributed under CC BY-SA 4.0 (see its registry and dataset terms), OSM data under [ODbL](https://www.openstreetmap.org/copyright). Preserve attribution and applicable share-alike obligations. Verify the original DeepGlobe challenge and imagery terms before redistribution; a Kaggle download is not proof of unrestricted rights. No raw datasets are intended to be published in Git.

## 2. Acquisition procedure

These commands record the successful source locations and provide a reproducible acquisition procedure. Run from the project root, not from a dataset subdirectory. Existing verified datasets do not need to be downloaded again.

```bash
cd ~/Projects/anvik
mkdir -p data/{archives,manifests,processed}
mkdir -p data/raw/{spacenet5,spacenet3,deepglobe,osm}
aws s3 ls s3://spacenet-dataset/spacenet/SN5_roads/tarballs/ --no-sign-request --human-readable
aws s3 ls s3://spacenet-dataset/spacenet/SN3_roads/tarballs/ --no-sign-request --human-readable
```

### SpaceNet 5 Mumbai

```bash
aws s3 sync \
  s3://spacenet-dataset/spacenet/SN5_roads/train/AOI_8_Mumbai/PS-RGB/ \
  data/raw/spacenet5/AOI_8_Mumbai/PS-RGB/ --no-sign-request
aws s3 sync \
  s3://spacenet-dataset/spacenet/SN5_roads/train/AOI_8_Mumbai/geojson_roads_speed/ \
  data/raw/spacenet5/AOI_8_Mumbai/geojson_roads_speed/ --no-sign-request
```

Only these two prefixes were acquired. The complete Mumbai training archive was listed at 18.5 GiB but was not downloaded. PAN, MS and PS-MS products are not required initially. Provider documentation identifies the Mumbai acquisition date as 2018-01-06; confirm per-scene dates if needed for historical reference matching.

### SpaceNet 3 sample

```bash
aws s3 cp s3://spacenet-dataset/spacenet/SN3_roads/tarballs/SN3_roads_sample.tar.gz \
  data/archives/ --no-sign-request
mkdir -p data/raw/spacenet3/sample
gzip -t data/archives/SN3_roads_sample.tar.gz && \
  tar -xzf data/archives/SN3_roads_sample.tar.gz -C data/raw/spacenet3/sample/
```

The listing reported 728.8 MiB. The extracted archive contains `SpaceNet_Roads_Sample/` and the four AOI sample folders (Vegas, Paris, Shanghai and Khartoum). Extraction matching archive members by name and size does not establish annotation validity.

### DeepGlobe

The dataset was downloaded through Kaggle. Equivalent CLI procedure (requires Kaggle access and authentication if requested):

```bash
python -m pip install kaggle
kaggle datasets download -d balraj98/deepglobe-road-extraction-dataset -p data/archives/
unzip -t data/archives/deepglobe-road-extraction-dataset.zip && \
  unzip -n data/archives/deepglobe-road-extraction-dataset.zip -d data/raw/deepglobe/
```

### OpenStreetMap via OSMnx

Install OSMnx in the existing Python environment if needed. The original acquisition recipe used `ox.graph_from_point(center_point=..., dist=1500, network_type="drive", simplify=True, retain_all=True)` for Mumbai (19.0760, 72.8777) and Pune (18.5204, 73.8567), exporting GraphML, directed GeoPackage and PNG previews. The downloaded fixtures exist under `data/raw/osm/`. The existence of the proposed `scripts/download_osm.py` has not been confirmed. Re-running queries today would not necessarily reproduce the same OSM snapshot; retain the acquired graph and query metadata.

## 3. Local inventory and directory layout

```text
data/
├── archives/
│   ├── SN3_roads_sample.tar.gz
│   └── deepglobe-road-extraction-dataset.zip
├── manifests/
│   ├── dataset_inventory.json
│   └── inspection/
├── processed/
└── raw/
    ├── spacenet5/AOI_8_Mumbai/{PS-RGB,geojson_roads_speed}/
    ├── spacenet3/sample/SpaceNet_Roads_Sample/
    ├── deepglobe/{train,valid,test}/
    │   # metadata.csv and class_dict.csv in deepglobe root
    └── osm/                         # mumbai_demo.*, pune_demo.*, cache/
```

| Source | Local count | Reported size |
|---|---|---:|
| SpaceNet 5 Mumbai | 1,016 TIFF + 1,016 GeoJSON | 5.16 GB |
| SpaceNet 3 sample | 204 files | 1.69 GB |
| DeepGlobe | 14,798 files | 4.12 GB |
| OSM | 8 files | 8 MB |
| Original archives | 2 files | ~4.6 GB |

The two archives passed integrity checks and were retained. Phase 2 resolved misplaced nested directories by moving files without overwriting and removing only empty directories. The acquisition manifest records archive SHA-256 values, counts, sizes and validation results. Total data storage was reported at about 16 GB; free space after inspection was 23 GB (85% filesystem utilization). Sizes are rounded reported figures.

## 4. SpaceNet 5 Mumbai inspection

| Property | Observed result |
|---|---|
| Images | 1,016 matched chips, 1300 × 1300, RGB uint8 |
| Georeferencing | EPSG:4326, north-up, no rotation, nodata tag 0 |
| Measured GSD | 0.296 m/pixel x; 0.311 m/pixel y |
| Footprints | Approx. 385 × 404 m each; 158 km² total; reported 49 × 30 grid extent with 1,016 occupied cells |
| Duplicate/overlapping footprints | None reported |
| Vector features | 12,192; 12,006 LineString and 186 MultiLineString |
| Total annotated road length | 1,397.5 km |
| Empty/nonempty labels | 375 / 641 |
| Invalid or out-of-tile features | 0 reported |
| Median nonempty road density | ~14 km/km²; 95th percentile ~25 km/km² |

Properties include `OBJECTID`, `osm_id`, `highway` (six classes), `surface`, `lanes` (including fractional values), `bridge`, `inferred_speed_mph`, `inferred_speed_mps` and legacy fields. `origlen` is always 0, `partialDec` always 1 and `truncated` always 0 in this subset. Coordinates are longitude/latitude; empty files declare EPSG:4326 and nonempty files CRS84. Handle coordinate axis order explicitly and use a metric projection for lengths and buffers.

### Empty labels and nodata

375 identical empty GeoJSONs comprise the full empty-label set (36.9% of chips). Inspection classified 43 as mostly nodata, approximately 284 as low-texture water/open land, 15 as textured/near dense chips, and 33 at the labeled area edge. These are screening categories, not verified negative labels. Chip 197 shows an unlabeled causeway/bridge-like feature; chip 262 shows a jetty. Whether these structures fall inside the dataset's road labeling scope needs review. Do not treat empty files automatically as background.

The imagery is dark: mean luminance 37/255 and 69% of pixels below 40. Zero-valued edge rows/columns occur. 44 chips have over 50% reported nodata; 99 have over 1%. Chip 628 is nonempty with 86% nodata and a 19 m label. Verify validity-mask semantics; black imagery and nodata must not be conflated without checking. Contrast normalization and nodata exclusion policy remain open.

### Alignment and diagnostic rasterization

Visual overlays show generally close centerline alignment. A 30-chip shift-contrast diagnostic peaks around +2 pixels (~0.6 m), but individual peaks vary and this weak diagnostic does not justify a global shift correction.

| Total target width | Mean road coverage (30 chips) |
|---:|---:|
| 2 m | 3.6% |
| 4 m | 7.1% |
| 6 m | 10.5% |
| 8 m | 13.8% |
| 12 m | 19.6% |

Here width means total corridor width, not buffer radius; use radius = width / 2. Metric rasterization was tested on the anisotropic grid. Two metres was visually thin, while 12 m over-expanded dense areas. Some divided highways have a single centerline. Rasterized corridors are proxy road masks, not verified road-surface boundaries. No production mask width has been selected.

### Geographic split feasibility

Adjacent chip road-density correlation was reported at 0.76. A random chip split risks spatial leakage. Candidate block splits with an approximately 400 m (one-tile) buffer:

| Block size | Kept | Train / validation / test |
|---|---:|---|
| 6 × 6 | 73% | 581 / 97 / 63 |
| 8 × 8 | 78% | 615 / 78 / 98 |
| 10 × 10 | 85% | 582 / 120 / 161 |

Latitude bands showed imbalanced road density (validation 3.8 vs test 11.3 km/km²). Kiro recommended 8 × 8, but 10 × 10 retains more chips and warrants comparison for geographic diversity and class balance. No split was finalized or written. Re-evaluate candidates after quality exclusions and preserve a fixed test set before training.

## 5. SpaceNet 3 sample inspection

- Four AOIs, 10 chips each; 160 readable TIFFs across MUL (325 px, 8 bands), MUL-PanSharpen (1300 px, 8 bands), PAN (one band) and RGB-PanSharpen (three bands).
- TIFFs are uint16 (reported maximum 2047), EPSG:4326, without nodata tags. Measured high-resolution GSD was reported as 0.20–0.29 m; do not apply it to lower-resolution MUL products.
- 38 of 40 GeoJSON files are valid/readable; 839 features, 66.9 km of annotated roads. `summaryData` pixel-length comparison gave ratio 1.0000 for the reported valid comparison, despite differing feature/row counts.
- Shanghai `img1227` and `img1890` have zero-byte GeoJSON files; corresponding summary rows exist. Exclude these broken labels from supervised use; they are not valid negatives.
- Product types, bit depth, resolution and annotation schema differ from SpaceNet 5. Use as a development fixture initially; training or external evaluation inclusion remains undecided.

## 6. DeepGlobe inspection

| Property | Observed result |
|---|---|
| Labeled train | 6,226 image/mask pairs |
| Original valid/test | 1,243 / 1,101 images, no labels |
| Images | 1024 × 1024 RGB JPEG |
| Masks | RGB PNG, identical channels, only 0 and 255 |
| Road coverage | Mean 4.2%, median 2.5%, min 0.15%, max 29% |
| Empty/full masks | None reported |
| Metadata columns | image_id, split, sat_image_path, mask_path |

`class_dict.csv` encodes background as (0,0,0), road as (255,255,255). All metadata paths resolve, with null mask paths for valid/test. Visual alignment is good; the shift diagnostic peaks at 0 to -2 px. Some rural dirt tracks are unlabeled. No exact duplicate images or masks were found. Six near-duplicate pairs were flagged at dHash distance ≤8 (four train, two test; none detected across original splits by this heuristic). The metadata lacks scene/location identifiers, so geographic independence cannot be established. For local supervised experiments use only the labeled train subset, group detected near-duplicates before splitting, and disclose residual geographic leakage risk. Do not fabricate labels for the original unlabeled splits.

## 7. OSM fixtures

Both acquired graphs are EPSG:4326 NetworkX MultiDiGraphs with edge length in metres (reported agreement with geometry-derived lengths within 0.2%).

| Property | Mumbai | Pune |
|---|---:|---:|
| Nodes | 960 | 1,653 |
| Directed edges | 2,030 | 3,836 |
| Reported total edge length | 162.6 km | 259.7 km |
| Weak components (largest nodes) | 16 (891) | 12 (1,628) |
| Strong components (largest nodes) | 28 (877) | 39 (1,588) |
| Median edge length | 52 m | 55 m |
| One-way edges | 382 | 732 |
| Parallel edges | 19 | 5 |
| Self-loops | 6 | 0 |

Total edge length is not established as unique physical road length; bidirectional edges can count roads twice. Only about half of edges have stored geometry; straight geometry from endpoint coordinates can be used when appropriate. `lanes`, `name` and `maxspeed` are often missing, and `highway` can be list-valued.

The Mumbai fixture was acquired 2026-12-13, covers a thin strip of the historical SpaceNet extent (nine tiles; 10.9 km reported overlapping graph length), and is not a matched reference. Pune has no overlap. A reported 1.9× label-to-OSM length ratio is not like-for-like because of partial coverage and differing graph/annotation scope. Do not infer accuracy from it. Both fixtures are intended for developing graph algorithms, not for scoring SpaceNet predictions. Obtain spatially and temporally matched reference data later if needed; report any OSM use in healing separately from independent evaluation.
