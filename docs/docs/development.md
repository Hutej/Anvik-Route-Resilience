# Development record and roadmap

Status: Phase 3 complete by reported local inspection, 2026-12-13. This record is based on Kiro CLI's acquisition and inspection reports and the project discussion. It does not certify that the underlying scripts were independently audited.

## Completed milestones

| Phase | Work completed | Evidence |
|---|---|---|
| 0 — Project definition | Objectives, SEE/THINK/ACT architecture, research scope | README and supplied ISRO problem statement |
| 1 — Dataset selection | Primary SpaceNet Mumbai, secondary DeepGlobe, SpaceNet sample and OSM fixtures selected | [Dataset provenance](datasets.md) |
| 2 — Acquisition and organization | Selective S3 download, archive integrity/extraction, path repair, pairing verification, OSM fixture availability | `data/manifests/dataset_inventory.json`, `scripts/build_manifest.py` |
| 3 — Exploration | Content-level inspection of all four sources, geometry/CRS validation, diagnostic rasterization, geographic split feasibility, OSM graph analysis | Inspection scripts, manifests, figures and tests below |

Phase 2 fixed nested `data/` directories caused by running relative-path commands outside the project root. The files were moved without overwriting, archives preserved and only verified empty directories removed. Phase 3 performed read-only inspection of raw data and generated diagnostic outputs. No new datasets were downloaded, no production masks or split files created, and no model trained.

## Implemented tools

| Path | Reported responsibility |
|---|---|
| `scripts/build_manifest.py` | Regenerate acquisition inventory including paths, counts, sizes, verification and archive hashes |
| `scripts/inspection/common.py` | Shared inspection helpers |
| `scripts/inspection/sn5_stats.py` | Mumbai imagery, annotation, footprint and quality statistics |
| `scripts/inspection/sn5_viz.py` | Representative overlays and rasterization/alignment diagnostics |
| `scripts/inspection/sn3_stats.py` | Sample imagery, annotation and coordinate consistency inspection |
| `scripts/inspection/deepglobe_stats.py` | Metadata, mask encoding, road coverage and duplication inspection |
| `scripts/inspection/osm_stats.py` | Graph schema, connectivity, length and spatial overlap diagnostics |
| `scripts/inspection/split_feasibility.py` | Spatial correlation, block/buffer candidates and split feasibility |
| `tests/test_inspection.py` | Focused tests of inspection behavior |

### Inspection outputs

Under `data/manifests/inspection/` (reported total 908 KB):

- `sn5_summary.json`, `sn5_tiles.csv`, `sn5_visual_and_raster_diagnostics.json`, `sn5_split_feasibility.json`
- `sn3_summary.json`, `sn3_tiles.csv`, `sn3_annotations.csv`
- `deepglobe_summary.json`, `deepglobe_train_road_coverage.csv`
- `osm_summary.json`

Under `outputs/inspection/` (reported total 7.2 MB): SpaceNet 5 empty/random/suspicious/sparse/dense/occlusion-candidate overlays, `sn5_rasterization_buffers.png`, `sn5_geographic_coverage.png`, `deepglobe_overlays.png` and `deepglobe_road_coverage_hist.png`. `sn5_overlay_empty_suspicious.png` includes inspected anomalous examples.

### Verification and version control

Nine tests reportedly passed in `tests/test_inspection.py`. They cover lon/lat to pixel conversion, UTM zone selection, anisotropic GSD, metric buffer width, shift contrast and SpaceNet 5 pairing. This validates specific inspection utilities, not the future preprocessing, model or graph pipeline. Run `python -m pytest tests/test_inspection.py -q` from the active environment to reproduce.

Kiro reported an externally modified `.gitignore` in Phase 3 and changed `data/` to `data/*` with `!data/manifests/`, adding ignores for `outputs/`, `__pycache__/` and `.pytest_cache/`. Verify the effective rules with `git status --short` and `git check-ignore` before committing. Keep raw data, archives, generated outputs, environment directories and credentials out of Git; retain useful manifests where appropriate. Commit status after inspection is not established.

## Research and engineering constraints

- Raw source datasets are immutable; derived artifacts belong outside raw paths. Preserve source IDs, georeferencing, provenance and licensing.
- Use project-root-relative paths resolved reliably; no working-directory-dependent nested data directories.
- Process data with bounded memory. Available storage was 23 GB at inspection. Avoid materializing all augmented images or duplicate patch datasets; use on-demand tiling and augmentation where practical.
- Keep geographic split groups fixed before training. All patches and augmented variants of a source chip inherit its split. Fit any learned or dataset-level preprocessing parameters on training data only. Preserve an untouched test set.
- SpaceNet centerline corridors are proxy segmentation targets, not verified road-surface boundaries. Do not silently treat empty labels as confirmed negatives or nodata as background.
- Keep the satellite-derived prediction graph independent of the OSM development graph. Do not claim independent evaluation when OSM data is used to construct or heal the prediction and also serve as reference.
- Preserve genuine disconnected components, parallel links and cycles where appropriate. A constrained MST/Union-Find approach is a candidate for gap selection, not a requirement to force all roads into one connected tree. Mark reconstructed edges with provenance and confidence.
- Distinguish planned experiments from completed work; report measured results with sample definitions, limitations and reproducible configurations.

## Roadmap

| Phase | Scope | Completion gate |
|---|---|---|
| 0–3 | Definition, selection, acquisition, inspection | Reported complete; outstanding data caveats recorded |
| 4 | Geospatial preprocessing | Approved quality policy, split manifests, reproducible aligned masks/validity masks, patch index and tests |
| 5 | Baseline segmentation | U-Net/ResNet candidate trained and evaluated with fixed data protocol |
| 6 | Advanced segmentation | SegFormer candidate compared fairly with baseline |
| 7 | Occlusion robustness | Controlled synthetic occlusions, audited natural occlusions and ablation results |
| 8 | Geospatial inference | Spatially consistent prediction stitching, georeferenced probability/mask outputs |
| 9 | Graph reconstruction | Tested skeleton-to-vector graph with lengths, CRS and topology validation |
| 10 | Topological healing | Evidence-aware candidate scoring, conservative repairs, false-link and recovery evaluation |
| 11 | Network criticality | Verified centrality, bridge and articulation analysis with graph representation documented |
| 12 | Routing and resilience | Reproducible node/edge ablations, alternate routes and robust connectivity metrics |
| 13 | Dashboard | Interactive imagery/graph layers, scenario controls and result reporting |
| 14 | Integration | End-to-end pipeline, repeatable runs and smoke tests |
| 15 | Final evaluation | Geographic holdout, ablations, limitations, research report and demonstration |

The active milestone is Phase 4 design; do not advance to production preprocessing until the relevant decisions above are resolved. Graph algorithm prototyping may later proceed independently using the OSM fixtures, but is not reported as implemented.

## Planned evaluation

Segmentation: IoU, Dice, precision/recall and occluded-region recall, with valid-pixel masking and explicit occlusion labels. Graph quality: centerline/topology similarity, APLS or equivalent path-length errors, recovered versus false links, connectivity and reachable-pair rate. Resilience: node and edge centrality, failure impacts, fixed-origin/destination efficiency (unreachable pairs contribute zero), and baseline/perturbed path lengths with reachability reported separately. Report targeted and random failure scenarios; do not compare path-length averages over silently changing populations.

Compare baseline and advanced models on the same held-out data. Isolate effects of augmentation, connectivity loss and graph healing through ablations. The potential research contribution is measured end-to-end improvement in routing/topology and resilience estimation under occlusion, not novelty merely from combining existing algorithms.
