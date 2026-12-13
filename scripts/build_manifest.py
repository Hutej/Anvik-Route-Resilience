"""build_manifest.py

WHAT IT DOES
    Phase 2 acquisition check. Read-only. Verifies the organised data/ tree and writes
    data/manifests/dataset_inventory.json containing, per dataset: file counts, byte sizes,
    SpaceNet 5 image<->GeoJSON pairing (by chip id), GeoTIFF readability + CRS/transform,
    GeoJSON validity, SpaceNet 3 extraction vs the tar.gz member list (name + size),
    DeepGlobe train image/mask pairing and un-masked valid/test, OSM GraphML loadability,
    archive sha256 hashes, SHA-256 duplicate groups, and any leftover nested "data" dirs.

WHY IT IS NEEDED
    Proves the downloads are complete and in the standard layout before any analysis.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/build_manifest.py      # ~2-3 min (hashes 4.6 GB of archives)

OUTPUT
    data/manifests/dataset_inventory.json and a short summary on the terminal.
    Known result: 1016/1016 SN5 pairs matched, 375 byte-identical empty GeoJSONs (the
    "duplicate group"), no nested directories.
"""
import json, os, re, hashlib, tarfile
from collections import defaultdict
from pathlib import Path
import rasterio, networkx as nx

D = Path(__file__).resolve().parent.parent / "data"
R = D / "raw"

def stats(p):
    n = s = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            n += 1; s += os.path.getsize(os.path.join(r, f))
    return {"path": str(p.relative_to(D.parent)), "files": n, "bytes": s}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def tif_check(p):
    try:
        with rasterio.open(p) as d:
            return d.crs is not None and d.transform is not None and not d.transform.is_identity, d.count, d.dtypes[0]
    except Exception as e:
        return None, str(e), None

out = {"datasets": {}}

# SpaceNet 5
b = R / "spacenet5/AOI_8_Mumbai"
cid = lambda n: re.search(r"(chip\d+)", n).group(1)
img = {cid(f): f for f in os.listdir(b / "PS-RGB") if f.endswith(".tif")}
ann = {cid(f): f for f in os.listdir(b / "geojson_roads_speed") if f.endswith(".geojson")}
bad_tif, bad_gj, bands, empty_gj = [], [], defaultdict(int), 0
for c, f in img.items():
    geo, cnt, dt = tif_check(b / "PS-RGB" / f)
    bands[f"{cnt}b/{dt}"] += 1
    if not geo: bad_tif.append(f)
for c, f in ann.items():
    try:
        j = json.load(open(b / "geojson_roads_speed" / f))
        assert j.get("type") == "FeatureCollection"
        if not j["features"]: empty_gj += 1
    except Exception as e:
        bad_gj.append(f)
out["datasets"]["spacenet5_mumbai"] = {
    **stats(b), "images": len(img), "geojson": len(ann),
    "images_without_geojson": sorted(set(img) - set(ann)),
    "geojson_without_image": sorted(set(ann) - set(img)),
    "unreadable_or_non_georeferenced_tif": bad_tif, "invalid_geojson": bad_gj,
    "empty_geojson_valid": empty_gj, "tif_band_dtype": dict(bands),
    "valid": not (bad_tif or bad_gj or set(img) ^ set(ann))}

# SpaceNet 3 sample
s3 = R / "spacenet3/sample"
arc = D / "archives/SN3_roads_sample.tar.gz"
with tarfile.open(arc) as t:
    members = {m.name: m.size for m in t if m.isfile()}
missing = [n for n, sz in members.items()
           if not (s3 / n).is_file() or (s3 / n).stat().st_size != sz]
aois = {p.name: stats(p) for p in (s3 / "SpaceNet_Roads_Sample").iterdir() if p.is_dir()}
out["datasets"]["spacenet3_sample"] = {**stats(s3), "archive_members": len(members),
    "missing_or_size_mismatch": missing, "aois": aois, "valid": not missing}

# DeepGlobe
g = R / "deepglobe"
sp = {k: sorted(os.listdir(g / k)) for k in ("train", "valid", "test")}
sat = lambda L: {f[:-8] for f in L if f.endswith("_sat.jpg")}
msk = lambda L: {f[:-9] for f in L if f.endswith("_mask.png")}
tr_s, tr_m = sat(sp["train"]), msk(sp["train"])
other = {k: [f for f in sp[k] if f.endswith("_mask.png")] for k in ("valid", "test")}
out["datasets"]["deepglobe"] = {**stats(g),
    "train_images": len(tr_s), "train_masks": len(tr_m),
    "train_images_without_mask": sorted(tr_s - tr_m), "train_masks_without_image": sorted(tr_m - tr_s),
    "valid_images": len(sat(sp["valid"])), "test_images": len(sat(sp["test"])),
    "masks_in_valid_or_test": {k: len(v) for k, v in other.items()},
    "valid": tr_s == tr_m and not any(other.values())}

# OSM
o = R / "osm"; graphs = {}
for f in sorted(o.glob("*.graphml")):
    try:
        G = nx.read_graphml(f); graphs[f.name] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "readable": True}
    except Exception as e:
        graphs[f.name] = {"readable": False, "error": str(e)}
out["datasets"]["osm"] = {**stats(o), "graphs": graphs, "gpkg": [f.name for f in o.glob("*.gpkg")],
    "valid": all(v["readable"] for v in graphs.values())}

# archives + duplicates
out["archives"] = []
for a in sorted((D / "archives").iterdir()):
    out["archives"].append({"path": str(a.relative_to(D.parent)), "bytes": a.stat().st_size, "sha256": sha(a)})
by = defaultdict(list)
for r, _, fs in os.walk(R):
    for f in fs:
        p = os.path.join(r, f)
        if "/spacenet5/" in p or "/deepglobe/" in p: by[os.path.getsize(p)].append(p)
dups = []
bysize = defaultdict(list)
for sz, ps in by.items():
    if len(ps) > 1 and sz > 0:
        h = defaultdict(list)
        for p in ps: h[sha(p)].append(p)
        dups += [v for v in h.values() if len(v) > 1]
out["duplicate_groups_spacenet5_deepglobe"] = dups
out["nested_data_dirs"] = [str(p) for p in R.rglob("data") if p.is_dir()]
(D / "manifests").mkdir(exist_ok=True)
json.dump(out, open(D / "manifests/dataset_inventory.json", "w"), indent=2)
print(json.dumps({k: {x: y for x, y in v.items() if x in ("files","bytes","images","geojson","valid","train_images","train_masks","valid_images","test_images","archive_members","graphs","images_without_geojson","geojson_without_image","empty_geojson_valid","tif_band_dtype","missing_or_size_mismatch")} for k, v in out["datasets"].items()}, indent=1))
print("dups:", len(dups), "nested:", out["nested_data_dirs"])
