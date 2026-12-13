"""sn5_stats.py

WHAT IT DOES
    SpaceNet 5 Mumbai (AOI_8) full pass over all 1016 image/GeoJSON pairs, one tile at a
    time (~5 MB in memory). Read-only.
      Imagery  : size, bands, dtype, CRS, nodata tag, pixel size in degrees and in metres
                 (actual GSD), bounds, rotation, nodata-pixel fraction, brightness stats,
                 vegetation fraction (ExG), dark/shadow fraction, texture (Laplacian), md5.
      Labels   : geometry types, CRS string, validity, zero-length lines, features outside
                 the tile, road length in metres (UTM 43N), per-feature length and vertices,
                 property keys and value distributions (highway, surface, lanes, bridge,
                 speed ...), file md5.
      Footprints: overlap/duplicate detection with an STRtree; the "375 identical empties"
                 are checked against the true set of empty annotations.

WHY IT IS NEEDED
    Establishes what the data really is (GSD, nodata, empty labels, density) before the
    preprocessing design.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/sn5_stats.py          # ~2 min

OUTPUT
    data/manifests/inspection/sn5_tiles.csv      (one row per tile)
    data/manifests/inspection/sn5_summary.json   (aggregated statistics)
    Key results: 1016 tiles, 1300x1300 uint8 3-band EPSG:4326, GSD 0.296 x 0.311 m,
    1,397.5 km of roads, 641 non-empty / 375 empty (= exactly the identical-file group),
    0 invalid geometries, 0 features outside tiles, 0 overlapping tiles.
"""
import hashlib
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box, shape
from shapely.strtree import STRtree
from shapely.validation import explain_validity

from common import (OUT_JSON, RAW, dump_json, ground_sampling_m, read_fc, to_metric,
                    length_m)

B = RAW / "spacenet5" / "AOI_8_Mumbai"
IMG, ANN = B / "PS-RGB", B / "geojson_roads_speed"
chip = lambda n: int(re.search(r"chip(\d+)", n).group(1))


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def img_stats(path):
    with rasterio.open(path) as d:
        a = d.read()  # 3xHxW uint8, ~5 MB
        lon, lat = (d.bounds.left + d.bounds.right) / 2, (d.bounds.bottom + d.bounds.top) / 2
        gx, gy = ground_sampling_m(d.transform, d.width, d.height, lon, lat)
        meta = dict(width=d.width, height=d.height, count=d.count, dtype=d.dtypes[0],
                    crs=d.crs.to_string(), nodata=d.nodata, res_x=d.res[0], res_y=d.res[1],
                    gsd_x_m=gx, gsd_y_m=gy, left=d.bounds.left, bottom=d.bounds.bottom,
                    right=d.bounds.right, top=d.bounds.top, rotated=bool(d.transform.b or d.transform.d),
                    compression=d.compression.value if d.compression else None)
    f = a.astype(np.float32)
    zero_all = (a == 0).all(0)
    zero_any = (a == 0).any(0)
    valid = ~zero_all
    lum = f.mean(0)
    s = f.sum(0) + 1e-6
    exg = (2 * f[1] - f[0] - f[2]) / s
    nv = max(valid.sum(), 1)
    g = lum[::2, ::2]
    lap = np.abs(g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    meta.update(nodata_all_frac=float(zero_all.mean()), zero_any_frac=float(zero_any.mean()),
                lum_mean=float(lum[valid].mean()) if valid.any() else 0.0,
                lum_std=float(lum[valid].std()) if valid.any() else 0.0,
                saturated_frac=float((a == 255).any(0).mean()),
                veg_frac=float(((exg > 0.05) & valid).sum() / nv),
                dark_frac=float(((lum < 40) & valid).sum() / nv),
                lap_mean=float(lap.mean()),
                **{f"b{i}_mean": float(f[i][valid].mean()) if valid.any() else 0.0 for i in range(3)})
    return meta


def ann_stats(path, bounds, fwd, acc):
    fc = read_fc(path)
    feats = fc.get("features", [])
    tile = box(*bounds).buffer(2.9e-6)
    types, L, outside_len, n_out, n_invalid, n_zero, n_z = Counter(), 0.0, 0.0, 0, 0, 0, 0
    lons, lats = [], []
    for ft in feats:
        g = ft.get("geometry")
        types[g["type"] if g else "None"] += 1
        for k in ("highway", "surface", "lanes", "bridge"):
            acc[k][str(ft["properties"].get(k))] += 1
        for k in ("inferred_speed_mph", "origlen", "partialDec", "truncated", "origarea"):
            acc["num_" + k].append(ft["properties"].get(k))
        acc["keys"].update(ft["properties"].keys())
        if not g:
            continue
        geom = shape(g)
        n_z += int(geom.has_z)
        if not geom.is_valid:
            n_invalid += 1
            acc["invalid_reasons"][explain_validity(geom)[:60]] += 1
        ln = length_m(geom, fwd)
        L += ln
        n_zero += int(ln == 0)
        x0, y0, x1, y1 = geom.bounds
        lons += [x0, x1]; lats += [y0, y1]
        if not geom.intersects(tile):
            n_out += 1
            outside_len += ln
        else:
            outside_len += max(ln - length_m(geom.intersection(tile), fwd), 0)
        acc["feat_len"].append(ln)
        acc["npts"].append(len(geom.coords) if geom.geom_type == "LineString" else -1)
    return dict(n_features=len(feats), road_len_m=L, n_invalid=n_invalid, n_zero_len=n_zero,
                n_has_z=n_z, n_wholly_outside=n_out, len_outside_m=outside_len,
                geom_types=dict(types), crs_name=fc.get("crs", {}).get("properties", {}).get("name"),
                lon_min=min(lons, default=None), lon_max=max(lons, default=None),
                lat_min=min(lats, default=None), lat_max=max(lats, default=None))


def main():
    ids = sorted(chip(f) for f in (p.name for p in IMG.glob("*.tif")))
    acc = defaultdict(Counter)
    for k in ("feat_len", "npts"):
        acc[k] = []
    for k in [k for k in ("num_inferred_speed_mph", "num_origlen", "num_partialDec", "num_truncated", "num_origarea")]:
        acc[k] = []
    rows = []
    _, fwd, _ = to_metric(72.85, 19.05)
    for i, c in enumerate(ids):
        ip = IMG / f"SN5_roads_train_AOI_8_Mumbai_PS-RGB_chip{c}.tif"
        ap = ANN / f"SN5_roads_train_AOI_8_Mumbai_geojson_roads_speed_chip{c}.geojson"
        r = dict(chip=c, img_md5=md5(ip), ann_md5=md5(ap), ann_bytes=ap.stat().st_size)
        r.update(img_stats(ip))
        r.update(ann_stats(ap, (r["left"], r["bottom"], r["right"], r["top"]), fwd, acc))
        r["area_km2"] = None
        rows.append(r)
        if i % 100 == 0:
            print(i, flush=True)
    df = pd.DataFrame(rows)
    # tile area in km2 (UTM)
    _, f43, _ = to_metric(72.85, 19.05)
    w = [f43.transform(r.right, r.top)[0] - f43.transform(r.left, r.top)[0] for r in df.itertuples()]
    h = [f43.transform(r.left, r.top)[1] - f43.transform(r.left, r.bottom)[1] for r in df.itertuples()]
    df["area_km2"] = np.array(w) * np.array(h) / 1e6
    df["geom_types"] = df["geom_types"].astype(str)

    # footprints
    boxes = [box(r.left, r.bottom, r.right, r.top) for r in df.itertuples()]
    tree = STRtree(boxes)
    overlaps, dup_fp = [], []
    for i, b in enumerate(boxes):
        for j in tree.query(b):
            if j <= i:
                continue
            inter = b.intersection(boxes[j]).area
            if inter / b.area > 1e-4:
                overlaps.append((int(df.chip[i]), int(df.chip[j]), inter / b.area))
            if np.allclose(b.bounds, boxes[j].bounds, atol=1e-7):
                dup_fp.append((int(df.chip[i]), int(df.chip[j])))
    ov = np.array([o[2] for o in overlaps]) if overlaps else np.array([])
    df.drop(columns=["geom_types"]).to_csv(OUT_JSON / "sn5_tiles.csv", index=False)

    empty = df[df.n_features == 0]
    nonempty = df[df.n_features > 0]
    ann_dup = df.groupby("ann_md5").chip.apply(list)
    ann_dup = {k: v for k, v in ann_dup.items() if len(v) > 1}
    img_dup = df.groupby("img_md5").chip.apply(list)
    img_dup = {k: v for k, v in img_dup.items() if len(v) > 1}
    big_ann_groups = {k: len(v) for k, v in ann_dup.items()}
    empty_md5 = set(empty.ann_md5)
    q = lambda s: {k: float(v) for k, v in s.describe(percentiles=[.05, .25, .5, .75, .95]).items()}
    summ = dict(
        n_tiles=len(df),
        image=dict(sizes=df.groupby(["width", "height"]).size().astype(int).to_dict().__repr__(),
                   bands=df["count"].value_counts().to_dict(), dtype=df.dtype.value_counts().to_dict(),
                   crs=df.crs.value_counts().to_dict(), nodata_tag=df.nodata.value_counts().to_dict(),
                   rotated=int(df.rotated.sum()),
                   res_x_deg=q(df.res_x), gsd_x_m=q(df.gsd_x_m), gsd_y_m=q(df.gsd_y_m),
                   tiles_with_any_nodata=int((df.nodata_all_frac > 0).sum()),
                   nodata_frac=q(df.nodata_all_frac), lum_mean=q(df.lum_mean), lum_std=q(df.lum_std),
                   veg_frac=q(df.veg_frac), dark_frac=q(df.dark_frac), saturated_frac=q(df.saturated_frac),
                   tiles_nodata_gt_50pct=df[df.nodata_all_frac > .5].chip.tolist(),
                   tiles_nodata_gt_1pct=int((df.nodata_all_frac > .01).sum()),
                   lap_mean=q(df.lap_mean), area_km2=q(df.area_km2), total_area_km2=float(df.area_km2.sum()),
                   bounds=[df.left.min(), df.bottom.min(), df.right.max(), df.top.max()]),
        footprints=dict(n_overlapping_pairs=len(overlaps), overlap_frac=q(pd.Series(ov)) if len(ov) else None,
                        pairs_overlap_gt_10pct=int((ov > .1).sum()) if len(ov) else 0,
                        identical_footprint_pairs=dup_fp, sample_overlaps=overlaps[:10]),
        duplicates=dict(identical_image_groups=list(img_dup.values()),
                        identical_annotation_group_sizes=big_ann_groups),
        annotations=dict(
            n_empty=len(empty), n_nonempty=len(nonempty),
            empty_md5_variants=len(empty_md5),
            identical_group_equals_empty_set=bool(set(c for g in ann_dup.values() for c in g) ==
                                                 set(empty.chip) or None),
            empty_ids_sample=empty.chip.head(20).tolist(),
            nonempty_in_identical_group=int(sum(len(v) for k, v in ann_dup.items() if k not in empty_md5)),
            total_features=int(df.n_features.sum()), total_length_km=float(df.road_len_m.sum() / 1000),
            per_tile_length_m_nonempty=q(nonempty.road_len_m),
            density_km_per_km2_nonempty=q(nonempty.road_len_m / 1000 / nonempty.area_km2),
            features_per_tile_nonempty=q(nonempty.n_features),
            feat_len_m=q(pd.Series(acc["feat_len"])), feat_npts=q(pd.Series([n for n in acc["npts"] if n >= 0])),
            geom_types=dict(sum((Counter(eval(g)) for g in pd.Series(df.geom_types)), Counter())),
            crs_names=df.crs_name.value_counts(dropna=False).to_dict(),
            lon_range=[df.lon_min.min(), df.lon_max.max()], lat_range=[df.lat_min.min(), df.lat_max.max()],
            n_invalid=int(df.n_invalid.sum()), invalid_reasons=dict(acc["invalid_reasons"]),
            n_zero_len=int(df.n_zero_len.sum()), n_has_z=int(df.n_has_z.sum()),
            n_features_wholly_outside_tile=int(df.n_wholly_outside.sum()),
            tiles_with_features_outside=int((df.n_wholly_outside > 0).sum()),
            len_outside_m_total=float(df.len_outside_m.sum()),
            property_keys=dict(acc["keys"]),
            highway=dict(acc["highway"]), surface=dict(acc["surface"]), lanes=dict(acc["lanes"]),
            bridge=dict(acc["bridge"]),
            speed_mph=Counter(map(str, acc["num_inferred_speed_mph"])).most_common(12),
            origlen_stats=q(pd.Series(acc["num_origlen"], dtype=float)),
            partialDec=dict(Counter(map(str, acc["num_partialDec"]))),
            truncated=dict(Counter(map(str, acc["num_truncated"]))),
        ))
    dump_json(summ, "sn5_summary.json")
    print("done")


if __name__ == "__main__":
    main()
