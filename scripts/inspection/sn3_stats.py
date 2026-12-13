"""sn3_stats.py

WHAT IT DOES
    SpaceNet 3 sample (Vegas, Paris, Shanghai, Khartoum; 10 images each). Reads EVERY file:
      * 4 GeoTIFF products per image (MUL, MUL-PanSharpen, PAN, RGB-PanSharpen): readable?
        size, bands, dtype, CRS, GSD in metres, bounds, nodata fraction, value range.
      * every GeoJSON: parse, geometry types, property keys/values, length in metres,
        invalid geometries, features outside the image.
      * pairing: image ids across the 4 products + GeoJSON + summaryData CSV.
      * consistency: GeoJSON converted to pixel coordinates vs the CSV WKT_Pix lengths
        (validates the coordinate conversion).
      Unreadable (0-byte) GeoJSONs are recorded as problems instead of crashing.

WHY IT IS NEEDED
    Completes the content-level verification missing from Phase 2 and lists the differences
    to SpaceNet 5 that matter for a shared pipeline.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/sn3_stats.py          # ~1 min

OUTPUT
    data/manifests/inspection/sn3_tiles.csv, sn3_annotations.csv, sn3_summary.json
    Key results: 160/160 GeoTIFFs readable (uint16, max 2047, EPSG:4326, GSD 0.20-0.29 m);
    38/40 GeoJSONs valid; Shanghai img1227 and img1890 are 0-byte files; pixel-length ratio
    GeoJSON vs CSV = 1.0000; property names differ from SN5 (road_type, lane_number,
    truncated 10-char names such as lane_numbe).
"""
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import rasterio
from shapely import wkt
from shapely.geometry import box, shape

from common import RAW, dump_json, ground_sampling_m, read_fc, to_metric, length_m, geom_to_pixel_xy

B = RAW / "spacenet3" / "sample" / "SpaceNet_Roads_Sample"
TYPES = ["MUL", "MUL-PanSharpen", "PAN", "RGB-PanSharpen"]


def tif_meta(p):
    try:
        with rasterio.open(p) as d:
            a = d.read()
            lon, lat = (d.bounds.left + d.bounds.right) / 2, (d.bounds.bottom + d.bounds.top) / 2
            gx, gy = ground_sampling_m(d.transform, d.width, d.height, lon, lat)
            valid = ~(a == 0).all(0)
            return dict(ok=True, w=d.width, h=d.height, bands=d.count, dtype=d.dtypes[0],
                        crs=d.crs.to_string() if d.crs else None, nodata=d.nodata, gsd_x_m=gx, gsd_y_m=gy,
                        res_deg=d.res[0], left=d.bounds.left, bottom=d.bounds.bottom, right=d.bounds.right,
                        top=d.bounds.top, nodata_frac=float(1 - valid.mean()),
                        vmin=int(a.min()), vmax=int(a.max()), vmean=float(a.mean()),
                        transform=tuple(d.transform)[:6])
    except Exception as e:
        return dict(ok=False, err=str(e))


def main():
    rows, ann_rows = [], []
    props, gtypes, crsn = Counter(), Counter(), Counter()
    prop_vals = defaultdict(Counter)
    problems = []
    unreadable = []
    for aoi in sorted(p for p in B.iterdir() if p.is_dir()):
        name = aoi.name.replace("_Roads_Sample", "")
        ids = sorted(re.search(r"(img\d+)", f.name).group(1) for f in (aoi / "geojson").glob("*/*.geojson")
                     if True) if (aoi / "geojson" / "spacenetroads").is_dir() else []
        ids = sorted(re.search(r"(img\d+)", f.name).group(1) for f in (aoi / "geojson" / "spacenetroads").glob("*.geojson"))
        csv = pd.read_csv(next((aoi / "summaryData").glob("*.csv")))
        csv_ids = set(csv.ImageId.str.extract(r"(img\d+)")[0])
        fx = {}
        for t in TYPES:
            files = {re.search(r"(img\d+)", f.name).group(1): f for f in (aoi / t).glob("*.tif")}
            for i in set(ids) - set(files):
                problems.append(f"{name}/{t}: missing {i}")
            for i in set(files) - set(ids):
                problems.append(f"{name}/{t}: unmatched {i}")
            for i, f in files.items():
                m = tif_meta(f)
                m.update(aoi=name, type=t, img=i)
                rows.append(m)
                fx[(t, i)] = m
        if csv_ids != set(ids):
            problems.append(f"{name}: summaryData ids differ from geojson ids: {csv_ids ^ set(ids)}")
        _, fwd, _ = to_metric(*[(fx[("RGB-PanSharpen", ids[0])]["left"]), fx[("RGB-PanSharpen", ids[0])]["bottom"]])
        for i in ids:
            gp = aoi / "geojson" / "spacenetroads" / f"spacenetroads_{name}_{i}.geojson"
            try:
                fc = read_fc(gp)
            except Exception as e:
                problems.append(f"{name}/{i}: unreadable geojson ({gp.stat().st_size} bytes): {e.__class__.__name__}")
                fc = {"features": []}
                unreadable.append((name, i))
            m = fx.get(("RGB-PanSharpen", i))
            crsn[fc.get("crs", {}).get("properties", {}).get("name")] += 1
            L, ninv, nout, geoms = 0.0, 0, 0, []
            tile = box(m["left"], m["bottom"], m["right"], m["top"]).buffer(5e-6) if m and m["ok"] else None
            for ft in fc["features"]:
                g = shape(ft["geometry"]); geoms.append(g)
                gtypes[g.geom_type] += 1
                props.update(ft["properties"].keys())
                for k, v in ft["properties"].items():
                    if k in ("road_type", "paved", "bridge_typ", "lane_number", "one_way_ty", "heading", "partialDec", "truncated"):
                        prop_vals[k][str(v)] += 1
                ninv += int(not g.is_valid)
                L += length_m(g, fwd)
                nout += int(tile is not None and not g.intersects(tile))
            # consistency with summaryData WKT_Pix (pixel coordinates)
            w = csv[csv.ImageId.str.contains(f"{i}$")]
            wlen = sum(wkt.loads(s).length for s in w.WKT_Pix if "EMPTY" not in s and "LINESTRING" in s)
            plen = 0.0
            if m and m["ok"]:
                import rasterio.transform as rt
                tr = rt.Affine(*m["transform"])
                for g in geoms:
                    for xs, ys in geom_to_pixel_xy(g, tr):
                        plen += float(np.hypot(np.diff(xs), np.diff(ys)).sum())
            ann_rows.append(dict(aoi=name, img=i, unreadable=(name, i) in unreadable, n_features=len(fc["features"]), len_m=L, n_invalid=ninv,
                                 n_outside=nout, csv_rows=len(w), csv_len_px=wlen, geojson_len_px=plen))
    t = pd.DataFrame(rows)
    a = pd.DataFrame(ann_rows)
    a["px_len_ratio"] = a.geojson_len_px / a.csv_len_px.replace(0, np.nan)
    t.drop(columns=["transform"]).to_csv(__import__("common").OUT_JSON / "sn3_tiles.csv", index=False)
    a.to_csv(__import__("common").OUT_JSON / "sn3_annotations.csv", index=False)
    ok = t[t.ok == True]
    g = lambda df, by: {str(k): v for k, v in df.groupby(by).size().to_dict().items()}
    summ = dict(
        n_tifs=len(t), n_unreadable=int((t.ok != True).sum()), n_geojson=len(a),
        pairing_problems=problems,
        by_type=ok.groupby("type").agg(w=("w", lambda s: sorted(set(s))), bands=("bands", "first"), dtype=("dtype", "first"),
                                       gsd_x_m=("gsd_x_m", "mean"), vmax=("vmax", "max"),
                                       nodata_tag=("nodata", lambda s: str(set(s))), crs=("crs", lambda s: sorted(set(s)))
                                       ).to_dict("index"),
        rgb_pansharpen_gsd_by_aoi=ok[ok.type == "RGB-PanSharpen"].groupby("aoi").gsd_x_m.mean().to_dict(),
        nodata_frac_max=float(ok.nodata_frac.max()),
        geojson=dict(crs=dict(crsn), geom_types=dict(gtypes), property_keys=dict(props),
                     property_values={k: dict(v) for k, v in prop_vals.items()},
                     n_invalid=int(a.n_invalid.sum()), features_outside_tile=int(a.n_outside.sum()),
                     empty_geojson=int(((a.n_features == 0) & ~a.unreadable).sum()), unreadable_geojson=unreadable,
                     total_km=float(a.len_m.sum() / 1000), per_aoi_km=a.groupby("aoi").len_m.sum().div(1000).to_dict(),
                     per_aoi_features=a.groupby("aoi").n_features.sum().to_dict(),
                     px_len_ratio_geojson_vs_csv=a.px_len_ratio.describe().to_dict(),
                     csv_geojson_feature_count_mismatch=a[a.csv_rows != a.n_features][["aoi", "img", "csv_rows", "n_features"]].to_dict("records")),
    )
    dump_json(summ, "sn3_summary.json")
    print("done", len(t), len(a), problems[:5])


if __name__ == "__main__":
    main()
