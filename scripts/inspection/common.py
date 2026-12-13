"""common.py

WHAT IT DOES
    Shared helpers imported by every inspection script and by the tests:
      * paths  : ROOT, RAW, OUT_JSON (data/manifests/inspection), OUT_FIG (outputs/inspection)
      * dump_json / ensure_dirs / rng(tag): JSON writer and DETERMINISTIC random generator
        (seed 42 + a tag string) so every sampled tile id is reproducible.
      * utm_epsg / to_metric : pick the local UTM zone (e.g. EPSG:32643 for Mumbai) and build
        lon/lat <-> metre transformers, so lengths/buffers are in real metres.
      * length_m             : length of a lon/lat geometry in metres.
      * lonlat_to_pixel / geom_to_pixel_xy : convert geographic coords to raster (col,row)
        with the inverse affine transform (lon = x/col, lat = y/row, north-up).
      * ground_sampling_m    : true metres-per-pixel in x and y (geodesic). Needed because
        the rasters are in degrees so a pixel is NOT square in metres (0.296 x 0.311 m).
      * read_fc / lines_from_fc : load a GeoJSON FeatureCollection / get shapely geometries.
      * rasterize_buffered   : TEMPORARY in-memory road mask. Buffers lines by a width in
        METRES in UTM, projects back to lon/lat and rasterizes with the tile transform.
      * shift_contrast       : alignment test - |mean gray inside mask - mean gray in a ring|
        while the mask is shifted by N pixels; a peak near 0 means label and image agree.
      * stretch_rgb          : 2-98 percentile stretch for DISPLAY only (imagery is dark).

WHY IT IS NEEDED
    Keeps coordinate conversion and metric rasterization in one tested place instead of
    duplicating it per dataset.

RUN
    Not run directly. Imported: `from common import ...` (run scripts from the repo root).
    Tested by: venv/bin/python -m pytest -q tests

OUTPUT
    None by itself (library module).
"""
import json
import random
from pathlib import Path

import numpy as np
import pyproj
from rasterio import features
from rasterio.transform import Affine
from shapely.geometry import shape
from shapely.ops import transform as shp_transform

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT_JSON = ROOT / "data" / "manifests" / "inspection"
OUT_FIG = ROOT / "outputs" / "inspection"
SEED = 42


def ensure_dirs():
    OUT_JSON.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)


def dump_json(obj, name):
    ensure_dirs()
    with open(OUT_JSON / name, "w") as f:
        json.dump(obj, f, indent=1, default=_jd)


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def rng(tag=""):
    return random.Random(f"{SEED}-{tag}")


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def to_metric(lon, lat):
    """Transformer EPSG:4326 (lon,lat) -> UTM zone covering (lon,lat), plus inverse."""
    epsg = utm_epsg(lon, lat)
    fwd = pyproj.Transformer.from_crs(4326, epsg, always_xy=True)
    inv = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
    return epsg, fwd, inv


def length_m(geom_lonlat, fwd):
    return shp_transform(fwd.transform, geom_lonlat).length


def lonlat_to_pixel(transform: Affine, lon, lat):
    """Geographic (lon, lat) -> fractional (col, row) in the raster."""
    col, row = (~transform) * (np.asarray(lon), np.asarray(lat))
    return col, row


def geom_to_pixel_xy(geom, transform):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        x, y = g.xy
        out.append(lonlat_to_pixel(transform, np.array(x), np.array(y)))
    return out


def ground_sampling_m(transform: Affine, width, height, lon, lat):
    """Actual (x, y) metres per pixel, measured geodesically at the raster centre."""
    geod = pyproj.Geod(ellps="WGS84")
    cx, cy = transform * (width / 2, height / 2)
    x1, y1 = transform * (width / 2 + 1, height / 2)
    x2, y2 = transform * (width / 2, height / 2 + 1)
    _, _, dx = geod.inv(cx, cy, x1, y1)
    _, _, dy = geod.inv(cx, cy, x2, y2)
    return dx, dy


def read_fc(path):
    with open(path) as f:
        return json.load(f)


def rasterize_buffered(lines_lonlat, transform, shape_hw, width_m):
    """Metric-buffered road mask (bool HxW). Buffer = total width_m (radius width_m/2),
    computed in the local UTM CRS, then returned to lon/lat for rasterization."""
    mask = np.zeros(shape_hw, dtype=np.uint8)
    lines = [g for g in lines_lonlat if g is not None and not g.is_empty]
    if not lines:
        return mask.astype(bool)
    cx, cy = transform * (shape_hw[1] / 2, shape_hw[0] / 2)
    _, fwd, inv = to_metric(cx, cy)
    polys = []
    for g in lines:
        gm = shp_transform(fwd.transform, g)
        polys.append(shp_transform(inv.transform, gm.buffer(width_m / 2.0, cap_style="round")))
    features.rasterize(((p, 1) for p in polys), out_shape=shape_hw, transform=transform,
                       out=mask, all_touched=False)
    return mask.astype(bool)


def lines_from_fc(fc):
    out = []
    for ft in fc.get("features", []):
        g = ft.get("geometry")
        if g:
            out.append(shape(g))
    return out


def shift_contrast(gray, mask, shifts=range(-12, 13, 2), ring=6, axis=1):
    """|mean(gray in mask) - mean(gray in ring around mask)| as the mask is shifted in x.
    A peak near shift 0 supports image/label alignment."""
    from scipy.ndimage import binary_dilation
    res = {}
    for s in shifts:
        m = np.roll(mask, s, axis=axis)
        if m.sum() == 0:
            res[s] = 0.0
            continue
        r = binary_dilation(m, iterations=ring) & ~binary_dilation(m, iterations=2)
        res[s] = float(abs(gray[m].mean() - gray[r].mean()))
    return res


def stretch_rgb(a):
    """uint8/uint16 CxHxW -> float HxWx3 in [0,1], 2-98 percentile stretch over valid pixels (display only)."""
    a = a[:3].astype(np.float32)
    valid = ~(a == 0).all(0)
    out = np.zeros(a.shape[1:] + (3,), np.float32)
    if not valid.any():
        return out
    for i in range(3):
        lo, hi = np.percentile(a[i][valid], (2, 98))
        out[..., i] = np.clip((a[i] - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~valid] = 0
    return out
