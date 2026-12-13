"""test_inspection.py

Focused unit tests for the inspection helpers (scripts/inspection/common.py).

WHAT IT TESTS
    * lon/lat -> pixel conversion (corner, round trip, north-up / east = +col direction)
    * UTM zone selection (Mumbai -> EPSG:32643, Las Vegas -> EPSG:32611)
    * ground sampling distance is anisotropic in degrees (0.296 m x, 0.311 m y)
    * metric rasterization: 3/6/12 m buffers have the right width in pixels in BOTH axes
      and empty/outside geometries give empty masks
    * shift-contrast alignment metric peaks at shift 0 for an aligned mask
    * SpaceNet 5 chip-id pairing logic and (if raw data exist) that all 1016 pairs match

WHY IT IS NEEDED
    Guards the coordinate conversion and metric rasterization that the preprocessing
    pipeline will rely on.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python -m pytest -q tests

OUTPUT
    "9 passed" (some shapely deprecation warnings are harmless).
"""
import re

import numpy as np
import pytest
from rasterio.transform import Affine
from shapely.geometry import LineString

import common
from common import (ground_sampling_m, lonlat_to_pixel, rasterize_buffered, shift_contrast, utm_epsg)

# Mumbai-like 1300 px tile, 2.81e-6 deg/px, north-up (as in SpaceNet 5)
TR = Affine(2.810439729084619e-06, 0, 72.82826890969095, 0, -2.810439729084619e-06, 19.03164356249498)


def test_lonlat_to_pixel_corners_and_roundtrip():
    c, r = lonlat_to_pixel(TR, 72.82826890969095, 19.03164356249498)
    assert (c, r) == (pytest.approx(0), pytest.approx(0))
    x, y = TR * (650.5, 100.25)
    c, r = lonlat_to_pixel(TR, x, y)
    assert (c, r) == (pytest.approx(650.5), pytest.approx(100.25))


def test_lat_increases_upward_and_lon_is_x():
    c0, r0 = lonlat_to_pixel(TR, 72.8283, 19.0300)
    c1, r1 = lonlat_to_pixel(TR, 72.8290, 19.0310)   # east and north
    assert c1 > c0 and r1 < r0


def test_utm_zone_mumbai_and_vegas():
    assert utm_epsg(72.85, 19.05) == 32643
    assert utm_epsg(-115.16, 36.12) == 32611


def test_gsd_anisotropy_in_geographic_crs():
    gx, gy = ground_sampling_m(TR, 1300, 1300, 72.83, 19.03)
    assert gx == pytest.approx(0.296, abs=0.003) and gy == pytest.approx(0.311, abs=0.003)


def test_rasterize_width_in_metres():
    # straight east-west line through the tile centre; width 6 m -> ~6/0.311 rows tall
    cx, cy = TR * (650, 650)
    line = LineString([(cx - 0.0008, cy), (cx + 0.0008, cy)])
    for w in (3, 6, 12):
        m = rasterize_buffered([line], TR, (1300, 1300), w)
        rows = m[:, 650].sum()
        assert rows == pytest.approx(w / 0.311, abs=1.5)
    # north-south line: width measured along x uses the (smaller) x GSD
    line = LineString([(cx, cy - 0.0008), (cx, cy + 0.0008)])
    m = rasterize_buffered([line], TR, (1300, 1300), 6)
    assert m[650, :].sum() == pytest.approx(6 / 0.296, abs=1.5)


def test_rasterize_empty_and_outside():
    assert not rasterize_buffered([], TR, (64, 64), 4).any()
    far = LineString([(10, 10), (10.001, 10)])
    assert not rasterize_buffered([far], TR, (64, 64), 4).any()


def test_shift_contrast_peaks_at_zero_for_aligned_mask():
    gray = np.zeros((200, 200), np.float32)
    gray[:, 95:105] = 1.0
    mask = np.zeros_like(gray, bool); mask[:, 97:103] = True
    curve = shift_contrast(gray, mask, shifts=range(-8, 9, 2), ring=3)
    assert max(curve, key=curve.get) == 0


def test_annotation_pairing_ids_sn5():
    img = ["SN5_roads_train_AOI_8_Mumbai_PS-RGB_chip12.tif", "SN5_roads_train_AOI_8_Mumbai_PS-RGB_chip3.tif"]
    ann = ["SN5_roads_train_AOI_8_Mumbai_geojson_roads_speed_chip12.geojson"]
    cid = lambda n: int(re.search(r"chip(\d+)", n).group(1))
    assert {cid(n) for n in img} - {cid(n) for n in ann} == {3}


def test_real_sn5_pairs_if_present():
    d = common.RAW / "spacenet5" / "AOI_8_Mumbai"
    if not d.exists():
        pytest.skip("raw data absent")
    cid = lambda n: int(re.search(r"chip(\d+)", n).group(1))
    a = {cid(p.name) for p in (d / "PS-RGB").glob("*.tif")}
    b = {cid(p.name) for p in (d / "geojson_roads_speed").glob("*.geojson")}
    assert a == b and len(a) == 1016
