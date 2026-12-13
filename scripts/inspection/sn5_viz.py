"""sn5_viz.py

WHAT IT DOES
    Needs sn5_tiles.csv (run sn5_stats.py first). Builds deterministic samples of SpaceNet 5
    tiles and draws overlays of the road vectors on the (contrast-stretched) imagery:
      empty (random), empty (suspicious = textured or surrounded by dense tiles),
      sparse (<=10th density percentile), dense (>=90th), occlusion candidates
      (high vegetation share in dense-ish tiles).  Empty tiles are classified into risk
      classes (mostly_nodata, low_texture_water_or_open, likely_edge_of_labelled_area,
      suspicious_textured_or_dense_neighbours).
    Then runs TEMPORARY rasterization diagnostics (nothing saved to disk except figures):
    buffers of 2/4/6/8/12 m on a dense, a sparse and an occlusion chip, pixel coverage per
    width over 30 deterministic chips, and an x/y shift test of alignment at 6 m.

WHY IT IS NEEDED
    To judge label/imagery alignment, empty-label trustworthiness and buffer width
    feasibility visually and numerically WITHOUT creating the production dataset.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/sn5_viz.py            # ~1 min

OUTPUT
    outputs/inspection/sn5_overlay_{empty_random,empty_suspicious,sparse,dense,
                                    occlusion_veg_candidates}.png
    outputs/inspection/sn5_rasterization_buffers.png
    data/manifests/inspection/sn5_visual_and_raster_diagnostics.json  (sample ids, coverage,
                                                                       shift curves)
    Key results: alignment good (best shift ~ +2 px = 0.6 m); mean road pixels 3.6/7.1/
    10.5/13.8/19.6 % at 2/4/6/8/12 m; chip 197/262 empties contain unlabelled causeway/jetty.
"""
import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (OUT_FIG, OUT_JSON, RAW, dump_json, ensure_dirs, lines_from_fc, read_fc, rng,
                    rasterize_buffered, shift_contrast, stretch_rgb, geom_to_pixel_xy)

B = RAW / "spacenet5" / "AOI_8_Mumbai"
ip = lambda c: B / "PS-RGB" / f"SN5_roads_train_AOI_8_Mumbai_PS-RGB_chip{c}.tif"
ap = lambda c: B / "geojson_roads_speed" / f"SN5_roads_train_AOI_8_Mumbai_geojson_roads_speed_chip{c}.geojson"
WIDTHS = [2, 4, 6, 8, 12]


def neighbours(d, tol=3e-6):
    L = d[["left", "bottom", "right", "top"]].values
    out = []
    for i in range(len(d)):
        gx = np.maximum(L[:, 0] - L[i, 2], L[i, 0] - L[:, 2])
        gy = np.maximum(L[:, 1] - L[i, 3], L[i, 1] - L[:, 3])
        m = (gx <= tol) & (gy <= tol)
        m[i] = False
        out.append(np.where(m)[0])
    return out


def load(c):
    with rasterio.open(ip(c)) as ds:
        a, tr = ds.read(), ds.transform
    return a, tr, lines_from_fc(read_fc(ap(c)))


def overlay(ax, c, title):
    a, tr, lines = load(c)
    ax.imshow(stretch_rgb(a))
    for g in lines:
        for xs, ys in geom_to_pixel_xy(g, tr):
            ax.plot(xs, ys, "-", color="yellow", lw=1.0)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def grid(ids, titles, name):
    fig, axs = plt.subplots(2, 2, figsize=(11, 11))
    for ax, c, t in zip(axs.ravel(), ids, titles):
        overlay(ax, c, t)
    fig.tight_layout()
    fig.savefig(OUT_FIG / name, dpi=70)
    plt.close(fig)


def main():
    ensure_dirs()
    d = pd.read_csv(OUT_JSON / "sn5_tiles.csv")
    d["dens"] = d.road_len_m / 1000 / d.area_km2
    nb = neighbours(d)
    d["nb_dens"] = [d.dens.values[a].mean() if len(a) else np.nan for a in nb]
    d["nb_nonempty"] = [(d.n_features.values[a] > 0).mean() if len(a) else np.nan for a in nb]
    d["nvalid"] = 1 - d.nodata_all_frac
    ne = d[(d.n_features > 0) & (d.nodata_all_frac < .05)]
    em = d[d.n_features == 0]
    em_land = em[em.nodata_all_frac <= .05]
    # empty-annotation risk classes
    cls = np.where(em.nodata_all_frac > .5, "mostly_nodata",
          np.where((em.lum_std > 12) | (em.nb_dens > 8), "suspicious_textured_or_dense_neighbours",
          np.where(em.nb_nonempty >= .5, "likely_edge_of_labelled_area", "low_texture_water_or_open")))
    em = em.assign(risk=cls)
    r = rng("sn5")
    sel = {}
    sel["empty_random"] = sorted(r.sample(sorted(em.chip), 4))
    susp = em[em.risk == "suspicious_textured_or_dense_neighbours"].sort_values("chip")
    sel["empty_suspicious"] = sorted(r.sample(list(susp.chip), min(4, len(susp))))
    sparse = ne[ne.dens <= ne.dens.quantile(.1)]
    dense = ne[ne.dens >= ne.dens.quantile(.9)]
    occl = ne[(ne.dens >= ne.dens.median())].sort_values("veg_frac", ascending=False).head(25)
    sel["sparse"] = sorted(r.sample(sorted(sparse.chip), 4))
    sel["dense"] = sorted(r.sample(sorted(dense.chip), 4))
    sel["occlusion_veg_candidates"] = sorted(r.sample(sorted(occl.chip), 4))
    sel = {k: [int(x) for x in v] for k, v in sel.items()}
    q = d.set_index("chip")
    for k, v in sel.items():
        grid(v, [f"{k} chip{c} dens={q.dens[c]:.1f}km/km2 veg={q.veg_frac[c]:.2f} nodata={q.nodata_all_frac[c]:.2f}" for c in v],
             f"sn5_overlay_{k}.png")

    # ---- rasterization diagnostics (temporary, in-memory only)
    chips = {"dense": sel["dense"][0], "sparse": sel["sparse"][0], "occlusion": sel["occlusion_veg_candidates"][0]}
    fig, axs = plt.subplots(3, len(WIDTHS) + 1, figsize=(3 * (len(WIDTHS) + 1), 9))
    diag = {}
    for row, (name, c) in enumerate(chips.items()):
        a, tr, lines = load(c)
        rgb = stretch_rgb(a)
        masks = {w: rasterize_buffered(lines, tr, a.shape[1:], w) for w in WIDTHS}
        cov = masks[6]
        ii = cov.astype(np.int32).cumsum(0).cumsum(1)
        best, by, bx = -1, 0, 0
        for y in range(0, 1300 - 400 + 1, 50):
            for x in range(0, 1300 - 400 + 1, 50):
                s = ii[y + 399, x + 399] - ii[y - 1, x + 399] * (y > 0) - ii[y + 399, x - 1] * (x > 0) + (ii[y - 1, x - 1] if x > 0 and y > 0 else 0)
                if s > best:
                    best, by, bx = s, y, x
        sl = (slice(by, by + 400), slice(bx, bx + 400))
        axs[row, 0].imshow(rgb[sl]); axs[row, 0].set_title(f"{name} chip{c} crop y{by} x{bx}", fontsize=8)
        for k, w in enumerate(WIDTHS):
            ov = rgb[sl].copy()
            m = masks[w][sl]
            ov[m] = 0.5 * ov[m] + 0.5 * np.array([1, 0, 0])
            axs[row, k + 1].imshow(ov); axs[row, k + 1].set_title(f"{w} m ({masks[w].mean()*100:.1f}% px)", fontsize=8)
        for ax in axs[row]:
            ax.axis("off")
        gray = rgb.mean(-1)
        diag[name] = dict(chip=c, coverage_pct={w: float(masks[w].mean() * 100) for w in WIDTHS},
                          shift_x_contrast_6m=shift_contrast(gray, masks[6], axis=1),
                          shift_y_contrast_6m=shift_contrast(gray, masks[6], axis=0), crop=[by, bx, 400])
    fig.tight_layout(); fig.savefig(OUT_FIG / "sn5_rasterization_buffers.png", dpi=60); plt.close(fig)

    # ---- alignment statistics over a deterministic sample of 30 nonempty chips
    samp = sorted(rng("sn5-align").sample(sorted(ne.chip), 30))
    covs = {w: [] for w in WIDTHS}
    peaks_x, peaks_y = [], []
    curves_x, curves_y = [], []
    for c in samp:
        a, tr, lines = load(c)
        gray = stretch_rgb(a).mean(-1)
        for w in WIDTHS:
            m = rasterize_buffered(lines, tr, a.shape[1:], w)
            covs[w].append(float(m.mean() * 100))
            if w == 6:
                sx = shift_contrast(gray, m, axis=1); sy = shift_contrast(gray, m, axis=0)
                curves_x.append(sx); curves_y.append(sy); peaks_x.append(max(sx, key=sx.get)); peaks_y.append(max(sy, key=sy.get))
    pc = lambda v: {"mean": float(np.mean(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
    dump_json(dict(selection=sel, empty_risk_classes=em.risk.value_counts().to_dict(),
                   empty_risk_ids={k: [int(x) for x in g.chip] for k, g in em.groupby("risk")} if False else
                   {k: [int(x) for x in g.chip][:15] for k, g in em.groupby("risk")},
                   nonempty_with_gt5pct_nodata=int(((d.n_features > 0) & (d.nodata_all_frac >= .05)).sum()),
                   raster_diagnostics=diag, alignment_sample=samp,
                   coverage_pct_by_width_sample30={str(w): pc(v) for w, v in covs.items()},
                   best_shift_px_x_6m=dict(zip(*np.unique(peaks_x, return_counts=True))) and
                       {int(k): int(v) for k, v in zip(*np.unique(peaks_x, return_counts=True))},
                   mean_contrast_curve_x_6m={int(k): float(np.mean([c[k] for c in curves_x])) for k in curves_x[0]},
                   mean_contrast_curve_y_6m={int(k): float(np.mean([c[k] for c in curves_y])) for k in curves_y[0]},
                   best_shift_px_y_6m={int(k): int(v) for k, v in zip(*np.unique(peaks_y, return_counts=True))}),
              "sn5_visual_and_raster_diagnostics.json")
    print("done", sel)


if __name__ == "__main__":
    main()
