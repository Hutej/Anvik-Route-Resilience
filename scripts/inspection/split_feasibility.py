"""split_feasibility.py

WHAT IT DOES
    Needs sn5_tiles.csv. Places the SpaceNet 5 tiles on their regular row/col grid and
    evaluates geographic split strategies WITHOUT writing any split files:
      * grid shape (49 x 30), contiguity (1 component), neighbouring-tile road-density
        correlation (0.76 => random tile splits would leak), density by latitude/longitude.
      * block-based splits (3,4,6,8,10 tiles per block) with 0 or 1 tile (~400 m) buffer,
        blocks assigned to train/val/test inside density-sorted groups (seeded, ~70/15/15).
      * a latitude-band alternative.
      Reports tiles kept, tiles per split, km of road, empty share and mean density.
      Draws a coverage map with the OSM Mumbai bbox and one candidate split.

WHY IT IS NEEDED
    Tells us whether geographically separated train/val/test regions are feasible and what
    buffer/block size to choose before the real split is made.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/split_feasibility.py   # seconds

OUTPUT
    data/manifests/inspection/sn5_split_feasibility.json
    outputs/inspection/sn5_geographic_coverage.png
    Key results: with a 1-tile buffer, 6x6 blocks keep 73 % of tiles, 8x8 keep 78 %,
    10x10 keep 85 %; latitude bands give very different densities per split.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import label, maximum_filter

from common import OUT_FIG, OUT_JSON, dump_json, ensure_dirs, rng

TARGET = dict(train=.70, val=.15, test=.15)


def grid(d):
    w = (d.right - d.left).median(); h = (d.top - d.bottom).median()
    c = (d.left - d.left.min()) / w; r = (d.top.max() - d.top) / h
    d = d.assign(col=np.round(c).astype(int), row=np.round(r).astype(int))
    return d, float(np.abs(c - d.col).max()), float(np.abs(r - d.row).max())


def summarize(d, col):
    out = {}
    for s, g in d.groupby(col):
        ne = g[g.n_features > 0]
        out[s] = dict(tiles=len(g), nonempty=len(ne), empty_frac=float((g.n_features == 0).mean()),
                      km_roads=float(g.road_len_m.sum() / 1000), mean_dens=float(g.dens.mean()),
                      mean_veg=float(g.veg_frac.mean()), mean_nodata=float(g.nodata_all_frac.mean()))
    return out


def block_split(d, k, buf, seed_tag):
    d = d.copy()
    d["bid"] = list(zip(d.row // k, d.col // k))
    B = d.groupby("bid").agg(n=("chip", "size"), dens=("dens", "mean")).reset_index()
    B = B[B.n >= max(2, k * k // 4)].sort_values("dens").reset_index(drop=True)
    r = rng(seed_tag)
    asg = {}
    group = 7  # one test + one val per ~7 density-sorted blocks (15%/15%)
    for i in range(0, len(B), group):
        ch = list(B.bid[i:i + group]); r.shuffle(ch)
        for j, b in enumerate(ch):
            asg[b] = "test" if j == 0 else "val" if j == 1 else "train"
    d["split"] = d.bid.map(asg).fillna("unassigned_small_block")
    # buffer: tiles within `buf` tiles (Chebyshev) of a tile of a different split
    R = d.row.max() + 1; C = d.col.max() + 1
    lab = {s: np.zeros((R, C), bool) for s in TARGET}
    for s in TARGET:
        g = d[d.split == s]; lab[s][g.row, g.col] = True
    near = {s: maximum_filter(lab[s], size=2 * buf + 1) if buf else lab[s] for s in TARGET}
    def is_buf(x):
        if x.split not in TARGET: return True
        return any(near[o][x.row, x.col] for o in TARGET if o != x.split)
    d["buffer"] = d.apply(is_buf, axis=1) if buf else d.split == "unassigned_small_block"
    d["final"] = np.where(d.buffer, "excluded_buffer", d.split)
    return d


def main():
    ensure_dirs()
    d = pd.read_csv(OUT_JSON / "sn5_tiles.csv")
    d["dens"] = d.road_len_m / 1000 / d.area_km2
    d, ex, ey = grid(d)
    occ = np.zeros((d.row.max() + 1, d.col.max() + 1), int); occ[d.row, d.col] = 1
    lab8, ncomp = label(occ, structure=np.ones((3, 3)))
    sizes = np.bincount(lab8[occ == 1])[1:]
    out = dict(grid=dict(rows=int(d.row.max() + 1), cols=int(d.col.max() + 1), tiles=len(d), occupancy=float(occ.mean()),
                         max_grid_rounding_error_cols_rows=[ex, ey], contiguous_components_8conn=int(ncomp),
                         component_sizes=sorted(sizes.tolist(), reverse=True)[:10],
                         tile_size_m_approx=[385, 404]),
               density_by_row_band={str(b): float(g.dens.mean()) for b, g in d.groupby(pd.cut(d.row, 6))},
               density_by_col_band={str(b): float(g.dens.mean()) for b, g in d.groupby(pd.cut(d.col, 6))},
               moran_like_neighbor_density_corr=None)
    # spatial autocorrelation of density between adjacent tiles (leakage risk if split randomly)
    G = np.full(occ.shape, np.nan); G[d.row, d.col] = d.dens
    a = np.concatenate([G[:, :-1].ravel(), G[:-1, :].ravel()]); b = np.concatenate([G[:, 1:].ravel(), G[1:, :].ravel()])
    ok = ~np.isnan(a) & ~np.isnan(b)
    out["moran_like_neighbor_density_corr"] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    strategies = {}
    best = None
    for k in (3, 4, 6, 8, 10):
        for buf in (0, 1):
            s = block_split(d, k, buf, f"split-k{k}-b{buf}")
            tot = len(d)
            summ = summarize(s, "final")
            strategies[f"blocks{k}x{k}_buffer{buf}"] = dict(
                tiles_kept_frac=float((~s.buffer).mean()),
                per_split=summ,
                kept_share={x: summ.get(x, {}).get("tiles", 0) / max((~s.buffer).sum(), 1) for x in TARGET})
            if (k, buf) == (6, 1):
                best = s
    # latitude-band alternative
    d["lat_rank"] = d.row
    q1, q2 = d.row.quantile(.15), d.row.quantile(.85)
    d["band"] = np.where(d.row <= q1, "test_north", np.where(d.row >= q2, "val_south", "train_middle"))
    strategies["lat_bands_15_70_15"] = dict(per_split=summarize(d, "band"))
    out["strategies"] = strategies
    out["proposal"] = dict(strategy="spatial blocks of 6x6 tiles (~2.3x2.4 km), blocks assigned within density-sorted groups of 7 "
                                    "(1 test, 1 val, 5 train), 1-tile (~400 m) buffer with excluded tiles; seed-based, not finalized",
                           per_split=summarize(best, "final"), block_counts=best.groupby("final").bid.nunique().to_dict())
    dump_json(out, "sn5_split_feasibility.json")

    fig, axs = plt.subplots(1, 2, figsize=(16, 9))
    cmap = {"train": "#4c72b0", "val": "#dd8452", "test": "#c44e52", "excluded_buffer": "#cccccc", "unassigned_small_block": "#999999"}
    for _, r in best.iterrows():
        axs[1].add_patch(Rectangle((r.left, r.bottom), r.right - r.left, r.top - r.bottom, fc=cmap[r.final], ec="none"))
    sc = axs[0].scatter((d.left + d.right) / 2, (d.top + d.bottom) / 2, c=d.dens, s=14, marker="s", cmap="viridis")
    plt.colorbar(sc, ax=axs[0], label="road density km/km2")
    axs[0].set_title("SN5 Mumbai tile footprints, road density (empty = 0)")
    axs[1].set_title("Candidate (non-final) block split: blue train, orange val, red test, grey excluded buffer")
    mum = (72.8634676, 19.0625372, 72.8919733, 19.0894137)
    for ax in axs:
        ax.add_patch(Rectangle(mum[:2], mum[2] - mum[0], mum[3] - mum[1], fill=False, ec="magenta", lw=1.5))
        ax.set_xlim(d.left.min() - .002, d.right.max() + .002); ax.set_ylim(d.bottom.min() - .002, d.top.max() + .006)
        ax.set_aspect(1 / np.cos(np.radians(19))); ax.set_xlabel("lon"); ax.set_ylabel("lat")
    axs[0].text(mum[0], mum[3] + .001, "OSM mumbai_demo bbox", color="magenta", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT_FIG / "sn5_geographic_coverage.png", dpi=60); plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
