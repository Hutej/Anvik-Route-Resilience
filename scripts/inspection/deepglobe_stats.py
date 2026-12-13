"""deepglobe_stats.py

WHAT IT DOES
    DeepGlobe road extraction (train 6226 / valid 1243 / test 1101). Read-only.
      * metadata.csv / class_dict.csv: columns, split counts, id uniqueness, id ranges,
        id overlap between splits, paths exist, masks only for train.
      * every image header (size/mode); md5 exact duplicates; 256-bit difference hash
        (dhash) for near-duplicate pairs (hamming <= 8), also across splits.
      * every train mask: mode, unique pixel values, binary/RGB encoding, road fraction,
        empty/full anomalies, exact duplicate masks.
      * overlay figure of 6 deterministic samples and an x/y shift alignment test on 30
        masks.  Valid/test are only inspected as images and never given labels.

WHY IT IS NEEDED
    Confirms how the masks are encoded, whether metadata can support leakage-resistant
    splitting (it cannot: no geographic/scene ids), and whether duplicates exist.

RUN
    cd /home/hutej/Projects/anvik
    venv/bin/python scripts/inspection/deepglobe_stats.py    # ~8 min (decodes 6226 masks)

OUTPUT
    data/manifests/inspection/deepglobe_summary.json, deepglobe_train_road_coverage.csv
    outputs/inspection/deepglobe_overlays.png, deepglobe_road_coverage_hist.png
    Key results: all 1024x1024 RGB; masks 3-channel but strictly {0,255}; road coverage
    mean 4.2 % (0.15-29 %), no empty/full masks; no exact duplicates; 6 near-duplicate pairs
    (all within one split); alignment peak at 0 to -2 px.
"""
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUT_FIG, OUT_JSON, RAW, dump_json, ensure_dirs, rng, shift_contrast

G = RAW / "deepglobe"
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()


def dhash(im, n=16):
    im.draft("L", (128, 128))
    g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def main():
    ensure_dirs()
    meta = pd.read_csv(G / "metadata.csv")
    cls = pd.read_csv(G / "class_dict.csv")
    out = dict(class_dict=cls.to_dict("records"), metadata_columns=list(meta.columns),
               metadata_rows=len(meta), metadata_split_counts=meta.split.value_counts().to_dict(),
               metadata_mask_path_null_by_split=meta.groupby("split").mask_path.apply(lambda s: int(s.isna().sum())).to_dict(),
               metadata_id_unique=bool(meta.image_id.is_unique))
    ids = {}
    for sp in ("train", "valid", "test"):
        ids[sp] = meta[meta.split == sp].image_id.astype(int)
        out[f"id_range_{sp}"] = [int(ids[sp].min()), int(ids[sp].max())]
    out["metadata_paths_exist"] = bool(all((G / p).exists() for p in meta.sat_image_path))
    on_disk = {sp: sorted(f.name for f in (G / sp).iterdir()) for sp in ("train", "valid", "test")}
    out["on_disk_vs_metadata_images"] = {sp: [len([f for f in on_disk[sp] if f.endswith("_sat.jpg")]), int((meta.split == sp).sum())] for sp in on_disk}
    out["masks_on_disk"] = {sp: len([f for f in on_disk[sp] if f.endswith("_mask.png")]) for sp in on_disk}
    out["valid_test_rows_with_mask_path"] = int(meta[meta.split != "train"].mask_path.notna().sum())
    out["id_overlap_between_splits"] = {"train&valid": len(set(ids["train"]) & set(ids["valid"])),
                                        "train&test": len(set(ids["train"]) & set(ids["test"])),
                                        "valid&test": len(set(ids["valid"]) & set(ids["test"]))}
    # --- image headers (all splits), hashes
    hashes, keys, img_md5 = [], [], {}
    sizes, modes = Counter(), Counter()
    for r in meta.itertuples():
        p = G / r.sat_image_path
        with Image.open(p) as im:
            sizes[(r.split, im.size)] += 1
            modes[(r.split, im.mode)] += 1
            hashes.append(dhash(im))
        keys.append((r.split, r.image_id))
        img_md5.setdefault(md5(p), []).append(f"{r.split}/{r.image_id}")
    out["image_sizes"] = {f"{k[0]}:{k[1]}": v for k, v in sizes.items()}
    out["image_modes"] = {f"{k[0]}:{k[1]}": v for k, v in modes.items()}
    out["exact_duplicate_images"] = [v for v in img_md5.values() if len(v) > 1]
    # near duplicates (dhash hamming)
    H = np.array(hashes)
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    near = []
    for i in range(0, len(H), 256):
        d = pop[H[i:i + 256, None, :] ^ H[None, :, :]].sum(-1)
        ii, jj = np.where(d <= 8)
        for a, b in zip(ii, jj):
            if a + i < b:
                near.append((keys[a + i], keys[b], int(d[a, b])))
    out["near_duplicate_pairs_dhash256_le8"] = len(near)
    out["near_duplicate_cross_split_pairs"] = sum(1 for a, b, _ in near if a[0] != b[0])
    out["near_duplicate_sample"] = [[f"{a[0]}/{a[1]}", f"{b[0]}/{b[1]}", d] for a, b, d in near[:15]]
    # --- masks (train)
    tr = meta[meta.split == "train"].sort_values("image_id")
    cov, vals, mset, mmodes, msizes, mmd5 = [], Counter(), Counter(), Counter(), Counter(), {}
    for r in tr.itertuples():
        p = G / r.mask_path
        with Image.open(p) as im:
            mmodes[im.mode] += 1; msizes[im.size] += 1
            a = np.asarray(im)
        u, c = np.unique(a, return_counts=True)
        for x, y in zip(u.tolist(), c.tolist()):
            vals[x] += y
        mset[tuple(u.tolist()) if len(u) <= 4 else "many"] += 1
        g = a if a.ndim == 2 else a.max(-1)
        if a.ndim == 3:
            out["_rgb_channels_equal"] = bool(out.get("_rgb_channels_equal", True) and (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all())
        cov.append(float((g > 127).mean()))
        mmd5.setdefault(md5(p), []).append(int(r.image_id))
    cov = np.array(cov)
    tr = tr.assign(cov=cov)
    tr[["image_id", "cov"]].to_csv(OUT_JSON / "deepglobe_train_road_coverage.csv", index=False)
    out["masks"] = dict(modes=dict(mmodes), sizes={str(k): v for k, v in msizes.items()},
                        pixel_value_counts={int(k): int(v) for k, v in sorted(vals.items())},
                        unique_value_sets={str(k): v for k, v in mset.items()},
                        rgb_channels_identical=out.pop("_rgb_channels_equal", None),
                        coverage=dict(mean=float(cov.mean()), median=float(np.median(cov)),
                                      pcts={str(q): float(np.percentile(cov, q)) for q in (1, 5, 25, 75, 95, 99)},
                                      min=float(cov.min()), max=float(cov.max()),
                                      empty_masks=int((cov == 0).sum()), lt_0p1pct=int((cov < .001).sum()),
                                      gt_30pct=int((cov > .3).sum()), full_masks=int((cov > .99).sum()),
                                      hist_10bins=np.histogram(cov, bins=10, range=(0, cov.max()))[0].tolist()),
                        empty_mask_ids=tr[tr["cov"] == 0].image_id.head(20).tolist(),
                        duplicate_mask_groups_nonempty=[v for k, v in mmd5.items() if len(v) > 1 and
                                                         tr.set_index("image_id").loc[v[0], "cov"] > 0][:10])
    # --- overlays + alignment test
    r = rng("dg")
    pick = sorted(r.sample(list(tr.image_id), 4))
    low = tr[tr["cov"] > 0].sort_values("cov").head(30).image_id
    pick += [int(r.choice(sorted(low))), int(r.choice(sorted(tr[tr["cov"] > np.percentile(cov, 95)].image_id)))]
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    for ax, i in zip(axs.ravel(), pick):
        im = np.asarray(Image.open(G / "train" / f"{i}_sat.jpg").convert("RGB"))
        m = np.asarray(Image.open(G / "train" / f"{i}_mask.png").convert("L")) > 127
        ov = im.copy(); ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        ax.imshow(ov); ax.set_title(f"train {i} road={m.mean()*100:.1f}%", fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT_FIG / "deepglobe_overlays.png", dpi=70); plt.close(fig)
    samp = sorted(rng("dg-align").sample(list(tr[tr["cov"] > .02].image_id), 30))
    cx, cy = [], []
    for i in samp:
        gray = np.asarray(Image.open(G / "train" / f"{i}_sat.jpg").convert("L"), dtype=np.float32) / 255
        m = np.asarray(Image.open(G / "train" / f"{i}_mask.png").convert("L")) > 127
        cx.append(shift_contrast(gray, m, axis=1, ring=8)); cy.append(shift_contrast(gray, m, axis=0, ring=8))
    out["alignment_sample"] = samp
    out["alignment_mean_contrast_x"] = {int(k): float(np.mean([c[k] for c in cx])) for k in cx[0]}
    out["alignment_mean_contrast_y"] = {int(k): float(np.mean([c[k] for c in cy])) for k in cy[0]}
    out["overlay_ids"] = pick
    # histogram figure
    fig, ax = plt.subplots(figsize=(6, 3)); ax.hist(cov * 100, bins=60); ax.set_xlabel("road % of pixels (train masks)")
    fig.tight_layout(); fig.savefig(OUT_FIG / "deepglobe_road_coverage_hist.png", dpi=70); plt.close(fig)
    dump_json(out, "deepglobe_summary.json")
    print("done")


if __name__ == "__main__":
    main()
