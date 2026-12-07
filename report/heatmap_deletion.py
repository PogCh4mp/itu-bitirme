"""Deletion test of the deployed model's heatmaps on the held-out test set: are the regions the maps highlight the ones
the model actually uses?

    .venv/bin/python report/heatmap_deletion.py [--limit N]

For every test image and each head, the closed-form Grad-CAM map (7 x 7) of the predicted class is computed. The k
most highlighted cells are then replaced by a blurred copy of the image (blurring removes detail and colour edges but
keeps the image looking like a photograph), and the model is run again. The same is done with k cells chosen at random
(3 draws). If the maps are faithful, deleting the highlighted cells lowers the predicted class's probability and
changes the answer more than deleting random cells of the same area. Probabilities are raw (T = 1).
Pre-processing is that of run_all_models.py. Writes report/results/heatmap_deletion.{md,csv,json}.
"""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi_app"))
from fruitqc_engine import Bundle, Engine, cam_maps, softmax  # noqa: E402

DATA, OUT = ROOT / "data/fruitnet_clean", Path(__file__).parent / "results"
DEPLOYED = "effnet_lite0_int8"
FRACTIONS = (0.1, 0.2, 0.4)  # share of the 7 x 7 = 49 cells deleted: 5, 10, 20 cells
RANDOM_DRAWS = 3

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="only the first N test images (0 = all)")
args = ap.parse_args()

bundle = Bundle(ROOT / "runs/v1/bundle")
eng = Engine(bundle, DEPLOYED, threads=4)
Wf, Wq = eng.heads
rows = [r for r in csv.DictReader(open(DATA / "manifest.csv")) if r["split"] == "test"]
if args.limit:
    rows = rows[:args.limit]
rng = np.random.default_rng(0)


def run(x):
    lf, lq, A = eng.session.run(["fruit_logits", "quality_logits", "features"], {"image": x})
    return softmax(lf[0]), softmax(lq[0]), A[0]


def delete_cells(img, blurred, cells, grid):
    out = img.copy()
    s = img.shape[0] // grid
    for c in cells:
        r, q = divmod(int(c), grid)
        out[r * s:(r + 1) * s, q * s:(q + 1) * s] = blurred[r * s:(r + 1) * s, q * s:(q + 1) * s]
    return out


heads = {"fruit": (Wf, 0), "quality": (Wq, 1)}
# per head, fraction, kind -> lists of (prob drop, answer changed)
res = {h: {f: {"cam": [], "random": []} for f in FRACTIONS} for h in heads}
for i, r in enumerate(rows):
    pil = Image.open(DATA / r["path"]).convert("RGB").resize((224, 224), Image.BILINEAR)
    img = np.asarray(pil)
    blurred = np.asarray(pil.filter(ImageFilter.GaussianBlur(8)))
    probs = run(img[None])
    A = probs[2]
    grid = A.shape[-1]
    for h, (W, k) in heads.items():
        p0 = probs[k]
        c = int(p0.argmax())
        cam = cam_maps(A, W[c:c + 1], "gradcam")[0].ravel()
        order = np.argsort(-cam)
        for f in FRACTIONS:
            n = max(1, round(f * grid * grid))
            p = run(delete_cells(img, blurred, order[:n], grid)[None])[k]
            res[h][f]["cam"].append((p0[c] - p[c], int(p.argmax() != c)))
            for _ in range(RANDOM_DRAWS):
                p = run(delete_cells(img, blurred, rng.choice(grid * grid, n, replace=False), grid)[None])[k]
                res[h][f]["random"].append((p0[c] - p[c], int(p.argmax() != c)))
    if (i + 1) % 250 == 0:
        print(f"  {i + 1}/{len(rows)}", flush=True)

summary, table = {}, []
for h in heads:
    for f in FRACTIONS:
        cam, rnd = np.array(res[h][f]["cam"]), np.array(res[h][f]["random"])
        s = {"cells": max(1, round(f * 49)), "cam_drop": float(cam[:, 0].mean()), "random_drop": float(rnd[:, 0].mean()),
             "cam_changed": float(cam[:, 1].mean()), "random_changed": float(rnd[:, 1].mean())}
        summary[f"{h}@{f}"] = s
        table.append((h, f, s))

OUT.mkdir(exist_ok=True)
info = {"variant": DEPLOYED, "images": len(rows), "machine": f"{platform.system()} {platform.machine()}",
        "baseline": "Gaussian blur radius 8 px", "random_draws": RANDOM_DRAWS, "results": summary}
(OUT / "heatmap_deletion.json").write_text(json.dumps(info, indent=2))
with open(OUT / "heatmap_deletion.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["head", "fraction", "cells", "cam_drop", "random_drop", "cam_changed", "random_changed"])
    for h, f, s in table:
        w.writerow([h, f, s["cells"], s["cam_drop"], s["random_drop"], s["cam_changed"], s["random_changed"]])
md = [f"# Heatmap deletion test — {DEPLOYED}, FruitNet test split ({len(rows)} images), measured on {info['machine']}\n",
      "The k most highlighted cells of the closed-form Grad-CAM map (7 × 7) of the predicted class are replaced by a "
      f"blurred copy of the image; the same with k random cells ({RANDOM_DRAWS} draws). Probabilities at T = 1.\n",
      "| head | cells deleted | prob. drop, Grad-CAM cells | prob. drop, random cells | answer changed, Grad-CAM | answer changed, random |",
      "|---|---|---|---|---|---|"]
for h, f, s in table:
    md.append(f"| {h} | {s['cells']} of 49 ({f:.0%}) | {s['cam_drop']:.3f} | {s['random_drop']:.3f} | "
              f"{s['cam_changed']:.1%} | {s['random_changed']:.1%} |")
(OUT / "heatmap_deletion.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
