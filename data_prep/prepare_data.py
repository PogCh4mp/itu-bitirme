"""Build a clean, leak-free, upload-ready copy of the FruitNet dataset.

What it does
  1. Maps the 15 source folders to (fruit, quality) labels ("Lemon" in Mixed -> lime).
  2. Downsizes the few huge images (up to 8000x6000) to the dataset's native 256 px,
     so resolution can't act as a class cue. Already-small files are copied byte-for-byte.
  3. Groups near-duplicates (pre-augmented gray/colour copies, burst shots) by
       - filename stem (IMG..._01_27212 -> IMG...),
       - correlation of normalised 32x32 grayscale thumbnails >= --sim-thresh.
     0.97 is above the highest similarity ever seen between two images of *different*
     classes (0.964), so anything that close is treated as the same photo.
  4. Stratified *group* split into train/val/test so no group crosses splits.
  5. Writes manifest.csv, labels.json, split_report.json, and optionally a zip.

Usage
  python prepare_data.py --src "../../b6fftwbr2v-3/Processed Images_Fruits" --out ../data/fruitnet_clean --zip
"""

import argparse
import csv
import json
import os
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

FRUITS = ["apple", "banana", "lime", "orange", "pomegranate"]
QUALITIES = ["good", "mixed", "bad"]

FOLDER_MAP = {
    "Good Quality_Fruits/Apple_Good": ("apple", "good"),
    "Good Quality_Fruits/Banana_Good": ("banana", "good"),
    "Good Quality_Fruits/Lime_Good": ("lime", "good"),
    "Good Quality_Fruits/Orange_Good": ("orange", "good"),
    "Good Quality_Fruits/Pomegranate_Good": ("pomegranate", "good"),
    "Bad Quality_Fruits/Apple_Bad": ("apple", "bad"),
    "Bad Quality_Fruits/Banana_Bad": ("banana", "bad"),
    "Bad Quality_Fruits/Lime_Bad": ("lime", "bad"),
    "Bad Quality_Fruits/Orange_Bad": ("orange", "bad"),
    "Bad Quality_Fruits/Pomegranate_Bad": ("pomegranate", "bad"),
    "Mixed Qualit_Fruits/Apple": ("apple", "mixed"),
    "Mixed Qualit_Fruits/Banana": ("banana", "mixed"),
    "Mixed Qualit_Fruits/Lemon": ("lime", "mixed"),
    "Mixed Qualit_Fruits/Orange": ("orange", "mixed"),
    "Mixed Qualit_Fruits/Pomegranate": ("pomegranate", "mixed"),
}

AUG_SUFFIX = re.compile(r"_\d{5}$")  # pre-augmented copies: 20190820_153104_25443
BURST_SUFFIX = re.compile(r"_\d{1,2}$")  # burst/duplicate shots: IMG_..._1, IMG..._01


def stem_key(name):
    stem = os.path.splitext(name)[0]
    stem = AUG_SUFFIX.sub("", stem)
    stem = BURST_SUFFIX.sub("", stem)
    return stem


def thumb_vec(im):
    """Zero-mean, unit-norm 32x32 grayscale thumbnail: dot product = correlation."""
    a = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def process(args):
    src_path, dst_path, max_side = args
    im = Image.open(src_path)
    orig_w, orig_h = im.size
    orig_mode = im.mode
    orientation = im.getexif().get(0x0112, 1)
    if max(im.size) > 4 * max_side:
        im.draft("RGB", (max_side, max_side))  # fast JPEG downscale for huge files
    im = ImageOps.exif_transpose(im)
    rgb = im.convert("RGB")
    arr = np.asarray(rgb.resize((64, 64)), dtype=np.int16)
    is_gray = orig_mode == "L" or (
        np.abs(arr[..., 0] - arr[..., 1]).mean() < 2 and np.abs(arr[..., 1] - arr[..., 2]).mean() < 2
    )
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    needs_reencode = max(orig_w, orig_h) > max_side or orientation != 1 or orig_mode not in ("RGB", "L")
    if needs_reencode:
        rgb.thumbnail((max_side, max_side), Image.LANCZOS)
        rgb.save(dst_path, quality=92)
        out_w, out_h = rgb.size
    else:
        shutil.copyfile(src_path, dst_path)
        out_w, out_h = orig_w, orig_h
    return dict(
        is_gray=int(is_gray),
        orig_w=orig_w,
        orig_h=orig_h,
        w=out_w,
        h=out_h,
        reencoded=int(needs_reencode),
        thumb=thumb_vec(rgb),
    )


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_groups(rows, sim_thresh):
    uf = UnionFind(len(rows))
    by_folder = defaultdict(list)
    for i, r in enumerate(rows):
        by_folder[r["folder"]].append(i)

    links = Counter()
    for idxs in by_folder.values():
        first = {}
        for i in idxs:
            k = stem_key(rows[i]["name"])
            if k in first:
                uf.union(first[k], i)
                links["stem"] += 1
            else:
                first[k] = i
        X = np.stack([rows[i]["thumb"] for i in idxs])
        S = np.triu(X @ X.T, k=1)
        for a, b in zip(*np.nonzero(S >= sim_thresh)):
            uf.union(idxs[a], idxs[b])
            links["similar"] += 1

    # near-identical images in *different* folders would be label noise: report only
    X = np.stack([r["thumb"] for r in rows])
    folders = np.array([r["folder"] for r in rows])
    cross = []
    for s0 in range(0, len(rows), 2048):
        S = X[s0 : s0 + 2048] @ X.T
        for a, b in zip(*np.nonzero(S >= sim_thresh)):
            i = s0 + a
            if i < b and folders[i] != folders[b]:
                cross.append((rows[i]["src"], rows[b]["src"], round(float(S[a, b]), 3)))

    roots = {}
    for i in range(len(rows)):
        rows[i]["group"] = roots.setdefault(uf.find(i), len(roots))
    return dict(links), cross


def split_groups(rows, val_frac, test_frac, seed):
    n_splits = 20
    y = [r["label15"] for r in rows]
    g = [r["group"] for r in rows]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_test = round(test_frac * n_splits)
    n_val = round(val_frac * n_splits)
    for fold, (_, idx) in enumerate(sgkf.split(np.zeros(len(rows)), y, g)):
        split = "test" if fold < n_test else "val" if fold < n_test + n_val else "train"
        for i in idx:
            rows[i]["split"] = split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="path to 'Processed Images_Fruits'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-side", type=int, default=256)
    ap.add_argument("--sim-thresh", type=float, default=0.97, help="thumbnail correlation for near-dups")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip for Colab/Kaggle upload")
    args = ap.parse_args()

    rows, jobs = [], []
    for folder, (fruit, quality) in FOLDER_MAP.items():
        d = os.path.join(args.src, folder)
        if not os.path.isdir(d):
            raise SystemExit(f"missing folder: {d}")
        for name in sorted(os.listdir(d)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            rel = f"images/{fruit}_{quality}/{os.path.splitext(name)[0]}.jpg"
            rows.append(
                dict(
                    path=rel,
                    fruit=fruit,
                    quality=quality,
                    fruit_id=FRUITS.index(fruit),
                    quality_id=QUALITIES.index(quality),
                    label15=FRUITS.index(fruit) * len(QUALITIES) + QUALITIES.index(quality),
                    folder=folder,
                    name=name,
                    src=f"{folder}/{name}",
                    is_aug_copy=int(bool(AUG_SUFFIX.search(os.path.splitext(name)[0]))),
                )
            )
            jobs.append((os.path.join(d, name), os.path.join(args.out, rel), args.max_side))

    print(f"processing {len(jobs)} images ...")
    with Pool() as pool:
        for r, info in zip(rows, pool.imap(process, jobs, chunksize=64)):
            r.update(info)

    links, cross = build_groups(rows, args.sim_thresh)
    split_groups(rows, args.val, args.test, args.seed)

    cols = ["path", "fruit", "quality", "fruit_id", "quality_id", "label15", "split", "group",
            "is_gray", "is_aug_copy", "reencoded", "orig_w", "orig_h", "w", "h", "src"]
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump({"fruits": FRUITS, "qualities": QUALITIES}, f, indent=2)

    table = defaultdict(Counter)
    for r in rows:
        table[f"{r['fruit']}_{r['quality']}"][r["split"]] += 1
    group_sizes = Counter(Counter(r["group"] for r in rows).values())
    report = dict(
        n_images=len(rows),
        n_groups=len({r["group"] for r in rows}),
        group_links=links,
        largest_groups=sorted(group_sizes.items())[-5:],
        n_gray=sum(r["is_gray"] for r in rows),
        gray_by_class=dict(Counter(f"{r['fruit']}_{r['quality']}" for r in rows if r["is_gray"])),
        n_aug_copies=sum(r["is_aug_copy"] for r in rows),
        n_reencoded=sum(r["reencoded"] for r in rows),
        cross_folder_near_dups=cross[:50],
        n_cross_folder_near_dups=len(cross),
        split_counts={k: dict(v) for k, v in sorted(table.items())},
        settings=vars(args),
    )
    with open(os.path.join(args.out, "split_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # leak check: no group in more than one split
    g2s = defaultdict(set)
    for r in rows:
        g2s[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in g2s.values()), "group leaked across splits"

    print(f"\n{'class':20s} {'train':>6s} {'val':>6s} {'test':>6s}")
    for k, v in sorted(table.items()):
        print(f"{k:20s} {v['train']:6d} {v['val']:6d} {v['test']:6d}")
    tot = Counter(r["split"] for r in rows)
    print(f"{'TOTAL':20s} {tot['train']:6d} {tot['val']:6d} {tot['test']:6d}")
    print(f"\ngroups: {report['n_groups']}  links: {links}  grayscale: {report['n_gray']}  "
          f"cross-folder near-dups: {len(cross)}")

    if args.zip:
        zpath = args.out.rstrip("/") + ".zip"
        print(f"writing {zpath} ...")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # jpgs don't compress
            for dp, _, fs in os.walk(args.out):
                for fn in fs:
                    if fn == ".DS_Store":
                        continue
                    full = os.path.join(dp, fn)
                    z.write(full, os.path.relpath(full, os.path.dirname(args.out.rstrip("/"))))
        print(f"zip size: {os.path.getsize(zpath) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
