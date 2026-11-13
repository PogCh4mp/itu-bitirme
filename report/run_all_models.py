"""Run every model in the bundle over the held-out test set on this machine and write the tables for the progress report.

    .venv/bin/python report/run_all_models.py

Writes report/results/: all_models.{csv,md}, deployed_per_class.md, mistakes.csv, mistakes.jpg, run_info.json
The test set is the leak-free split made by data_prep/prepare_data.py (near-duplicate photos never cross splits).
"""

import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BUNDLE, DATA, OUT = ROOT / "runs/v1/bundle", ROOT / "data/fruitnet_clean", Path(__file__).parent / "results"
DEPLOYED = "effnet_lite0_int8"
OUT.mkdir(exist_ok=True)

labels = json.loads((DATA / "labels.json").read_text())
FR, QU = labels["fruits"], labels["qualities"]
GOOD, MIXED, BAD = QU.index("good"), QU.index("mixed"), QU.index("bad")
meta = json.loads((BUNDLE / "bundle.json").read_text())

rows = [r for r in csv.DictReader(open(DATA / "manifest.csv")) if r["split"] == "test"]
print(f"loading {len(rows)} test images ...", flush=True)
X = np.stack([np.asarray(Image.open(DATA / r["path"]).convert("RGB").resize((224, 224), Image.BILINEAR)) for r in rows])
yf = np.array([int(r["fruit_id"]) for r in rows])
yq = np.array([int(r["quality_id"]) for r in rows])
gid = np.unique([int(r["group"]) for r in rows], return_inverse=True)[1]  # photo groups, for the bootstrap
G = gid.max() + 1


def macro_f1(y, p, n):
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float(f1[cm.sum(1) > 0].mean())


def bootstrap_exact(correct, n=1000, seed=42):
    """95 % range of the exact-match rate, resampling whole photo groups (near-duplicates stay together)."""
    rng = np.random.default_rng(seed)
    per_group_n = np.bincount(gid, minlength=G).astype(float)
    per_group_ok = np.bincount(gid, weights=correct, minlength=G)
    draws = rng.integers(0, G, (n, G))
    est = per_group_ok[draws].sum(1) / per_group_n[draws].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def run(path, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(BUNDLE / path), so, providers=["CPUExecutionProvider"])
    out = [s.run(["fruit_logits", "quality_logits"], {"image": X[i:i + 32]}) for i in range(0, len(X), 32)]
    pf, pq = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    for _ in range(5):
        s.run(None, {"image": X[:1]})
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        s.run(None, {"image": X[:1]})
        ts.append((time.perf_counter() - t0) * 1000)
    return pf, pq, float(np.median(ts))


results, preds = [], {}
for v in meta["variants"]:
    print(f"  {v['name']} ...", flush=True)
    lf, lq, ms = run(v["onnx"])
    pf, pq = lf.argmax(1), lq.argmax(1)
    ok = (pf == yf) & (pq == yq)
    lo, hi = bootstrap_exact(ok)
    ext = (yq == GOOD) | (yq == BAD)
    pruned = v["experiment"].rsplit("_p", 1)[-1] if "_p" in v["experiment"] else ""
    results.append(dict(
        variant=v["name"], model=v["title"], precision=v["precision"], pruned=f"{pruned} %" if pruned else "none",
        size_mb=v["size_mb"], params_m=v["params"] / 1e6, macs_g=v["macs"] / 1e9,
        exact=ok.mean(), exact_lo=lo, exact_hi=hi, fruit_acc=(pf == yf).mean(), quality_acc=(pq == yq).mean(),
        fruit_f1=macro_f1(yf, pf, len(FR)), quality_f1=macro_f1(yq, pq, len(QU)),
        bad_recall=(pq[yq == BAD] == BAD).mean(),
        good_bad_swap=(((yq == GOOD) & (pq == BAD)) | ((yq == BAD) & (pq == GOOD)))[ext].mean(), ms_here=ms,
    ))
    preds[v["name"]] = (pf, pq, lf, lq)

cols = list(results[0])
with open(OUT / "all_models.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(results)

md = ["| model | precision | pruned | size (MB) | compute (G MACs) | both right [95 % range] | fruit F1 | quality F1 | bad fruit caught | good↔bad swaps | time here (ms) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in results:
    md.append(f"| {r['model']} | {r['precision']} | {r['pruned']} | {r['size_mb']:.1f} | {r['macs_g']:.2f} | "
              f"{r['exact']:.1%} [{r['exact_lo']:.1%}, {r['exact_hi']:.1%}] | {r['fruit_f1']:.3f} | {r['quality_f1']:.3f} | "
              f"{r['bad_recall']:.1%} | {r['good_bad_swap']:.2%} | {r['ms_here']:.1f} |")
(OUT / "all_models.md").write_text("\n".join(md) + "\n")

# ---- deployed model in detail
pf, pq, lf, lq = preds[DEPLOYED]
ok = (pf == yf) & (pq == yq)
det = [f"# {DEPLOYED}: per-class results on {len(rows)} test images\n", "## Fruit\n", "| fruit | test images | recall | precision |", "|---|---|---|---|"]
for i, name in enumerate(FR):
    det.append(f"| {name} | {(yf == i).sum()} | {(pf[yf == i] == i).mean():.1%} | {(yf[pf == i] == i).mean():.1%} |")
det += ["\n## Quality\n", "| quality | test images | recall | precision |", "|---|---|---|---|"]
for i, name in enumerate(QU):
    det.append(f"| {name} | {(yq == i).sum()} | {(pq[yq == i] == i).mean():.1%} | {(yq[pq == i] == i).mean():.1%} |")
det += ["\n## Both right, per combination\n", "| fruit | good | mixed | bad |", "|---|---|---|---|"]
for i, name in enumerate(FR):
    cells = []
    for j in range(len(QU)):
        m = (yf == i) & (yq == j)
        cells.append(f"{ok[m].mean():.0%} ({ok[m].sum()}/{m.sum()})")
    det.append(f"| {name} | " + " | ".join(cells) + " |")
(OUT / "deployed_per_class.md").write_text("\n".join(det) + "\n")


def confusion(y, p, n):
    """rows = true class, columns = predicted class"""
    return np.bincount(y * n + p, minlength=n * n).reshape(n, n).tolist()


(OUT / "confusion_deployed.json").write_text(json.dumps(dict(
    model=DEPLOYED, test_images=len(rows), fruits=FR, qualities=QU,
    fruit=confusion(yf, pf, len(FR)), quality=confusion(yq, pq, len(QU))), indent=2))

# ---- the mistakes of the deployed model
wrong = np.nonzero(~ok)[0]
conf = lambda i: float(np.exp(lf[i] - lf[i].max())[pf[i]] / np.exp(lf[i] - lf[i].max()).sum() * (np.exp(lq[i] - lq[i].max())[pq[i]] / np.exp(lq[i] - lq[i].max()).sum()))
with open(OUT / "mistakes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "true_fruit", "true_quality", "predicted_fruit", "predicted_quality", "confidence"])
    for i in wrong:
        w.writerow([rows[i]["path"], FR[yf[i]], QU[yq[i]], FR[pf[i]], QU[pq[i]], f"{conf(i):.2f}"])
T = 200
cells = list(wrong[:20])
sheet = Image.new("RGB", (T * 5, (T + 34) * ((len(cells) + 4) // 5)), "white")
d = ImageDraw.Draw(sheet)
for k, i in enumerate(cells):
    im = Image.open(DATA / rows[i]["path"]).convert("RGB")
    im.thumbnail((T, T))
    x, y = (k % 5) * T, (k // 5) * (T + 34)
    sheet.paste(im, (x, y))
    d.text((x + 3, y + T + 2), f"true: {FR[yf[i]]} / {QU[yq[i]]}", fill=(0, 100, 0))
    d.text((x + 3, y + T + 16), f"said: {FR[pf[i]]} / {QU[pq[i]]}", fill=(180, 0, 0))
sheet.save(OUT / "mistakes.jpg", quality=88)

(OUT / "run_info.json").write_text(json.dumps(dict(
    date=datetime.now().isoformat(timespec="seconds"), machine=f"{platform.system()} {platform.machine()}",
    onnxruntime=ort.__version__, test_images=len(rows), photo_groups=int(G), deployed=DEPLOYED,
    mistakes_deployed=int(len(wrong)), bundle_created=meta["created"]), indent=2))
print(f"\ndone -> {OUT}/  ({len(wrong)} mistakes for {DEPLOYED})")
