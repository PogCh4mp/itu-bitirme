"""Fit the "unfamiliar image" thresholds for every explainable variant and write <bundle>/unfamiliar.json.

    python fit_unfamiliar.py --bundle ../runs/v1/bundle --data ../data/fruitnet_clean [--percentile 99] [--every 2]

The score is energy = -logsumexp(fruit_logits) (see fruitqc_engine.energy_score). The threshold is the given percentile
of the score over the validation images, i.e. with 99 about 1 % of genuine fruit photos get flagged, while plain walls,
charts, noise and shuffled pictures score far higher. Run it on an ARM machine for the INT8 variants (x86 INT8 differs).
The sanity columns show what share of some synthetic non-fruit images is flagged; they should be close to 100 %.
"""

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fruitqc_engine import Bundle, Engine  # noqa: E402


def synthetic_non_fruit(rng, n=20, size=480):
    solid = [Image.new("RGB", (size, size), tuple(int(c) for c in col)) for col in rng.integers(0, 255, (n, 3))]
    noise = [Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)) for _ in range(n)]
    ramps = [Image.fromarray(np.tile(np.linspace(a, b, size)[:, None, None], (1, size, 3)).astype(np.uint8))
             for a, b in rng.integers(60, 220, (n, 2))]
    return {"solid colours": solid, "noise": noise, "wall-like gradients": ramps}


def energies(engine, images):
    out = []
    for im in images:
        _, x = engine.prepare(im)
        out.append(engine.predict(x)[4])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="bundle")
    ap.add_argument("--data", required=True, help="fruitnet_clean folder (manifest.csv + images)")
    ap.add_argument("--percentile", type=float, default=99.0, help="share of validation fruit photos kept below the threshold")
    ap.add_argument("--every", type=int, default=1, help="use every n-th validation image (faster)")
    ap.add_argument("--variants", help="comma-separated subset (default: all explainable variants)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    bundle = Bundle(args.bundle)
    data = Path(args.data)
    rows = [r for r in csv.DictReader(open(data / "manifest.csv")) if r["split"] == "val"][::args.every]
    if any(r["fruit"] not in bundle.fruits or r["quality"] not in bundle.qualities for r in rows):
        raise SystemExit(f"{data} has classes this model does not know; use the matching dataset (v2 models: data/fruitnet_4x2)")
    print(f"loading {len(rows)} validation images ...", flush=True)
    val = [Image.open(data / r["path"]).convert("RGB") for r in rows]
    synthetic = synthetic_non_fruit(np.random.default_rng(0))
    names = args.variants.split(",") if args.variants else bundle.explainable_variants()

    out = {"score": "energy = -logsumexp(fruit_logits); higher = less familiar", "percentile": args.percentile,
           "fit": {"data": str(data), "n_val": len(rows), "machine": f"{platform.system()} {platform.machine()}",
                   "date": datetime.now().isoformat(timespec="seconds")}, "variants": {}}
    print(f"{'variant':24s} {'threshold':>9s} {'val median':>10s} {'val flagged':>11s}  " + "  ".join(f"{k:>19s}" for k in synthetic))
    for name in names:
        t0 = time.time()
        engine = Engine(bundle, name, args.threads)
        ev = energies(engine, val)
        thr = float(np.percentile(ev, args.percentile))
        checks = {k: float(np.mean(energies(engine, ims) > thr)) for k, ims in synthetic.items()}
        out["variants"][name] = dict(threshold=round(thr, 4), val_median=round(float(np.median(ev)), 4),
                                     val_flagged=round(float(np.mean(ev > thr)), 4), synthetic_flagged=checks)
        print(f"{name:24s} {thr:9.3f} {np.median(ev):10.3f} {np.mean(ev > thr):11.1%}  "
              + "  ".join(f"{v:19.0%}" for v in checks.values()) + f"   ({time.time() - t0:.0f}s)", flush=True)

    target = bundle.root / "unfamiliar.json"
    target.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {target}")


if __name__ == "__main__":
    main()
