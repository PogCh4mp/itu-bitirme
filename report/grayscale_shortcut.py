"""Does the deployed model use "no colour" as a shortcut for good pomegranate?

In FruitNet every grayscale image is a good pomegranate (thesis §3.2.1). Training applied random grayscale to all
classes to neutralise this (§4.3). This script tests it directly: every *colour* test image is converted to grayscale
(PIL "L", replicated to RGB) and run through the deployed INT8 model. If the shortcut had been learned, images of other
classes would flip to "pomegranate / good".

    .venv/bin/python report/grayscale_shortcut.py [--bundle runs/v1/bundle] [--variant effnet_lite0_int8]
    -> report/results/grayscale_shortcut.md + .csv   (accuracy on ARM, FruitNet test split)
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi_app"))
from fruitqc_engine import Bundle, Engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default=str(ROOT / "runs/v1/bundle"))
ap.add_argument("--variant", default="effnet_lite0_int8")
ap.add_argument("--data", default=str(ROOT / "data/fruitnet_clean"))
args = ap.parse_args()

bundle = Bundle(args.bundle)
engine = Engine(bundle, args.variant, threads=4)
data = Path(args.data)
rows = [r for r in csv.DictReader(open(data / "manifest.csv")) if r["split"] == "test" and r["is_gray"] == "0"]
print(f"{len(rows)} colour test images, variant {args.variant}")


def answer(img):
    _, x = engine.prepare(img)
    pf, pq, _, _, energy = engine.predict(x)
    return bundle.fruits[int(pf.argmax())], bundle.qualities[int(pq.argmax())], energy


stats = defaultdict(Counter)  # class -> counts
out = []
for i, r in enumerate(rows):
    cls = f"{r['fruit']}/{r['quality']}"
    im = Image.open(data / r["path"]).convert("RGB")
    fc, qc, ec = answer(im)
    fg, qg, eg = answer(im.convert("L").convert("RGB"))
    s = stats[cls]
    s["n"] += 1
    s["colour_right"] += (fc, qc) == (r["fruit"], r["quality"])
    s["gray_right"] += (fg, qg) == (r["fruit"], r["quality"])
    s["gray_fruit_right"] += fg == r["fruit"]
    s["gray_to_pom_good"] += (fg, qg) == ("pomegranate", "good")
    s["gray_to_pom"] += fg == "pomegranate"
    out.append(dict(path=r["path"], true=cls, colour=f"{fc}/{qc}", gray=f"{fg}/{qg}",
                    energy_colour=round(ec, 3), energy_gray=round(eg, 3)))
    if (i + 1) % 300 == 0:
        print(f"  {i + 1}/{len(rows)}")

res = ROOT / "report/results"
with open(res / "grayscale_shortcut.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

tot = Counter()
for s in stats.values():
    tot.update(s)
others = Counter()
for c, s in stats.items():
    if c != "pomegranate/good":
        others.update(s)
pct = lambda a, b: f"{100 * a / b:.1f} %" if b else "–"
lines = [
    f"# Grayscale-shortcut test — {args.variant}, FruitNet test split, colour images only, measured on ARM",
    "",
    "Each colour test image is converted to grayscale and classified again. A learned \"no colour → good pomegranate\"",
    "shortcut would show up as other classes flipping to pomegranate/good.",
    "",
    "| class | images | both right (colour) | both right (gray) | fruit right (gray) | gray → pomegranate | gray → pomegranate/good |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for c in sorted(stats):
    s = stats[c]
    lines.append(f"| {c} | {s['n']} | {pct(s['colour_right'], s['n'])} | {pct(s['gray_right'], s['n'])} | "
                 f"{pct(s['gray_fruit_right'], s['n'])} | {pct(s['gray_to_pom'], s['n'])} | {pct(s['gray_to_pom_good'], s['n'])} |")
for name, s in (("**all except pomegranate/good**", others), ("**all**", tot)):
    lines.append(f"| {name} | {s['n']} | {pct(s['colour_right'], s['n'])} | {pct(s['gray_right'], s['n'])} | "
                 f"{pct(s['gray_fruit_right'], s['n'])} | {pct(s['gray_to_pom'], s['n'])} | {pct(s['gray_to_pom_good'], s['n'])} |")
flips = Counter(o["gray"] for o in out if o["true"] != "pomegranate/good" and o["gray"] != o["true"])
lines += ["", "Most frequent wrong answers on grayscale images of the other classes: "
          + ", ".join(f"{k} ({v})" for k, v in flips.most_common(6))]
(res / "grayscale_shortcut.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
