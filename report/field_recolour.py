"""Exploratory: would a software colour correction have changed the model's answers on the first field photos?

The 18 labelled captures of 2026-10-19 (from the pi-data backup) are re-run through today's engine (temperature floor,
UNFAMILIAR check) with four fixed variants, chosen before looking at the results and all reported:
  none       - the crop as stored
  greyworld  - per-image grey-world white balance in linear light (assumes the average of the picture is grey)
  ring       - gains that make the outer ring of the crop neutral (assumes a grey background); skipped when the ring
               is too dark to measure (black background)
  grayscale  - colour removed entirely; if an error survives this, its cause is not colour and no white balance fixes it
This is NOT the dashboard's white calibration (that needs white paper in the scene's own light). Nothing in the capture
folder is modified.

    .venv/bin/python report/field_recolour.py --captures <folder with session_log.csv> [--out report/results]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pi_app"))
from fruitqc_engine import Bundle, Engine  # noqa: E402
from sources import linear_to_srgb, srgb_to_linear  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--captures", required=True)
ap.add_argument("--bundle", default=str(ROOT / "runs/v1/bundle"))
ap.add_argument("--variant", default="effnet_lite0_int8")
ap.add_argument("--out", default=str(ROOT / "report/results"))
args = ap.parse_args()

bundle = Bundle(args.bundle)
engine = Engine(bundle, args.variant, threads=4)
cap = Path(args.captures)
rows = [r for r in csv.DictReader(open(cap / "session_log.csv")) if r["true_fruit"] in bundle.fruits]


def gains_apply(img, r, b):
    return linear_to_srgb(srgb_to_linear(img) * np.array([r, 1.0, b]))


def greyworld(img):
    m = srgb_to_linear(img).reshape(-1, 3).mean(0)
    return gains_apply(img, m[1] / m[0], m[1] / m[2])


def ring(img, width=0.12):
    h, w = img.shape[:2]
    k = int(min(h, w) * width)
    mask = np.ones((h, w), bool)
    mask[k:h - k, k:w - k] = False
    px = img[mask]
    if px[:, 1].mean() < 60:  # black background: nothing to measure
        return None
    m = srgb_to_linear(px).mean(0)
    return gains_apply(img, m[1] / m[0], m[1] / m[2])


def grayscale(img):
    return np.asarray(Image.fromarray(img).convert("L").convert("RGB"))


def ask(img):
    _, x = engine.prepare(img)
    pf, pq, _, _, energy = engine.predict(x)
    d = engine.decide(pf, pq, energy=energy)
    return f"{d.fruit}/{d.quality}", d.action, round(d.confidence, 2)


VARIANTS = {"none": lambda im: im, "greyworld": greyworld, "ring": ring, "grayscale": grayscale}
out_rows, sheet_imgs = [], []
for i, r in enumerate(rows):
    img = np.asarray(Image.open(cap / r["image"]).convert("RGB"))
    h, w = img.shape[:2]
    centre = img[h // 4:3 * h // 4, w // 4:3 * w // 4]
    clipped = float(((centre[..., 0] >= 250) | (centre[..., 2] >= 250)).mean())
    true = f"{r['true_fruit']}/{r['true_quality']}"
    rec = dict(n=i, time=r["time"][11:16], true=true, logged=f"{r['pred_fruit']}/{r['pred_quality']}",
               clipped_RB=f"{clipped:.0%}")
    imgs = {}
    for name, fn in VARIANTS.items():
        im = fn(img)
        if im is None:
            rec[name] = "n/a (dark ring)"
            continue
        ans, action, conf = ask(im)
        rec[name] = f"{ans} {'✓' if ans == true else '✗'} {action} {conf}"
        imgs[name] = im
    out_rows.append(rec)
    sheet_imgs.append((rec, imgs))

out = Path(args.out)
with open(out / "field_recolour.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    wr.writeheader()
    wr.writerows(out_rows)


def right(rec, name):
    return rec.get(name, "").split(" ")[1:2] == ["✓"]


lines = [f"# Field photos 2026-10-19, exploratory colour corrections — {args.variant}, today's engine, measured on ARM", "",
         "Not the dashboard calibration: corrections are estimated from each photo itself. 18 photos, fewer distinct "
         "fruits (15–17 are the same pomegranate). Photos 0–14 were taken before the NoIR tuning fix.", "",
         "| # | time | true | logged answer (Oct 19 engine) | R/B clipped in centre | none | greyworld | ring | grayscale |",
         "|---|---|---|---|---:|---|---|---|---|"]
for rec in out_rows:
    lines.append("| " + " | ".join(str(rec.get(k, "")) for k in
                                    ("n", "time", "true", "logged", "clipped_RB", "none", "greyworld", "ring", "grayscale")) + " |")
lines += ["", "Both labels right, out of 18: " + ", ".join(
    f"{v} {sum(right(r, v) for r in out_rows)}" + (f" (of {sum(v in r and not r[v].startswith('n/a') for r in out_rows)} measurable)" if v == "ring" else "")
    for v in VARIANTS)]
lines += ["", "Notes:",
          "- Today's engine reproduces the logged fruit/quality for 17 of 18 photos; #8 (0.44 confidence on Oct 19) flips from "
          "orange to apple, most likely because the stored crop is a re-encoded JPEG.",
          "- With the UNFAMILIAR check most of these photos are flagged (energy above the FruitNet threshold): the threshold does "
          "not transfer to this camera as it was then (magenta cast), which is itself a field finding.",
          "- The pomegranate → apple error of #14–17 survives every variant, including grayscale: its cause is not colour, so no "
          "white balance fixes it; it needs field photos of this (pale, local) variety in training.",
          "- Grey-world over-corrects the magenta photos into green: the infrared cast is not a uniform colour shift.",
          "- 18 photos of fewer distinct fruits, one session, two tunings: not a field-accuracy measurement."]
(out / "field_recolour.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

T, cols = 150, len(VARIANTS)
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 11)
sheet = Image.new("RGB", (cols * T + 150, len(sheet_imgs) * (T + 4) + 20), "white")
d = ImageDraw.Draw(sheet)
for j, name in enumerate(VARIANTS):
    d.text((150 + j * T + 4, 4), name, fill="black", font=font)
for i, (rec, imgs) in enumerate(sheet_imgs):
    y = 20 + i * (T + 4)
    d.text((4, y + 4), f"#{rec['n']} {rec['time']}\ntrue {rec['true']}\nclipped {rec['clipped_RB']}", fill="black", font=font)
    for j, name in enumerate(VARIANTS):
        if name in imgs:
            sheet.paste(Image.fromarray(imgs[name]).resize((T, T)), (150 + j * T, y))
            ans = rec[name].split(" ")
            d.rectangle((150 + j * T, y + T - 16, 150 + (j + 1) * T - 1, y + T), fill="white")
            ok = ans[1] == "✓"
            d.text((150 + j * T + 3, y + T - 15), f"{ans[0]} {'right' if ok else 'WRONG'}", fill="green" if ok else "red", font=font)
sheet.save(out / "field_recolour.jpg", quality=85)
print("wrote", out / "field_recolour.jpg")
