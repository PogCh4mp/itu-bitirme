"""Deployed INT8 model on the field set (field/captures), before any fine-tuning -> report/results/field_before.{md,csv}.

    .venv/bin/python report/field_before.py        (ARM CPU: Mac or Pi)
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pi_app"))
from fruitqc_engine import Bundle, Engine  # noqa: E402

eng = Engine(Bundle(ROOT / "runs/v1/bundle"), "effnet_lite0_int8")
if not (ROOT / "runs/v1/bundle/unfamiliar.json").exists() and (ROOT / "pi_app/bundle/unfamiliar.json").exists():
    raise SystemExit("unfamiliar.json is not in runs/v1/bundle")
rows = list(csv.DictReader(open(ROOT / "field/captures/session_log.csv", encoding="utf-8")))
for r in rows:
    _, x = eng.prepare(Image.open(ROOT / "field/captures" / r["image"]))
    fp, qp, _, _, energy = eng.predict(x)
    d = eng.decide(fp, qp, energy=energy)
    r.update(pf=d.fruit, pq=d.quality, conf=float(max(fp) * max(qp)), energy=float(energy), unf=bool(d.unfamiliar),
             unc=bool(d.uncertain), f=d.fruit == r["true_fruit"], q=d.quality == r["true_quality"])
    r["b"] = r["f"] and r["q"]


def ci(rs, key):
    g = {}
    for r in rs:
        g.setdefault(r["group"], []).append(r[key])
    g, rng = list(g.values()), np.random.default_rng(0)
    v = [np.mean(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(2000)]
    return "[{:.1f}, {:.1f}]".format(*(100 * np.percentile(v, [2.5, 97.5])))


out = ["# Deployed EfficientNet-Lite0 INT8 on the field photos (before fine-tuning)", "",
       f"{len(rows)} photos of {len({r['group'] for r in rows})} physical fruits, no mixed class; labels from field/labels.csv. "
       "95 % ranges: bootstrap over physical fruits.", "",
       "| subset | photos | fruits | fruit right | quality right | both right [95 %] | UNFAMILIAR | UNCERTAIN |", "|---|---|---|---|---|---|---|---|"]


def line(name, rs):
    p = lambda k: f"{100 * np.mean([r[k] for r in rs]):.1f} %"
    out.append(f"| {name} | {len(rs)} | {len({r['group'] for r in rs})} | {p('f')} | {p('q')} | {p('b')} {ci(rs, 'b')} | {p('unf')} | {p('unc')} |")


line("**all**", rows)
for key in ("cls", "background", "light"):
    val = lambda r: f"{r['true_fruit']} / {r['true_quality']}" if key == "cls" else r[key]
    for v in sorted({val(r) for r in rows}):
        line(v, [r for r in rows if val(r) == v])
out += ["", "| true | predicted | photos |", "|---|---|---|"]
for (t, p), n in Counter((r["true_fruit"] + "/" + r["true_quality"], r["pf"] + "/" + r["pq"]) for r in rows).most_common():
    out.append(f"| {t} | {p} | {n} |")
# exploratory: is the fruit too small in the square? Same photos, cropped tighter around the centre.
out += ["", "Exploratory: tighter centre crop of the same photos (the fruit fills more of the model's input).", "",
        "| crop (share of the square's side) | both right | " + " | ".join(FR := sorted({r["true_fruit"] for r in rows})) + " (fruit right) |",
        "|---|---|" + "---|" * len(FR)]
for k in (1, 0.75, 0.5, 0.3):
    ok = []
    for r in rows:
        im = Image.open(ROOT / "field/captures" / r["image"])
        s = int(im.width * k)
        a = (im.width - s) // 2
        fp, qp, _, _, energy = eng.predict(eng.prepare(im.crop((a, a, a + s, a + s)))[1])
        d = eng.decide(fp, qp, energy=energy)
        ok.append((r["true_fruit"], d.fruit == r["true_fruit"], d.quality == r["true_quality"]))
    out.append(f"| {k} | {100 * np.mean([a and b for _, a, b in ok]):.1f} % | "
               + " | ".join(f"{100 * np.mean([a for t, a, _ in ok if t == f]):.1f} %" for f in FR) + " |")
(ROOT / "report/results/field_before.md").write_text("\n".join(out) + "\n")
with open(ROOT / "report/results/field_before.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["capture_id", "group", "true_fruit", "true_quality", "light", "background", "pf", "pq", "conf", "energy", "unf", "unc"], extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
print("\n".join(out))
