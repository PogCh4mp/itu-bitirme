"""Why the deployed model fails on the field photos (before fine-tuning): what it answers when it is not in doubt, how
familiar real fruit looks to the energy check, how large the fruit is, and whether the heatmaps sit on the fruit.

    .venv/bin/python report/field_analysis.py        (ARM CPU; run report/field_before.py first)

Reads report/results/field_before.csv. Writes report/results/field_analysis.md and thesis/figures/fig6_7_field_before.png,
fig6_8_field_heatmaps.jpg. The fruit mask is only computed on the white-paper photos, where the fruit is the one saturated
object near the centre; photos whose mask looks wrong (see MASK_AREA) are left out and counted.
"""
import csv
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pi_app"))
from fruitqc_engine import Bundle, Engine, overlay  # noqa: E402

FRUITS = ["apple", "banana", "orange", "pomegranate"]
MASK_AREA = (0.005, 0.25)  # plausible share of the square covered by one fruit
eng = Engine(Bundle(ROOT / "runs/v1/bundle"), "effnet_lite0_int8")
THR = eng.unfamiliar_threshold
rows = list(csv.DictReader(open(ROOT / "report/results/field_before.csv", encoding="utf-8")))
for r in rows:
    r["conf"], r["energy"] = float(r["conf"]), float(r["energy"])
    r["unf"], r["unc"] = r["unf"] == "True", r["unc"] == "True"
    r["f"] = r["pf"] == r["true_fruit"]
    r["b"] = r["f"] and r["pq"] == r["true_quality"]


def pct(rs, key="b"):
    return f"{100 * np.mean([r[key] for r in rs]):.1f} %" if rs else "–"


def fruit_mask(im):
    """Saturated pixels connected to the most saturated spot near the centre (white-paper photos only)."""
    hsv = np.asarray(im.convert("HSV").resize((120, 120), Image.BILINEAR)).astype(int)
    on = (hsv[..., 1] > 110) & (hsv[..., 2] > 40)
    mid = np.zeros_like(on)
    mid[36:84, 36:84] = True
    grown = on & mid
    if not grown.any():
        return None
    while True:  # flood fill by repeated dilation inside `on`
        p = np.pad(grown, 1)
        new = on & (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
        if (new == grown).all():
            return grown
        grown = new


out = ["# Field photos before fine-tuning: what goes wrong", "",
       f"Deployed EfficientNet-Lite0 INT8, {len(rows)} photos of {len({r['group'] for r in rows})} physical fruits, ARM CPU. "
       "Made by report/field_analysis.py from field_before.csv.", ""]

# 1. the two "I don't know" mechanisms
answered = [r for r in rows if not r["unf"] and not r["unc"]]
no_pg = [r for r in answered if r["true_fruit"] != "pomegranate"]
out += ["## Does the system know when it is wrong?", "", "| photos | n | both right |", "|---|---|---|"]
for name, rs in [("all", rows), ("flagged UNFAMILIAR", [r for r in rows if r["unf"]]),
                 ("not flagged UNFAMILIAR", [r for r in rows if not r["unf"]]),
                 ("joint confidence below 0.5", [r for r in rows if r["unc"]]),
                 ("joint confidence 0.5 or more", [r for r in rows if not r["unc"]]),
                 ("answered (neither flag)", answered), ("answered, pomegranates left out", no_pg)]:
    out.append(f"| {name} | {len(rs)} | {pct(rs)} ({sum(r['b'] for r in rs)}) |")
wrong = Counter(f"{r['true_fruit']}/{r['true_quality']} -> {r['pf']}/{r['pq']}" for r in answered if not r["b"])
out += ["", "Answered and wrong: " + "; ".join(f"{k}: {n}" for k, n in wrong.most_common()) + ".", ""]
out += ["| fruit | median energy (threshold {:.2f}) | UNFAMILIAR | median joint confidence |".format(THR), "|---|---|---|---|"]
for f in FRUITS:
    rs = [r for r in rows if r["true_fruit"] == f]
    out.append(f"| {f} | {np.median([r['energy'] for r in rs]):.2f} | {pct(rs, 'unf')} | {np.median([r['conf'] for r in rs]):.2f} |")

# 2. size of the fruit and position of the heatmaps (white paper only)
paper, skipped = [r for r in rows if r["background"] == "white paper"], 0
for r in paper:
    im = Image.open(ROOT / "field/captures/all" / f"{r['capture_id']}.jpg").convert("RGB")
    m = fruit_mask(im)
    r["area"] = m.mean() if m is not None else 0
    if m is None or not MASK_AREA[0] <= r["area"] <= MASK_AREA[1]:
        skipped += 1
        r["mask"] = None
        continue
    r["mask"] = m
    fp, qp, A, _, _ = eng.predict(eng.prepare(im)[1])
    maps = eng.heatmaps(A, int(fp.argmax()), int(qp.argmax()))
    grid = maps[0].shape[0]
    edge = np.linspace(0, m.shape[0], grid + 1).astype(int)
    cells = np.array([[m[edge[i]:edge[i + 1], edge[j]:edge[j + 1]].any() for j in range(grid)] for i in range(grid)])
    r["cells"], r["on"] = cells.mean(), cells  # chance that a random cell touches the fruit
    r["centre"] = bool(cells[grid // 2, grid // 2])
    r["peaks"] = [int(hm.argmax()) for hm in maps]
    for k, hm in zip(("hf", "hq"), maps):
        r[k] = bool(cells.flat[int(hm.argmax())])
        r[k + "_mass"] = float(hm[cells].sum() / max(hm.sum(), 1e-9))
ok = [r for r in paper if r["mask"] is not None]
for r in ok:  # the fruit is always near the centre, so a map that ignores the picture could score well: compare each map with
    other = [q["on"] for q in ok if q is not r]  # the fruit positions of all the other photos
    r["sf"], r["sq"] = (float(np.mean([o.flat[k] for o in other])) for k in r["peaks"])
out += ["", "## Where do the heatmaps point? (white-paper photos)", "",
        f"{len(ok)} of {len(paper)} photos with a usable fruit mask ({skipped} left out). A cell of the {grid} × {grid} map counts as "
        "\"on the fruit\" when the fruit mask touches it. Maps are those of the predicted class. Controls: a random cell, the fixed "
        "centre cell, and the same peak judged against the fruit positions of all the other photos.", "",
        "| photos | n | fruit covers (median) | random cell | centre cell | fruit map: peak on fruit | same peak, other photos | "
        "fruit map: share on fruit | quality map: peak on fruit | same peak, other photos | quality map: share on fruit |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]


def heat_line(name, rs):
    if rs:
        mean = lambda k: f"{100 * np.mean([r[k] for r in rs]):.0f} %"
        out.append(f"| {name} | {len(rs)} | {100 * np.median([r['area'] for r in rs]):.1f} % | {mean('cells')} | {mean('centre')} | "
                   f"{mean('hf')} | {mean('sf')} | {mean('hf_mass')} | {mean('hq')} | {mean('sq')} | {mean('hq_mass')} |")


heat_line("all", ok)
for f in FRUITS:
    heat_line(f, [r for r in ok if r["true_fruit"] == f])
heat_line("fruit right", [r for r in ok if r["f"]])
heat_line("fruit wrong", [r for r in ok if not r["f"]])
(ROOT / "report/results/field_analysis.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

# Figure 6.7: confusion over the good photos of each type, and the energy scores against the threshold
labels = FRUITS[:2] + ["lime"] + FRUITS[2:]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
M = np.array([[sum(r["true_fruit"] == t and r["pf"] == p for r in rows) for p in labels] for t in FRUITS])
a.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > 0.5 * M[i].sum() else "#222222")
a.set_xticks(range(len(labels)), [t.replace("pomegranate", "pome-\ngranate") for t in labels])
a.set_yticks(range(len(FRUITS)), FRUITS)
a.set_xlabel("predicted fruit")
a.set_ylabel("true fruit")
a.set_title("Fruit predictions on field photographs", fontsize=10)
rng = np.random.default_rng(0)
for i, f in enumerate(FRUITS):
    for flag, c in ((True, "#2f6fb0"), (False, "#d1702a")):
        e = [r["energy"] for r in rows if r["true_fruit"] == f and r["f"] == flag]
        b.scatter(e, i + rng.uniform(-0.28, 0.28, len(e)), s=7, color=c, alpha=0.6, linewidths=0,
                  label=("fruit right" if flag else "fruit wrong") if i == (0 if flag else 3) else None)
b.axvline(THR, color="#222222", lw=1, ls="--")
b.text(THR + 0.02, -0.62, "UNFAMILIAR →", fontsize=8, va="center")
b.set_yticks(range(len(FRUITS)), FRUITS)
b.set_ylim(4.0, -0.8)
b.set_xlabel("energy score (higher = less familiar)")
b.set_title("Energy score of genuine field fruit", fontsize=10)
b.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.savefig(ROOT / "thesis/figures/fig6_7_field_before.png", dpi=170)

# Figure 6.8: one photo per fruit with both heatmaps. Chosen by rule, not by eye: the photo whose joint confidence is the
# median among that fruit's most frequent answer.
fig, ax = plt.subplots(4, 3, figsize=(6.6, 9.2), constrained_layout=True)
for i, f in enumerate(FRUITS):
    rs = [r for r in ok if r["true_fruit"] == f]
    top = Counter((r["pf"], r["pq"]) for r in rs).most_common(1)[0][0]
    rs = sorted((r for r in rs if (r["pf"], r["pq"]) == top), key=lambda r: r["conf"])
    r = rs[len(rs) // 2]
    sq, x = eng.prepare(Image.open(ROOT / "field/captures/all" / f"{r['capture_id']}.jpg"))
    fp, qp, A, _, _ = eng.predict(x)
    img = np.asarray(sq)
    for j, (p, t) in enumerate(zip([img] + [overlay(img, h) for h in eng.heatmaps(A, int(fp.argmax()), int(qp.argmax()))],
                                   [f"true: {f} / {r['true_quality']}", f"fruit map: {r['pf']}", f"quality map: {r['pq']}"])):
        ax[i, j].imshow(p)
        ax[i, j].set_axis_off()
        ax[i, j].set_title(t, fontsize=9)
fig.savefig(ROOT / "thesis/figures/fig6_8_field_heatmaps.jpg", dpi=170, pil_kwargs={"quality": 90})

if "--check-masks" in sys.argv:  # contact sheet to judge the masks by eye
    pick = ok[:: max(1, len(ok) // 60)][:60]
    W = Image.new("RGB", (10 * 120, 6 * 120))
    for k, r in enumerate(pick):
        im = np.asarray(Image.open(ROOT / "field/captures/all" / f"{r['capture_id']}.jpg").convert("RGB").resize((120, 120))).copy()
        im[~r["mask"]] //= 3
        W.paste(Image.fromarray(im), ((k % 10) * 120, (k // 10) * 120))
    W.save(sys.argv[sys.argv.index("--check-masks") + 1])
