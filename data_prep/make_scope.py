"""Write data/fruitnet_4x2: the scope of run v2 (four fruits, good/bad, corrected labels) for the scripts that run on the Mac.

    python data_prep/make_scope.py        # reads data/fruitnet_clean, copies no images (links the images folder)

    manifest.csv  good/bad photos of apple, banana, orange and pomegranate; splits and groups unchanged
    mixed.csv     the *mixed* photos of the same fruits (challenge test, never trained on)
    labels.json   class order of the v2 models

The notebook builds the same tables from fruitnet_clean itself (FRUITS, QUALITIES, LABEL_FIXES, apply_scope), so the zip on
Drive stays as it is; training/test_scope.py checks that both give the same result.
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "data/fruitnet_clean", ROOT / "data/fruitnet_4x2"
FRUITS, QUALITIES = ["apple", "banana", "orange", "pomegranate"], ["good", "bad"]
# (folder fruit, quality, file prefix, true fruit, number of images): 15 bananas filed as good apples, checked by eye
LABEL_FIXES = [("apple", "good", "IMG20200730", "banana", 15)]


def scope(rows):
    """-> (good/bad rows, mixed rows) with corrected labels and new class numbers."""
    rows = [dict(r) for r in rows]
    for fruit, quality, prefix, true_fruit, n in LABEL_FIXES:
        hit = [r for r in rows if r["fruit"] == fruit and r["quality"] == quality and Path(r["path"]).name.startswith(prefix)]
        if len(hit) != n:
            raise SystemExit(f"label fix {prefix}: {len(hit)} images match, expected {n}; nothing written")
        for r in hit:
            r["fruit"] = true_fruit
    rows = [r for r in rows if r["fruit"] in FRUITS]
    mixed, keep = [r for r in rows if r["quality"] == "mixed"], [r for r in rows if r["quality"] in QUALITIES]
    for r in keep:
        r["fruit_id"], r["quality_id"] = FRUITS.index(r["fruit"]), QUALITIES.index(r["quality"])
        r["combo_id"] = r["fruit_id"] * len(QUALITIES) + r["quality_id"]
    for r in keep + mixed:
        r.pop("label15")
    return keep, mixed


def write(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    keep, mixed = scope(csv.DictReader(open(SRC / "manifest.csv", encoding="utf-8")))
    OUT.mkdir(exist_ok=True)
    if not (OUT / "images").exists():
        (OUT / "images").symlink_to("../fruitnet_clean/images")
    write(OUT / "manifest.csv", keep, list(keep[0]))
    write(OUT / "mixed.csv", mixed, [k for k in mixed[0] if k not in ("fruit_id", "quality_id")])
    (OUT / "labels.json").write_text(json.dumps({"fruits": FRUITS, "qualities": QUALITIES}, indent=2) + "\n")
    n = Counter((r["fruit"], r["quality"], r["split"]) for r in keep)
    print(f"{'':20}{'train':>7}{'val':>7}{'test':>7}")
    for f in FRUITS:
        for q in QUALITIES:
            print(f"{f + ' ' + q:20}" + "".join(f"{n[f, q, s]:>7}" for s in ("train", "val", "test")))
    t = Counter(r["split"] for r in keep)
    print(f"{'all':20}" + "".join(f"{t[s]:>7}" for s in ("train", "val", "test")) + f"   = {len(keep)};  mixed: {len(mixed)}\n-> {OUT}")
