"""Build the thesis field set: the shared (paper-mode) photos + the thesis' own guided captures, in one folder.

    git fetch origin pi-data                         # the nightly backup of the Pi's photos
    python field/import_paper_photos.py              # -> field/captures/ (session_log.csv, all/, <fruit>_<quality>/)

Sources are only read. The output has the layout of pi_app/captures/, so `benchmark.py --field field/captures` and
section 12 of the notebook read it. Paper-mode photos get decision `imported` (nobody accepted a prediction) and their
quality from field/labels.csv; IDs without a label are left out. Of a retaken shot only the last one is kept.

Column `group` = physical fruit: a spoiled fruit has a new ID (AP07 = AP01 later), field/pairs.csv maps it back.
Thesis photos (class *mixed*) belong to the fruits in the picture: write their IDs in the dashboard's session name, e.g.
"2026-12-28 AP07 AP13"; every fruit that appears together ends up in the same group. Without IDs the session is the group.
Thesis captures before --since are left out (NoIR camera with a colour cast, trial shots).
"""

import argparse
import csv
import io
import re
import shutil
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
LIGHT = {"L1": "daylight", "L2": "white light", "L3": "warm fluorescent"}
BACKGROUND = {"B1": "white paper", "B2": "cluttered"}
FRUITS, QUALITIES = ("apple", "banana", "lime", "orange", "pomegranate"), ("good", "mixed", "bad")
ID = re.compile(r"\b(?:AP|BN|OR|PG)\d{2}\b")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def center_square(im):
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s))


def fruit_groups(id_sets, pairs):
    """Union-find over physical fruits: {fruit id: group name}; ids photographed together share a group."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for ids in id_sets:
        roots = sorted({find(pairs.get(i, i)) for i in ids})
        for r in roots[1:]:
            parent[r] = roots[0]
    return {i: find(pairs.get(i, i)) for ids in id_sets for i in ids}


def build(src, out, labels, pairs, since):
    paper = {}
    for r in sorted(read_csv(src / "captures_paper" / "capture_log.csv"), key=lambda r: r["timestamp"]):
        paper[(r["fruit_id"], r["lighting"], r["background"], r["angle"])] = r  # the last take wins
    unlabelled = Counter(r["fruit_id"] for r in paper.values() if not labels.get(r["fruit_id"]))
    paper = [r for r in paper.values() if labels.get(r["fruit_id"])]
    thesis = {}
    log = src / "captures" / "session_log.csv"
    for r in read_csv(log) if log.exists() else []:
        if (r["decision"] in ("accepted", "corrected") and r["time"][:10] >= since
                and r["true_fruit"] in FRUITS and r["true_quality"] in QUALITIES):
            thesis[r["capture_id"]] = r
    thesis = list(thesis.values())
    group = fruit_groups([{r["fruit_id"]} for r in paper] + [set(ID.findall(r["session"])) for r in thesis], pairs)

    rows, no_ids = [], 0
    for r in paper:
        t = r["timestamp"]
        rows.append((src / "captures_paper" / r["relpath"], dict(
            time=f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}", capture_id=Path(r["relpath"]).stem,
            decision="imported", true_fruit=r["fruit"], true_quality=labels[r["fruit_id"]],
            session=f"{t[:4]}-{t[4:6]}-{t[6:8]} {r['lighting']}{r['background']}", light=LIGHT[r["lighting"]],
            background=BACKGROUND[r["background"]], camera=r["backend"], mode="paper", fruit_ids=r["fruit_id"],
            group=group[r["fruit_id"]])))
    for r in thesis:
        ids = sorted(set(ID.findall(r["session"])))
        no_ids += not ids
        rows.append((src / "captures" / r["image"], {**r, "fruit_ids": " ".join(ids),
                                                     "group": group[ids[0]] if ids else "session " + r["session"]}))
    missing = [str(p) for p, _ in rows if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} logged photos are missing, e.g. {missing[0]}; nothing written")
    if not rows:
        raise SystemExit("no labelled photos; nothing written")

    tmp = out.with_name(out.name + ".new")  # build beside the old folder, swap at the end
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "all").mkdir(parents=True)
    for path, r in rows:
        r["image"], r["full_image"] = f"all/{r['capture_id']}.jpg", ""
        with Image.open(path) as im:
            if im.width == im.height:
                shutil.copy2(path, tmp / r["image"])
            else:
                center_square(im.convert("RGB")).save(tmp / r["image"], quality=95)
        d = tmp / f"{r['true_fruit']}_{r['true_quality']}"
        d.mkdir(exist_ok=True)
        shutil.copy2(tmp / r["image"], d)
    base = ["time", "capture_id", "decision", "model", "pred_fruit", "pred_quality", "true_fruit", "true_quality", "image",
            "full_image", "session", "light", "background", "camera", "mode", "fruit_ids", "group"]
    with open(tmp / "session_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, base, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted((r for _, r in rows), key=lambda r: r["time"]))
    if out.exists():
        if not (out / "session_log.csv").exists():
            raise SystemExit(f"{out} exists but is not a field set; not replaced")
        shutil.rmtree(out)
    tmp.rename(out)

    print(f"{len(rows)} photos ({len(paper)} shared, {len(thesis)} thesis), {len({r['group'] for _, r in rows})} groups -> {out}")
    n = Counter((r["true_fruit"], r["true_quality"]) for _, r in rows)
    print("fruit        " + "".join(f"{q:>8}" for q in QUALITIES))
    for fr in FRUITS:
        print(f"{fr:13}" + "".join(f"{n[fr, q]:>8}" for q in QUALITIES))
    if unlabelled:
        print("left out, no label:", ", ".join(f"{k} ({v})" for k, v in sorted(unlabelled.items())))
    if no_ids:
        print(f"WARNING: {no_ids} thesis photos have no fruit ID in the session name; grouped by session, so a fruit in them "
              "may also be in the other split")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="folder with captures/ and captures_paper/ (default: branch origin/pi-data)")
    ap.add_argument("--out", type=Path, default=HERE / "captures")
    ap.add_argument("--labels", type=Path, default=HERE / "labels.csv")
    ap.add_argument("--pairs", type=Path, default=HERE / "pairs.csv")
    ap.add_argument("--since", default="2026-12-17", help="first day of thesis captures to use")
    a = ap.parse_args()
    labels = {r["fruit_id"]: r["quality"].strip() for r in read_csv(a.labels)}
    bad = {k: v for k, v in labels.items() if v not in ("", *QUALITIES)}
    if bad:
        raise SystemExit(f"unknown quality in {a.labels}: {bad}")
    pairs = {r["fruit_id"]: r["physical_id"] for r in read_csv(a.pairs)}
    if a.src:
        return build(a.src, a.out, labels, pairs, a.since)
    with tempfile.TemporaryDirectory() as t:
        tar = subprocess.run(["git", "archive", "origin/pi-data"], cwd=HERE.parent, stdout=subprocess.PIPE, check=True).stdout
        tarfile.open(fileobj=io.BytesIO(tar)).extractall(t, filter="data")
        build(Path(t), a.out, labels, pairs, a.since)


if __name__ == "__main__":
    main()
