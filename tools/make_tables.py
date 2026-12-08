#!/usr/bin/env python3
"""Build LaTeX table rows for the paper from fruitpi_kit outputs.

Never type a result into the paper by hand: run this script, paste the
printed rows into the matching table in sections/04_results.tex, and commit
the result files you used. Each row ends with a LaTeX comment naming its
source file, so anyone can trace a number back.

Add --fmt word before the subcommand to get tab-separated values for the
Word version instead of LaTeX rows, e.g.
  python tools/make_tables.py --fmt word bench --row "...=metrics.json"

Subcommands (run with -h for details):
  bench  Table I    rows from evaluate.py metrics.json (FruitNet test)
  field  Table II   overall rows (ZS + FT metrics.json) and per-condition rows
  pear   Table III  unseen-fruit probe from evaluate.py predictions.csv
  xai    Table IV   Grad-CAM energy ratio from gradcam_records.csv
  edge   Table V    Raspberry Pi rows from pi/benchmark.py JSON files

Examples:
  python tools/make_tables.py bench \
      --row "FruitQ-GradeX (ours);random;0.52\\,M=results/fq_random/test/metrics.json" \
      --row "FruitQ-GradeX (ours);grouped;0.52\\,M=results/fq_grouped/test/metrics.json"
  python tools/make_tables.py field \
      --row "FruitQ-GradeX=results/fq/pi_zs/metrics.json,results/fq/pi_ft/metrics.json" \
      --cond-zs results/fq/pi_zs/by_condition.csv --cond-ft results/fq/pi_ft/by_condition.csv
  python tools/make_tables.py pear --row "FruitQ-GradeX=results/fq/pi_zs/predictions.csv"
  python tools/make_tables.py xai --records results/fq/gradcam_fn/gradcam_records.csv \
      --index data/splits/grouped/test_masked.csv --root data/fruitnet --label "FruitNet test"
  python tools/make_tables.py edge \
      --row "FruitQ-GradeX;FP32=results/bench_fq_fp32.json;export/fruitq/model_fp32.tflite" \
      --row "FruitQ-GradeX;INT8=results/bench_fq_int8.json;export/fruitq/model_int8.tflite;1.3"
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import math
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FRUITS  # noqa: E402

KNOWN = tuple(FRUITS)  # types the model was trained on
LIGHT = {"L1": "L1 daylight", "L2": "L2 fluorescent", "L3": "L3 dim LED"}
BACK = {"B1": "B1 white", "B2": "B2 clutter"}


def pct(x: float, nd: int = 1) -> str:
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{nd}f}"


def ci(lo_hi, nd: int = 1, tiny: bool = False) -> str:
    lo, hi = lo_hi
    s = f"[{pct(lo, nd)}, {pct(hi, nd)}]"
    return "{\\tiny" + s + "}" if tiny else s


def split_row(spec: str) -> tuple[str, str]:
    if "=" not in spec:
        raise SystemExit(f"--row must look like LABEL=PATH, got: {spec}")
    label, path = spec.split("=", 1)
    return label.strip(), path.strip()


def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ bench
def cmd_bench(a) -> None:
    f1_gaps = []
    for spec in a.row:
        label, path = split_row(spec)
        parts = [p.strip() for p in label.split(";")]
        model, split, params = (parts + ["", "", ""])[:3]
        m = load_json(path)
        t, q = m["fruit_type"], m["quality_known_fruits"]
        f1_gaps += [abs(t["accuracy"] - t["macro_f1"]), abs(q["accuracy"] - q["macro_f1"])]
        print(f"{model} & {split} & {params} & {pct(t['accuracy'])} {ci(t['accuracy_ci95'])} & "
              f"{pct(q['accuracy'])} {ci(q['accuracy_ci95'])} \\\\  % {path} "
              f"(n={t['n_images']} images, {t['n_groups']} groups)")
    if f1_gaps:
        print(f"% max |accuracy - macro-F1| over all rows: {100 * max(f1_gaps):.1f} points")


# ------------------------------------------------------------------ field
def cmd_field(a) -> None:
    for spec in a.row:
        label, paths = split_row(spec)
        zs_p, ft_p = [p.strip() for p in paths.split(",")]
        zs, ft = load_json(zs_p), load_json(ft_p)
        if zs["fruit_type"]["n_images"] != ft["fruit_type"]["n_images"]:
            print(f"% WARNING {label}: ZS and FT were evaluated on different image sets "
                  f"({zs['fruit_type']['n_images']} vs {ft['fruit_type']['n_images']}). "
                  "Evaluate ZS on pi_ft/test.csv so both use the same fruits.")
        cells = []
        for key in ("fruit_type", "quality_known_fruits"):
            for m in (zs, ft):
                cells.append(f"{pct(m[key]['accuracy'])} {ci(m[key]['accuracy_ci95'], 0, tiny=True)}")
        n = zs["fruit_type"]["n_images"]
        print(f"{label} & {n} & " + " & ".join(cells) + f" \\\\  % {zs_p} | {ft_p}")
    if a.cond_zs and a.cond_ft:
        zs = pd.read_csv(a.cond_zs)
        ft = pd.read_csv(a.cond_ft)
        keys = [c for c in ("lighting", "background") if c in zs.columns]
        both = zs.merge(ft, on=keys, suffixes=("_zs", "_ft"))
        print("\\midrule")
        for _, r in both.sort_values(keys).iterrows():
            name = ", ".join([LIGHT.get(r.get("lighting"), str(r.get("lighting", ""))),
                              BACK.get(r.get("background"), str(r.get("background", "")))])
            print(f"{name} & {int(r['n_zs'])} & {pct(r['fruit_acc_zs'])} & {pct(r['fruit_acc_ft'])} & "
                  f"{pct(r['quality_acc_zs'])} & {pct(r['quality_acc_ft'])} \\\\  % {a.cond_zs} | {a.cond_ft}")


# ------------------------------------------------------------------ pear
def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg) with ties counted as 1/2 (Mann-Whitney)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    ranks = pd.Series(s).rank(method="average").to_numpy()
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_pear(a) -> None:
    for spec in a.row:
        label, path = split_row(spec)
        d = pd.read_csv(path)
        known = d[d["fruit"].isin(KNOWN)]
        unseen = d[~d["fruit"].isin(KNOWN)]
        if unseen.empty:
            print(f"% {label}: no unseen-fruit rows in {path}")
            continue
        for fruit, u in unseen.groupby("fruit"):
            top = u["pred_fruit"].value_counts(normalize=True)
            top_s = f"{top.index[0]} ({100 * top.iloc[0]:.0f}\\%)"
            msp_u, msp_k = u["p_fruit_max"].mean(), known["p_fruit_max"].mean()
            # known fruit = positive class: a higher MSP should mean "known"
            au = auroc(known["p_fruit_max"].to_numpy(), u["p_fruit_max"].to_numpy())
            qacc = (u["quality"] == u["pred_quality"]).mean()
            print(f"{label} & {top_s} & {msp_u:.2f} / {msp_k:.2f} & {au:.2f} & {pct(qacc)} \\\\  "
                  f"% {path} ({fruit}: {len(u)} images, {u['group_id'].nunique() if 'group_id' in u else '?'} fruits)")
            print(f"%   full predicted-type distribution for {fruit}: "
                  + ", ".join(f"{k} {100 * v:.0f}%" for k, v in top.items()))


# ------------------------------------------------------------------ xai
def mask_area(path: Path, size: int = 224) -> float:
    from PIL import Image
    m = Image.open(path).convert("L")
    w, h = m.size
    s = min(w, h)
    m = m.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.NEAREST)
    return float((np.asarray(m) > 127).mean())


def cmd_xai(a) -> None:
    rec = pd.read_csv(a.records)
    idx = pd.read_csv(a.index)
    d = rec.merge(idx, on="relpath", how="left", suffixes=("", "_idx"))
    n_unseen = int((~d["fruit"].isin(KNOWN)).sum())
    if n_unseen:
        print(f"% {n_unseen} unseen-fruit images (e.g. pears) excluded: their type prediction is always wrong.")
    d = d[d["fruit"].isin(KNOWN)].copy()
    missing = [c for c in ("mask_energy_fruit", "mask_energy_quality") if c not in d]
    if missing:
        raise SystemExit(f"{a.records} has no {missing}: run gradcam.py on a CSV with a mask_relpath column.")
    if a.root and "mask_relpath" in d:
        d["area"] = [mask_area(Path(a.root) / p) if isinstance(p, str) else np.nan for p in d["mask_relpath"]]
    else:
        d["area"] = np.nan
    d["ok_fruit"] = d["fruit"] == d["pred_fruit"]
    d["ok_quality"] = d["quality"] == d["pred_quality"]
    groups = [(a.label, d)] if not a.by else [(f"{a.label}, {BACK.get(k, k)}", g) for k, g in d.groupby(a.by)]
    for name, g in groups:
        cells = [f"{g['area'].mean():.2f}" if g["area"].notna().any() else "--"]
        for h in ("fruit", "quality"):
            for ok in (True, False):
                v = g.loc[g[f"ok_{h}"] == ok, f"mask_energy_{h}"]
                cells.append(f"{v.mean():.2f}" if v.notna().any() else "--")
        n_wrong = int((~g["ok_fruit"]).sum())
        print(f"{name} & " + " & ".join(cells) + f" \\\\  % {a.records} (n={len(g)}, type errors={n_wrong})")
        if n_wrong < 20:
            print(f"%   only {n_wrong} type errors in '{name}': E_i is noisy, give n in the text.")


# ------------------------------------------------------------------ edge
def cmd_edge(a) -> None:
    for spec in a.row:
        label, rest = split_row(spec)
        model, prec = [p.strip() for p in label.split(";")]
        parts = [p.strip() for p in rest.split(";")]
        b = load_json(parts[0])
        size = f"{Path(parts[1]).stat().st_size / 2**20:.1f}" if len(parts) > 1 and parts[1] else "--"
        delta = parts[2] if len(parts) > 2 else "--"
        cam = b.get("camera_pipeline", {}).get("fps")
        pw = b.get("power", {})
        mj = pw.get("energy_per_inference_mj")
        cells = [model, prec, size,
                 f"{b['latency_ms_median']:.1f}", f"{b['latency_ms_p90']:.1f}",
                 f"{cam:.0f}" if cam else "--",
                 f"{b['peak_rss_mb']:.0f}",
                 f"{mj:.0f}" if mj is not None else "--",
                 delta]
        print(" & ".join(cells) + f" \\\\  % {parts[0]}")
        if b.get("machine") != "aarch64":
            print(f"%   WARNING: {parts[0]} was measured on '{b.get('machine')}', not on the Raspberry Pi.")
        if pw:
            print(f"%   P_idle={pw.get('p_idle_w')} W, P_active={pw.get('p_active_w')} W, "
                  f"window={pw.get('window_s')} s, inferences={pw.get('inferences')}")
        s = b.get("sustained")
        if s:
            print(f"%   sustained {s.get('seconds')} s: max temp {s.get('temp_max_c')} C, "
                  f"min freq {s.get('freq_min_mhz')} MHz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fmt", choices=["latex", "word"], default="latex",
                    help="word: tab-separated values to type or paste into the Word tables (default: latex)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("bench", help="Table I")
    p.add_argument("--row", action="append", required=True, help='"Model;Split;Params=metrics.json"')
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("field", help="Table II")
    p.add_argument("--row", action="append", default=[], help='"Model=zs/metrics.json,ft/metrics.json"')
    p.add_argument("--cond-zs", default=None, help="by_condition.csv of the zero-shot run")
    p.add_argument("--cond-ft", default=None, help="by_condition.csv of the fine-tuned run")
    p.set_defaults(fn=cmd_field)

    p = sub.add_parser("pear", help="Table III")
    p.add_argument("--row", action="append", required=True, help='"Model=predictions.csv" (zero-shot run)')
    p.set_defaults(fn=cmd_pear)

    p = sub.add_parser("xai", help="Table IV")
    p.add_argument("--records", required=True, help="gradcam_records.csv")
    p.add_argument("--index", required=True, help="the CSV given to gradcam.py (true labels, mask_relpath)")
    p.add_argument("--root", default=None, help="root folder of mask_relpath, to compute the area fraction a")
    p.add_argument("--label", default="Data")
    p.add_argument("--by", default=None, help="optional grouping column, e.g. background")
    p.set_defaults(fn=cmd_xai)

    p = sub.add_parser("edge", help="Table V")
    p.add_argument("--row", action="append", required=True,
                   help='"Model;FP32=bench.json;model.tflite;delta" (model file and delta optional)')
    p.set_defaults(fn=cmd_edge)

    a = ap.parse_args()
    if a.fmt == "latex":
        a.fn(a)
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        a.fn(a)
    for line in buf.getvalue().splitlines():
        if line.startswith("\\midrule"):
            print("-" * 40)
            continue
        if line.lstrip().startswith("%"):
            print("#" + line.lstrip()[1:])
            continue
        row, _, src = line.partition("\\\\")
        cells = [re.sub(r"\{\\tiny|[{}]", "", c).replace("\\%", "%").replace("\\,", " ").strip()
                 for c in row.split(" & ")]
        print("\t".join(cells) + ("\t# " + src.strip(" %") if src.strip() else ""))


if __name__ == "__main__":
    main()
