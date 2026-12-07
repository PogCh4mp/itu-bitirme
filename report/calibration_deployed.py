"""Calibration and the UNCERTAIN threshold of the deployed model, on the held-out test set, measured on this machine.

    .venv/bin/python report/calibration_deployed.py

Uses the engine's own temperatures (fitted values floored at 1.0, i.e. what the dashboard shows) and its decision rule
(joint confidence = p(fruit) x p(quality) below min_confidence -> UNCERTAIN). Pre-processing is that of
run_all_models.py, so the accuracy matches all_models.csv. Writes report/results/calibration_deployed.{md,json}.
"""

import csv
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BUNDLE, DATA, OUT = ROOT / "runs/v1/bundle", ROOT / "data/fruitnet_clean", Path(__file__).parent / "results"
DEPLOYED = "effnet_lite0_int8"
BINS = 15

meta = json.loads((BUNDLE / "bundle.json").read_text())
v = next(x for x in meta["variants"] if x["name"] == DEPLOYED)
t_fruit, t_quality = max(1.0, v["temperature"]["fruit"]), max(1.0, v["temperature"]["quality"])
threshold = v["min_confidence"]

rows = [r for r in csv.DictReader(open(DATA / "manifest.csv")) if r["split"] == "test"]
X = np.stack([np.asarray(Image.open(DATA / r["path"]).convert("RGB").resize((224, 224), Image.BILINEAR)) for r in rows])
yf = np.array([int(r["fruit_id"]) for r in rows])
yq = np.array([int(r["quality_id"]) for r in rows])

s = ort.InferenceSession(str(BUNDLE / v["onnx"]), providers=["CPUExecutionProvider"])
out = [s.run(["fruit_logits", "quality_logits"], {"image": X[i:i + 32]}) for i in range(0, len(X), 32)]
lf, lq = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def softmax(z, t):
    z = z / t
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def ece(conf, correct, bins=BINS):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


res = {"variant": DEPLOYED, "images": len(rows), "bins": BINS, "machine": f"{platform.system()} {platform.machine()}",
       "min_confidence": threshold, "fitted_T": v["temperature"], "used_T": {"fruit": t_fruit, "quality": t_quality}}
for name, (tf_, tq_) in {"T1": (1.0, 1.0), "engine": (t_fruit, t_quality)}.items():
    pf, pq = softmax(lf, tf_), softmax(lq, tq_)
    cf, cq = pf.max(1), pq.max(1)
    okf, okq = pf.argmax(1) == yf, pq.argmax(1) == yq
    joint, ok = cf * cq, okf & okq
    answered = joint >= threshold
    res[name] = {
        "ece_fruit": ece(cf, okf), "ece_quality": ece(cq, okq), "ece_joint": ece(joint, ok),
        "mean_conf_fruit": float(cf.mean()), "acc_fruit": float(okf.mean()),
        "mean_conf_quality": float(cq.mean()), "acc_quality": float(okq.mean()),
        "coverage": float(answered.mean()), "uncertain": int((~answered).sum()),
        "exact_answered": float(ok[answered].mean()), "exact_all": float(ok.mean()),
        "errors_total": int((~ok).sum()), "errors_caught_uncertain": int((~ok & ~answered).sum()),
        "fruit_errors_total": int((~okf).sum()), "fruit_errors_caught": int((~okf & ~answered).sum()),
    }

OUT.mkdir(exist_ok=True)
(OUT / "calibration_deployed.json").write_text(json.dumps(res, indent=2))
md = [f"# Calibration and UNCERTAIN threshold — {DEPLOYED}, FruitNet test split ({len(rows)} images), measured on "
      f"{res['machine']}\n",
      f"ECE with {BINS} equal-width bins. Fitted temperatures fruit {v['temperature']['fruit']:.3f}, quality "
      f"{v['temperature']['quality']:.3f}; the engine uses max(1, T). UNCERTAIN when p(fruit) x p(quality) < {threshold}.\n",
      "| setting | ECE fruit | ECE quality | ECE joint | coverage | UNCERTAIN | both right (answered) | both right (all) | errors caught by UNCERTAIN | fruit errors caught |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for name, label in [("T1", "T = 1 (raw)"), ("engine", f"engine T = {t_fruit:.2f} / {t_quality:.2f}")]:
    r = res[name]
    md.append(f"| {label} | {r['ece_fruit']:.4f} | {r['ece_quality']:.4f} | {r['ece_joint']:.4f} | {r['coverage']:.1%} | "
              f"{r['uncertain']} | {r['exact_answered']:.2%} | {r['exact_all']:.2%} | "
              f"{r['errors_caught_uncertain']} of {r['errors_total']} | {r['fruit_errors_caught']} of {r['fruit_errors_total']} |")
(OUT / "calibration_deployed.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
