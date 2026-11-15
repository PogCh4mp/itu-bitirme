"""Figure 6.4: accuracy (ARM) vs latency (Raspberry Pi 5) for all ten variants + the EfficientNet-Lite0 ladder.
Sources: report/results/all_models.csv (ARM test exact match, sizes) and runs/v1/pi5/benchmark_summary.md (Pi latency).
    .venv/bin/python thesis/figures/src/fig6_4_compression.py
"""
import csv, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[3]
rows = {r["variant"]: r for r in csv.DictReader(open(root / "report/results/all_models.csv"))}
pi = {}
for line in open(root / "runs/v1/pi5/benchmark_summary.md"):
    m = re.match(r"\|\s*\**(\w+?)\**(?: \(recommended\))?\**\s*\|\s*\**([\d.]+)\**", line)
    if m and m.group(1) in rows:
        pi[m.group(1)] = float(m.group(2))
assert len(pi) == 10, pi
label = {"effnet_lite0": "EffNet-Lite0", "mobilenetv3": "MobileNetV3-L", "paper_cnn": "FruitQ-GradeX CNN",
         "effnet_lite0_p30": "EffNet-Lite0 p30", "effnet_lite0_p50": "EffNet-Lite0 p50"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
for v, r in rows.items():
    fam, prec = v.rsplit("_", 1)
    x, y = pi[v], float(r["exact"]) * 100
    a1.scatter(x, y, s=40 + 10 * float(r["size_mb"]), marker="o" if prec == "fp32" else "s", alpha=0.75,
               color="C0" if fam.startswith("effnet") else "C1" if fam.startswith("mobile") else "C2")
    a1.annotate(f"{label[fam]} {prec.upper()}", (x, y), fontsize=7, xytext=(5, 3), textcoords="offset points")
a1.set(xlabel="latency per image on the Raspberry Pi 5 (ms, batch 1, 4 threads)", ylabel="both right on the test split (%, ARM)",
       title="accuracy vs latency (marker size = ONNX size; ○ FP32, □ INT8)")
a1.grid(alpha=0.3)
ladder = ["effnet_lite0_fp32", "effnet_lite0_int8", "effnet_lite0_p30_fp32", "effnet_lite0_p30_int8", "effnet_lite0_p50_fp32", "effnet_lite0_p50_int8"]
xs = range(len(ladder))
a2.bar([x - 0.2 for x in xs], [float(rows[v]["size_mb"]) for v in ladder], 0.4, label="ONNX size (MB)")
a2.bar([x + 0.2 for x in xs], [pi[v] for v in ladder], 0.4, label="Pi 5 latency (ms)")
a2.set_xticks(list(xs), [v.replace("effnet_lite0_", "").replace("_", " ").upper() for v in ladder], rotation=30, ha="right", fontsize=8)
b = a2.twinx()
b.plot(list(xs), [float(rows[v]["exact"]) * 100 for v in ladder], "k.-", label="both right (%)")
b.set_ylabel("both right (%)"); b.set_ylim(85, 100.5)
a2.set_title("compression ladder: EfficientNet-Lite0"); a2.legend(loc="upper right", fontsize=8)
fig.tight_layout()
out = root / "thesis/figures/fig6_4_compression.png"
fig.savefig(out, dpi=150); print("wrote", out)
