"""Figure 4.1: processing pipeline. .venv/bin/python thesis/figures/src/fig4_1_pipeline.py"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

fig, ax = plt.subplots(figsize=(13.5, 4.9))
ax.set_xlim(0, 13.2); ax.set_ylim(-0.15, 4.4); ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(p, q, ls="-", color="#333"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=color, linestyle=ls))


def line(xs, ys, ls="-", color="#333"):
    ax.plot(xs, ys, ls, color=color, lw=1.3)


BLUE, GREEN, ORANGE, PURPLE, RED, VIOLET, GREY, CAM = (
    ("#eef3fb", "#3b5b92"), ("#e8f5e9", "#2e7d32"), ("#fff3e0", "#ef6c00"), ("#f3e5f5", "#6a1b9a"),
    ("#fdecea", "#c62828"), ("#ede7f6", "#6d4ccf"), ("#f5f5f5", "#616161"), ("#e3f2fd", "#1565c0"))

# prediction path (top)
box(0.1, 2.75, 1.7, 0.9, "Pi Camera\n640 × 480 RGB", *BLUE)
box(2.25, 2.75, 1.85, 0.9, "centre square crop\n→ 224 × 224 uint8", *BLUE)
box(4.55, 2.35, 2.6, 1.7, "shared backbone\nEfficientNet-Lite0\nINT8, ONNX Runtime\n\nfeature map A: 1280 × 7 × 7\n→ global average pool", *GREEN, fs=8.5)
box(7.6, 3.35, 1.45, 0.75, "fruit head\n5 logits", *ORANGE)
box(7.6, 2.2, 1.45, 0.75, "quality head\n3 logits", *ORANGE)
box(9.6, 3.35, 1.45, 0.75, "softmax(z / T)\nT ≥ 1", *PURPLE)
box(9.6, 2.2, 1.45, 0.75, "softmax(z / T)\nT ≥ 1", *PURPLE)
box(11.55, 2.55, 1.55, 1.2, "decision\nACCEPT · INSPECT\nREJECT · UNCERTAIN\nUNFAMILIAR", *RED, fs=8)
arrow((1.8, 3.2), (2.25, 3.2)); arrow((4.1, 3.2), (4.55, 3.2))
arrow((7.15, 3.6), (7.6, 3.72)); arrow((7.15, 2.8), (7.6, 2.58))
arrow((9.05, 3.72), (9.6, 3.72)); arrow((9.05, 2.58), (9.6, 2.58))
arrow((11.05, 3.72), (11.55, 3.4)); arrow((11.05, 2.58), (11.55, 2.9))

# energy check (dashed)
box(9.6, 0.45, 1.45, 1.0, "energy\n−log Σ exp(z_fruit)\n> limit?", *VIOLET, fs=8)
line([9.3, 9.3], [3.72, 0.95], ls="--", color="#6d4ccf"); arrow((9.3, 0.95), (9.6, 0.95), ls="--", color="#6d4ccf")
arrow((11.05, 1.2), (11.9, 2.55), ls="--", color="#6d4ccf")

# closed-form heatmaps
box(4.55, 0.45, 4.5, 1.0, "closed-form Grad-CAM / Grad-CAM++ (no back-propagation)\nmap_c = ReLU( Σ_k W_ck · A_k ), predicted fruit and quality\n7 × 7 → up-sampled overlay", *CAM, fs=7.8)
arrow((5.85, 2.35), (5.85, 1.45)); ax.text(5.95, 1.85, "A", fontsize=9, color="#333")
arrow((8.3, 2.2), (8.3, 1.45), ls=":"); ax.text(8.2, 1.75, "head weights\nW_fruit, W_quality", fontsize=7.5, color="#333", ha="right")

# dashboard
box(0.1, 0.45, 4.0, 1.0, "Streamlit dashboard: action, fruit and quality with\nconfidences, both heatmaps; every capture logged\n(session_log.csv → nightly backup → fine-tuning)", *GREY, fs=8)
arrow((4.55, 0.95), (4.1, 0.95))
line([12.33, 12.33], [2.55, 0.05]); line([12.33, 2.1], [0.05, 0.05]); arrow((2.1, 0.05), (2.1, 0.45))

out = Path(__file__).resolve().parents[1] / "fig4_1_pipeline.png"
fig.savefig(out, dpi=170, bbox_inches="tight"); print("wrote", out)
