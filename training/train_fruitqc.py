# %% [markdown]
# # Lightweight multi-task deep learning and explainable AI for fruit sorting on edge devices
# ## Training, experiments and export
#
# Builds on **FruitQ-GradeX** (Dutta et al., ICRITO 2025): one shared backbone, two heads —
# **fruit** (apple, banana, orange, pomegranate) and **quality** (good, bad) — plus dual
# Grad-CAM explanations, compressed for a Raspberry Pi 5.
#
# | ID | Model | Split | Purpose |
# |---|---|---|---|
# | E1 `effnet_lite0` | EfficientNet-Lite0, two linear heads | leak-free | candidate for the Pi |
# | E2 `mobilenetv3` | MobileNetV3-Large, two linear heads | leak-free | candidate for the Pi (named in the brief) |
# | E3 `paper_cnn` | FruitQ-GradeX CNN, re-implemented with the paper's recipe | leak-free | baseline |
# | E4 `paper_cnn_random` | same | random (paper's protocol) | how much near-duplicate leakage inflates accuracy |
# | C `<deploy>_p30/_p50` | best of E1/E2, 30 % / 50 % of channels pruned + fine-tuned | leak-free | compression |
#
# Every model is exported to ONNX **FP32 and INT8**. The heads of E1/E2 are linear on average-pooled features,
# so Grad-CAM / Grad-CAM++ have a closed form — the Pi computes both heatmaps from the model's outputs with an
# inference-only runtime (ONNX Runtime, INT8, future NPU), no gradients needed.
#
# **Before running**
# - **Colab:** with the project folder on Drive (e.g. `My Drive/BATU/archive/`), open this notebook from
#   `archive/fruitqc/training/` with Google Colaboratory. Runtime → Change runtime type → **T4 GPU**. Runtime → Run all.
#   It finds `archive/fruitqc/data/fruitnet_clean.zip` and saves results to `archive/fruitqc/runs/v2/`.
# - **Kaggle:** *Add Input → Upload* `fruitnet_clean.zip` as a private dataset. Settings → Accelerator **GPU**, **Internet on**. Run all.
#   Results are in `/kaggle/working/runs/v2/` (Output tab).
#
# Expect **~3–4 h** on a T4 (run v1: about 50 min for each of E1–E4, 21 min for each pruned model). Each experiment is saved as soon as it finishes: if the session disconnects, just
# **Run all** again and finished experiments are loaded instead of retrained.
#
# **Output:** `fruitqc_bundle.zip` (all ONNX models, heatmap head weights, calibration, thresholds, report tables
# and figures) — everything the Pi app and the report need.

# %% [markdown]
# ## 1. Setup

# %%
import copy
import glob
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
IN_NOTEBOOK = "ipykernel" in sys.modules
SMOKE = os.environ.get("FRUITQC_SMOKE") == "1"  # tiny run to test the pipeline end-to-end on a laptop

if IN_COLAB:
    # Mount Google Drive first: results are written there. Always "/content/drive" (where Drive is attached, not where
    # this notebook lives); calling it again when already mounted is harmless.
    from google.colab import drive

    try:
        drive.mount("/content/drive")
    except ValueError as e:  # "/content/drive" holds files from an earlier failed run on this VM
        raise RuntimeError("Drive can't be mounted on this VM: Runtime -> Disconnect and delete runtime, then Run all") from e

for module, package in [("timm", "timm"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("onnxscript", "onnxscript"),
                        ("torch_pruning", "torch-pruning")]:
    try:
        __import__(module)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)


def imports_cleanly(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


# New onnx wheels can need a newer protobuf than Colab ships ("Detected incompatible Protobuf Gencode/Runtime versions").
# Check in a fresh interpreter now, not after hours of training.
EXPORT_IMPORTS = "import onnx, onnxruntime.quantization"
if not imports_cleanly(EXPORT_IMPORTS):
    print("onnx can't load with this protobuf — upgrading protobuf")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "protobuf"], check=True)
    if not imports_cleanly(EXPORT_IMPORTS):
        raise RuntimeError("onnx still fails to import — paste the output of: !python -c 'import onnx'")
    if "google.protobuf" in sys.modules:  # the old protobuf is already loaded in this session
        raise RuntimeError("protobuf upgraded. Runtime -> Restart session, then Run all (finished experiments are kept).")

import matplotlib

if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_pruning as tp
from PIL import Image
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"env: {'colab' if IN_COLAB else 'kaggle' if IN_KAGGLE else 'local'}  device: {device}  torch {torch.__version__}  "
      f"timm {timm.__version__}  onnxruntime {ort.__version__}  torch-pruning {tp.__version__}  smoke: {SMOKE}")
if device.type == "cuda":
    print(torch.cuda.get_device_name(0))
elif (IN_COLAB or IN_KAGGLE) and not SMOKE:
    raise RuntimeError("No GPU — training on CPU would take days. Colab: Runtime -> Change runtime type -> T4 GPU, "
                       "then Run all. Kaggle: Settings -> Accelerator -> GPU.")

# %% [markdown]
# ## 2. Configuration

# %%
RUN_NAME = os.environ.get("FRUITQC_RUN", "v2")  # re-running with the same name resumes finished experiments
# Scope since run v2 (Dec 22): four fruits, good/bad, the same classes as the field photos. Run v1 had lime and *mixed* too;
# the *mixed* photos are now a challenge test (section 9b), never trained on.
FRUITS = ["apple", "banana", "orange", "pomegranate"]
QUALITIES = ["good", "bad"]
# Wrong labels in FruitNet, checked by eye: (folder fruit, quality, file prefix, true fruit, number of images). The 15 photos
# show bananas on the ground; without the count check a changed dataset would silently stay uncorrected.
LABEL_FIXES = [("apple", "good", "IMG20200730", "banana", 15)]
S = 224
SEED = 42

RECIPES = {
    # ours: pretrained backbone, AdamW, warm-up + cosine, label smoothing, balanced sampling
    "ours": dict(epochs=25, batch_size=64, optimizer="adamw", lr_backbone=5e-4, lr_heads=3e-3, weight_decay=1e-2,
                 schedule="cosine", warmup_epochs=1, label_smoothing=0.1, loss_weights=(1.0, 1.0),
                 balance_power=0.5, augment="ours", dense_l2=0.0, patience=8),
    # FruitQ-GradeX as published: from scratch, Adam + triangular cyclic LR, loss 1.5/1.0, L2 on the dense layer
    "paper": dict(epochs=50, batch_size=32, optimizer="adam", base_lr=1e-5, max_lr=1e-3, step_size=2000,
                  schedule="cyclic", label_smoothing=0.0, loss_weights=(1.5, 1.0), balance_power=0.0,
                  augment="paper", dense_l2=0.01, patience=None),
    # recovering accuracy after pruning
    "finetune": dict(epochs=10, batch_size=64, optimizer="adamw", lr_backbone=2e-4, lr_heads=1e-3, weight_decay=1e-2,
                     schedule="cosine", warmup_epochs=0, label_smoothing=0.1, loss_weights=(1.0, 1.0),
                     balance_power=0.5, augment="ours", dense_l2=0.0, patience=None),
}
EXPERIMENTS = {
    "effnet_lite0": dict(arch="efficientnet_lite0.ra_in1k", recipe="ours", split="group", title="EfficientNet-Lite0"),
    "mobilenetv3": dict(arch="mobilenetv3_large_100.ra_in1k", recipe="ours", split="group", title="MobileNetV3-Large"),
    "paper_cnn": dict(arch="paper_cnn", recipe="paper", split="group", title="FruitQ-GradeX CNN"),
    "paper_cnn_random": dict(arch="paper_cnn", recipe="paper", split="random", title="FruitQ-GradeX CNN (random split)"),
}
# Pruned + shipped to the Pi. Run v1: both ~99.5 % exact match, but on ARM (the Pi's CPU) EfficientNet-Lite0 keeps its
# accuracy in INT8 (-0.03 points) while MobileNetV3's hard-swish/SE layers lose ~2.8 points. "auto" = better val score.
DEPLOY = "effnet_lite0"
PRUNE_RATIOS = [0.3, 0.5]  # share of channels removed per layer (structured pruning)

EVAL = dict(
    bad_recall_min=0.95,  # checkpoint selection prefers epochs that reach this
    target_covered_accuracy=0.99,  # picks the Pi's "uncertain" threshold on validation
    n_bootstrap=1000,
    n_calibration=256,  # images used to calibrate INT8 quantisation
    max_drop_points=1.0,  # largest accuracy drop accepted for a smaller/faster variant
)
TARGETS = {
    "fruit_macro_f1": (">=", 0.97),
    "quality_macro_f1": (">=", 0.90),
    "bad_recall": (">=", 0.95),
    "good_bad_swap": ("<=", 0.01),
}
PAPER_REPORTED = {"fruit_acc": 0.9771, "quality_acc": 0.9918,
                  "setup": "apple/banana/guava/orange × good/bad, random 80/20 split, validation set reported"}

if SMOKE:
    for r in RECIPES.values():
        r.update(epochs=1, batch_size=16)
    EVAL.update(n_bootstrap=50, n_calibration=16)

NUM_WORKERS = 0 if platform.system() != "Linux" else min(4, os.cpu_count() or 2)
CPU_THREADS = min(4, os.cpu_count() or 1)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def drive_runs_dir(run_name, my_drive="/content/drive/MyDrive"):
    """Results go next to the project when it's on Drive (e.g. My Drive/BATU/archive/fruitqc/runs).
    An existing run with this name is reused wherever it is, so a re-run resumes instead of retraining."""
    projects = [os.path.join(my_drive, p) for p in ("BATU/archive/fruitqc", "archive/fruitqc", "fruitqc")]
    candidates = [os.path.join(p, "runs") for p in projects] + [os.path.join(my_drive, "fruitqc_runs")]
    for c in candidates:
        if os.path.isdir(os.path.join(c, run_name, "experiments")):
            return c
    for p in projects:
        if os.path.isdir(os.path.join(p, "training")):
            return os.path.join(p, "runs")
    return candidates[-1]


OUT_ROOT = (drive_runs_dir(RUN_NAME + ("-smoke" if SMOKE else "")) if IN_COLAB
            else "/kaggle/working/runs" if IN_KAGGLE
            else os.environ.get("FRUITQC_RUNS", "../runs"))
OUT = Path(OUT_ROOT) / (RUN_NAME + ("-smoke" if SMOKE else ""))
FIG, TAB, EXP = OUT / "report" / "figures", OUT / "report" / "tables", OUT / "experiments"
for d in (FIG, TAB, EXP):
    d.mkdir(parents=True, exist_ok=True)
print("outputs ->", OUT)


def show(fig, path):
    fig.savefig(path, dpi=130, bbox_inches="tight")
    if IN_NOTEBOOK:
        plt.show()
    else:
        plt.close(fig)


def md_table(frame):
    cols = [frame.index.name or ""] + [str(c) for c in frame.columns]
    fmt = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([str(i)] + [fmt(v) for v in row]) + " |" for i, row in frame.iterrows()]
    return "\n".join(lines)


def save_table(frame, name):
    frame.to_csv(TAB / f"{name}.csv")
    (TAB / f"{name}.md").write_text(md_table(frame) + "\n")
    if IN_NOTEBOOK:
        from IPython.display import display

        display(frame)
    else:
        print(frame.to_string())


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# %% [markdown]
# ## 3. Data
# The **leak-free** split comes from `prepare_data.py`: near-duplicate photos (gray/colour copies, burst shots)
# are grouped and a group never crosses splits. The **random** split (paper's protocol) is a plain stratified
# 70/15/15 split of the same images, made here.

# %%
def candidate_paths():
    if os.environ.get("FRUITQC_DATA"):
        yield os.environ["FRUITQC_DATA"]
    if IN_COLAB:  # Drive was mounted in the setup cell
        yield "/content/fruitnet_clean"  # already unzipped in this session
        for d in ("", "fruitqc/", "fruitqc/data/", "archive/fruitqc/data/", "BATU/archive/fruitqc/data/"):
            yield f"/content/drive/MyDrive/{d}fruitnet_clean.zip"
        yield from glob.iglob("/content/drive/MyDrive/**/fruitnet_clean.zip", recursive=True)
    if IN_KAGGLE:
        yield from glob.iglob("/kaggle/input/**/manifest.csv", recursive=True)
        yield from glob.iglob("/kaggle/input/**/fruitnet_clean.zip", recursive=True)
    yield from ["../data/fruitnet_clean", "fruitnet_clean", "fruitnet_clean.zip"]


def find_data():
    for c in candidate_paths():
        if c.endswith("manifest.csv"):
            c = os.path.dirname(c)
        if os.path.isfile(os.path.join(c, "manifest.csv")):
            return Path(c)
        if c.endswith(".zip") and os.path.isfile(c):
            dst = "/content" if IN_COLAB else "/kaggle/working" if IN_KAGGLE else os.path.dirname(os.path.abspath(c))
            print(f"unzipping {c} -> {dst}")
            with zipfile.ZipFile(c) as z:
                z.extractall(dst)
            return Path(dst) / "fruitnet_clean"
    raise FileNotFoundError("fruitnet_clean not found — see the instructions at the top")


DATA = find_data()
COMBOS = [f"{f}_{q}" for f in FRUITS for q in QUALITIES]  # combo_id = fruit_id * len(QUALITIES) + quality_id
GOOD, BAD = QUALITIES.index("good"), QUALITIES.index("bad")
SHARED_WITH_PAPER = [FRUITS.index(f) for f in ("apple", "banana", "orange")]

RAW = pd.read_csv(DATA / "manifest.csv")


def apply_scope(raw):
    """-> (good/bad images of FRUITS with corrected labels, the *mixed* images of the same fruits). Splits and groups are
    those of prepare_data.py. data_prep/make_scope.py writes the same tables for the scripts that run on the Mac."""
    d = raw.copy()
    for fruit, quality, prefix, true_fruit, n in LABEL_FIXES:
        hit = (d.fruit == fruit) & (d.quality == quality) & d.path.str.contains(f"/{prefix}", regex=False)
        assert hit.sum() == n, f"label fix {prefix}: {hit.sum()} images match, expected {n} — wrong dataset version?"
        assert not (set(d.group[hit]) & set(d.group[~hit])), "a relabelled photo group also holds other photos"
        d.loc[hit, "fruit"] = true_fruit
    d = d[d.fruit.isin(FRUITS)]
    mixed = d[d.quality == "mixed"].reset_index(drop=True)
    d = d[d.quality.isin(QUALITIES)].reset_index(drop=True)
    d["fruit_id"], d["quality_id"] = d.fruit.map(FRUITS.index), d.quality.map(QUALITIES.index)
    d["combo_id"] = d.fruit_id * len(QUALITIES) + d.quality_id
    return d, mixed


df, MIXED_SET = apply_scope(RAW)
if SMOKE:
    df = pd.concat([g.sample(min(len(g), 8 if split == "train" else 4), random_state=0)
                    for (split, _), g in df.groupby(["split", "combo_id"])]).reset_index(drop=True)
    MIXED_SET = MIXED_SET.sample(12, random_state=0).reset_index(drop=True)

tr_idx, rest_idx = train_test_split(df.index, test_size=0.30, stratify=df.combo_id, random_state=SEED)
va_idx, te_idx = train_test_split(rest_idx, test_size=0.50, stratify=df.combo_id[rest_idx], random_state=SEED)
df["split_random"] = "train"
df.loc[va_idx, "split_random"] = "val"
df.loc[te_idx, "split_random"] = "test"
SPLIT_COLUMN = {"group": "split", "random": "split_random"}


def get_split(kind, name):
    return df[df[SPLIT_COLUMN[kind]] == name].reset_index(drop=True)


print(f"data: {DATA}  ({len(df)} images)")
print(df.pivot_table(index=["fruit", "quality"], columns="split", values="path", aggfunc="count")[["train", "val", "test"]].to_string())
leak = {}
for kind, col in SPLIT_COLUMN.items():
    train_groups = set(df.group[df[col] == "train"])
    leak[kind] = df[df[col] == "test"].group.isin(train_groups).mean()
    print(f"{kind:6s} split: {leak[kind]:.1%} of test images have a near-duplicate of the same photo in train")

# %% [markdown]
# ### Augmentation and sampling
# - **Ours:** crops keep ≥ 60 % of the image (the defect or second fruit stays in frame), small hue jitter only
#   (colour separates the fruits and ripe/rotten), **random grayscale for every class** (in the raw data all
#   grayscale images are good pomegranates), mild blur. Balanced sampling: weight `(1/class size)^p · (1/group size)^p`.
# - **Paper:** Keras `ImageDataGenerator` settings from FruitQ-GradeX — rotation ±40°, shift 20 %, zoom ±30 %,
#   shear, flips, brightness 0.7–1.3, channel shift ±20, pixels scaled to [0, 1]. No balancing.

# %%
class ChannelShift(nn.Module):
    """Keras channel_shift_range: one random offset per channel, given in 0-255 units."""

    def __init__(self, shift):
        super().__init__()
        self.shift = shift / 255

    def forward(self, x):
        return (x + torch.empty(x.shape[0], 1, 1).uniform_(-self.shift, self.shift)).clamp(0, 1)


resize_tf = T.Resize((S, S), antialias=True)  # evaluation squashes the whole image — same as the ONNX input


def make_transforms(augment, mean, std):
    tail = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    norm = T.Normalize(mean, std)
    if augment == "ours":
        train = T.Compose([
            T.RandomResizedCrop(S, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(20)], p=0.3),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            *tail, norm,
        ])
    elif augment == "paper":
        train = T.Compose([
            resize_tf,
            T.RandomAffine(degrees=40, translate=(0.2, 0.2), scale=(0.7, 1.3), shear=11.3),  # shear 0.2 rad
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.3),
            *tail, ChannelShift(20), norm,
        ])
    else:
        raise ValueError(augment)
    return train, T.Compose([resize_tf, *tail, norm])


class FruitDataset(Dataset):
    def __init__(self, frame, tf):
        self.paths = [DATA / p for p in frame.path]
        self.fruit = frame.fruit_id.to_numpy()
        self.quality = frame.quality_id.to_numpy()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        return self.tf(im), self.fruit[i], self.quality[i]


def make_loader(frame, tf, batch_size, balance_power=None):
    kw = dict(batch_size=batch_size, num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
              persistent_workers=NUM_WORKERS > 0)
    if balance_power is None:  # evaluation
        return DataLoader(FruitDataset(frame, tf), shuffle=False, **kw)
    if balance_power == 0:
        return DataLoader(FruitDataset(frame, tf), shuffle=True, drop_last=True, **kw)
    p = balance_power
    w = ((1 / frame.combo_id.map(frame.combo_id.value_counts())) ** p * (1 / frame.group.map(frame.group.value_counts())) ** p).to_numpy()
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(frame), replacement=True)
    return DataLoader(FruitDataset(frame, tf), sampler=sampler, drop_last=True, **kw)


tf_ours, _ = make_transforms("ours", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
tf_paper, _ = make_transforms("paper", (0, 0, 0), (1, 1, 1))
sample = get_split("group", "train").sample(8, random_state=1)
fig, axes = plt.subplots(3, 8, figsize=(16, 6.6))
for j, (_, r) in enumerate(sample.iterrows()):
    im = Image.open(DATA / r.path).convert("RGB")
    for i, (name, tf, mean, std) in enumerate([("original", T.Compose([resize_tf, T.ToImage(), T.ToDtype(torch.float32, scale=True)]), (0, 0, 0), (1, 1, 1)),
                                               ("ours", tf_ours, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                                               ("paper", tf_paper, (0, 0, 0), (1, 1, 1))]):
        x = tf(im)
        axes[i, j].imshow((x.permute(1, 2, 0).numpy() * np.array(std) + np.array(mean)).clip(0, 1))
        axes[i, j].set_title(f"{r.fruit}/{r.quality}" if i == 0 else name, fontsize=8)
        axes[i, j].axis("off")
fig.suptitle("augmentation: original / ours / paper")
show(fig, FIG / "augmentation.png")

# %% [markdown]
# ## 4. Models and closed-form Grad-CAM
#
# **FruitQCNet** (E1, E2): timm backbone → last feature map `A` → global average pool → dropout → two linear heads.
# For head `c`, `logit_c = W_c · mean_ij(A) + b_c`, so `∂logit_c/∂A_k,ij = W_ck/(h·w)` at every pixel. Plugging this
# constant gradient into the standard formulas (as in `pytorch-grad-cam`):
#
# - **Grad-CAM:** `α_k = W_ck/(hw)` → `map = ReLU(Σ_k α_k A_k)`
# - **Grad-CAM++:** `g = W_ck/(hw)`, `s_k = Σ_ij A_k,ij`, `w_k = hw · ReLU(g) · g² / (2g² + s_k g³ + ε)` → `map = ReLU(Σ_k w_k A_k)`
#
# **PaperCNN** (E3, E4): FruitQ-GradeX as published — 4 × [Conv3×3 → BN → ReLU → MaxPool] (32/64/128/256),
# GAP, Dense 512 + ReLU + Dropout 0.5 (L2 0.01), two softmax heads. The shared dense layer makes its heads
# non-linear in `A`, so its Grad-CAM needs gradients — i.e. a training framework (autograd) on the device,
# not just an inference runtime like ONNX Runtime / TFLite / an NPU.

# %%
class FruitQCNet(nn.Module):
    def __init__(self, arch, n_fruit, n_quality, dropout=0.3, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0, global_pool="")
        with torch.no_grad():
            k = self.backbone.forward_features(torch.zeros(1, 3, 64, 64)).shape[1]
        self.drop = nn.Dropout(dropout)
        self.fruit_head = nn.Linear(k, n_fruit)
        self.quality_head = nn.Linear(k, n_quality)

    def forward(self, x, return_features=False):
        A = self.backbone.forward_features(x)  # [B, K, h, w] last conv feature map
        z = self.drop(A.mean((2, 3)))
        fruit, quality = self.fruit_head(z), self.quality_head(z)
        return (fruit, quality, A) if return_features else (fruit, quality)


class PaperCNN(nn.Module):
    def __init__(self, n_fruit, n_quality):
        super().__init__()
        layers, c = [], 3
        for i, o in enumerate((32, 64, 128, 256)):
            layers += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
            if i < 3:
                layers.append(nn.MaxPool2d(2))
            c = o
        self.features = nn.Sequential(*layers)  # output of the last conv block = Grad-CAM layer (28x28)
        self.pool = nn.MaxPool2d(2)
        self.dense = nn.Linear(256, 512)
        self.drop = nn.Dropout(0.5)
        self.fruit_head = nn.Linear(512, n_fruit)
        self.quality_head = nn.Linear(512, n_quality)
        for m in self.modules():  # Keras defaults: Glorot-uniform weights, zero bias
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, return_features=False):
        A = self.features(x)
        z = self.drop(F.relu(self.dense(self.pool(A).mean((2, 3)))))
        fruit, quality = self.fruit_head(z), self.quality_head(z)
        return (fruit, quality, A) if return_features else (fruit, quality)


IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_model(arch, pretrained=True):
    """-> model, normalisation mean, std"""
    if arch == "paper_cnn":
        return PaperCNN(len(FRUITS), len(QUALITIES)), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    m = FruitQCNet(arch, len(FRUITS), len(QUALITIES), pretrained=pretrained)
    cfg = timm.data.resolve_model_data_config(m.backbone)
    return m, tuple(cfg["mean"]), tuple(cfg["std"])


def has_closed_form_cam(model):
    return isinstance(model, FruitQCNet)


def cam_maps(A, W, method="gradcam", eps=1e-7):
    """Closed-form Grad-CAM / Grad-CAM++ for a linear head on average-pooled features.
    A: [K, h, w] features of one image, W: [C, K] head weights -> [C, h, w] maps (unnormalised)."""
    K, h, w = A.shape
    flat = A.reshape(K, -1).astype(np.float64)
    g = W.astype(np.float64) / (h * w)  # [C, K] = d logit_c / d A_k (same at every pixel)
    if method == "gradcam":
        weights = g
    elif method == "gradcampp":
        s = flat.sum(1)  # [K]
        weights = (h * w) * np.maximum(g, 0) * g**2 / (2 * g**2 + s[None] * g**3 + eps)
    else:
        raise ValueError(method)
    return np.maximum(weights @ flat, 0).reshape(-1, h, w).astype(np.float32)


def autograd_cam(model, x, head, c, method="gradcam", eps=1e-7):
    """Reference Grad-CAM / Grad-CAM++ with real gradients (mirrors pytorch-grad-cam). head: 0 fruit, 1 quality."""
    out = model(x, return_features=True)
    A = out[2]
    grads = torch.autograd.grad(out[head][0, c], A)[0][0].detach().cpu().double()
    A0 = A[0].detach().cpu().double()
    if method == "gradcam":
        weights = grads.mean((1, 2))
    else:
        g2, g3 = grads**2, grads**3
        aij = g2 / (2 * g2 + A0.sum((1, 2))[:, None, None] * g3 + eps)
        aij = torch.where(grads != 0, aij, torch.zeros_like(aij))
        weights = (torch.relu(grads) * aij).sum((1, 2))
    return torch.relu((weights[:, None, None] * A0).sum(0)).float().cpu().numpy()


x_check = T.Compose([resize_tf, T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(*IMAGENET)])(
    Image.open(DATA / get_split("group", "val").path[0]).convert("RGB"))[None]
for eid in ("effnet_lite0", "mobilenetv3"):
    net = build_model(EXPERIMENTS[eid]["arch"])[0].eval()
    with torch.no_grad():
        _, _, A = net(x_check, return_features=True)
    for head, layer in enumerate((net.fruit_head, net.quality_head)):
        W = layer.weight.detach().numpy()
        for method in ("gradcam", "gradcampp"):
            closed = cam_maps(A[0].numpy(), W, method)
            for c in range(W.shape[0]):
                ref = autograd_cam(net, x_check, head, c, method)
                err, scale = np.abs(closed[c] - ref).max(), max(np.abs(closed[c]).max(), ref.max())
                assert err <= 1e-4 * scale + 1e-7, (eid, head, method, c, err, scale)  # float32 rounding only
    print(f"{eid}: closed-form Grad-CAM / Grad-CAM++ match autograd ✓  (feature map {tuple(A.shape[1:])})")
del net

# %% [markdown]
# ## 5. Training and evaluation functions
# **Checkpoint selection** (all models): highest `(fruit macro-F1 + quality macro-F1) / 2` on validation,
# preferring epochs with bad-fruit recall ≥ 0.95. **Calibration:** one temperature per head fitted on validation.
# **Confidence intervals:** group bootstrap (whole photo groups resampled).

# %%
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def weighted_cm(y, p, n, w):
    return np.bincount(y * n + p, weights=w, minlength=n * n).reshape(n, n)


def macro_f1(cm):
    tp_ = np.diag(cm)
    prec = tp_ / np.maximum(cm.sum(0), 1e-12)
    rec = tp_ / np.maximum(cm.sum(1), 1e-12)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return f1[cm.sum(1) > 0].mean()  # classes present in the ground truth


def metric_suite(yf, pf, yq, pq, w=None):
    """Headline metrics from (true, predicted) labels. `w` = per-sample weights (used by the bootstrap)."""
    w = np.ones(len(yf)) if w is None else w
    nf, nq = len(FRUITS), len(QUALITIES)
    cmf, cmq = weighted_cm(yf, pf, nf, w), weighted_cm(yq, pq, nq, w)
    cmc = weighted_cm(yf * nq + yq, pf * nq + pq, nf * nq, w)
    rec_q = np.diag(cmq) / np.maximum(cmq.sum(1), 1e-12)
    rec_f = np.diag(cmf) / np.maximum(cmf.sum(1), 1e-12)
    return dict(
        fruit_acc=np.trace(cmf) / w.sum(),
        fruit_macro_f1=macro_f1(cmf),
        fruit_bal_acc=rec_f[cmf.sum(1) > 0].mean(),
        quality_acc=np.trace(cmq) / w.sum(),
        quality_macro_f1=macro_f1(cmq),
        quality_bal_acc=rec_q[cmq.sum(1) > 0].mean(),
        exact_match=np.trace(cmc) / w.sum(),
        combo_macro_f1=macro_f1(cmc),
        bad_recall=rec_q[BAD],
        good_bad_swap=(cmq[GOOD, BAD] + cmq[BAD, GOOD]) / max(cmq[GOOD].sum() + cmq[BAD].sum(), 1e-12),
    )


def paper_comparable(yf, yq, lq):
    """Good-vs-bad accuracy on the fruits shared with FruitQ-GradeX (apple, banana, orange)."""
    m = np.isin(yf, SHARED_WITH_PAPER)
    pred = np.where(lq[m, GOOD] >= lq[m, BAD], GOOD, BAD)
    return float((pred == yq[m]).mean()) if m.any() else float("nan")


def bootstrap_ci(yf, pf, yq, pq, groups, n):
    rng = np.random.default_rng(SEED)
    gid = pd.Series(groups).astype("category").cat.codes.to_numpy()
    G = gid.max() + 1
    boot = pd.DataFrame([metric_suite(yf, pf, yq, pq, w=np.bincount(rng.integers(0, G, G), minlength=G)[gid].astype(float))
                         for _ in range(n)])
    return {k: [boot[k].quantile(0.025), boot[k].quantile(0.975)] for k in boot}


def fit_temperature(logits, y):
    # T >= 1 only: calibration may soften probabilities, never sharpen them. Run v1 let T go down to 0.2; with 100 %
    # validation fruit accuracy the search hit that bound and every answer on the Pi looked ~100 % sure (fixed in the
    # engine with max(1, T) on Nov 13; here the search range itself is fixed for the next run).
    temps = np.exp(np.linspace(np.log(1.0), np.log(5.0), 300))
    nll = [-np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean() for t in temps]
    return float(temps[int(np.argmin(nll))])


def ece(prob, y, bins=15):
    conf, correct = prob.max(1), prob.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


TAUS = np.linspace(0, 1, 201)


def coverage_curve(pf, pq, yf, yq):
    conf = pf.max(1) * pq.max(1)
    ok = (pf.argmax(1) == yf) & (pq.argmax(1) == yq)
    cov = np.array([(conf >= t).mean() for t in TAUS])
    acc = np.array([ok[conf >= t].mean() if (conf >= t).any() else np.nan for t in TAUS])
    return cov, acc


@torch.no_grad()
def predict(model, loader):
    model.eval()
    lf, lq = [], []
    for x, _, _ in loader:
        f, q = model(x.to(device, non_blocking=True))
        lf.append(f.float().cpu())
        lq.append(q.float().cpu())
    return torch.cat(lf).numpy(), torch.cat(lq).numpy()


def selection_key(m):
    return (m["bad_recall"] >= EVAL["bad_recall_min"], (m["fruit_macro_f1"] + m["quality_macro_f1"]) / 2)


def count_macs_params(model):
    m = copy.deepcopy(model).cpu().eval()
    macs, params = tp.utils.count_ops_and_params(m, torch.zeros(1, 3, S, S))
    return int(macs), int(params)


def train(model, recipe, tr, va, train_tf, eval_tf, ckpt_path):
    R = RECIPES[recipe]
    model.to(device)
    train_loader = make_loader(tr, train_tf, R["batch_size"], R["balance_power"])
    val_loader = make_loader(va, eval_tf, R["batch_size"])
    if R["optimizer"] == "adamw":
        heads = list(model.fruit_head.parameters()) + list(model.quality_head.parameters())
        head_ids = {id(p) for p in heads}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW([{"params": body, "lr": R["lr_backbone"]}, {"params": heads, "lr": R["lr_heads"]}],
                                weight_decay=R["weight_decay"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=R["base_lr"])
    steps = len(train_loader)
    if R["schedule"] == "cyclic":
        sched = torch.optim.lr_scheduler.CyclicLR(opt, base_lr=R["base_lr"], max_lr=R["max_lr"], step_size_up=R["step_size"],
                                                  mode="triangular", cycle_momentum=False)
    else:
        total, warm = R["epochs"] * steps, R["warmup_epochs"] * steps

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ce = nn.CrossEntropyLoss(label_smoothing=R["label_smoothing"])
    wf, wq = R["loss_weights"]
    yf_val, yq_val = va.fruit_id.to_numpy(), va.quality_id.to_numpy()

    history, best_key, best_epoch, t_start = [], None, 0, time.time()
    for epoch in range(1, R["epochs"] + 1):
        t0 = time.time()
        model.train()
        running, n = 0.0, 0
        for x, yf, yq in train_loader:
            x, yf, yq = x.to(device, non_blocking=True), yf.to(device), yq.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lf, lq = model(x)
                loss = wf * ce(lf, yf) + wq * ce(lq, yq)
            if R["dense_l2"]:
                loss = loss + R["dense_l2"] * model.dense.weight.float().pow(2).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item() * len(x)
            n += len(x)
        lf_val, lq_val = predict(model, val_loader)
        m = metric_suite(yf_val, lf_val.argmax(1), yq_val, lq_val.argmax(1))
        key = selection_key(m)
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch}, ckpt_path)
        history.append(dict(epoch=epoch, train_loss=running / n, **m, secs=time.time() - t0))
        print(f"  ep {epoch:2d}  loss {running / n:.3f}  fruit F1 {m['fruit_macro_f1']:.3f}  quality F1 {m['quality_macro_f1']:.3f}  "
              f"exact {m['exact_match']:.3f}  bad-recall {m['bad_recall']:.3f}  {time.time() - t0:.0f}s{'  *' if improved else ''}")
        if R["patience"] and epoch - best_epoch >= R["patience"]:
            print(f"  early stop: no improvement for {R['patience']} epochs")
            break
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    return pd.DataFrame(history), best_epoch, (time.time() - t_start) / 60


def evaluate(model, eid, split, eval_tf, extra):
    """Validation-fitted calibration + full test metrics; saves logits and result.json."""
    d = EXP / eid
    va, te = get_split(split, "val"), get_split(split, "test")
    lf_va, lq_va = predict(model, make_loader(va, eval_tf, 64))
    lf_te, lq_te = predict(model, make_loader(te, eval_tf, 64))
    yf_va, yq_va, yf_te, yq_te = va.fruit_id.to_numpy(), va.quality_id.to_numpy(), te.fruit_id.to_numpy(), te.quality_id.to_numpy()
    t_f, t_q = fit_temperature(lf_va, yf_va), fit_temperature(lq_va, yq_va)
    cov, acc = coverage_curve(softmax(lf_va / t_f), softmax(lq_va / t_q), yf_va, yq_va)
    meets = np.nonzero(np.nan_to_num(acc) >= EVAL["target_covered_accuracy"])[0]
    min_conf = max(float(TAUS[meets[0]]) if len(meets) else 0.9, 0.5)
    pf, pq = softmax(lf_te / t_f), softmax(lq_te / t_q)
    test = metric_suite(yf_te, pf.argmax(1), yq_te, pq.argmax(1))
    macs, params = count_macs_params(model)
    # timm keeps an unused `conv_head` in some backbones (MobileNetV3: 960 -> 1280) that forward_features never runs;
    # report it so the thesis can state the parameter count of the executed graph (review note B10).
    unused = sum(p.numel() for n, p in model.named_parameters() if "conv_head" in n or "classifier" in n)
    if unused:
        print(f"  note: {unused:,} parameters belong to timm's unused conv_head/classifier (counted in params={params:,})")
    result = dict(
        id=eid, split=split, **extra,
        temperature={"fruit": t_f, "quality": t_q}, min_confidence=min_conf,
        val=metric_suite(yf_va, lf_va.argmax(1), yq_va, lq_va.argmax(1)),
        test=test,
        test_ci95=bootstrap_ci(yf_te, pf.argmax(1), yq_te, pq.argmax(1), te.group, EVAL["n_bootstrap"]),
        ece={"fruit_raw": ece(softmax(lf_te), yf_te), "quality_raw": ece(softmax(lq_te), yq_te),
             "fruit": ece(pf, yf_te), "quality": ece(pq, yq_te)},
        binary_quality_acc_shared=paper_comparable(yf_te, yq_te, lq_te),
        macs=macs, params=params,
    )
    np.savez(d / "logits.npz", lf_val=lf_va, lq_val=lq_va, lf_test=lf_te, lq_test=lq_te)
    (d / "result.json").write_text(json.dumps(jsonable(result), indent=2))
    return result


def plot_history(hist, best_epoch, title, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.6))
    a1.plot(hist.epoch, hist.train_loss)
    a1.set(title=f"{title}: train loss", xlabel="epoch")
    for k in ("fruit_macro_f1", "quality_macro_f1", "exact_match", "bad_recall"):
        a2.plot(hist.epoch, hist[k], label=k)
    a2.axvline(best_epoch, color="gray", ls="--", lw=1)
    a2.set(title=f"{title}: validation (best epoch {best_epoch})", xlabel="epoch")
    a2.legend(fontsize=8)
    show(fig, path)


# %% [markdown]
# ## 6. Experiments E1–E4

# %%
MODELS, RESULTS, NORM = {}, {}, {}


def run_experiment(eid):
    E = EXPERIMENTS[eid]
    d = EXP / eid
    d.mkdir(exist_ok=True)
    model, mean, std = build_model(E["arch"])
    NORM[eid] = (mean, std)
    if (d / "result.json").exists():
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu")["model"])
        print(f"{eid}: loaded finished experiment")
        return model.to(device).eval(), json.loads((d / "result.json").read_text())
    print(f"=== {eid}: {E['title']} — recipe '{E['recipe']}', {E['split']} split ===")
    train_tf, eval_tf = make_transforms(RECIPES[E["recipe"]]["augment"], mean, std)
    hist, best_epoch, minutes = train(model, E["recipe"], get_split(E["split"], "train"), get_split(E["split"], "val"),
                                      train_tf, eval_tf, d / "best.pt")
    hist.to_csv(d / "history.csv", index=False)
    plot_history(hist, best_epoch, E["title"], FIG / f"training_{eid}.png")
    return model, evaluate(model, eid, E["split"], eval_tf, dict(
        title=E["title"], arch=E["arch"], recipe=E["recipe"], mean=mean, std=std,
        best_epoch=best_epoch, epochs_run=len(hist), train_minutes=minutes))


for eid in EXPERIMENTS:
    MODELS[eid], RESULTS[eid] = run_experiment(eid)

if DEPLOY == "auto":
    DEPLOY = max(("effnet_lite0", "mobilenetv3"),
                 key=lambda e: (selection_key(RESULTS[e]["val"]), -RESULTS[e]["macs"]))
    print(f"\ndeployed model family: {DEPLOY} (chosen on validation)")
else:
    print(f"\ndeployed model family: {DEPLOY} (set in the configuration)")

# %% [markdown]
# ### Comparison table and leakage
# `binary_quality_acc_shared` = good-vs-bad accuracy on apple, banana and orange — the closest like-for-like number to
# the paper's quality accuracy (the paper's 4th fruit is guava, ours is pomegranate).

# %%
def ci_str(r, k):
    lo, hi = r["test_ci95"][k]
    return f"{r['test'][k]:.3f} [{lo:.3f}, {hi:.3f}]"


rows = {}
for eid, r in RESULTS.items():
    rows[r["title"]] = {
        "split": r["split"], "params (M)": r["params"] / 1e6, "MACs (G)": r["macs"] / 1e9,
        "fruit macro-F1 [95% CI]": ci_str(r, "fruit_macro_f1"),
        "quality macro-F1 [95% CI]": ci_str(r, "quality_macro_f1"),
        "exact match [95% CI]": ci_str(r, "exact_match"),
        "fruit acc": r["test"]["fruit_acc"], "quality acc": r["test"]["quality_acc"],
        "bad recall": r["test"]["bad_recall"], "good↔bad swap": r["test"]["good_bad_swap"],
        "good/bad acc (shared fruits)": r["binary_quality_acc_shared"],
        "ECE fruit/quality": f"{r['ece']['fruit']:.3f} / {r['ece']['quality']:.3f}",
        "train (min)": r["train_minutes"],
    }
experiments_table = pd.DataFrame(rows).T
experiments_table.index.name = "model"
save_table(experiments_table, "experiments")

g, rnd = RESULTS["paper_cnn"], RESULTS["paper_cnn_random"]
leakage_table = pd.DataFrame({
    "test images with a near-duplicate in train": [leak["random"], leak["group"]],
    "fruit acc": [rnd["test"]["fruit_acc"], g["test"]["fruit_acc"]],
    "quality acc": [rnd["test"]["quality_acc"], g["test"]["quality_acc"]],
    "exact match": [rnd["test"]["exact_match"], g["test"]["exact_match"]],
    "quality macro-F1": [rnd["test"]["quality_macro_f1"], g["test"]["quality_macro_f1"]],
    "good/bad acc (shared fruits)": [rnd["binary_quality_acc_shared"], g["binary_quality_acc_shared"]],
}, index=["random split (paper's protocol)", "leak-free split"])
leakage_table.loc["inflation (points)"] = (leakage_table.iloc[0] - leakage_table.iloc[1]) * 100
leakage_table.index.name = "FruitQ-GradeX CNN"
save_table(leakage_table, "leakage")
print(f"\nFruitQ-GradeX paper reported: fruit acc {PAPER_REPORTED['fruit_acc']:.4f}, quality acc "
      f"{PAPER_REPORTED['quality_acc']:.4f} ({PAPER_REPORTED['setup']})")

# %% [markdown]
# ## 7. Compression: structured pruning + fine-tuning
# Whole channels are removed (Torch-Pruning, L2-magnitude importance, channel counts rounded to multiples of 8),
# so layers are physically smaller — this is what cuts latency and memory on a CPU. Unstructured pruning would only
# zero individual weights, which dense CPU kernels still multiply. The two heads keep their outputs; their inputs
# shrink with the last layer, so the closed-form heatmaps still apply.

# %%
def prune_experiment(ratio):
    eid = f"{DEPLOY}_p{int(ratio * 100)}"
    d = EXP / eid
    d.mkdir(exist_ok=True)
    mean, std = NORM[DEPLOY]
    NORM[eid] = (mean, std)
    if (d / "result.json").exists():
        print(f"{eid}: loaded finished experiment")
        return eid, torch.load(d / "model.pt", map_location=device, weights_only=False).eval(), json.loads((d / "result.json").read_text())
    print(f"=== {eid}: prune {ratio:.0%} of channels, fine-tune ===")
    model = copy.deepcopy(MODELS[DEPLOY]).cpu().eval()
    pruner = tp.pruner.MetaPruner(model, torch.zeros(1, 3, S, S), importance=tp.importance.GroupMagnitudeImportance(p=2),
                                  pruning_ratio=ratio, ignored_layers=[model.fruit_head, model.quality_head], round_to=8)
    pruner.step()
    model.to(device)
    train_tf, eval_tf = make_transforms("ours", mean, std)
    va = get_split("group", "val")
    lf, lq = predict(model, make_loader(va, eval_tf, 64))
    before_ft = metric_suite(va.fruit_id.to_numpy(), lf.argmax(1), va.quality_id.to_numpy(), lq.argmax(1))
    print(f"  right after pruning (val): exact {before_ft['exact_match']:.3f}, fruit F1 {before_ft['fruit_macro_f1']:.3f}, "
          f"quality F1 {before_ft['quality_macro_f1']:.3f}")
    hist, best_epoch, minutes = train(model, "finetune", get_split("group", "train"), va, train_tf, eval_tf, d / "best.pt")
    hist.to_csv(d / "history.csv", index=False)
    torch.save(model, d / "model.pt")
    result = evaluate(model, eid, "group", eval_tf, dict(
        title=f"{EXPERIMENTS[DEPLOY]['title']} pruned {ratio:.0%}", arch=EXPERIMENTS[DEPLOY]["arch"], recipe="finetune",
        mean=mean, std=std, prune_ratio=ratio, val_before_finetune=before_ft,
        best_epoch=best_epoch, epochs_run=len(hist), train_minutes=minutes))
    return eid, model, result


for ratio in PRUNE_RATIOS:
    eid, MODELS[eid], RESULTS[eid] = prune_experiment(ratio)

# %% [markdown]
# ## 8. Export to ONNX (FP32 + INT8) and compression ladder
# Every model takes a **uint8 RGB image `[N, 224, 224, 3]`** (normalisation is inside the graph) and returns
# `fruit_logits`, `quality_logits` and `features` (the last feature map the heatmaps are computed from).
# INT8 = ONNX Runtime static quantisation (QDQ, signed 8-bit activations and per-channel weights, percentile
# calibration on training images). Latency here is this machine's CPU — **indicative only**: on Colab's x86 CPUs INT8 is often *slower*
# than FP32, on the Pi's ARM CPU it is ~3x faster. The Pi app's `benchmark.py` gives the real numbers.

# %%
class ExportModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1) * 255)

    def forward(self, image):
        x = (image.permute(0, 3, 1, 2).float() - self.mean) / self.std
        return self.model(x, return_features=True)


def onnx_export(model, path):
    kw = dict(input_names=["image"], output_names=["fruit_logits", "quality_logits", "features"],
              dynamic_axes={n: {0: "batch"} for n in ("image", "fruit_logits", "quality_logits", "features")},
              opset_version=17)
    example = torch.zeros(1, S, S, 3, dtype=torch.uint8)
    try:
        torch.onnx.export(model, (example,), str(path), dynamo=False, **kw)
    except TypeError:  # older torch without the `dynamo` switch
        torch.onnx.export(model, (example,), str(path), **kw)
    except Exception as e:  # newer torch without the TorchScript exporter
        print(f"TorchScript ONNX exporter unavailable ({type(e).__name__}); using the dynamo exporter")
        batch = torch.export.Dim("batch", min=1, max=1024)  # example of 2: size-1 dims would be fixed
        torch.onnx.export(model, (torch.zeros(2, S, S, 3, dtype=torch.uint8),), str(path), dynamo=True,
                          external_data=False, input_names=kw["input_names"], output_names=kw["output_names"],
                          dynamic_shapes=({0: batch},))


class CalibReader(CalibrationDataReader):
    def __init__(self, images):
        self.it = iter([{"image": im[None]} for im in images])

    def get_next(self):
        return next(self.it, None)


def uint8_images(frame):
    return np.stack([np.asarray(resize_tf(Image.open(DATA / p).convert("RGB"))) for p in frame.path])


def ort_session(path, threads=None):
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_onnx(path, images, batch=32):
    sess = ort_session(path)
    outs = [sess.run(["fruit_logits", "quality_logits"], {"image": images[i:i + batch]}) for i in range(0, len(images), batch)]
    return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])


def latency_ms(path, image, threads=CPU_THREADS, n=50):
    sess = ort_session(path, threads)
    for _ in range(5):
        sess.run(None, {"image": image})
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        sess.run(None, {"image": image})
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


BUNDLE = OUT / "bundle"
(BUNDLE / "models").mkdir(parents=True, exist_ok=True)
te = get_split("group", "test")
yf_test, yq_test = te.fruit_id.to_numpy(), te.quality_id.to_numpy()
test_u8 = uint8_images(te)
tr_g = get_split("group", "train")
per_class = max(1, EVAL["n_calibration"] // len(COMBOS))
calib_u8 = uint8_images(pd.concat([g.sample(min(len(g), per_class), random_state=0) for _, g in tr_g.groupby("combo_id")]))

VARIANTS = []
for eid in ["effnet_lite0", "mobilenetv3", "paper_cnn"] + [f"{DEPLOY}_p{int(r * 100)}" for r in PRUNE_RATIOS]:
    r, model = RESULTS[eid], MODELS[eid]
    cpu_model = copy.deepcopy(model).cpu().eval()
    fp32, int8 = BUNDLE / "models" / f"{eid}_fp32.onnx", BUNDLE / "models" / f"{eid}_int8.onnx"
    onnx_export(ExportModel(cpu_model, *NORM[eid]).eval(), fp32)
    pre = OUT / f"{eid}_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    # S8S8 (signed activations): ONNX Runtime's recommended QDQ setting. U8S8 can saturate on x86 CPUs without VNNI
    # (Colab), which cut INT8 accuracy there by up to 34 points in run v1; on ARM both give the same accuracy and speed.
    # Percentile calibration ignores rare activation outliers: on ARM it took MobileNetV3's INT8 drop from 2.6 to
    # 0.6 points and left EfficientNet-Lite0 (-0.07) and the paper CNN (+0.3) as good as MinMax.
    quantize_static(str(pre), str(int8), CalibReader(calib_u8), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink()
    heads = None
    if has_closed_form_cam(cpu_model):
        heads = f"models/{eid}_heads.npz"
        np.savez(BUNDLE / heads,
                 fruit_W=cpu_model.fruit_head.weight.detach().numpy(), fruit_b=cpu_model.fruit_head.bias.detach().numpy(),
                 quality_W=cpu_model.quality_head.weight.detach().numpy(), quality_b=cpu_model.quality_head.bias.detach().numpy())
    torch_logits = np.load(EXP / eid / "logits.npz")
    for precision, path in (("fp32", fp32), ("int8", int8)):
        lf, lq = run_onnx(path, test_u8)
        if precision == "fp32":
            diff = max(np.abs(lf - torch_logits["lf_test"]).max(), np.abs(lq - torch_logits["lq_test"]).max())
            print(f"{eid}: FP32 ONNX vs PyTorch max |Δlogit| {diff:.1e}")
        m = metric_suite(yf_test, lf.argmax(1), yq_test, lq.argmax(1))
        med, p95 = latency_ms(path, test_u8[:1])
        VARIANTS.append(dict(
            name=f"{eid}_{precision}", experiment=eid, title=r["title"], precision=precision,
            onnx=f"models/{path.name}", heads=heads, closed_form_cam=heads is not None,
            size_mb=os.path.getsize(path) / 1e6, params=r["params"], macs=r["macs"],
            latency_ms_here=med, latency_p95_ms_here=p95,
            temperature=r["temperature"], min_confidence=r["min_confidence"],
            test=m, binary_quality_acc_shared=paper_comparable(yf_test, yq_test, lq),
        ))
        print(f"  {precision}: {VARIANTS[-1]['size_mb']:.1f} MB, {med:.1f} ms, exact {m['exact_match']:.4f}, "
              f"fruit F1 {m['fruit_macro_f1']:.4f}, quality F1 {m['quality_macro_f1']:.4f}")

base = next(v for v in VARIANTS if v["name"] == f"{DEPLOY}_fp32")["test"]
for v in VARIANTS:
    v["drop_points_vs_deploy_fp32"] = max((base[k] - v["test"][k]) * 100 for k in ("exact_match", "fruit_macro_f1", "quality_macro_f1"))
candidates = [v for v in VARIANTS if v["experiment"].startswith(DEPLOY) and v["drop_points_vs_deploy_fp32"] <= EVAL["max_drop_points"]]
# Fewest MACs, INT8 preferred: what's fast on the Pi's ARM CPU. This machine's latency isn't used — INT8 can be slower
# than FP32 on x86 without VNNI (Colab) while being ~3x faster on ARM. benchmark.py on the Pi gives the real numbers.
RECOMMENDED = min(candidates, key=lambda v: (v["macs"], v["precision"] != "int8"))["name"]
print(f"\nrecommended for the Pi: {RECOMMENDED} (smallest {DEPLOY} variant within {EVAL['max_drop_points']} points of its FP32 model)")
if platform.machine().lower() in ("x86_64", "amd64"):
    print("NOTE: INT8 accuracy measured on this x86 CPU can be far below what an ARM CPU gets (run v1: paper CNN 61 % here, "
          "95 % on ARM). Re-measure on the Pi or an Apple-silicon Mac: pi_app/benchmark.py --testset <fruitnet_clean>, which "
          "also writes the corrected recommendation into the bundle.")

compression_table = pd.DataFrame({
    v["name"]: {"params (M)": v["params"] / 1e6, "MACs (G)": v["macs"] / 1e9, "ONNX size (MB)": v["size_mb"],
                f"latency here (ms, {platform.machine()})": v["latency_ms_here"],
                "exact match": v["test"]["exact_match"], "fruit macro-F1": v["test"]["fruit_macro_f1"],
                "quality macro-F1": v["test"]["quality_macro_f1"], "bad recall": v["test"]["bad_recall"],
                "drop vs deploy FP32 (points)": v["drop_points_vs_deploy_fp32"]}
    for v in VARIANTS}).T
compression_table.index.name = "variant"
save_table(compression_table, "compression")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5))
for v in VARIANTS:
    a1.scatter(v["latency_ms_here"], v["test"]["exact_match"], s=40 + 12 * v["size_mb"],
               marker="o" if v["precision"] == "fp32" else "s", alpha=0.7)
    a1.annotate(v["name"], (v["latency_ms_here"], v["test"]["exact_match"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
a1.set(xlabel=f"latency per image on this CPU (ms)", ylabel="exact match (test)",
       title="accuracy vs latency (marker size = ONNX size; ○ FP32, □ INT8)")
ladder = [v for v in VARIANTS if v["experiment"].startswith(DEPLOY)]
xs = np.arange(len(ladder))
a2.bar(xs - 0.2, [v["size_mb"] for v in ladder], 0.4, label="ONNX size (MB)")
a2.bar(xs + 0.2, [v["latency_ms_here"] for v in ladder], 0.4, label="latency (ms)")
a2.set_xticks(xs, [v["name"] for v in ladder], rotation=30, ha="right", fontsize=8)
a2b = a2.twinx()
a2b.plot(xs, [v["test"]["exact_match"] for v in ladder], "k.-", label="exact match")
a2b.set_ylabel("exact match")
a2.set_title(f"compression ladder: {DEPLOY}")
a2.legend(loc="upper left", fontsize=8)
show(fig, FIG / "compression.png")

# %% [markdown]
# ## 9. Deployed model in detail
# Full test report, calibration and coverage, confusion matrices — for the deployed family's FP32 model.

# %%
r = RESULTS[DEPLOY]
lg = np.load(EXP / DEPLOY / "logits.npz")
pf_test, pq_test = softmax(lg["lf_test"] / r["temperature"]["fruit"]), softmax(lg["lq_test"] / r["temperature"]["quality"])
pf_lab, pq_lab = pf_test.argmax(1), pq_test.argmax(1)

summary = pd.DataFrame({"value": r["test"], "ci_low": {k: v[0] for k, v in r["test_ci95"].items()},
                        "ci_high": {k: v[1] for k, v in r["test_ci95"].items()}})
summary["target"] = [f"{TARGETS[k][0]} {TARGETS[k][1]}" if k in TARGETS else "" for k in summary.index]
summary["met"] = ["✓" if k in TARGETS and (r["test"][k] >= TARGETS[k][1] if TARGETS[k][0] == ">=" else r["test"][k] <= TARGETS[k][1])
                  else "✗" if k in TARGETS else "" for k in summary.index]
summary.index.name = "metric"
save_table(summary, f"test_summary_{DEPLOY}")

combo_true, combo_pred = yf_test * len(QUALITIES) + yq_test, pf_lab * len(QUALITIES) + pq_lab
reports = ("FRUIT\n" + classification_report(yf_test, pf_lab, labels=range(len(FRUITS)), target_names=FRUITS, digits=3, zero_division=0)
           + "\nQUALITY\n" + classification_report(yq_test, pq_lab, labels=range(len(QUALITIES)), target_names=QUALITIES, digits=3, zero_division=0)
           + "\nFRUIT × QUALITY\n" + classification_report(combo_true, combo_pred, labels=range(len(COMBOS)), target_names=COMBOS, digits=3, zero_division=0))
(TAB / f"classification_report_{DEPLOY}.txt").write_text(reports)
print(reports)
gray = te.is_gray.to_numpy() == 1
if gray.any():
    print(f"grayscale test images ({gray.sum()}): fruit acc {np.mean(pf_lab[gray] == yf_test[gray]):.3f}, "
          f"quality acc {np.mean(pq_lab[gray] == yq_test[gray]):.3f}  | colour: fruit acc "
          f"{np.mean(pf_lab[~gray] == yf_test[~gray]):.3f}, quality acc {np.mean(pq_lab[~gray] == yq_test[~gray]):.3f}")


def plot_cm(ax, cm, names, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set(xlabel="predicted", ylabel="true", title=title)


ones = np.ones(len(te))
fig = plt.figure(figsize=(17, 6.5))
plot_cm(fig.add_subplot(1, 3, 1), weighted_cm(yf_test, pf_lab, len(FRUITS), ones), FRUITS, "fruit")
plot_cm(fig.add_subplot(1, 3, 2), weighted_cm(yq_test, pq_lab, len(QUALITIES), ones), QUALITIES, "quality")
plot_cm(fig.add_subplot(1, 3, 3), weighted_cm(combo_true, combo_pred, len(COMBOS), ones), COMBOS, "fruit × quality")
show(fig, FIG / f"confusion_{DEPLOY}.png")

va = get_split("group", "val")
cov_val, acc_val = coverage_curve(softmax(lg["lf_val"] / r["temperature"]["fruit"]), softmax(lg["lq_val"] / r["temperature"]["quality"]),
                                  va.fruit_id.to_numpy(), va.quality_id.to_numpy())
cov_test, acc_test = coverage_curve(pf_test, pq_test, yf_test, yq_test)
i = int(np.searchsorted(TAUS, r["min_confidence"]))
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, logits, t, y) in zip(axes[:2], [("fruit", lg["lf_test"], r["temperature"]["fruit"], yf_test),
                                               ("quality", lg["lq_test"], r["temperature"]["quality"], yq_test)]):
    for label, pr in [("before", softmax(logits)), ("after T", softmax(logits / t))]:
        conf, correct = pr.max(1), pr.argmax(1) == y
        idx = np.clip(np.digitize(conf, np.linspace(0, 1, 11)) - 1, 0, 9)
        bins = [b for b in range(10) if (idx == b).any()]
        ax.plot([conf[idx == b].mean() for b in bins], [correct[idx == b].mean() for b in bins], "o-", label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title=f"{name} reliability (test)", xlabel="confidence", ylabel="accuracy")
    ax.legend()
axes[2].plot(cov_val, acc_val, label="val")
axes[2].plot(cov_test, acc_test, label="test")
axes[2].scatter([cov_test[i]], [acc_test[i]], color="red", zorder=3, label=f"threshold {r['min_confidence']:.2f}")
axes[2].set(title="coverage vs accuracy (exact match)", xlabel="share of images answered", ylabel="accuracy on answered")
axes[2].legend()
show(fig, FIG / f"calibration_{DEPLOY}.png")
print(f"'uncertain' threshold {r['min_confidence']:.3f}: answers {cov_test[i]:.1%} of test images, {acc_test[i]:.2%} of those fully correct")

# %% [markdown]
# ## 9b. Challenge test: *mixed* photos
# FruitNet's *mixed* photos show good and bad fruit of one type together. The model knows only good and bad and was never
# trained on them, so there is no right quality answer. The question is whether it **hesitates**: is the joint confidence lower
# than on ordinary test photos, and how many fall below the UNCERTAIN threshold? The fruit name does have a right answer.
# Caution when reading the result: these photos are also different pictures (heaps, grass, blue sheet), so a low confidence
# may come from the scene and not from the mixture. The INT8 numbers for the thesis come from an ARM CPU.

# %%
def auroc(low, high):
    """Probability that a random value of `low` is below a random value of `high` (ties count half)."""
    ranks = pd.Series(np.concatenate([low, high])).rank().to_numpy()
    return float((ranks[len(low):].sum() - len(high) * (len(high) + 1) / 2) / (len(low) * len(high)))


mixed_u8 = uint8_images(MIXED_SET)
rows = {}
for v in VARIANTS:
    if v["experiment"] not in (DEPLOY, "mobilenetv3", "paper_cnn"):
        continue
    t_f, t_q = v["temperature"]["fruit"], v["temperature"]["quality"]
    (lf_m, lq_m), (lf_t, lq_t) = run_onnx(BUNDLE / v["onnx"], mixed_u8), run_onnx(BUNDLE / v["onnx"], test_u8)
    pm, qm, pt, qt = softmax(lf_m / t_f), softmax(lq_m / t_q), softmax(lf_t / t_f), softmax(lq_t / t_q)
    cm_, ct = pm.max(1) * qm.max(1), pt.max(1) * qt.max(1)
    rows[v["name"]] = {
        "mixed photos": len(MIXED_SET), "fruit right": float((pm.argmax(1) == MIXED_SET.fruit.map(FRUITS.index)).mean()),
        "answered good": float((qm.argmax(1) == GOOD).mean()), "answered bad": float((qm.argmax(1) == BAD).mean()),
        "median joint conf, mixed": float(np.median(cm_)), "median joint conf, test": float(np.median(ct)),
        "UNCERTAIN, mixed": float((cm_ < v["min_confidence"]).mean()), "UNCERTAIN, test": float((ct < v["min_confidence"]).mean()),
        "AUROC (confidence separates them)": auroc(cm_, ct)}
mixed_table = pd.DataFrame(rows).T
mixed_table.index.name = "variant"
save_table(mixed_table, "mixed_challenge")

# %% [markdown]
# ## 10. Explainability: dual Grad-CAM audit
# Where does each head look? Check that **quality** focuses on defects. Then the same images through the
# paper's CNN (Grad-CAM by backpropagation), and what producing both heatmaps costs at inference time.

# %%
def overlay(img, cam, alpha=0.45):
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    up = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.shape[1::-1], Image.BILINEAR)) / 255.0
    return (1 - alpha) * img / 255.0 + alpha * plt.cm.jet(up)[..., :3]


def tensor_for(eid, path):
    return T.Compose([resize_tf, T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(*NORM[eid])])(
        Image.open(DATA / path).convert("RGB"))[None].to(device)


deploy_model = MODELS[DEPLOY].eval()
W_fruit = deploy_model.fruit_head.weight.detach().cpu().numpy()
W_quality = deploy_model.quality_head.weight.detach().cpu().numpy()
right = (pf_lab == yf_test) & (pq_lab == yq_test)
rng = np.random.default_rng(SEED)
gallery = []
for q in range(len(QUALITIES)):
    for ok, k in [(True, 3), (False, 3)]:
        pool = np.nonzero((yq_test == q) & (right == ok))[0]
        gallery += list(rng.choice(pool, min(k, len(pool)), replace=False))

fig, axes = plt.subplots(len(gallery), 4, figsize=(11, 2.8 * len(gallery)))
axes = np.atleast_2d(axes)
for row, idx in enumerate(gallery):
    img = test_u8[idx]
    with torch.no_grad():
        A = deploy_model(tensor_for(DEPLOY, te.path[idx]), return_features=True)[2][0].float().cpu().numpy()
    f, q = pf_lab[idx], pq_lab[idx]
    panels = [
        (img / 255.0, f"true {FRUITS[yf_test[idx]]}/{QUALITIES[yq_test[idx]]}\npred {FRUITS[f]} {pf_test[idx, f]:.2f} / {QUALITIES[q]} {pq_test[idx, q]:.2f}"),
        (overlay(img, cam_maps(A, W_fruit, "gradcam")[f]), f"fruit Grad-CAM ({FRUITS[f]})"),
        (overlay(img, cam_maps(A, W_quality, "gradcam")[q]), f"quality Grad-CAM ({QUALITIES[q]})"),
        (overlay(img, cam_maps(A, W_quality, "gradcampp")[q]), f"quality Grad-CAM++ ({QUALITIES[q]})"),
    ]
    for ax, (im, title) in zip(axes[row], panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=8, color="black" if right[idx] else "crimson")
        ax.axis("off")
show(fig, FIG / f"gradcam_gallery_{DEPLOY}.png")

# paper CNN vs ours on the same images (quality head, predicted class)
paper = MODELS["paper_cnn"].eval()
pick = gallery[::2][:6]
fig, axes = plt.subplots(len(pick), 3, figsize=(8.5, 2.8 * len(pick)))
axes = np.atleast_2d(axes)
for row, idx in enumerate(pick):
    img = test_u8[idx]
    x = tensor_for("paper_cnn", te.path[idx])
    with torch.no_grad():
        q_paper = int(paper(x)[1].argmax(1))
    cam_paper = autograd_cam(paper, x, 1, q_paper)
    with torch.no_grad():
        A = deploy_model(tensor_for(DEPLOY, te.path[idx]), return_features=True)[2][0].float().cpu().numpy()
    q = pq_lab[idx]
    for ax, (im, title) in zip(axes[row], [
            (img / 255.0, f"true {FRUITS[yf_test[idx]]}/{QUALITIES[yq_test[idx]]}"),
            (overlay(img, cam_paper), f"FruitQ-GradeX CNN: {QUALITIES[q_paper]}"),
            (overlay(img, cam_maps(A, W_quality, "gradcam")[q]), f"{EXPERIMENTS[DEPLOY]['title']}: {QUALITIES[q]}")]):
        ax.imshow(im)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
fig.suptitle("quality-head Grad-CAM: paper CNN (backprop) vs ours (closed form)", fontsize=10)
show(fig, FIG / "gradcam_paper_vs_ours.png")

# cost of both heatmaps on CPU, batch 1. Grad-CAM at the last conv layer only backpropagates through the
# layers after it, so the extra compute is small either way — the real difference is the runtime it needs.
torch.set_num_threads(CPU_THREADS)
cpu_paper = copy.deepcopy(paper).cpu().eval()
xp = tensor_for("paper_cnn", te.path[0]).cpu()
sess = ort_session(BUNDLE / "models" / f"{DEPLOY}_fp32.onnx", CPU_THREADS)
img1 = test_u8[:1]


def time_ms(fn, n=30):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def ours_predict():
    sess.run(None, {"image": img1})


def ours_with_maps():
    f, q, A = sess.run(None, {"image": img1})
    cam_maps(A[0], W_fruit)[int(f.argmax())], cam_maps(A[0], W_quality)[int(q.argmax())]


def paper_predict():
    with torch.no_grad():
        cpu_paper(xp)


def paper_with_maps():
    out = cpu_paper(xp, return_features=True)
    for head in (0, 1):
        torch.autograd.grad(out[head][0, int(out[head].argmax())], out[2], retain_graph=True)


cam_cost = pd.DataFrame({
    "runtime": ["PyTorch (needs autograd)", "ONNX Runtime (inference only)"],
    "prediction (ms)": [time_ms(paper_predict), time_ms(ours_predict)],
    "prediction + both heatmaps (ms)": [time_ms(paper_with_maps), time_ms(ours_with_maps)],
    "works with INT8 / accelerators": ["no: gradients need a training framework on the device", "yes: maps come from the features output"],
}, index=["FruitQ-GradeX CNN (backprop Grad-CAM)", f"{EXPERIMENTS[DEPLOY]['title']} (closed-form Grad-CAM)"])
cam_cost.insert(3, "heatmap overhead (ms)", cam_cost["prediction + both heatmaps (ms)"] - cam_cost["prediction (ms)"])
cam_cost.index.name = f"CPU ({platform.machine()}), batch 1"
save_table(cam_cost, "gradcam_cost")

# %% [markdown]
# ## 11. Bundle for the Pi app and the report

# %%
bundle_meta = {
    "name": "fruitqc",
    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    "run": RUN_NAME,
    "labels": {"fruits": FRUITS, "qualities": QUALITIES},
    "input": {"name": "image", "shape": [1, S, S, 3], "dtype": "uint8", "color": "RGB",
              "preprocess": f"crop the camera frame to a centred square, resize to {S}x{S}; normalisation is inside the model"},
    "outputs": ["fruit_logits", "quality_logits", "features"],
    "cam": {"methods": ["gradcam", "gradcampp"], "eps": 1e-7,
            "how": "maps = cam_maps(features[0], W) with W from the variant's heads npz (closed form, no backward pass)"},
    "deploy_family": DEPLOY,
    "recommended": RECOMMENDED,
    "variants": VARIANTS,
    "experiments": RESULTS,
    "leakage": {"share_test_with_near_duplicate_in_train": leak},
    "paper_reported": PAPER_REPORTED,
}
(BUNDLE / "bundle.json").write_text(json.dumps(jsonable(bundle_meta), indent=2))
shutil.copytree(OUT / "report", BUNDLE / "report", dirs_exist_ok=True)
zip_path = shutil.make_archive(str(OUT / "fruitqc_bundle"), "zip", BUNDLE)
print(f"bundle: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
print(f"recommended variant: {RECOMMENDED}")
if IN_COLAB:
    from google.colab import files

    files.download(zip_path)

# %% [markdown]
# ## 12. Field photos from the Pi: accuracy before and after fine-tuning
# The test set above comes from the same phone photo sessions as the training set. The real question for the thesis is
# how the model does on **this Pi camera**, so the Pi app logs every labelled capture (`pi_app/captures/session_log.csv`,
# backed up daily on the GitHub branch `pi-data`). This section:
# 1. loads the labelled field photos (decisions `accepted` / `corrected` / `imported`, one of the 4 fruits, good or bad),
# 2. holds out whole **physical fruits** as a field test set: all photos of one fruit, fresh and spoiled, stay on one side
#    (splitting randomly would leak the fruit into the test set — the same trap as the near-duplicates in FruitNet).
#    The groups come from `field/import_paper_photos.py` (column `group`); a log without them is split by capture session,
# 3. measures the **deployed INT8 model** on them ("before"),
# 4. fine-tunes the deployed network on FruitNet-train + the field-train photos (repeated so they count), re-exports
#    FP32 + INT8, re-fits temperatures and the UNFAMILIAR threshold ("after"),
# 5. writes `bundle_field/` (+ zip): the normal bundle plus the new variants, ready for `pi_app/bundle/`.
#
# **Build the photo folder first** on the Mac: `python field/import_paper_photos.py` → `field/captures/`, copy it to Drive.
#
# **Where it looks for the photos** (first hit wins): `$FRUITQC_FIELD`, on Drive `archive/fruitqc/field/captures` or
# `archive/fruitqc/pi-data/captures` (download the `pi-data` branch as a zip from GitHub → unzip → copy its
# `captures/` folder there), `/content/pi-data/captures`, locally `../field/captures`, `../pi_app/captures`.
# With no field photos the section only prints a notice; with fewer than `FIELD_MIN_TRAIN` labelled photos it measures
# but does not fine-tune.

# %%
FIELD_MIN_TRAIN = 40  # fewer labelled field photos in the train split than this: measure only, don't fine-tune
FIELD_TEST_SHARE = 1 / 3  # share of the physical fruits (or capture sessions) kept as the field test set
FIELD_SHARE_IN_TRAIN = 0.15  # field photos are repeated until they are about this share of the fine-tuning set
FIELD_ID = f"{DEPLOY}_field"
RECIPES["finetune_field"] = dict(RECIPES["finetune"], epochs=8, lr_backbone=1e-4, lr_heads=5e-4)  # gentler than pruning recovery


def field_candidates():
    if os.environ.get("FRUITQC_FIELD"):
        yield os.environ["FRUITQC_FIELD"]
    if IN_COLAB:
        for proj in ("BATU/archive/fruitqc", "archive/fruitqc", "fruitqc"):
            for sub in ("field/captures", "pi-data/captures", "field", "captures"):
                yield f"/content/drive/MyDrive/{proj}/{sub}"
        yield "/content/pi-data/captures"
        yield "/content/captures"
    yield from ["../field/captures", "../pi_app/captures", "../../fruitqc-pi-data/captures", "captures"]


def find_field():
    for c in field_candidates():
        if os.path.isfile(os.path.join(c, "session_log.csv")):
            return Path(c).resolve()
    return None


def load_field(folder):
    """Labelled field photos as a frame with the same columns the training code uses (path, fruit_id, quality_id,
    combo_id, group) plus the Pi's own prediction. `group` = the physical fruit when the log has it, else the session."""
    log = pd.read_csv(folder / "session_log.csv", dtype=str, keep_default_na=False)
    keep = (log["decision"].isin(["accepted", "corrected", "imported"]) & log["true_fruit"].isin(FRUITS)
            & log["true_quality"].isin(QUALITIES) & (log["image"] != ""))
    f = log[keep].drop_duplicates("capture_id", keep="last").copy()
    f["path"] = [str(folder / p) for p in f["image"]]  # the square crop the model saw; absolute, so DATA / path = path
    missing = [not os.path.isfile(p) for p in f["path"]]
    if any(missing):
        print(f"field: {sum(missing)} logged images are missing on disk, skipped")
        f = f[[not m for m in missing]]
    f["fruit"], f["quality"] = f["true_fruit"], f["true_quality"]
    f["fruit_id"] = f["fruit"].map(FRUITS.index).astype(int)
    f["quality_id"] = f["quality"].map(QUALITIES.index).astype(int)
    f["combo_id"] = f["fruit_id"] * len(QUALITIES) + f["quality_id"]
    f["session"] = np.where(f["session"].str.len() > 0, f["session"], f["time"].str[:10])  # old rows: the capture date
    own = f["group"] if "group" in f.columns else pd.Series("", index=f.index)  # physical fruit, from import_paper_photos.py
    f["by_fruit"] = own.str.len() > 0
    f["group"] = "field:" + np.where(f["by_fruit"], own, f["session"])
    ok = (f["pred_fruit"] == f["fruit"]) & (f["pred_quality"] == f["quality"])
    f["pi_pred_ok"] = ok.astype(float).where(f["pred_fruit"] != "")  # imported photos were never graded on the Pi
    return f.sort_values("time").reset_index(drop=True)


def split_field_sessions(session_counts):
    """Which capture sessions form the held-out field TEST set.

    `session_counts` is a pandas Series: index = session name (e.g. "2026-11-13", "2026-11-20 kitchen lamp"), sorted
    alphabetically, value = number of labelled photos in that session. Return the test sessions as a list (or set) of
    names; return an empty list when there is only one session (the caller then splits that session by time instead).

    Rule (Yaman, Nov 14): the LAST sessions by name — session names start with the date, so the newest capture days are the
    test set ("a new day = a real test"). About FIELD_TEST_SHARE of the sessions, at least one, never all of them.
    """
    if len(session_counts) < 2:
        return []
    n_test = min(len(session_counts) - 1, max(1, round(len(session_counts) * FIELD_TEST_SHARE)))
    return list(session_counts.index[-n_test:])


def split_field_groups(f, seed=0):
    """Test groups when the log knows the physical fruits: FIELD_TEST_SHARE of the groups in every stratum
    (fruit type × the qualities photographed of that group), at least one; a stratum with one group stays in train."""
    info = f.groupby("group").agg(fruit=("fruit", "first"), q=("quality", lambda s: "+".join(sorted(set(s)))))
    rng, test = np.random.default_rng(seed), set()
    for _, g in sorted(info.groupby(["fruit", "q"])):
        names = sorted(g.index)
        if len(names) >= 2:
            test |= set(rng.choice(names, max(1, round(len(names) * FIELD_TEST_SHARE)), replace=False))
    return test


def split_field(f):
    f = f.copy()
    if f["by_fruit"].any():
        test = split_field_groups(f)
        f["field_split"] = np.where(f["group"].isin(test), "test", "train")
        print(f"field split: {len(test)} of {f.group.nunique()} physical fruits/groups in test -> "
              f"train {int((f.field_split == 'train').sum())}, test {int((f.field_split == 'test').sum())}")
        return f
    counts = f.groupby("session").size().sort_index()
    test_sessions = set(split_field_sessions(counts))
    unknown = test_sessions - set(counts.index)
    assert not unknown, f"split_field_sessions returned unknown sessions: {unknown}"
    if test_sessions and test_sessions != set(counts.index):
        f["field_split"] = np.where(f["session"].isin(test_sessions), "test", "train")
        how = f"{len(test_sessions)} of {len(counts)} sessions"
    else:  # a single session: the last third of it by capture time (weaker: same scene, later photos)
        n_test = max(1, round(len(f) * FIELD_TEST_SHARE))
        f["field_split"] = ["train"] * (len(f) - n_test) + ["test"] * n_test
        how = f"last {n_test} photos by time (only {len(counts)} session — weak split, collect more sessions!)"
    print(f"field split: {how} -> train {int((f.field_split == 'train').sum())}, test {int((f.field_split == 'test').sum())}")
    return f


def logsumexp_energy(lf):
    m = lf.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(lf - m).sum(1)))


def fit_unfamiliar(variant, percentile=99.0):
    """Threshold of one of this run's variants, fitted here on FruitNet validation. Never taken from another run: the variant
    names are the same in every run, the energy scales are not. pi_app/fit_unfamiliar.py repeats this for all variants on ARM."""
    va_ = get_split("group", "val").iloc[::2]
    e = logsumexp_energy(run_onnx(BUNDLE / variant["onnx"], uint8_images(va_))[0])
    thr = float(np.percentile(e, percentile))
    return {"score": "energy = -logsumexp(fruit_logits); higher = less familiar", "percentile": percentile,
            "variants": {variant["name"]: {"threshold": thr, "val_median": float(np.median(e)), "val_flagged": float((e > thr).mean()),
                                           "fit": {"n_val": len(va_), "machine": platform.platform()}}}}


def field_row(name, lf, lq, frame, temps, threshold=None):
    """One table row: metrics on `frame` with calibrated probabilities, plus how many photos UNFAMILIAR would reject."""
    t_f, t_q = max(1.0, temps["fruit"]), max(1.0, temps["quality"])
    pf, pq = softmax(lf / t_f), softmax(lq / t_q)
    yf, yq = frame.fruit_id.to_numpy(), frame.quality_id.to_numpy()
    m = metric_suite(yf, pf.argmax(1), yq, pq.argmax(1))
    energy = logsumexp_energy(lf)
    row = {"n": len(frame), "exact match": m["exact_match"], "fruit acc": m["fruit_acc"], "quality acc": m["quality_acc"],
           "bad recall": m["bad_recall"], "good↔bad swap": m["good_bad_swap"],
           "mean joint conf": float((pf.max(1) * pq.max(1)).mean()),
           "flagged UNFAMILIAR": float((energy > threshold).mean()) if threshold is not None else float("nan")}
    if frame.group.nunique() >= 3:
        lo, hi = bootstrap_ci(yf, pf.argmax(1), yq, pq.argmax(1), frame.group, 300)["exact_match"]
        row["exact match 95% CI (by group)"] = f"[{lo:.3f}, {hi:.3f}]"
    return name, row, pf.argmax(1), pq.argmax(1), energy


def confusion_frame(frame, pf_lab, pq_lab):
    true = frame.fruit + "/" + frame.quality
    pred = pd.Series([f"{FRUITS[a]}/{QUALITIES[b]}" for a, b in zip(pf_lab, pq_lab)], index=frame.index)
    return pd.crosstab(true.rename("true"), pred.rename("predicted"))


FIELD_DIR = find_field()
FIELD = load_field(FIELD_DIR) if FIELD_DIR else None
if FIELD is None:
    print("No field photos found (see the markdown above for where to put them) — section 12 skipped.")
elif len(FIELD) == 0:
    print(f"{FIELD_DIR}: session_log.csv has no accepted/corrected captures with a known label — nothing to measure yet.")
else:
    FIELD = split_field(FIELD)
    print(f"field photos: {FIELD_DIR}  {len(FIELD)} labelled, {FIELD.group.nunique()} groups, {FIELD.session.nunique()} sessions, "
          f"Pi's own answers right on {FIELD.pi_pred_ok.mean():.0%} of {FIELD.pi_pred_ok.count()} graded there")
    print(FIELD.pivot_table(index=["fruit", "quality"], columns="field_split", values="path", aggfunc="count").fillna(0).astype(int).to_string())
    FOUT = OUT / "field"
    FOUT.mkdir(exist_ok=True)
    FIELD.to_csv(FOUT / "field_photos.csv", index=False)

# %% [markdown]
# ### Before: the deployed INT8 model on the field photos

# %%
if FIELD is not None and len(FIELD):
    field_u8 = uint8_images(FIELD)
    te_field = FIELD[FIELD.field_split == "test"]
    tr_field = FIELD[FIELD.field_split == "train"]
    deployed = next(v for v in VARIANTS if v["name"] == f"{DEPLOY}_int8")
    UNFAM = fit_unfamiliar(deployed)
    thr_before = UNFAM["variants"].get(deployed["name"], {}).get("threshold")
    lf_all, lq_all = run_onnx(BUNDLE / deployed["onnx"], field_u8)
    FIELD_ROWS, FIELD_PRED = {}, {}
    for scope, frame, idx in (("all field photos", FIELD, slice(None)), ("field test", te_field, te_field.index.to_numpy())):
        name, row, pf_lab, pq_lab, energy = field_row(deployed["name"], lf_all[idx], lq_all[idx], frame, deployed["temperature"], thr_before)
        FIELD_ROWS[(name, scope)] = row
        FIELD_PRED[(name, scope)] = (pf_lab, pq_lab, energy)
    FIELD["energy_before"] = logsumexp_energy(lf_all)
    cf = confusion_frame(FIELD, *FIELD_PRED[(deployed["name"], "all field photos")][:2])
    cf.index.name = "before (true \\ predicted)"
    save_table(cf, "field_confusion_before")
    if thr_before is not None:
        print(f"UNFAMILIAR threshold {thr_before:.3f}: {(FIELD.energy_before > thr_before).mean():.0%} of real field photos would "
              f"be flagged (should be a few %; much more = domain gap, re-fit the threshold after fine-tuning)")
    print(pd.DataFrame({k[1]: v for k, v in FIELD_ROWS.items()}).T.to_string())

# %% [markdown]
# ### Fine-tune on FruitNet-train + field-train, re-export, measure after
# Checkpoints are still chosen on the **FruitNet validation set**, so the field test photos never influence training or
# model selection, and a drop on FruitNet (forgetting) shows up immediately.

# %%
if FIELD is not None and len(FIELD) and len(tr_field) < FIELD_MIN_TRAIN:
    print(f"only {len(tr_field)} labelled field photos in the train split (< {FIELD_MIN_TRAIN}): no fine-tuning yet. "
          f"Collect more with the Guided capture screen (target ≈ 30 per fruit × quality), then run this section again.")
elif FIELD is not None and len(FIELD):
    d = EXP / FIELD_ID
    d.mkdir(exist_ok=True)
    mean, std = NORM[DEPLOY]
    NORM[FIELD_ID] = (mean, std)
    train_tf, eval_tf = make_transforms("ours", mean, std)
    if (d / "result.json").exists():
        model = copy.deepcopy(MODELS[DEPLOY])
        model.load_state_dict(torch.load(d / "best.pt", map_location=device)["model"])
        MODELS[FIELD_ID], RESULTS[FIELD_ID] = model.to(device).eval(), json.loads((d / "result.json").read_text())
        print(f"{FIELD_ID}: loaded finished experiment")
    else:
        reps = int(np.clip(round(FIELD_SHARE_IN_TRAIN * len(tr_g) / ((1 - FIELD_SHARE_IN_TRAIN) * len(tr_field))), 1, 40))
        train_frame = pd.concat([tr_g, pd.concat([tr_field] * reps)], ignore_index=True)
        print(f"=== {FIELD_ID}: fine-tune {DEPLOY} on {len(tr_g)} FruitNet + {len(tr_field)} field photos × {reps} ===")
        model = copy.deepcopy(MODELS[DEPLOY])
        hist, best_epoch, minutes = train(model, "finetune_field", train_frame, get_split("group", "val"), train_tf, eval_tf, d / "best.pt")
        hist.to_csv(d / "history.csv", index=False)
        plot_history(hist, best_epoch, f"{EXPERIMENTS[DEPLOY]['title']} + field", FIG / f"training_{FIELD_ID}.png")
        MODELS[FIELD_ID] = model
        RESULTS[FIELD_ID] = evaluate(model, FIELD_ID, "group", eval_tf, dict(
            title=f"{EXPERIMENTS[DEPLOY]['title']} fine-tuned on field photos", arch=EXPERIMENTS[DEPLOY]["arch"],
            recipe="finetune_field", mean=mean, std=std, best_epoch=best_epoch, epochs_run=len(hist), train_minutes=minutes,
            field=dict(folder=str(FIELD_DIR), n_train=len(tr_field), n_test=len(te_field), repeats=reps,
                       train_sessions=sorted(tr_field.session.unique()), test_sessions=sorted(te_field.session.unique()),
                       train_groups=sorted(tr_field.group.unique()), test_groups=sorted(te_field.group.unique()))))
    r = RESULTS[FIELD_ID]
    print(f"FruitNet test after fine-tuning: exact {r['test']['exact_match']:.4f} (deployed model: "
          f"{RESULTS[DEPLOY]['test']['exact_match']:.4f}) — a drop here means forgetting")

    # export FP32 + INT8 like the other variants; INT8 calibration also sees field photos
    cpu_model = copy.deepcopy(MODELS[FIELD_ID]).cpu().eval()
    FB = OUT / "bundle_field"
    shutil.copytree(BUNDLE, FB, dirs_exist_ok=True)
    fp32, int8 = FB / "models" / f"{FIELD_ID}_fp32.onnx", FB / "models" / f"{FIELD_ID}_int8.onnx"
    onnx_export(ExportModel(cpu_model, mean, std).eval(), fp32)
    pre = OUT / f"{FIELD_ID}_pre.onnx"
    quant_pre_process(str(fp32), str(pre))
    calib_field = np.concatenate([calib_u8, field_u8[tr_field.index.to_numpy()][:64]])
    quantize_static(str(pre), str(int8), CalibReader(calib_field), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink()
    heads = f"models/{FIELD_ID}_heads.npz"
    np.savez(FB / heads, fruit_W=cpu_model.fruit_head.weight.detach().numpy(), fruit_b=cpu_model.fruit_head.bias.detach().numpy(),
             quality_W=cpu_model.quality_head.weight.detach().numpy(), quality_b=cpu_model.quality_head.bias.detach().numpy())

    # UNFAMILIAR thresholds for the new variants: 99th percentile of the energy on FruitNet validation (as fit_unfamiliar.py)
    va_g = get_split("group", "val").iloc[::2]
    val_u8 = uint8_images(va_g)
    FIELD_VARIANTS = []
    for precision, path in (("fp32", fp32), ("int8", int8)):
        name = f"{FIELD_ID}_{precision}"
        lf_va, _ = run_onnx(path, val_u8)
        e_va = logsumexp_energy(lf_va)
        thr = float(np.percentile(e_va, UNFAM.get("percentile", 99.0)))
        UNFAM["variants"][name] = {"threshold": thr, "val_median": float(np.median(e_va)), "val_flagged": float((e_va > thr).mean()),
                                   "fit": {"n_val": len(va_g), "date": time.strftime("%Y-%m-%dT%H:%M:%S"), "machine": platform.platform()}}
        lf_t, lq_t = run_onnx(path, test_u8)
        m = metric_suite(yf_test, lf_t.argmax(1), yq_test, lq_t.argmax(1))
        med, p95 = latency_ms(path, test_u8[:1])
        FIELD_VARIANTS.append(dict(
            name=name, experiment=FIELD_ID, title=r["title"], precision=precision, onnx=f"models/{path.name}", heads=heads,
            closed_form_cam=True, size_mb=os.path.getsize(path) / 1e6, params=r["params"], macs=r["macs"],
            latency_ms_here=med, latency_p95_ms_here=p95, temperature=r["temperature"], min_confidence=r["min_confidence"],
            test=m, binary_quality_acc_shared=paper_comparable(yf_test, yq_test, lq_t),
            drop_points_vs_deploy_fp32=max((base[k] - m[k]) * 100 for k in ("exact_match", "fruit_macro_f1", "quality_macro_f1"))))
        lf_f, lq_f = run_onnx(path, field_u8)
        for scope, frame, idx in (("all field photos", FIELD, slice(None)), ("field test", te_field, te_field.index.to_numpy())):
            _, row, pf_lab, pq_lab, energy = field_row(name, lf_f[idx], lq_f[idx], frame, r["temperature"], thr)
            FIELD_ROWS[(name, scope)] = row
            FIELD_PRED[(name, scope)] = (pf_lab, pq_lab, energy)
        print(f"  {precision}: FruitNet test exact {m['exact_match']:.4f}; field test exact {FIELD_ROWS[(name, 'field test')]['exact match']:.3f}")
    FIELD["energy_after"] = FIELD_PRED[(f"{FIELD_ID}_int8", "all field photos")][2]

    # tables + figure: before vs after
    tbl = pd.DataFrame(FIELD_ROWS).T
    tbl.index = pd.MultiIndex.from_tuples(tbl.index, names=["variant", "photos"])
    save_table(tbl, "field_before_after")
    cf = confusion_frame(FIELD, *FIELD_PRED[(f"{FIELD_ID}_int8", "all field photos")][:2])
    cf.index.name = "after (true \\ predicted)"
    save_table(cf, "field_confusion_after")

    show_idx = te_field.index.to_numpy()[:24]
    bf, af = FIELD_PRED[(deployed["name"], "field test")], FIELD_PRED[(f"{FIELD_ID}_int8", "field test")]
    cols = 6
    fig, axes = plt.subplots(math.ceil(len(show_idx) / cols), cols, figsize=(2.6 * cols, 3.0 * math.ceil(len(show_idx) / cols)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for k, idx in enumerate(show_idx):
        ax = np.ravel(axes)[k]
        rowf = FIELD.loc[idx]
        pos = int(np.nonzero(te_field.index.to_numpy() == idx)[0][0])
        b = f"{FRUITS[bf[0][pos]]}/{QUALITIES[bf[1][pos]]}"
        a = f"{FRUITS[af[0][pos]]}/{QUALITIES[af[1][pos]]}"
        ok = a == f"{rowf.fruit}/{rowf.quality}"
        ax.imshow(field_u8[idx])
        ax.set_title(f"true {rowf.fruit}/{rowf.quality}\nbefore {b}\nafter {a}", fontsize=7, color="black" if ok else "red")
    fig.suptitle(f"field test photos ({te_field.group.nunique()} held-out groups): deployed INT8 vs fine-tuned INT8; red = still wrong")
    show(fig, FIG / "field_before_after.png")

    # bundle_field: the deployed bundle + the new variants, recommended = fine-tuned INT8
    bj = json.loads((FB / "bundle.json").read_text())
    bj["variants"] = [v for v in bj["variants"] if v["experiment"] != FIELD_ID] + jsonable(FIELD_VARIANTS)
    bj["experiments"][FIELD_ID] = jsonable(r)
    bj["recommended"] = f"{FIELD_ID}_int8"
    bj["field"] = jsonable(dict(folder=str(FIELD_DIR), n_labelled=len(FIELD), sessions=sorted(FIELD.session.unique()),
                                test_sessions=sorted(te_field.session.unique()), before_after=tbl.reset_index().to_dict("records")))
    bj["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (FB / "bundle.json").write_text(json.dumps(bj, indent=2))
    (FB / "unfamiliar.json").write_text(json.dumps(jsonable(UNFAM), indent=2))
    FIELD.to_csv(FOUT / "field_photos.csv", index=False)
    shutil.copytree(OUT / "report", FB / "report", dirs_exist_ok=True)
    zip_field = shutil.make_archive(str(OUT / "fruitqc_bundle_field"), "zip", FB)
    print(f"\nbundle with the fine-tuned model: {zip_field} ({os.path.getsize(zip_field) / 1e6:.1f} MB)")
    print("Deploy: unzip over pi_app/bundle/ on the Mac (keeps the old variants, adds *_field_*), run the pi_app tests, commit, "
          "push; on the Pi: git pull + sudo systemctl restart fruitqc; then benchmark.py --field captures and --testset on the Pi.")
    if IN_COLAB:
        files.download(zip_field)
