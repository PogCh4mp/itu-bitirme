# FruitQC

Lightweight multi-task deep learning and explainable AI for automated fruit sorting on edge devices.
Builds on FruitQ-GradeX (Dutta et al., ICRITO 2025): **fruit** (apple, banana, lime, orange, pomegranate) +
**quality** (good, mixed, bad) from one shared backbone, dual Grad-CAM / Grad-CAM++ heatmaps, pruning + INT8
quantisation, running on a Raspberry Pi 5 with a Pi Camera and a Streamlit dashboard.

| Step | Where | Files |
|---|---|---|
| 1. Clean data, leak-free group split | local | `data_prep/prepare_data.py` → `data/fruitnet_clean.zip` |
| 2. Experiments, pruning, export (ONNX FP32 + INT8), report tables/figures | Colab / Kaggle GPU | `training/train_fruitqc.ipynb` → `fruitqc_bundle.zip` |
| 3. Real-time Streamlit app + Pi benchmark | Raspberry Pi 5 | `pi_app/` (see `pi_app/README.md`) |

## 1. Data

```bash
cd data_prep
python prepare_data.py --src "../../b6fftwbr2v-3/Processed Images_Fruits" --out ../data/fruitnet_clean --zip
```

## 2. Training

Colab: put the project folder on Google Drive (currently `My Drive/BATU/archive/`), open
`fruitqc/training/train_fruitqc.ipynb` with Google Colaboratory, pick a T4 GPU runtime, Run all (~1.5–2 h).
It finds `fruitqc/data/fruitnet_clean.zip` and writes results to `fruitqc/runs/v1/` on Drive.
Kaggle: upload `data/fruitnet_clean.zip` as a private dataset instead. Instructions are in the first cell.
Finished experiments are saved and skipped on re-run, so a disconnected session just continues.

| ID | Model | Split | Purpose |
|---|---|---|---|
| E1 | EfficientNet-Lite0 | leak-free | Pi candidate |
| E2 | MobileNetV3-Large | leak-free | Pi candidate |
| E3 | FruitQ-GradeX CNN (paper recipe) | leak-free | baseline |
| E4 | FruitQ-GradeX CNN (paper recipe) | random | shows leakage inflation |
| C | best of E1/E2, 30 % / 50 % channels pruned | leak-free | compression ladder |

`train_fruitqc.py` is the source of the notebook (percent format). After editing it:

```bash
cd training
python build_notebook.py
```

Quick local pipeline test on a tiny subset (needs `timm onnx onnxruntime torchvision torch-pruning`):

```bash
cd training
FRUITQC_SMOKE=1 python train_fruitqc.py
```
