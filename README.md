# FruitQC

Graduation thesis project: *Lightweight Multi-Task Deep Learning and Explainable AI for Automated Fruit Sorting on Edge Devices*.

One small neural network looks at a photograph of a fruit, names the **fruit**, grades its **quality** and shows two heatmaps: what
made it name that fruit, and what made it give that grade. It is compressed to 8-bit integers and runs on the CPU of a
Raspberry Pi 5, behind a web dashboard with a live camera. The project builds on FruitQ-GradeX (Dutta et al., ICRITO 2025).

![Pipeline](thesis/figures/fig4_1_pipeline.png)

## Status

| Run | Classes | State |
|---|---|---|
| **v1** (October 2026) | apple, banana, lime, orange, pomegranate × good, mixed, bad | finished; deployed on the Pi; all results in this repository |
| **v2** (December 2026) | apple, banana, orange, pomegranate × good, bad | training; will replace v1 in the thesis |

## Results of run v1

FruitNet test split without near-duplicates of training images (2,565 images). "Both right" means fruit and quality are both correct.
Accuracy measured on an ARM laptop, speed on the Raspberry Pi 5.

| Model | Both right [95 %] | Size | Raspberry Pi 5 |
|---|---|---:|---:|
| **EfficientNet-Lite0, INT8 (deployed)** | **99.4 % [98.3, 99.9]** | **3.8 MB** | **6.9 ms** |
| EfficientNet-Lite0, FP32 | 99.5 % [98.4, 99.9] | 13.5 MB | 19.7 ms |
| MobileNetV3-Large, INT8 | 98.9 % [97.9, 99.5] | 3.5 MB | 8.9 ms |
| FruitQ-GradeX CNN, re-implemented, FP32 | 95.2 % [93.7, 96.5] | 2.1 MB | 19.3 ms |

**These numbers do not carry over to a new camera.** On 592 photographs of 26 fruits taken with the Pi's own camera, the deployed model
gets both right on 56.6 % [42.2, 70.4] and never recognises a pomegranate (preliminary, before fine-tuning). See
[`report/results/field_before.md`](report/results/field_before.md).

All variants: [`report/results/all_models.md`](report/results/all_models.md).
Speed and memory: [`runs/v1/pi5/benchmark_summary.md`](runs/v1/pi5/benchmark_summary.md).

## Repository layout

| Folder | What is in it |
|---|---|
| [`data_prep/`](data_prep) | dataset cleaning, near-duplicate grouping, the leak-free split, the v2 class selection |
| [`training/`](training) | all experiments: training, pruning, export, quantization, field fine-tuning (`train_fruitqc.py` and the notebook made from it) |
| [`runs/v1/`](runs/v1) | trained models (ONNX), heatmap weights, thresholds, tables and figures of run v1 |
| [`pi_app/`](pi_app) | the dashboard, inference engine, benchmark and tests; [setup guide](pi_app/README.md) |
| [`field/`](field) | import, labels and grouping of the photographs taken with the Pi's camera |
| [`report/`](report) | scripts that evaluate the exported models; their output is in `report/results/` |
| [`thesis/`](thesis) | thesis text (Markdown), figures and the script that builds the Word file |
| [`docs/`](docs) | project history |
| `demo_photos/`, `demo_mac.sh` | try the dashboard without a camera |

`CLAUDE.md` holds the working notes for the AI coding assistant used in this project.

## Try the dashboard

On a Mac, with example pictures instead of a camera:

```bash
./demo_mac.sh
```

Then open `http://localhost:8501`. For the Raspberry Pi, follow [`pi_app/README.md`](pi_app/README.md).

## Repeat the training

1. Download FruitNet (Meshram & Patil, 2022) and build the working copy:

   ```bash
   python data_prep/prepare_data.py --src "<FruitNet>/Processed Images_Fruits" --out data/fruitnet_clean --zip
   ```

2. Install the packages in [`training/requirements.txt`](training/requirements.txt). A GPU or an Apple-silicon Mac is needed.
3. Check the installation on a few images per class (accuracies are meaningless in this mode):

   ```bash
   cd training
   FRUITQC_SMOKE=1 python train_fruitqc.py
   ```

4. Run it without `FRUITQC_SMOKE`. Results go to `runs/v2/`. A run that stops can be started again: finished models are loaded.

On Google Colab use `training/train_fruitqc.ipynb` ([steps, in Turkish](training/COLAB_v2.md)). After editing `train_fruitqc.py`, rebuild the
notebook with `python training/build_notebook.py`.

INT8 accuracy must be measured on an ARM processor. On x86 processors without VNNI the same files were wrong by up to 35 points.

## Tests

```bash
cd pi_app && FRUITQC_TEST_BUNDLE=../runs/v1/bundle python -m pytest tests -q
python -m pytest training/test_scope.py field/test_field_split.py -q      # from the repository root
```

## Build the thesis

```bash
./thesis/build.sh        # needs pandoc; writes thesis/out/thesis.docx
```
