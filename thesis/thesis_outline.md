# Lightweight Multi-Task Deep Learning and Explainable AI for Automated Fruit Sorting on Edge Devices

Graduation project thesis — outline and working draft (Markdown source; export to Word/PDF with pandoc when the text is final).

Conventions used in this file:
- `[TODO]` = text still to be written.
- `[FIELD RESULT PENDING]` = a number or figure that comes from the Raspberry Pi field study (available after the
  camera upgrade and the capture sessions; see §10 of CLAUDE.md).
- Numbers quoted below come from `report/results/`, `runs/v1/bundle/report/tables/` and `runs/v1/pi5/benchmark_summary.md`.
  Every number states where it was measured (Colab GPU for training, Apple-silicon/ARM CPU or Raspberry Pi 5 for
  inference) and on which data (FruitNet held-out test set vs. field photos).

---

## Front matter

- Title page: title, author, supervisor, department, university, date `[TODO]`
- Declaration of originality `[TODO]`
- Abstract (≈ 250 words): problem, approach (shared backbone + two heads, closed-form dual Grad-CAM, INT8 on a Pi 5),
  headline results (99.4 % both-right on the leak-free test set at 6.9 ms per image on the Pi; field accuracy
  `[FIELD RESULT PENDING]`), contribution `[TODO]`
- Özet (Turkish abstract, if the department requires one) `[TODO]`
- Acknowledgements `[TODO]`
- Table of contents, list of figures, list of tables, list of abbreviations (CNN, Grad-CAM, INT8, MACs, ONNX, OOD, PTQ, XAI)

---

## 1. Introduction

### 1.1 Motivation
- Manual fruit sorting: cost, fatigue, inconsistency; computer vision as the standard answer in packing houses.
- Why *edge*: no cloud latency or connectivity, privacy, cost of a Raspberry Pi 5 (< 100 USD) vs. a GPU server.
- Why *explainable*: an operator must be able to see *why* a fruit was rejected; a heatmap per decision is cheap trust.

### 1.2 Problem statement
From one photo taken by a Raspberry Pi camera, decide
1. the fruit type (apple, banana, lime, orange, pomegranate),
2. its quality (good, mixed, bad) and the resulting action (ACCEPT / INSPECT / REJECT),
3. and show two heatmaps: what drove the fruit decision and what drove the quality decision,
within real-time constraints on a CPU-only edge device.

### 1.3 Baseline and gap
- FruitQ-GradeX (Dutta et al., ICRITO 2025): custom CNN, FruitNet subset, two heads, standard Grad-CAM, Streamlit app
  with image upload. Reported 97.71 % fruit / 99.18 % quality accuracy on a random 80/20 split (validation set only).
- Gaps this thesis addresses: (a) no held-out test set and a random split over near-duplicate photos; (b) no deployment
  or latency study; (c) Grad-CAM needs back-propagation, which inference-only runtimes on edge devices do not provide;
  (d) no evaluation on images from a camera other than the dataset's.

### 1.4 Contributions
1. A leak-free evaluation protocol for FruitNet (near-duplicate grouping) and a measurement of how much the random
   split inflates accuracy (≈ 0.5 points — small, but documented).
2. A multi-task EfficientNet-Lite0 that reaches 99.4 % both-right accuracy after INT8 quantization, 3.8 MB, 6.9 ms per
   image on a Raspberry Pi 5.
3. A closed-form Grad-CAM / Grad-CAM++ for linear heads on pooled features: both heatmaps from the model's own
   outputs, no gradients, works with INT8 ONNX Runtime (and NPUs).
4. A systematic compression study: INT8 post-training quantization vs. structured pruning at 30 % and 50 %.
5. A deployed edge system: Pi 5 + Pi Camera + Streamlit dashboard with guided capture, an energy-based
   "unfamiliar image" check, and a field data pipeline (capture → log → backup → fine-tune).
6. A field study on the real camera: accuracy before and after fine-tuning on field photos `[FIELD RESULT PENDING]`.

### 1.5 Thesis structure
One sentence per chapter `[TODO]`.

---

## 2. Background and Related Work

### 2.1 Convolutional neural networks for image classification `[TODO, short]`
- Transfer learning from ImageNet; why pretrained backbones beat training from scratch on 17 k images.

### 2.2 Efficient architectures for edge devices
- MobileNetV3 (hard-swish, squeeze-and-excitation), EfficientNet-Lite (why "Lite": no SE, ReLU6 — quantization friendly).
- MACs vs. latency: why MACs alone do not predict speed on ARM (MobileNetV3 has fewer MACs but is slower in INT8).

### 2.3 Multi-task learning
- Shared representation, hard parameter sharing, loss weighting; one network instead of two halves the cost on the device.

### 2.4 Model compression
- Post-training quantization (static, QDQ format, calibration methods: MinMax vs. percentile; S8S8 vs. U8S8).
- Structured channel pruning (why structured: dense CPU kernels do not benefit from zeroed weights).

### 2.5 Explainable AI for CNNs
- Grad-CAM and Grad-CAM++ (formulas), their need for gradients; closed-form special case when the classifier is linear on
  global-average-pooled features (derivation in Chapter 4).

### 2.6 Out-of-distribution detection
- Energy score (Liu et al., 2020): `E(x) = −log Σ exp(z_k)`; why softmax confidence is not enough.

### 2.7 Fruit quality grading in the literature
- FruitNet dataset (Meshram & Patil, 2022); FruitQ-GradeX; other FruitNet papers `[TODO: 4–6 citations]`.
- Table: related work vs. this thesis (dataset, split protocol, multi-task, XAI, edge deployment, field test).

---

## 3. Dataset

### 3.1 FruitNet
- 5 fruits × 3 qualities = 15 classes; phone photos, mostly 256 px; the dataset's "Lemon" folders are the lime class;
  guava exists in the archive but is not used (the brief's five fruits).
- Class counts table (from `data/fruitnet_clean/manifest.csv`) `[TODO: insert table]`.

### 3.2 Data cleaning and the leak-free split
- Near-duplicates: augmented copies, grayscale copies, burst shots. Grouping with a perceptual-hash / thumbnail
  correlation threshold (0.97); a group never crosses splits.
- Split by group: train 11,999 / val 2,533 / test 2,565 images (test = 1,555 good, 885 bad, 125 mixed; 921 photo groups).
- With a random split, 75.1 % of test images have a near-duplicate in the training set.
- Quirks found in the audit: Pomegranate_Good holds all grayscale and all very large images (shortcut risk →
  grayscale augmentation); "mixed" images often share grass / blue backgrounds (background shortcut risk).
- Figure: example images per class; Figure: augmentation examples (`runs/v1/bundle/report/figures/augmentation.png`).

### 3.3 Field data from the Raspberry Pi camera
- Why it is needed: train, validation and test all come from the same photo sessions, so the test set does not measure
  generalisation to a new camera, light and background.
- Capture protocol (guided capture screen; session = date + place; light; background; one fruit centred; "mixed" =
  several fruits together); labelling rules (label only sure cases).
- Figure: the capture setup `[TODO: photo]`. Table: field photos per class and session `[FIELD RESULT PENDING]`.

---

## 4. Method

### 4.1 System overview
- Figure: pipeline — camera frame → centre square crop → 224×224 → shared backbone → two heads → decision rule →
  two heatmaps → dashboard. `[TODO: draw]`

### 4.2 Multi-task network
- Backbone (EfficientNet-Lite0 or MobileNetV3-Large, ImageNet-pretrained, timm) → global average pooling → two linear
  heads (5 fruit logits, 3 quality logits). Normalisation is inside the exported graph (uint8 RGB input).
- Loss: `L = w_f · CE(fruit) + w_q · CE(quality)`, label smoothing 0.1, weights (1, 1); the paper used (1.5, 1.0).

### 4.3 Training recipe
- "ours": AdamW, backbone lr 5e-4, heads 3e-3, weight decay 1e-2, 25 epochs, 1 warm-up epoch + cosine, batch 64,
  balanced sampling (class and group, power 0.5), augmentation list; mixed precision on a T4.
- Checkpoint selection on validation: bad-fruit recall ≥ 0.95 first, then mean of fruit and quality macro-F1.
- Baseline re-implementation of the FruitQ-GradeX CNN (4 conv blocks 32–256, dense 512, dropout 0.5, L2 0.01, Adam +
  triangular cyclic LR, 50 epochs, the paper's augmentation) on both the group split and the random split.

### 4.4 Calibration and decision rule
- One temperature per head fitted on validation (search restricted to T ≥ 1 so that calibration can only soften
  probabilities — lesson learned from run v1, where T hit 0.2 and every answer looked 100 % sure).
- Joint confidence `p(fruit) · p(quality)`; below a threshold chosen on validation for 99 % covered accuracy (floored at
  0.5) → UNCERTAIN; otherwise good → ACCEPT, mixed → INSPECT, bad → REJECT.

### 4.5 Closed-form dual Grad-CAM
- Derivation: for a head `z_c = Σ_k W_ck · GAP(A_k) + b_c`, the Grad-CAM weights `∂z_c/∂A_k` equal `W_ck / (h·w)`,
  so `CAM_c = ReLU(Σ_k W_ck A_k)`; Grad-CAM++ weights follow in closed form as well (second and third derivatives are
  constant per channel).
- Consequences: no backward pass, works with any inference runtime, with INT8 models and with NPUs; the device only needs
  the `features` output and the head matrix (`*_heads.npz`). Verified numerically equal to autograd Grad-CAM.
- Honest framing: the compute saving is small (one extra layer of backprop is cheap); the real gain is runtime
  independence. Table `gradcam_cost.md`: PyTorch backprop Grad-CAM 13.3 ms vs. ONNX closed form 4.6 ms (x86, batch 1).
- Figure: `gradcam_paper_vs_ours.png` — the paper CNN's maps light up borders and grass, ours stay on the fruit.

### 4.6 Compression
- INT8: ONNX Runtime static quantization, QDQ, signed 8-bit activations and per-channel weights (S8S8), percentile 99.99
  calibration on 256 training images. Why S8S8 and percentile (U8S8 saturates on x86 CPUs without VNNI; percentile cut
  MobileNetV3's INT8 loss from 2.6 to 0.6 points on ARM).
- Pruning: Torch-Pruning, L2 group-magnitude importance, 30 % and 50 % of channels per layer, rounded to multiples of 8,
  one-shot, then a 10-epoch fine-tune; heads keep their outputs so the closed-form CAM still applies.
- Selection rule for the device: fewest MACs within 1 point of the FP32 model, INT8 preferred; latency must be measured
  on ARM (x86 INT8 numbers were misleading).

### 4.7 Unfamiliar-image check
- Energy score on the fruit logits; threshold = 99th percentile of validation energies per model variant (≈ 1 % of real
  fruit flagged); sanity check on synthetic images (solid colours, noise, gradients: 100 % flagged for the unpruned
  models, 0 % for the 50 %-pruned ones, whose thresholds are therefore not used).
- Action priority: UNFAMILIAR > UNCERTAIN > ACCEPT / INSPECT / REJECT.

### 4.8 Edge deployment
- Hardware: Raspberry Pi 5 (4 cores, 8 GB), Pi Camera (IMX219 NoIR for the 19 Oct session → Raspberry Pi AI Camera IMX500 from 7 Dec, IR filter, manual focus; on-sensor NPU unused),
  ONNX Runtime CPU, 3 inference threads, systemd service.
- Dashboard (Streamlit): guided capture (preview → capture → result → continue / redo / correct), live mode, upload,
  browser snapshot; shared camera worker across browser tabs; English/Turkish interface.
- Field data pipeline: every capture logged with prediction, confidence, energy, decision, true label, session, light,
  background, camera; daily automatic backup to a Git branch; notebook section that splits field photos by session,
  measures, fine-tunes, re-quantizes and re-fits the thresholds.
- Camera lessons: NoIR sensor needs the NoIR tuning file or the picture is magenta; the 640×480 sensor mode is a centre
  crop — use the full-field-of-view mode and let the ISP scale; manual-focus AI Camera → live sharpness meter + one-time white calibration.

---

## 5. Experimental Setup

- Experiments E1–E4 (table from Chapter 1 of the notebook): E1 EfficientNet-Lite0, E2 MobileNetV3-Large, E3 paper CNN on
  the group split, E4 paper CNN on the random split; C: pruned variants of the deployed family.
- Metrics: fruit accuracy / macro-F1, quality accuracy / macro-F1, both-right ("exact match"), bad-fruit recall,
  good↔bad swap rate, ECE; 95 % confidence intervals by group bootstrap (1,000 resamples).
- Hardware and software: Colab T4 for training (≈ 1.5–2 h for all experiments), Apple-silicon Mac (ARM) and Raspberry
  Pi 5 for inference; versions (PyTorch, timm, ONNX Runtime 1.30/1.31, Python 3.13 on the Pi).
- Field study design: held-out capture sessions (newest sessions form the test set), before/after fine-tuning, same
  metrics `[FIELD RESULT PENDING]`.

---

## 6. Results

### 6.1 Reproduction of the baseline
- Our FruitQ-GradeX CNN: 98.1 % fruit accuracy on the leak-free test set (paper: 97.7 % on its validation set) → faithful
  re-implementation; best epoch 43 as in the paper.

### 6.2 Leakage of the random split
- Table `leakage.md`: random split 75.1 % near-duplicates; inflation ≈ +0.55 points fruit accuracy / exact match, none for
  quality. Conclusion: the paper's numbers are not materially inflated, but a held-out test set and a cross-setup test
  were missing.

### 6.3 Main comparison (leak-free test set, 2,565 images, measured on ARM)

| model | precision | size (MB) | MACs (G) | both right [95 %] | fruit F1 | quality F1 | bad caught |
|---|---|---|---|---|---|---|---|
| EfficientNet-Lite0 | fp32 | 13.5 | 0.39 | 99.5 % [98.4, 99.9] | 1.000 | 0.995 | 99.9 % |
| **EfficientNet-Lite0 (deployed)** | **int8** | **3.8** | 0.39 | **99.4 % [98.3, 99.9]** | 0.999 | 0.994 | 99.9 % |
| MobileNetV3-Large | fp32 | 11.9 | 0.22 | 99.5 % [98.6, 99.9] | 1.000 | 0.995 | 99.9 % |
| MobileNetV3-Large | int8 | 3.5 | 0.22 | 98.9 % [97.9, 99.5] | 0.998 | 0.989 | 98.9 % |
| FruitQ-GradeX CNN | fp32 | 2.1 | 0.75 | 95.2 % [93.7, 96.5] | 0.976 | 0.933 | 98.5 % |
| FruitQ-GradeX CNN | int8 | 0.6 | 0.75 | 95.5 % [94.1, 96.7] | 0.977 | 0.934 | 98.4 % |
| EffNet-Lite0 pruned 30 % | int8 | 2.0 | 0.18 | 96.1 % [94.3, 97.4] | 0.980 | 0.948 | 98.4 % |
| EffNet-Lite0 pruned 50 % | int8 | 1.2 | 0.11 | 88.8 % [86.4, 91.2] | 0.925 | 0.888 | 96.6 % |

- Per-class results of the deployed model (`deployed_per_class.md`): fruit recall ≥ 99.7 % for every fruit; quality
  recall good 99.2 %, mixed 99.2 %, bad 99.9 %; bad precision 98.6 %.
- Error analysis: 16 errors — 10 pomegranates from one scene and its augmented copies, 4 oranges, 1 lime → orange (the
  only fruit error), 1 mixed banana. Figure `report/results/mistakes.jpg`; confusion matrix `confusion_effnet_lite0.png`.
- Calibration: figure `calibration_effnet_lite0.png`; ECE before/after temperature `[TODO: numbers from result.json]`.

### 6.4 Compression ladder
- INT8 costs 0.03–0.6 points on ARM and gives 2.9× speed and 3.5× smaller files; pruning costs 3.4 (30 %) and 10 (50 %)
  points — on this task, quantization dominates pruning. Figure `compression.png`.
- Note on measurement: INT8 accuracy on Colab's x86 CPU was wrong (saturation without VNNI; paper CNN 61 % there vs.
  95 % on ARM) — always measure where the model will run.

### 6.5 Latency and resources on the Raspberry Pi 5

| variant | model (ms) | FPS | with crop + heatmaps + overlays (ms) | peak RAM (MB) |
|---|---|---|---|---|
| EfficientNet-Lite0 fp32 | 19.7 | 51 | 36.7 | 104 |
| **EfficientNet-Lite0 int8** | **6.9** | **144** | **24.3** | **93** |
| MobileNetV3-Large int8 | 8.9 | 113 | 26.0 | 93 |
| FruitQ-GradeX CNN int8 | 7.6 | 131 | – | 88 |
| EffNet-Lite0 pruned 30 % int8 | 4.5 | 221 | 21.3 | 87 |
| EffNet-Lite0 pruned 50 % int8 | 3.6 | 281 | 21.1 | 86 |

- Live loop: 11 ms per frame for prediction + both heatmaps; 30 FPS with the camera (camera-limited); CPU ≤ 57 °C, no
  throttling. 4 threads, batch 1, 100 timed runs, 2026-10-05.

### 6.6 Explainability
- Figure `gradcam_gallery_effnet_lite0.png`: fruit vs. quality heatmaps on correct and wrong test images; qualitative
  observations (quality maps focus on bruises/rot, fruit maps on shape/colour).
- Figure `gradcam_paper_vs_ours.png`: paper CNN attends to background; ours to the fruit.
- Closed-form vs. autograd equality check; cost table.

### 6.7 Unfamiliar-image check
- Validation flagged 1.0 %; synthetic images 100 %; on the real camera an empty table is flagged (before the check it
  was "apple 93 %"). Field photos' energy distribution vs. the threshold `[FIELD RESULT PENDING]`.

### 6.8 Field study on the Raspberry Pi camera `[FIELD RESULT PENDING]`
- Before fine-tuning: per-class accuracy, confusion matrix, example failures with heatmaps (early observation: a pale
  pomegranate under the NoIR camera was called "apple" with high confidence → colour cast and domain gap).
- After fine-tuning on field-train sessions: field-test accuracy, FruitNet test accuracy (forgetting check), new
  thresholds. Figure `field_before_after.png` from notebook §12.
- Effect of the camera upgrade (NoIR IMX219 vs. AI Camera IMX500), if both sets of photos exist.

---

## 7. Discussion

- What the numbers mean: near-perfect in-distribution accuracy is a property of FruitNet (homogeneous sessions) — the
  field study is the real test; honest comparison with the baseline (reproduced, not inflated).
- Quantization vs. pruning on small, already-efficient backbones.
- Closed-form CAM: where it applies (linear heads on pooled features) and where it does not.
- Limitations: five fruits, one camera, manually focused optics at one distance, lighting, "mixed" class ambiguity, small field set.
- Threats to validity: label noise in FruitNet, self-labelled field photos, session-based split with few sessions.

## 8. Conclusion and Future Work

- Summary of contributions and results.
- Future work: more fruits (guava from the same archive), a dedicated "no fruit / background" class, NPU deployment
  (Hailo-8L on the Pi AI Kit) with the same closed-form heatmaps, continual learning from operator corrections,
  conveyor-belt integration.

---

## References `[TODO: BibTeX / numbered list]`
- Dutta et al., FruitQ-GradeX, ICRITO 2025, DOI 10.1109/ICRITO66076.2025.11241706.
- Meshram & Patil, FruitNet dataset, Data in Brief 2022.
- Selvaraju et al., Grad-CAM, ICCV 2017. Chattopadhay et al., Grad-CAM++, WACV 2018.
- Tan & Le, EfficientNet, ICML 2019; EfficientNet-Lite (TensorFlow blog, 2020). Howard et al., MobileNetV3, ICCV 2019.
- Liu et al., Energy-based OOD detection, NeurIPS 2020.
- Guo et al., On calibration of modern neural networks, ICML 2017.
- Fang et al., Torch-Pruning / DepGraph, CVPR 2023. ONNX Runtime quantization documentation.
- `[TODO: 5–10 more on fruit grading and edge AI]`

## Appendices
- A. Training configuration (full recipe tables, augmentation parameters).
- B. Per-class classification reports (`classification_report_*.txt`).
- C. Dashboard screenshots (guided capture, result, live mode, unfamiliar case).
- D. Field capture protocol and session log columns.
- E. Source code and reproducibility (repository layout, how to run the notebook and the Pi app).

---

## Figures and tables available now (paths relative to `archive/fruitqc/`)

| Use in | File |
|---|---|
| §3.2 | `runs/v1/bundle/report/figures/augmentation.png` |
| §6.1–6.3 | `runs/v1/bundle/report/figures/training_*.png`, `confusion_effnet_lite0.png`, `calibration_effnet_lite0.png` |
| §6.3 | `report/results/all_models.md`, `deployed_per_class.md`, `mistakes.jpg`, `confusion_deployed.json` |
| §6.2 | `runs/v1/bundle/report/tables/leakage.md` |
| §6.4 | `runs/v1/bundle/report/figures/compression.png`, `tables/compression.md` |
| §6.5 | `runs/v1/pi5/benchmark_summary.md`, `runs/v1/mac_arm64/benchmark.md` |
| §6.6 | `runs/v1/bundle/report/figures/gradcam_gallery_effnet_lite0.png`, `gradcam_paper_vs_ours.png`, `tables/gradcam_cost.md` |
| §6.7 | `runs/v1/bundle/unfamiliar.json` |
| §6.8 | notebook §12 outputs: `runs/<run>/report/tables/field_before_after.md`, `figures/field_before_after.png` |
