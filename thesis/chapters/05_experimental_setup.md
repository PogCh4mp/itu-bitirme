# 5. Experimental Setup

This chapter states what was run, on what, and how it was measured, so that the results of Chapter 6 can be read
and reproduced. The method itself is in Chapter 4; the data in Chapter 3.

## 5.1 Experiments

Table 5.1 lists the experiments; the identifiers are used throughout Chapter 6.

**Table 5.1 — Experiments. All use the FruitNet working copy of §3.2; "group" is the leak-free split, "random" the
paper's protocol.**

| id | model | initialisation | recipe (§4.3) | split | purpose |
|---|---|---|---|---|---|
| E1 | EfficientNet-Lite0 + two linear heads | ImageNet | ours | group | candidate for the device |
| E2 | MobileNetV3-Large + two linear heads | ImageNet | ours | group | candidate named in the brief |
| E3 | FruitQ-GradeX CNN (re-implemented) | random | paper | group | baseline |
| E4 | FruitQ-GradeX CNN (re-implemented) | random | paper | random | effect of near-duplicate leakage |
| C30, C50 | E1 pruned 30 % / 50 % of channels | from E1 | finetune | group | compression study |
| Q | every model above exported FP32 and INT8 | – | – | – | quantization study (10 variants) |
| F | E1 fine-tuned on field-train fruits | from E1 | finetune_field | group + field | field adaptation `[FIELD RESULT PENDING]` |

The family deployed to the Pi is fixed to EfficientNet-Lite0 after E1 and E2 were compared (§6.3.1); the notebook
also supports choosing it automatically by validation score.

## 5.2 Metrics

For a test set of $N$ images with fruit labels $y^{f}$ and quality labels $y^{q}$ and predictions $\hat y^{f}$,
$\hat y^{q}$:

- **Fruit accuracy, quality accuracy** — fraction of images with the respective label right.
- **Both right (exact match)** — fraction with both labels right; the number that matters for a sorter, since a
  correctly graded fruit with the wrong name is still a wrong bin.
- **Macro-F1** per head — the unweighted mean of per-class F1 over the classes present in the ground truth, so that
  the 113-image apple/mixed class counts as much as the 5,940-image pomegranate/good class.
- **Bad-fruit recall** — share of truly bad images predicted bad; the safety metric. The checkpoint rule of §4.3
  requires at least 0.95 on validation.
- **Good↔bad swap rate** — share of good-or-bad images in which good was called bad or bad was called good, the two
  costly confusions, relative to all good and bad images.
- **Good/bad accuracy on shared fruits** — binary good-vs-bad accuracy on apple, banana and orange with *mixed*
  images excluded: the closest like-for-like comparison with the baseline paper, which has neither lime, pomegranate
  nor the mixed class.
- **Expected calibration error (ECE)** — 15 equal-width confidence bins, per head, before and after temperature
  scaling (Guo et al., 2017).
- **Confidence intervals** — 95 % percentile intervals from a bootstrap over *photo groups* (1,000 resamples, seed
  42): each resample draws groups with replacement and re-weights their images, so that the 120 copies of one
  photograph move together.

Design targets, used only to check that the deployed model is fit for purpose: fruit macro-F1 ≥ 0.97,
quality macro-F1 ≥ 0.90, bad recall ≥ 0.95, good↔bad swap ≤ 1 %.

Model cost is reported as parameters, multiply-accumulate operations for one 224 × 224 image (counted with
Torch-Pruning's operation counter on the FP32 graph), ONNX file size, and measured latency and peak resident memory
on the target device.

## 5.3 Hardware and software

**Training** ran on Google Colab with an NVIDIA T4 (16 GB) in mixed precision: about 50 min for each of E1–E3, 51 min
for E4 and 21 min for each pruned fine-tune, about 4 h in all. The notebook (`training/train_fruitqc.ipynb`, generated
from `train_fruitqc.py`) resumes finished experiments from Google Drive, so a disconnected session continues where
it stopped. A smoke mode (`FRUITQC_SMOKE=1`) runs the whole pipeline on a few images per class in minutes on a laptop
to test changes before a GPU run. Software: PyTorch 2.x, `timm` for the pretrained backbones, Torch-Pruning for
structured pruning, ONNX opset 17, ONNX Runtime's static quantization tool. Seeds (Python, NumPy, PyTorch) are fixed
to 42; GPU non-determinism remains, so repeated runs differ in the last decimal.

**Accuracy of exported models** was measured with ONNX Runtime on an ARM CPU (Apple M-series laptop, macOS,
onnxruntime 1.30–1.32), because INT8 accuracy on Colab's x86 CPUs without VNNI is not representative (§4.6.1,
Table 6.7). FP32 ONNX outputs were checked against the PyTorch logits (maximum absolute difference of order 10⁻⁵).

**Latency and memory** were measured on the deployment device: Raspberry Pi 5 Model B (Broadcom BCM2712,
4 × Cortex-A76 at 2.4 GHz, `[TODO: RAM size]`), Raspberry Pi OS 64-bit (Debian 13), Python 3.13,
onnxruntime 1.30, 4 intra-op threads for the benchmark (the dashboard uses 3 to leave a core for the camera and the
web server), batch size 1, 224 × 224 uint8 input, 5 warm-up runs and 100 timed runs per model; the median and the
95th percentile are reported. Peak resident memory is the process maximum RSS after loading one model and running
the benchmark. The CPU temperature and the throttling flag were read before and after. The live-loop figure was
measured with the real camera through the application's own worker thread.

**Dashboard and field capture** run on the same Pi with a Raspberry Pi camera: an IMX219 module without infrared filter
for the first session (19 October) and the Raspberry Pi AI Camera (Sony IMX500, with infrared filter and a manually
set focus) from 7 December onwards; its on-sensor accelerator is not used, all inference runs on the Pi's CPU. Picamera2, Streamlit 1.67, served over the
local network and over a Tailscale VPN to a phone.

## 5.4 Procedure

1. Build the working copy of FruitNet once (`data_prep/prepare_data.py`), upload the zip to Google Drive.
2. Run the notebook end to end: E1–E4, pruning, export, quantization, closed-form CAM verification, tables and
   figures, bundle. Every experiment writes its checkpoint, history and `result.json` as soon as it finishes.
3. Copy the bundle to the ARM laptop; re-evaluate every variant on the test split (`pi_app/benchmark.py --testset`);
   this writes the device-measured accuracies that the dashboard displays.
4. Deploy the bundle to the Pi through the Git repository; run the Pi benchmark (`benchmark.py`) and the self-test.
5. Fit the unfamiliar-image thresholds on the validation split on ARM (`fit_unfamiliar.py`); verify on synthetic images
   and on the live camera.
6. Field study: photographs taken with the dashboard (§3.3.2); nightly backup; import and grouping by physical fruit; analysis and fine-tuning in
   the notebook's field section (§4.8.3); re-deploy; re-measure on the Pi. `[FIELD RESULT PENDING]`

## 5.5 Reproducibility

All code, the notebook, the result tables and this text are in one Git repository (`fruitqc`), with the trained models
and the dataset copy on Google Drive; the Pi runs the same repository. The result tables in Chapter 6 are generated
files (`report/results/`, `runs/v1/bundle/report/tables/`), not hand-typed numbers, and the test suite of the device
application (59 tests: engine, decision rule, closed-form CAM against stored references, white-balance calibration on a
simulated camera, focus measure, logging, camera sources, guided-capture flow, field-capture protocol) runs on the laptop and on the Pi.
