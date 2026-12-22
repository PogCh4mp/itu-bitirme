# 6. Results

All accuracies in this chapter are measured on the leak-free FruitNet test split (2,565 images, 921 photo groups,
§3.2) unless the text says *field*. Floating-point models were evaluated in PyTorch on the training GPU and
re-evaluated as ONNX graphs on an ARM CPU (Apple M-series) with identical results; every INT8 number comes from the
ARM re-evaluation (§4.6.1 explains why x86 INT8 numbers are not used). Latency and memory were measured on the
Raspberry Pi 5 itself. "Both right" (exact match) means the fruit *and* the quality of an image were predicted
correctly; 95 % intervals are bootstrap intervals over photo groups (1,000 resamples), so that the 120 variants of
one photograph count as one piece of evidence.

## 6.1 Reproduction of the baseline

The FruitQ-GradeX CNN, re-implemented as described in §4.2.1 and trained with the paper's recipe on the group split,
reaches 98.1 % fruit accuracy and 96.9 % quality accuracy on the test split (Tables 6.1 and 6.2), with the best validation
epoch at 43 of 50, the same epoch the paper reports. The paper gives 97.7 % fruit and 99.2 % quality accuracy on its
20 % evaluation split (which it calls the test set, §1.3), for four fruits × two qualities. The fruit number is reproduced within a point. The quality number
is not directly comparable: the paper has no *mixed* class, and mixed images are the hardest quality class
(Table 6.4). On the closest like-for-like measure, good-vs-bad accuracy on the three fruits shared with the paper
(apple, banana, orange) with mixed images excluded, the re-implementation reaches 97.1 %. The reproduction is
therefore judged faithful: differences between the baseline and the proposed models in the rest of this chapter are
due to the models, not to a weak re-implementation.

**Table 6.1 — Experiments E1–E4: test-split results (FP32, PyTorch). CI = 95 % group-bootstrap interval.**

| model | split | params (M) | MACs (G) | fruit acc | quality acc | fruit macro-F1 [CI] | quality macro-F1 [CI] | both right [CI] | bad recall | good↔bad swap | good/bad acc, shared fruits | train (min, T4) |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| E1 EfficientNet-Lite0 | group | 3.38 | 0.39 | 100.0 % | 99.5 % | 1.000 [1.000, 1.000] | 0.995 [0.986, 0.999] | 99.5 % [98.4, 99.9] | 99.9 % | 0.53 % | 99.7 % | 50 |
| E2 MobileNetV3-Large | group | 4.21 | 0.22 | 99.96 % | 99.5 % | 1.000 [0.999, 1.000] | 0.995 [0.988, 0.999] | 99.5 % [98.6, 99.9] | 99.9 % | 0.49 % | 99.6 % | 46 |
| E3 FruitQ-GradeX CNN | group | 0.53 | 0.75 | 98.1 % | 96.9 % | 0.976 [0.962, 0.985] | 0.933 [0.909, 0.955] | 95.2 % [93.7, 96.5] | 98.5 % | 1.68 % | 97.1 % | 51 |
| E4 FruitQ-GradeX CNN | random | 0.53 | 0.75 | 98.7 % | 96.8 % | 0.983 [0.977, 0.988] | 0.931 [0.912, 0.948] | 95.7 % [94.8, 96.5] | 97.1 % | 1.48 % | 96.9 % | 51 |

The two pretrained backbones (E1, E2) are indistinguishable on this test split: both reach 99.5 % both-right with
overlapping intervals, a perfect fruit macro-F1 and 99.9 % recall of bad fruit. They beat the baseline CNN by
4.3 points of exact match, and the gap is almost entirely in quality (0.995 vs. 0.933 macro-F1): with 0.5 M
parameters trained from scratch, the baseline separates the five fruits well but confuses qualities, in particular
*mixed*. They do so with half the multiply-accumulates of the baseline (0.39 and 0.22 vs. 0.75 GMACs), because the
baseline runs its convolutions at full resolution.

## 6.2 How much the random split inflates accuracy

Experiments E3 and E4 are the same network and recipe on the group split and on a random split of the same images.
In the random split 75.1 % of the test images have a near-duplicate in the training set (§3.2.3).

**Table 6.2 — Group split vs. random split, FruitQ-GradeX CNN.**

| | near-duplicate of a test image in train | fruit acc | quality acc | both right | quality macro-F1 |
|---|---:|---:|---:|---:|---:|
| random split (paper's protocol) | 75.1 % | 98.67 % | 96.80 % | 95.71 % | 0.931 |
| leak-free group split | 0 % | 98.13 % | 96.88 % | 95.17 % | 0.933 |
| inflation (points) | | +0.55 | −0.08 | +0.55 | −0.2 |

The random split adds about half a point to fruit accuracy and to exact match, and nothing to quality. The inflation
is real but small, smaller than the width of the confidence intervals. The conclusion drawn in Chapter 3 stands: the
published FruitNet results are not materially inflated by near-duplicate leakage, and the honest limitation of the
dataset is the absence of a cross-session test, which §6.8 addresses.

## 6.3 Deployed model

### 6.3.1 Selection

EfficientNet-Lite0 was chosen as the family to deploy. The two pretrained backbones tie on accuracy; MobileNetV3 has
fewer MACs but, as §6.4 shows, loses 0.6 points under INT8 quantization and is slower than EfficientNet-Lite0 INT8 on
the Pi's CPU. No ablation was run to isolate the cause; the result is consistent with the reason EfficientNet-Lite
removed squeeze-and-excitation and swish in the first place (R. Liu, 2020). The notebook, which ran on an x86 CPU,
recommended the FP32 model, because INT8 appeared 2.7 points worse there; the re-evaluation on ARM reversed that
choice. Within the EfficientNet-Lite0 family the selection rule of §4.6.3 (fewest MACs within one point of the FP32 model, INT8
preferred) picks the unpruned INT8 model: 3.8 MB, 99.4 % both-right, 0.08 points below FP32.

### 6.3.2 Accuracy per class

**Table 6.3 — Deployed model (EfficientNet-Lite0 INT8, ARM): per-class recall and precision on the test split.**

| fruit | images | recall | precision | | quality | images | recall | precision |
|---|---:|---:|---:|---|---|---:|---:|---:|
| apple | 344 | 100.0 % | 100.0 % | | good | 1,555 | 99.2 % | 99.9 % |
| banana | 382 | 100.0 % | 100.0 % | | mixed | 125 | 99.2 % | 100.0 % |
| lime | 300 | 99.7 % | 100.0 % | | bad | 885 | 99.9 % | 98.6 % |
| orange | 407 | 100.0 % | 99.8 % | | | | | |
| pomegranate | 1,132 | 100.0 % | 100.0 % | | | | | |

**Table 6.4 — Deployed model: both right, per fruit × quality.**

| fruit | good | mixed | bad |
|---|---|---|---|
| apple | 100 % (181/181) | 100 % (13/13) | 100 % (150/150) |
| banana | 100 % (191/191) | 97 % (35/36) | 100 % (155/155) |
| lime | 100 % (76/76) | 100 % (44/44) | 99 % (179/180) |
| orange | 98 % (174/177) | 100 % (21/21) | 100 % (208/209) |
| pomegranate | 99 % (920/930) | 100 % (11/11) | 100 % (191/191) |

Fruit recognition is essentially solved on this data (Table 6.3, Figure 6.1): one error in 2,565 images. Quality is where the remaining
errors are, and they are of the safe kind. Bad fruit is caught 99.9 % of the time (one miss in 885) at the cost of
some good fruit being called bad (bad precision 98.6 %); good↔bad swaps are 0.57 % of the good and bad images.
The asymmetry is what the checkpoint-selection rule of §4.3 asks for.

![Figure 6.1 — Confusion matrices of EfficientNet-Lite0 (FP32, test split), fruit and quality; the INT8 model differs in two images (Table 6.3).](figures/confusion_effnet_lite0.png)

### 6.3.3 The sixteen errors

The deployed model makes 16 errors on 2,565 test images, listed in `report/results/mistakes.csv` and shown in
Figure 6.2:

- **10 good pomegranates called bad** are two consecutive photographs of the same fruit (`IMG20200728181713` and
  `…714`) and their eight pre-augmented copies. The group split keeps the whole group in the test set, as it should;
  under a random split most of these copies would have been training images and the error would have been invisible.
  In terms of distinct photographs this is one mistake, not ten. The fruit has a dull, blotchy skin that the quality
  heatmap highlights; whether it is good is arguable.
- **3 good oranges called bad** and **1 bad orange called good**, all with joint confidence between 0.53 and 0.87;
  all three good ones would be flagged UNCERTAIN at a threshold of 0.85.
- **1 bad lime called a bad orange** at 0.45 confidence, the only fruit error in the test split. It is a yellowed,
  rotting lime; the quality was right. At the default threshold of 0.5 this image is reported UNCERTAIN, not as a
  wrong answer.
- **1 mixed banana batch called good** at 0.72.

Counting photographs rather than files, the error rate is 7 photographs in 921 groups. None of the errors is a swap
between two sound fruits, and none lets a clearly rotten fruit through.

![Figure 6.2 — The sixteen test errors with the model's answer and confidence.](figures/fig6_2_mistakes.jpg)

### 6.3.4 Calibration

Before temperature scaling the two heads are under-confident rather than over-confident on the test split: the
expected calibration error (ECE, 15 bins) is 0.081 for fruit and 0.061 for quality, with almost all errors in the
direction of predicting, say, 90 % when the answer is right 99 % of the time. Label smoothing, which pulls training
targets towards uniform, is known to change a network's calibration (Müller et al., 2019) and is the likely cause. Temperature scaling as originally fitted (unconstrained search, §4.4.1)
brought the ECE to 0.0002 and 0.005, but it did so with temperatures of 0.20 and 0.39, which sharpen every answer,
including the answers on images that are not fruit at all. The deployed engine floors both temperatures at 1.0, so
the deployed probabilities are the under-confident raw ones. For the sorting decision this is the safe direction: a
correct answer still has a joint confidence of at least 0.83 on validation, and the UNCERTAIN threshold of 0.5 keeps
its meaning. With both temperatures floored at 1.0 the deployed probabilities are the raw ones, with an ECE of 0.081
(fruit) and 0.061 (quality) on the test split; the next training run restricts the search to T ≥ 1 from the start.
The calibration curves are shown in Figure 6.3. (Temperatures and ECE values are from the run's `bundle.json`.)

![Figure 6.3 — Reliability diagrams of EfficientNet-Lite0 (FP32) before and after temperature scaling, as fitted by the notebook (unconstrained search).](figures/calibration_effnet_lite0.png)

### 6.3.5 Is "no colour" a shortcut?

Every grayscale image in FruitNet is a good pomegranate (§3.2.1), and the counter-measure, random grayscale on all
classes during training (§4.3), was a design decision, not a result. It was tested directly: each of the 2,379 colour
images in the test split was converted to grayscale and classified again by the deployed model (Table 6.5). Had the
network learned "no colour → good pomegranate", images of the other fourteen classes would have flipped to that class.

**Table 6.5 — Deployed model (INT8, ARM) on colour test images and on the same images converted to grayscale.**

| images | both right, colour | both right, grayscale | fruit right, grayscale | grayscale answer "pomegranate / good" |
|---|---:|---:|---:|---:|
| 1,635 of the fourteen other classes | 99.6 % | 99.0 % | 99.1 % | 0.1 % (2 images) |
| 744 colour good pomegranates | 99.1 % | 98.9 % | 99.9 % | 98.9 % |
| all 2,379 | 99.5 % | 98.9 % | 99.4 % | – |

Two of 1,635 images flipped to good pomegranate, both good apples. Removing colour costs 0.6 points of exact match
overall, and the fruit is still named correctly 99.4 % of the time, including lime against orange, which differ mainly
in colour; the network therefore relies on shape and skin texture as well as hue. The shortcut was not learned. Per-class
numbers are in `report/results/grayscale_shortcut.md`, produced by `report/grayscale_shortcut.py`.

## 6.4 Compression: quantization vs. pruning

**Table 6.6 — Compression ladder. Accuracy on the test split measured on an ARM CPU; latency on the Raspberry Pi 5
(4 threads, batch 1, median of 100 runs).**

| variant | size (MB) | MACs (G) | both right [CI] | fruit F1 | quality F1 | bad recall | exact-match drop vs. FP32 (pts) | largest drop over the three metrics (pts) | Pi 5 (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| EfficientNet-Lite0 FP32 | 13.5 | 0.39 | 99.5 % [98.4, 99.9] | 1.000 | 0.995 | 99.9 % | 0.0 | 0.0 | 19.7 |
| **EfficientNet-Lite0 INT8** | **3.8** | 0.39 | **99.4 % [98.3, 99.9]** | 0.999 | 0.994 | 99.9 % | 0.1 | 0.1 | **6.9** |
| MobileNetV3-Large FP32 | 11.9 | 0.22 | 99.5 % [98.6, 99.9] | 1.000 | 0.995 | 99.9 % | 0.0 | 0.0 | 14.1 |
| MobileNetV3-Large INT8 | 3.5 | 0.22 | 98.9 % [97.9, 99.5] | 0.998 | 0.989 | 98.9 % | 0.5 | 0.6 | 8.9 |
| FruitQ-GradeX CNN FP32 | 2.1 | 0.75 | 95.2 % [93.7, 96.5] | 0.976 | 0.933 | 98.5 % | 4.3 | 6.2 | 19.3 |
| FruitQ-GradeX CNN INT8 | 0.6 | 0.75 | 95.5 % [94.1, 96.7] | 0.977 | 0.934 | 98.4 % | 4.0 | 6.1 | 7.6 |
| EffNet-Lite0 pruned 30 % FP32 | 6.5 | 0.18 | 96.1 % [94.3, 97.4] | 0.981 | 0.944 | 98.9 % | 3.4 | 5.1 | 11.2 |
| EffNet-Lite0 pruned 30 % INT8 | 2.0 | 0.18 | 96.1 % [94.3, 97.4] | 0.980 | 0.948 | 98.4 % | 3.4 | 5.1 | 4.5 |
| EffNet-Lite0 pruned 50 % FP32 | 3.6 | 0.11 | 89.5 % [87.1, 91.7] | 0.932 | 0.891 | 97.4 % | 10.0 | 10.4 | 7.7 |
| EffNet-Lite0 pruned 50 % INT8 | 1.2 | 0.11 | 88.8 % [86.4, 91.2] | 0.925 | 0.888 | 96.6 % | 10.6 | 10.7 | 3.6 |

Figure 6.4 plots the same ten variants. Three findings:

1. **INT8 quantization is almost free in accuracy and large in speed.** EfficientNet-Lite0 loses 0.08 points and
   becomes 2.9× faster (19.7 → 6.9 ms) and 3.5× smaller (13.5 → 3.8 MB). The baseline CNN loses nothing (its
   INT8 result is 0.3 points *higher*, within noise). MobileNetV3 loses 0.6 points of exact match and gains only 1.6× in speed,
   consistent with the layers EfficientNet-Lite removed for exactly this reason (§6.3.1); this is why EfficientNet-Lite0,
   not the model with the fewest MACs, is the one deployed.
2. **Structured pruning costs far more than it saves.** Removing 30 % of the channels halves the MACs but costs
   3.4 points of exact match even after fine-tuning (5.1 points of quality macro-F1, the metric that suffers most);
   50 % costs 10.6 points of exact match for the INT8 variant (10.0 for FP32). On a backbone that is already designed for mobile use,
   there is little redundancy left to prune at this data scale, and the quality head, the harder task, is the first to
   suffer (quality F1 0.995 → 0.944 → 0.891 while fruit F1 stays above 0.93). Pruning followed by INT8 does reach
   4.5 ms, but a 96.1 % model at 4.5 ms is not a better trade than a 99.4 % model at 6.9 ms when the camera delivers a
   frame every 33 ms anyway.
3. **INT8 accuracy must be measured on the target architecture.** Table 6.7 shows the same INT8 files (S8S8 QDQ,
   checked) evaluated on the Colab x86 CPU without VNNI and on ARM. On x86 the baseline CNN falls to 60.9 % and the pruned EfficientNets to
   84.8 % and 68.5 %, numbers that would have led to the wrong conclusions about both quantization and pruning. The
   ARM numbers are the ones a Raspberry Pi actually produces. The collapse is observed, not explained: the files use
   signed 8-bit activations and weights (§4.6.1), and no experiment here isolates which x86 kernel saturates.

**Table 6.7 — INT8 exact match of the same ONNX files on an x86 CPU without VNNI (Colab) and on ARM.**

| INT8 variant | x86 (Colab) | ARM |
|---|---:|---:|
| EfficientNet-Lite0 | 97.0 % | 99.4 % |
| MobileNetV3-Large | 98.9 % | 98.9 % |
| FruitQ-GradeX CNN | 60.9 % | 95.5 % |
| EffNet-Lite0 pruned 30 % | 84.8 % | 96.1 % |
| EffNet-Lite0 pruned 50 % | 68.5 % | 88.8 % |

![Figure 6.4 — Left: exact-match accuracy on the test split (ARM) against latency on the Raspberry Pi 5 for all ten variants (marker size = ONNX file size). Right: size, Pi latency and accuracy along the EfficientNet-Lite0 compression ladder. Drawn from `report/results/all_models.csv` and the Pi benchmark.](figures/fig6_4_compression.png)

## 6.5 Latency and resources on the Raspberry Pi 5

**Table 6.8 — Raspberry Pi 5 (4 × Cortex-A76, Raspberry Pi OS 64-bit, ONNX Runtime 1.30, 4 threads, batch 1,
224 × 224 input, 100 timed runs after warm-up).**

| variant | model only (ms) | p95 (ms) | frames / s | crop + model + both heatmaps + overlays (ms) | peak RAM (MB) |
|---|---:|---:|---:|---:|---:|
| EfficientNet-Lite0 FP32 | 19.7 | 20.6 | 51 | 36.7 | 104 |
| **EfficientNet-Lite0 INT8 (deployed)** | **6.9** | **7.5** | **144** | **24.3** | **93** |
| MobileNetV3-Large FP32 | 14.1 | 14.6 | 71 | 31.3 | 103 |
| MobileNetV3-Large INT8 | 8.9 | 9.4 | 113 | 26.0 | 93 |
| FruitQ-GradeX CNN FP32 | 19.3 | 22.3 | 52 | – | 94 |
| FruitQ-GradeX CNN INT8 | 7.6 | 8.2 | 131 | – | 88 |
| EffNet-Lite0 pruned 30 % FP32 | 11.2 | 13.4 | 90 | 28.2 | 96 |
| EffNet-Lite0 pruned 30 % INT8 | 4.5 | 5.2 | 221 | 21.3 | 87 |
| EffNet-Lite0 pruned 50 % FP32 | 7.7 | 9.2 | 130 | 24.9 | 89 |
| EffNet-Lite0 pruned 50 % INT8 | 3.6 | 3.7 | 281 | 21.1 | 86 |

The deployed model predicts in 6.9 ms (p95 7.5 ms), i.e. 144 frames per second on one image at a time, in 93 MB of
peak resident memory including the Python runtime. The full per-frame path of the dashboard, centre crop, model, both
closed-form heatmaps, two colour overlays at display size, takes 24.3 ms, of which the model is 7 ms and the image
work (bilinear up-sampling of the 7 × 7 maps, colour mapping, blending) most of the rest; this is image processing,
not inference, and is the same for every variant, which is why the pruned models gain little end to end (21 ms).
In the live loop with the real camera the application runs at the camera's 30 frames per second with the model and
both heatmaps computed on every frame (11.3 ms of work per frame without the display overlays). CPU temperature rose
from 46 °C to 57 °C during the benchmark with no thermal throttling. Model load time is under 0.1 s for every
variant, so switching models in the dashboard is instantaneous.

For comparison, the same INT8 model runs in 1.8 ms on an Apple M-series laptop core (`runs/v1/mac_arm64/benchmark.md`);
the Pi is about four times slower and more than enough for a sorting line that presents one fruit at a time.

## 6.6 Explainability

### 6.6.1 Closed-form maps are the Grad-CAM maps

The closed-form fruit and quality maps of §4.5 were compared with autograd Grad-CAM and Grad-CAM++ on validation
images for every class, head and method; the maximum deviation is at the level of single-precision rounding
(relative error ≤ 10⁻⁴ of the map's peak). Table 6.9 compares the cost of obtaining explanations in the two systems.

**Table 6.9 — Cost of one prediction with two heatmaps (x86 CPU, batch 1). The rows are two different networks in
two different runtimes; the table shows that the overhead of the maps is small in both, not which system is faster.**

| system | runtime | prediction (ms) | prediction + both heatmaps (ms) | heatmap overhead (ms) | works with INT8 / accelerators |
|---|---|---:|---:|---:|---|
| FruitQ-GradeX CNN, back-propagated Grad-CAM | PyTorch (autograd required) | 11.39 | 13.26 | 1.87 | no |
| EfficientNet-Lite0, closed-form Grad-CAM | ONNX Runtime (inference only) | 4.03 | 4.56 | 0.54 | yes |

The overhead of the heatmaps themselves is small in both systems, as expected (§4.5.3); the difference that matters is
the column on the right. The proposed system produces its explanations from an INT8 graph in an inference-only
runtime, with no training framework on the device.

### 6.6.2 What the maps show

Figure 6.5 shows fruit and quality maps for correctly and incorrectly classified test images of each quality. Three
observations recur across the gallery:

- The **fruit map** covers the body of the fruit, following its outline; on *mixed* images it spreads over several
  fruits in the heap.
- The **quality map** is more local. On bad fruit it sits on the defect, the dark bruise on a banana, the mould patch
  on an orange, the shrivelled part of a lime, and on good fruit it spreads over the clean skin with no single peak.
  The two maps therefore answer different questions about the same pixels, which is the point of computing both.
- On the baseline CNN (Figure 6.6) the maps often light up the image border, the grass or the table; its 28 × 28
  feature map and from-scratch training leave it attending to context. On the proposed model the maps stay on the fruit.
  This is consistent with the baseline's weaker quality accuracy and is a qualitative argument that the proposed model
  uses the right evidence.

Among the errors of §6.3.3, the quality map of the mis-graded pomegranate concentrates on the blotchy skin, i.e. the
model gives a reason an inspector could check; the lime-called-orange error has a diffuse fruit map, consistent with
its low confidence.

![Figure 6.5 — Dual heatmaps on test images: crop, fruit Grad-CAM, quality Grad-CAM, quality Grad-CAM++.](figures/gradcam_gallery_effnet_lite0.png)

![Figure 6.6 — Baseline CNN vs. proposed model on the same images.](figures/gradcam_paper_vs_ours.png)

### 6.6.3 Grad-CAM vs. Grad-CAM++

On this model the two methods produce very similar maps; Grad-CAM++ gives slightly tighter peaks on small defects and
spreads more evenly over multiple fruits in *mixed* images, as its weighting is designed to do. Both are offered in
the dashboard; Grad-CAM is the default because it is the simpler formula and the one operators are more likely to
have seen described.

### 6.6.4 Deletion test

To check that the maps point at what the model uses, every test image was perturbed twice per head: the k most
highlighted cells of the 7 × 7 Grad-CAM map of the predicted class were replaced by a blurred copy of the image, and,
as a control, k cells chosen at random (three draws). Table 6.10 lists the mean drop of the predicted class's
probability (raw, T = 1) and the share of answers that changed (deployed INT8 model, 2,565 test images, measured on
the Mac's ARM CPU; `report/results/heatmap_deletion.md`).

**Table 6.10 — Deletion test of the Grad-CAM maps, deployed model.**

| head | cells deleted | prob. drop, Grad-CAM cells | prob. drop, random cells | answer changed, Grad-CAM | answer changed, random |
|---|---|---|---|---|---|
| fruit | 5 of 49 (10 %) | 0.103 | 0.004 | 7.0 % | 0.3 % |
| fruit | 10 of 49 (20 %) | 0.230 | 0.021 | 16.8 % | 0.9 % |
| fruit | 20 of 49 (40 %) | 0.332 | 0.097 | 27.0 % | 4.3 % |
| quality | 5 of 49 (10 %) | 0.086 | 0.006 | 7.7 % | 0.2 % |
| quality | 10 of 49 (20 %) | 0.149 | 0.023 | 14.7 % | 1.1 % |
| quality | 20 of 49 (40 %) | 0.243 | 0.102 | 23.9 % | 6.2 % |

Removing the cells each map ranks highest costs the model far more than removing the same area at random, for both
heads and at every size: deleting the top 10 % of cells lowers the probability about 14 to 26 times as much as random
cells. The maps therefore rank image regions by how much the model relies on them. The test does not show *why* a
region matters (fruit surface or a background cue that happens to lie under the fruit), and blurring is one choice of
baseline among several.

## 6.7 Unfamiliar-image check

On the FruitNet validation split the energy threshold of the deployed model (−2.35) flags 1.0 % of the images by
construction. On the synthetic sanity set (solid colours, uniform noise, gradients) it flags 100 % for the unpruned
EfficientNet-Lite0 and MobileNetV3 models in FP32 and INT8, and 0 % for the 50 %-pruned models, whose thresholds are
therefore disabled. On the deployed system, before the check an empty work surface was classified "apple, good" with
93 % confidence and a bar chart "banana, good" with 99 %; with the check both are reported UNFAMILIAR.

The threshold does not transfer to the camera without re-fitting. On genuine field photographs it flags 72.0 % instead
of 1 %, and the flag does not separate wrong answers from right ones (§6.8.2).

## 6.8 Field study on the Raspberry Pi camera

The field study follows the protocol of §3.3 and the procedure of §4.8.3. It has two parts. First, the deployed INT8
model, trained on FruitNet only, is measured on photographs from the device's own camera (§6.8.2). Second, about one
third of the physical fruits are held out, the network is fine-tuned on the others together with FruitNet-train, and
both models are measured on the held-out fruits and on the FruitNet test split (§6.8.3). All accuracies are measured on
an ARM CPU, and 95 % intervals come from a bootstrap over physical fruits, not photographs.

### 6.8.1 The field set

**Table 6.11 — Labelled field photographs, with the number of physical fruits in brackets. State of 22 December 2026.**
`[TODO: update after the spoiled fruits and the mixed photographs]`

| fruit | good | mixed | bad | all |
|---|---:|---:|---:|---:|
| apple | 144 (6) | 0 | 0 | 144 (6) |
| banana | 144 (6) | 0 | 8 (1) | 152 (7) |
| orange | 144 (6) | 0 | 8 (1) | 152 (7) |
| pomegranate | 144 (6) | 0 | 0 | 144 (6) |
| **all** | **576 (24)** | **0** | **16 (2)** | **592 (26)** |

Each of the 24 good fruits was photographed 24 times: three lights, two backgrounds, four orientations. The two bad
fruits have been photographed in daylight only. Lime is not part of the field set (§3.3.2), and no fruit outside the
five classes was photographed, so the behaviour of the UNFAMILIAR check on unknown fruit is not measured. The camera is
the Raspberry Pi AI Camera (IMX500) with automatic white balance and an exposure compensation of −0.25,
`[TODO: distance in cm]`. The NoIR session of 19 October is excluded because of its colour cast.

### 6.8.2 The deployed model on field photographs

This section reports a preliminary measurement on all 592 photographs of Table 6.11. The model has seen none of them,
so no split is needed. The set consists almost entirely of good fruit. It therefore measures fruit recognition and
false alarms on sound fruit; it says next to nothing about how well bad fruit is caught.

**Table 6.12 — Deployed model (EfficientNet-Lite0 INT8, FruitNet training only) on the field photographs.**

| photographs | n | fruits | fruit right | quality right | both right [95 % CI] | UNFAMILIAR | UNCERTAIN |
|---|---:|---:|---:|---:|---|---:|---:|
| *FruitNet test split, for comparison* | *2,565* | – | *99.96 %* | *99.42 %* | *99.4 % [98.3, 99.9]* | *1.0 % (validation)* | *0.16 %* |
| **all field photographs** | **592** | **26** | **64.7 %** | **80.1 %** | **56.6 % [42.2, 70.4]** | **72.0 %** | **35.3 %** |
| apple, good | 144 | 6 | 84.7 % | 65.3 % | 62.5 % [58.3, 66.7] | 79.2 % | 59.7 % |
| banana, good | 144 | 6 | 100.0 % | 97.9 % | 97.9 % [96.5, 99.3] | 65.3 % | 8.3 % |
| orange, good | 144 | 6 | 72.9 % | 91.0 % | 66.0 % [56.9, 73.6] | 95.1 % | 42.4 % |
| pomegranate, good | 144 | 6 | 0.0 % | 68.1 % | 0.0 % | 50.7 % | 29.2 % |
| banana and orange, bad | 16 | 2 | 75.0 % | 62.5 % | 56.3 % | 50.0 % | 50.0 % |
| white paper | 296 | 26 | 65.2 % | 72.6 % | 54.7 % [40.5, 68.6] | 74.0 % | 38.9 % |
| cluttered table | 296 | 26 | 64.2 % | 87.5 % | 58.4 % [44.1, 72.3] | 69.9 % | 31.8 % |
| daylight | 208 | 26 | 65.9 % | 91.8 % | 63.5 % [48.1, 78.4] | 67.8 % | 29.8 % |
| white LED light | 192 | 24 | 70.8 % | 77.6 % | 58.3 % [43.8, 73.4] | 70.3 % | 36.5 % |
| warm fluorescent light | 192 | 24 | 57.3 % | 69.8 % | 47.4 % [32.3, 63.5] | 78.1 % | 40.1 % |

UNFAMILIAR and UNCERTAIN are counted separately, so a photograph can appear in both columns. The six pomegranates were
all misread in every photograph, so a bootstrap interval would have zero width and is not given; two bad fruits are too
few for one.

**The benchmark accuracy does not survive the change of camera.** Both labels are right on 56.6 % of the field
photographs, against 99.4 % on the FruitNet test split. The interval is wide because 592 photographs of 26 fruits are
26 pieces of evidence rather than 592, but even its upper end is far below the benchmark.

**The drop depends on the fruit more than on the scene.** Bananas are recognised in every photograph. Pomegranates are
never recognised: 125 of 144 are called apple (Figure 6.7, left), although pomegranate is the largest class in the training
data and was recognised without error on the FruitNet test split. Apples and oranges lie in between. The cluttered table
is not harder than white paper. Accuracy is lowest under the warm light, but the intervals of the three lights overlap,
and the lights were photographed on different days (§3.3.2), so the effect of light cannot be separated from that of
the day.

![Figure 6.7 — Deployed model on the 592 field photographs. Left: predicted fruit against true fruit. Right: energy score of every photograph (each point is one photograph, spread vertically for legibility); points to the right of the dashed threshold are reported UNFAMILIAR.](figures/fig6_7_field_before.png)

**The system does not know when it is wrong.** The two checks of §4.4 and §4.7 were meant to turn errors into
questions. Together they withhold an answer on 435 of the 592 photographs (73.5 %), and only 51.6 % of the remaining 157
answers are right. The UNFAMILIAR flag does not mark the errors: both labels are right on 58.5 % of the flagged
photographs and on 51.8 % of the others. The reason is visible in Figure 6.7, right. The pomegranates, always wrong,
have the *lowest* energy of the three round fruits, so to the network they look like familiar apples. Of the 76 wrong
answers that pass both checks, 69 are pomegranates and 60 of them are "apple, good", which the sorter would ACCEPT.
Leaving the pomegranates out, 81 of 88 answers (92.0 %) are right.

**Part of the drop is the size of the fruit in the picture.** On white paper the fruit can be separated from the
background by its colour saturation; it covers a median of 2.7 % of the square the model sees. As an exploratory check
the same photographs were cropped more tightly around the centre before being given to the unchanged model:

**Table 6.13 — Tighter centre crop of the same field photographs (exploratory).**

| side of the crop, share of the square | both right, all | apple, fruit right | banana, fruit right | orange, fruit right | pomegranate, fruit right |
|---|---:|---:|---:|---:|---:|
| 1 (as deployed) | 56.6 % | 84.7 % | 100.0 % | 71.7 % | 0.0 % |
| 0.75 | 66.6 % | 93.1 % | 97.4 % | 98.0 % | 1.4 % |
| 0.5 | 69.1 % | 95.1 % | 98.7 % | 100.0 % | 3.5 % |
| 0.3 | 68.6 % | 98.6 % | 96.1 % | 92.1 % | 20.1 % |

A tighter crop removes almost all fruit errors on apples and oranges but not on pomegranates. Their failure is therefore
not mainly one of scale. The best crop was read off the same photographs, so these numbers show a cause and are not an
estimate of what a cropped system would achieve.

**The heatmaps point at the fruit also when the answer is wrong.** On the 296 white-paper photographs the peak of the
fruit map lies on a cell that touches the fruit in 99 % of the cases, whether the fruit was named correctly or not, and
75 % of the map's total weight lies on such cells, which make up 11 % of the picture; for the quality map the figures are 93 % and
68 %. This is weaker evidence than it sounds. The fruit was always placed near the centre: the fixed centre cell alone
touches it in 96 % of the photographs, and the same peaks judged against the fruit positions of *other* photographs still
score 92 % and 89 %. What the measurement does show is that the errors do not come with maps that wander to the border
or the background. For the pomegranates in particular, the model looks at the right object and gives it the wrong name
(Figure 6.8).

![Figure 6.8 — Field photographs with the fruit and quality heatmaps of the predicted classes. For each fruit the white-paper photograph shown is the one with the median joint confidence among those with that fruit's most frequent answer; it was selected by this rule, not by eye.](figures/fig6_8_field_heatmaps.jpg)

The numbers of this section are generated by `report/field_before.py` and `report/field_analysis.py`.

### 6.8.3 Before and after fine-tuning on held-out fruits

Table 6.14 compares the deployed model with the same network after fine-tuning on the field-train fruits (recipe
"finetune_field", §4.8.3). Both are measured on the held-out fruits and on the FruitNet test split, where a drop would
mean that the network has forgotten its original task. `[FIELD RESULT PENDING: table and one paragraph — how much of
the gap closes, which classes still fail, whether FruitNet accuracy was kept.]`

**Table 6.14 — Before and after fine-tuning (INT8, ARM).** `[FIELD RESULT PENDING]`

| metric | field test, before | field test, after | FruitNet test, before | FruitNet test, after |
|---|---:|---:|---:|---:|
| photographs / fruits | n / n | n / n | 2,565 / – | 2,565 / – |
| fruit right | xx.x % | xx.x % | 99.96 % | xx.x % |
| quality right | xx.x % | xx.x % | 99.42 % | xx.x % |
| both right [95 % CI] | xx.x % | xx.x % | 99.38 % | xx.x % |
| bad fruit caught | xx.x % | xx.x % | 99.9 % | xx.x % |
| reported UNCERTAIN | xx.x % | xx.x % | 0.16 % | xx.x % |
| reported UNFAMILIAR (threshold re-fitted after) | xx.x % | xx.x % | 1.0 % (validation) | xx.x % |

`[FIELD RESULT PENDING: Figure 6.9, field_before_after.png from the notebook, per-class change.]`

### 6.8.4 First observations with the earlier camera

The first 18 labelled captures (one session, 19 October, NoIR camera after the colour correction) gave the first
indication of the domain gap: the operator accepted the model's answer for 9 and corrected it for 9, with a pale local
pomegranate repeatedly called "apple" at high confidence. These captures predate the UNFAMILIAR check and the
temperature floor and are not part of the field set. Removing the colour from them gave the right fruit for only two of
the eight pomegranate photographs (`report/results/field_recolour.md`), so a colour cast alone does not explain the
error. This agrees with §6.8.2, where the same confusion appears with another camera, another light and other
pomegranates.
