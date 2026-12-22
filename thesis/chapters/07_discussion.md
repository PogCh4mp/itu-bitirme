# 7. Discussion

This chapter interprets the results of Chapter 6: what the accuracy on FruitNet does and does not show (§7.1), why
quantization and pruning behaved so differently (§7.2), what the closed-form heatmaps are good for and where they stop
(§7.3), how far the two "I don't know" mechanisms can be relied on (§7.4), and the limitations and threats to validity
of the study (§7.5–7.6).

## 7.1 What the FruitNet numbers mean

**Near-perfect accuracy is a property of the dataset as much as of the model.** The deployed network is right on
both labels for 99.4 % of the held-out test images, and two different pretrained backbones reach the same 99.5 % in
FP32 with overlapping intervals (Table 6.1). When two architectures tie at the ceiling, the benchmark has stopped
discriminating between them. Published FruitNet classifiers report similar figures (§2.7). The reason is visible in
Chapter 3: training, validation and test images come from the same photo sessions, phones and backgrounds, so even
a leak-free split asks the model to recognise fruit it has, in effect, already seen under the same conditions.

**The comparison with the baseline is fair, and its size should not be overstated.** The re-implemented
FruitQ-GradeX CNN reproduces the paper's fruit accuracy within a point (98.1 % here, 97.7 % reported), so the 4.3-point
gap in exact match between it and the pretrained networks is a property of the models. Two qualifications belong
next to that number. First, the gap is almost entirely in the quality head and largely in the *mixed* class, which
the original paper did not have; on the paper's own task, good against bad on the shared fruits, the baseline
reaches 97.1 % and EfficientNet-Lite0 99.7 % (both FP32, Table 6.1). Second, the advantage comes mainly from ImageNet pretraining, which is
a standard technique (§2.1), not from an architectural idea of this thesis.

**Leakage: measured, small, and not the real problem.** The random split used by the baseline puts a near-duplicate
of 75.1 % of the test images into the training set, yet it inflates accuracy by only about half a point (Table 6.2),
less than the width of the confidence intervals. The published results are therefore not overturned. The finding
that matters is the one behind it: on a dataset this homogeneous, memorising a near-twin and recognising a new
photograph from the same session are almost equally easy, which is exactly why neither split can predict behaviour
on another camera.

**Errors counted in photographs.** Ten of the sixteen test errors are one pomegranate photographed twice and
augmented eight times. Reporting 16 errors in 2,565 files and 7 in 921 photo groups are both correct; the second is
the more honest unit, and the group bootstrap intervals are computed on it.

**The field study is the real test, and the benchmark did not predict it.** On photographs from the device's own camera
the network that is right on both labels for 99.4 % of the FruitNet test images is right on 56.6 % (Table 6.12). Nothing
about the model changed between the two numbers, only the pictures. Ismail and Malik (2022) also saw accuracy fall when
they moved from test sets to live fruit on a Raspberry Pi, but by 2.5 and 4.8 points (§2.7); the two studies differ in
fruits, classes and protocol, so the sizes should not be compared directly. Two causes can be told apart here. The first
is composition: in the field photographs the fruit covers a few per cent of the picture, and a tighter crop of the same
photographs repairs most errors on apples and oranges (Table 6.13). That is a property of the installation and can be
corrected by moving the camera closer or by locating the fruit before classifying it. The second is appearance: the
local pomegranates are taken for apples at every crop but the tightest, and mostly there too. No change of framing
corrects this; the training data must contain such fruit, which is what the fine-tuning of §6.8.3 tests.
`[FIELD RESULT PENDING: accuracy after fine-tuning; how many field photographs were needed; whether FruitNet accuracy
was kept.]`

## 7.2 Quantization versus pruning

**Why INT8 was almost free.** Post-training quantization cost the deployed network 0.08 points and made it 2.9 times
faster and 3.5 times smaller. This is the outcome EfficientNet-Lite was designed for: the family drops the two
components that quantize badly (§2.2). MobileNetV3, which keeps them, lost 0.55 points and gained only 1.6 times in
speed, so that the network with the fewest operations was not the fastest on the device. This is an association
between architecture and quantization cost observed on two networks, not an ablation: no layer was swapped or
measured on its own, so the explanation through the two components is plausible but not shown here.

**Why pruning was expensive.** Removing 30 % of the channels halved the operations and cost 3.4 points of exact match;
50 % cost 10.6 points (INT8 variants, Table 6.6), with the quality head losing the most. Three
explanations are plausible and the experiments do not separate them: (a) a mobile backbone found by architecture
search has little redundancy left; (b) the pruning was one-shot with a 10-epoch fine-tune, whereas iterative
schedules and longer fine-tuning usually recover more; (c) magnitude importance was computed without regard to
either task, and the harder quality head suffered first. The conclusion that can be defended is narrow: *with this
recipe, on this backbone and dataset*, quantization dominates pruning. It is not a general statement about pruning.

**What the device needs.** With the camera delivering 30 frames per second and the full per-frame path taking
24.3 ms, the unpruned INT8 model is already faster than its input. The pruned models would matter on a weaker
processor or with several cameras; on the Raspberry Pi 5 they buy nothing that the application can use.

**Measure on the target.** INT8 accuracy measured on the training machine's x86 CPU differed from the same
measurement on ARM by up to 35 points (Table 6.7). The files use signed 8-bit activations and weights, the setting ONNX Runtime
recommends, and they were still wrong on an x86 CPU without VNNI instructions and correct on ARM. Had the selection been made on those numbers, the thesis would have concluded that quantization destroys
the baseline CNN and the pruned models. The general lesson is methodological: accuracy after quantization is a
property of the model *and* the kernel implementation, and belongs in the device benchmark, not in the training
notebook.

## 7.3 Closed-form class activation maps

**What it is.** For a head that is linear in the globally pooled feature map, Grad-CAM needs no gradient: the
channel weights are the rows of the head matrix. This is the class activation mapping of Zhou et al. (2016), which
Grad-CAM generalises (§2.5); the thesis does not claim a new attribution method. Its contribution is the use:
two maps, one per head, computed outside the network from an exported feature map, numerically equal to autograd
Grad-CAM and Grad-CAM++, on the INT8 model in an inference-only runtime.

**Where it applies.** Any classifier whose last operations are global average pooling and one linear layer per
output: the two backbones used here, and the common ImageNet architectures that end the same way. Multi-head networks
get one map per head for the price of one matrix product each.

**Where it does not.** (a) Heads with a hidden layer or a non-linearity after pooling, such as the baseline CNN, whose
maps had to be computed with autograd. (b) Maps from earlier, higher-resolution layers, which need real gradients.
(c) Pooling other than the average. (d) It inherits every limitation of CAM itself: a 7 × 7 map up-sampled to the
image is coarse, and a heatmap shows *where* evidence was found, not *what* the evidence was or whether it is the
right kind.

**What the maps did and did not establish.** The maps stay on the fruit for the proposed model and wander to
borders and grass for the baseline (Figure 6.6), and the quality map concentrates on visible defects. The images
shown are selected, but a deletion test over the whole test split (§6.6.4) supports the maps quantitatively: deleting
the cells a map ranks highest lowers the predicted probability 14 to 26 times as much as deleting random cells of the
same area, for both heads. *Where* that evidence lies relative to the fruit is unmeasured on FruitNet, for which no fruit masks
exist. On the white-paper field photographs, where a mask can be computed, the maps peak on the fruit also when the
answer is wrong (§6.8.2). Because the fruit was always near the centre of the picture, that test cannot separate looking
at the fruit from looking at the centre; photographs with the fruit placed off-centre would.
The maps do not rule out the two shortcuts found in the audit (§3.2.1); the grayscale shortcut was tested separately, by
removing the colour from the test images (§6.3.5).

**A plausible heatmap is not a correct answer.** The field photographs show the limit of these explanations plainly. For a
pomegranate called apple, both maps sit neatly on the fruit (Figure 6.8). An operator who reads the map as a sign of
trust would be misled: it shows that the network used the right part of the picture, not that it understood it.

**Cost, stated honestly.** The saving in computation is small, because one layer of back-propagation is cheap. The
gain is that no training framework is needed on the device, and that the method would carry over unchanged to an
accelerator that returns the feature map.

## 7.4 Knowing when not to answer

**Calibration.** The deployed probabilities are the raw, slightly under-confident ones, because the fitted
temperatures were below one and are floored at one in the engine (§6.3.4). Under-confidence is the safe direction
for a sorter, but it means the confidences shown to the operator are not calibrated in the strict sense: with T = 1
the deployed INT8 model has an expected calibration error of 0.080 for fruit and 0.061 for quality on the test split
(15 bins; mean confidence 0.92 and 0.93 against accuracies of 99.96 % and 99.42 %), in line with §6.3.4.

**UNCERTAIN.** The joint-confidence threshold turns some errors into requests for a second look: the single
fruit-type error in the test set falls below it. At the deployed threshold of 0.5, 4 of the 2,565 test images
(0.16 %) are reported UNCERTAIN; they include the only fruit-type error and 2 of the 16 images with any error, and
exact match on the answered images rises from 99.38 % to 99.45 % (`report/results/calibration_deployed.md`, measured
on the Mac's ARM CPU). The threshold therefore costs almost no coverage on FruitNet, but it also catches few of the
quality errors, which are made with high confidence. On the field photographs the threshold does more work but not
enough: 35.3 % of them fall below it, and of the rest 63.7 % are right.

**UNFAMILIAR.** The energy threshold flags 1 % of validation images by construction and all synthetic non-fruit
images, and on the device it turned an empty table from "apple" into UNFAMILIAR. Its limits should be stated as
clearly: solid colours, noise and gradients are easy negatives; nothing here shows that it rejects a tomato, a hand
or a different fruit. The 50 %-pruned models failed even the easy check. And an energy threshold fitted on FruitNet
may flag genuine fruit seen through a different camera. It does: 72.0 % of the field photographs, all of real trained
fruit, are reported UNFAMILIAR. Re-fitting the threshold on field data would lower that share, but would not by itself
make the check useful against wrong answers, because the flagged photographs are not the wrong ones (58.5 % right among
the flagged, 51.8 % among the others). The energy score asks whether a picture resembles *some* known fruit. A local
pomegranate that resembles an apple passes that test, and it is exactly the case in which the sorter errs with
confidence. `[FIELD RESULT PENDING: share flagged after fine-tuning and re-fitting.]`

**Both together.** On this camera the two checks withhold an answer on 73.5 % of the photographs and are right on
51.6 % of the answers that remain. A rejection rule tuned on benchmark data should not be relied on as a safety net under a
change of camera; it needs the same field validation as the classifier it protects.

## 7.5 Limitations

- **Five fruits, three grades, one dataset.** The classes are FruitNet's. "Quality" is the dataset annotators'
  visual judgement, not a grading standard; internal defects are invisible to a camera.
- **The mixed class.** It denotes a batch, not a property of a fruit, and its images differ from the others in
  background and composition (§3.1). A model can score well on it for the wrong reason, and INSPECT has a clear
  meaning only when several fruits are presented together.
- **One device, one camera, one view.** One camera module with a manually set focus (the first session used an
  earlier module without infrared filter), one viewpoint, one side of the fruit. A defect on the hidden side is not seen. Lighting is whatever the
  room provides.
- **One training run.** Each experiment was run once with one seed; differences smaller than the bootstrap intervals
  (for example between the two pretrained backbones) should not be read as rankings.
- **Latency is not throughput.** 6.9 ms per image is the model alone; a sorting line also needs fruit presentation,
  triggering and an actuator, none of which is part of this work.
- **No lime in the field set.** Lime was not available locally, so its field accuracy is not measured; the test-set
  result for lime (§6.3.2) is the only evidence for it.
- **Small field set.** The 592 field photographs show 26 physical fruits, six good ones per type and two bad ones, bought
  in one place at one time. The intervals over fruits are accordingly wide, and field accuracy on bad and *mixed* fruit
  cannot be reported yet. `[TODO: update after the remaining captures]`

## 7.6 Threats to validity

- **Label noise in FruitNet.** At least one group of test "errors" is a fruit whose label is arguable (§6.3.3). With
  16 errors in total, a handful of doubtful labels moves the headline number by tenths of a point.
- **Residual leakage.** Near-duplicates were grouped by file name and thumbnail correlation at 0.97; different
  photographs of the same fruit from another angle fall below that threshold and can sit on both sides of the split.
  The measured inflation is therefore a lower bound on what a truly independent test would show.
- **Model selection on validation data of the same sessions.** Checkpoints, temperatures and thresholds were chosen
  on a validation split drawn from the same sessions as the test split.
- **Self-labelled field photographs.** The shared photographs carry one label per fruit, although a fruit can change
  between its first and last photograph (§3.3.2). For the thesis' own captures, the operator who labels a photograph sees the model's answer first (the
  *Continue* button confirms it), which can bias labels towards the prediction. `[FIELD RESULT PENDING: how many
  labels were confirmations and how many corrections; consider relabelling a sample blind.]`
- **New fruits, same scene.** The field split holds out physical fruits, but the table, camera position and lights are
  shared by both sides, and each type is represented by only a few fruits. A good result after fine-tuning does not
  establish generalisation to another site. `[FIELD RESULT PENDING: number of test fruits.]`
- **Fine-tuning and forgetting.** `[FIELD RESULT PENDING: FruitNet test accuracy after fine-tuning.]`
- **Transcribed measurements.** The Raspberry Pi latency table was copied from the device's terminal output;
  `[TODO: replace by the machine-readable benchmark file]`.

## 7.7 Summary

On FruitNet the task is solved by a quantized 3.8 MB network at 6.9 ms per image on a Raspberry Pi 5, with explanations
that need no training framework. On the device's own camera the same network is right on little more than half of the
photographs, and neither its confidence nor its energy score marks the errors reliably. The lessons that carry over to other
projects are to split data by photo group and by physical object, to measure quantized models on the target processor,
and to treat benchmark accuracy as an upper bound on accuracy in use. `[FIELD RESULT PENDING: one sentence on how much
of the gap fine-tuning closes.]`
