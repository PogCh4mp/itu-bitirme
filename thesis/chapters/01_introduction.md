# 1. Introduction

## 1.1 Motivation

Sorting fruit by type and quality is one of the oldest tasks in post-harvest handling and still one of the most
labour-intensive. In small and medium packing operations it is done by eye: a worker looks at each fruit, decides
whether it is sound, bruised or rotten, and sends it to the right bin. The task is simple to describe and hard to do
well for eight hours, because attention fades, standards drift between workers and shifts, and a single missed
rotten fruit can spoil a crate in transport. Computer vision has replaced the eye in large industrial lines for two
decades, but those systems are built around dedicated cameras, lighting tunnels and industrial computers whose cost
is out of reach for a small producer or a cooperative.

Three developments make a different kind of system possible. Convolutional neural networks pretrained on large image
collections can be adapted to a new visual task with a few thousand labelled photographs. Single-board computers such
as the Raspberry Pi 5 now have enough CPU performance to run such a network many times per second, once the network
is small and quantized to 8-bit integers. And the methods of explainable AI, Grad-CAM in particular, can show *which
part of the picture* produced a decision, so that an operator can check the machine rather than trust it blindly.
Putting the three together, a classifier, a compressed edge deployment and per-decision explanations, on hardware
costing less than a hundred dollars, is the subject of this thesis.

## 1.2 Problem statement

Given one photograph of a fruit taken by a fixed camera above a work surface, the system must

1. recognise the **fruit type** among five classes: apple, banana, lime, orange and pomegranate;
2. grade its **quality** as good, mixed or bad, and translate the grade into a sorting action: ACCEPT, INSPECT
   (a batch that contains both good and bad fruit and must be separated by hand) or REJECT;
3. show **two heatmaps**, one for the fruit decision and one for the quality decision, that indicate the evidence
   the network used;
4. do all of this on the **CPU of a Raspberry Pi 5**, in real time relative to a camera, in a web dashboard that a
   worker can operate from the device's screen or from a phone;
5. and say **"I don't know"** in the two cases that matter in practice: when the picture does not show any of the five
   fruits, and when the network's confidence is too low to act on.

The scope is deliberately narrow in one respect and wide in another. It is narrow in that the five fruits and three
grades are those of the FruitNet dataset used for training, and the camera looks at one fruit (or one small batch)
at a time. It is wide in that the deliverable is a working system rather than a model: data preparation, training,
compression, explanation, deployment, a field-data pipeline and an evaluation on the real camera.

## 1.3 Baseline and gap

The starting point is FruitQ-GradeX (Dutta et al., 2025), a recent paper that trains a small custom CNN with two
output heads, fruit and quality, on a subset of FruitNet (apple, banana, guava and orange, good and bad only) and
demonstrates it in a Streamlit application with image upload and Grad-CAM visualisations. It reports 97.7 % fruit
accuracy and 99.2 % quality accuracy. Four limitations of that work define the gap this thesis addresses.

- **Evaluation protocol.** The paper splits the images at random into 80 % for training and 20 % for evaluation and
  reports its results on that 20 %, which it calls the test set but which was also the set used to choose the model;
  there is no third, untouched split. FruitNet contains thousands of pre-augmented copies and burst shots, so a random
  split places near-duplicates of most evaluation images in the training set (75.1 % of them in a random split of the
  images used in this thesis). How much this inflates the reported accuracy was not known.
- **No deployment.** The model runs in a Keras session on a PC; there is no measurement of latency, memory or
  accuracy after compression, and no camera. "Edge" appears in the paper's future work, not in its results.
- **Explanations need a training framework.** Grad-CAM (Selvaraju et al., 2017) is computed by back-propagation, which requires PyTorch or
  TensorFlow on the serving machine. Inference-only runtimes for edge devices, and 8-bit integer models in
  particular, do not provide gradients, so the explanation method does not survive the deployment it is meant to
  accompany.
- **No test on another camera.** All images, for training and for evaluation, come from the dataset's own phone
  photographs. Whether the model recognises a fruit under a different sensor, light and background was not asked.

## 1.4 Contributions

This thesis makes the following contributions. Each is supported by a measurement in Chapter 6.

1. **A leak-free evaluation protocol for FruitNet.** Near-duplicate photographs are grouped and the groups, not the
   files, are split into training, validation and a held-out test set. The inflation caused by the usual random split
   is measured instead of assumed: about half a point of accuracy, small but documented, which places the published
   results on a firmer footing rather than overturning them.
2. **A compact multi-task network for the device.** An ImageNet-pretrained EfficientNet-Lite0 with a shared backbone
   and two linear heads reaches 99.4 % exact-match accuracy (fruit and quality both right) on the held-out test set
   after INT8 quantization, in a 3.8 MB file, at 6.9 ms per image on the Raspberry Pi 5, against 95.2 % for a faithful
   re-implementation of the baseline CNN.
3. **Closed-form dual Grad-CAM and Grad-CAM++.** Because each head is linear in the globally pooled feature map, the
   Grad-CAM weights are the head's own weights, the special case in which Grad-CAM reduces to CAM (Zhou et al., 2016;
   Selvaraju et al., 2017); both heatmaps are obtained from the network's outputs by one small matrix product, without
   back-propagation. The explanations therefore run inside an inference-only runtime, on the
   INT8 model, and would run unchanged on a neural accelerator. The result is verified against autograd Grad-CAM.
4. **A compression study with device-side measurement.** Ten variants (two backbones and the baseline, each in FP32
   and INT8, and two structured-pruning ratios of the deployed backbone, again each in FP32 and INT8) are compared on accuracy, size, operations and latency on the Pi. On this
   task INT8 quantization is nearly free in accuracy and worth a threefold speed-up, while structured pruning costs
   3.4 points (30 % of channels) and 10.6 points (50 %) of exact-match accuracy; and INT8 accuracy measured on an x86 CPU without VNNI instructions is shown to be misleading by up to
   35 points, so that all INT8 results are measured on ARM.
5. **A deployed, explainable sorting station.** A Raspberry Pi 5 with a camera runs a Streamlit dashboard with a
   guided capture loop, live grading, both heatmaps, calibrated confidences with an UNCERTAIN action, and an
   energy-based UNFAMILIAR check that rejects pictures without a known fruit (an empty table, which the uncorrected
   model called "apple" with 93 % confidence). Every capture is logged with its conditions and backed up, so the
   station collects its own training data.
6. **A field study on the real camera.** Field photographs are split by physical fruit, the deployed model is
   measured on held-out fruits, fine-tuned on the others and measured again, with the FruitNet test set as a check
   against forgetting. Before fine-tuning the model that scores 99.4 % on FruitNet gets both labels right on 56.6 % of
   592 field photographs. `[FIELD RESULT PENDING: after fine-tuning; update the counts]`

## 1.5 Thesis structure

Chapter 2 reviews the background: efficient CNN architectures, multi-task learning, quantization and pruning,
Grad-CAM and its variants, out-of-distribution detection with energy scores, and prior work on fruit grading with
FruitNet. Chapter 3 describes the dataset, the audit that uncovered its near-duplicates and shortcut features, the
leak-free split, and the field-data protocol. Chapter 4 presents the method: network, training recipe, calibration
and decision rule, the closed-form heatmaps, compression, the unfamiliar-image check and the deployment. Chapter 5
specifies the experiments, metrics, hardware and procedure. Chapter 6 reports the results on FruitNet, the
compression ladder, the Raspberry Pi measurements, the explanations and the field study. Chapter 7 discusses what
the results mean and where they are limited, and Chapter 8 concludes with directions for further work.
