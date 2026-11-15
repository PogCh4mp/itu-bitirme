# Abstract

`[DRAFT — helper session, 2026-11-15. about 260 words without the pending sentence; trim to the department's limit. Numbers: FruitNet held-out test split
measured on an ARM CPU; latency on the Raspberry Pi 5.]`

Sorting fruit by type and quality is still done by eye in small packing operations. This thesis builds a complete,
low-cost alternative: a Raspberry Pi 5 with a camera that names the fruit, grades its quality, and shows the evidence
for both decisions. One convolutional network with a shared EfficientNet-Lite0 backbone and two linear heads
classifies five fruits and three quality grades of the FruitNet dataset. Near-duplicate photographs (pre-augmented copies alone are 28 % of
the dataset) are grouped before splitting, so that the held-out test set is free of leakage; the usual random split is
shown to inflate accuracy by only about half a point. After post-training INT8 quantization the network is 3.8 MB,
runs in 6.9 ms per image on the Raspberry Pi 5 and gets fruit and quality both right on 99.4 % of the test images
(95 % interval 98.3–99.9), against 95.2 % for a faithful re-implementation of the FruitQ-GradeX baseline.
Quantization costs 0.08 points and gives a 2.9-fold speed-up, whereas structured pruning of 30 % and 50 % of the
channels costs 3.4 and 10.6 points; quantized accuracy measured on an x86 processor was wrong by up to 35 points,
so it must be measured on the target. Because the heads are linear on pooled features, Grad-CAM and Grad-CAM++
heatmaps for both decisions are computed in closed form from the network's outputs, without back-propagation,
on the quantized model in an inference-only runtime. An energy score rejects images that show no known fruit. The
system runs as a Streamlit dashboard that logs every capture for later fine-tuning.
`[FIELD RESULT PENDING: one sentence — accuracy on photographs from the device's own camera before and after
fine-tuning on field sessions.]`

**Keywords:** fruit quality grading; multi-task learning; edge AI; post-training quantization; structured pruning;
class activation mapping; Grad-CAM; out-of-distribution detection; Raspberry Pi.
