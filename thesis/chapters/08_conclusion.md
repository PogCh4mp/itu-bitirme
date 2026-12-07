# 8. Conclusion and Future Work

`[DRAFT SKELETON — helper session, 2026-11-15. Numbers are those of Chapter 6 (FruitNet test split on ARM, latency on
the Raspberry Pi 5). [FIELD RESULT PENDING] marks wait for §6.8.]`

## 8.1 Summary

This thesis set out to build a fruit sorting station that recognises five fruits, grades their quality, explains
both decisions and runs on the CPU of a Raspberry Pi 5. The result is a working system and a set of measurements
about it.

A single EfficientNet-Lite0 with two linear heads, fine-tuned from ImageNet weights and quantized to 8-bit integers
after training, predicts fruit and quality correctly for 99.4 % of the images in a held-out, leak-free FruitNet test
set. The model file is 3.8 MB and one prediction takes 6.9 ms on the Raspberry Pi 5; with both heatmaps drawn, the
full path takes 24.3 ms, faster than the camera delivers frames. A faithful re-implementation of the FruitQ-GradeX
baseline reaches 95.2 % on the same test set.

## 8.2 Answers to the questions raised in Chapter 1

1. **Evaluation protocol.** Near-duplicates were grouped and kept on one side of the split. A random split places a
   near-twin of 75.1 % of the test images in the training set but inflates accuracy by only about half a point: the
   published FruitNet results are not materially inflated, and the missing piece was a test on other conditions,
   not a cleaner split.
2. **A compact multi-task network.** Two pretrained mobile backbones tie at 99.5 % in FP32; the choice between them
   was decided by how they quantize and how fast they run on the device, not by accuracy.
3. **Explanations without gradients.** For linear heads on pooled features, Grad-CAM and Grad-CAM++ reduce to a
   closed form, the class activation mapping of Zhou et al. (2016), which was verified against autograd and computed
   per head on the INT8 model inside an inference-only runtime. A deletion test shows that the cells the maps rank
   highest matter 14 to 26 times more to the model than random cells; that they lie on the fruit is shown only
   qualitatively.
4. **Compression.** INT8 quantization cost 0.08 points for a 2.9-fold speed-up and a file 3.5 times smaller;
   structured pruning cost 3.4 points at 30 % and 10.6 points at 50 % with the recipe used. Quantized accuracy has to
   be measured on the target processor: on an x86 CPU the same files were wrong by up to 35 points.
5. **A deployed station.** The dashboard grades live, shows both heatmaps, answers UNCERTAIN below a confidence
   threshold and UNFAMILIAR when an energy score indicates that no known fruit is in view, and logs every capture
   with its conditions, so that the station collects the data needed to improve it.
6. **The field study.** `[FIELD RESULT PENDING: number of field photographs and sessions; accuracy of the deployed
   model on held-out sessions; accuracy after fine-tuning; FruitNet accuracy after fine-tuning; share of genuine
   fruit flagged UNFAMILIAR.]`

## 8.3 What the work shows beyond its own numbers

- Accuracy on a benchmark whose test images come from the same sessions as its training images is an upper bound
  on accuracy in use. `[FIELD RESULT PENDING: the size of the gap observed here.]`
- For an already efficient backbone, quantization is the compression step to try first, and the processor it will
  run on is the only valid place to measure it.
- Explanations should be designed into the deployment. Choosing a head that is linear on pooled features made the
  heatmaps a by-product of inference.
- A system that records its own inputs, predictions and corrections turns deployment into data collection.

## 8.4 Future work

- **Field data at scale.** More sessions, sites and lighting conditions; a blind relabelling of a sample to measure
  label bias (§7.6); `[FIELD RESULT PENDING: what the field study showed to be the weakest class or condition]`.
- **A "no fruit" class.** Training with an explicit background class, to complement the energy threshold, which has
  been tested only on easy negatives.
- **More fruits.** Guava is already in the FruitNet archive (2,429 images) and was left out only to match the brief.
- **Heatmaps against fruit masks.** The deletion test (§6.6.4) shows the maps are faithful to the model; an
  energy ratio or pointing test against fruit masks would show whether that evidence lies on the fruit.
- **Better pruning.** Iterative pruning with longer fine-tuning or task-aware importance, to test whether the
  result of §6.4 is a property of pruning or of the one-shot recipe.
- **Calibration.** Refit the temperatures with the search restricted to T ≥ 1 in the next training run and report the
  resulting calibration error.
- **Accelerators.** The closed-form maps need only the feature map and the head weights, so the same explanations
  should carry over to a neural accelerator for the Raspberry Pi `[TODO: name the device only if it is cited or
  tested]`.
- **Learning from corrections.** Periodic fine-tuning on operator-corrected captures, with held-out sessions as a
  guard against forgetting.
- **Integration.** Triggering, fruit presentation on a conveyor and an actuator, which turn a per-image latency into
  a throughput.
