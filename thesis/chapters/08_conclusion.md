# 8. Conclusion and Future Work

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
   highest matter 14 to 26 times more to the model than random cells; that they lie on the fruit was tested
   only on field photographs, where the fruit is always near the centre.
4. **Compression.** INT8 quantization cost 0.08 points for a 2.9-fold speed-up and a file 3.5 times smaller;
   structured pruning cost 3.4 points at 30 % and 10.6 points at 50 % with the recipe used. Quantized accuracy has to
   be measured on the target processor: on an x86 CPU the same files were wrong by up to 35 points.
5. **A deployed station.** The dashboard grades live, shows both heatmaps, answers UNCERTAIN below a confidence
   threshold and UNFAMILIAR when an energy score indicates that no known fruit is in view, and logs every capture
   with its conditions, so that the station collects the data needed to improve it.
6. **The field study.** On 592 photographs of 26 fruits from the device's own camera the deployed model gets both labels
   right 56.6 % of the time (95 % interval 42.2–70.4), against 99.4 % on FruitNet. Bananas are always recognised,
   pomegranates never. 72.0 % of these genuine fruits are flagged UNFAMILIAR, and the flag does not separate right
   answers from wrong ones. `[FIELD RESULT PENDING: accuracy on held-out fruits after fine-tuning; FruitNet accuracy
   after fine-tuning; update the counts.]`

## 8.3 What the work shows beyond its own numbers

- Accuracy on a benchmark whose test images come from the same sessions as its training images is an upper bound
  on accuracy in use, and here a loose one: the gap was 42.8 points.
- Confidence and energy thresholds inherit the domain they were fitted on. They did not protect the sorter where it needed
  protection most, on fruit that looks like another known fruit.
- For an already efficient backbone, quantization is the compression step to try first, and the processor it will
  run on is the only valid place to measure it.
- Explanations should be designed into the deployment. Choosing a head that is linear on pooled features made the
  heatmaps a by-product of inference.
- A system that records its own inputs, predictions and corrections turns deployment into data collection.

## 8.4 Future work

- **Field data at scale.** More sessions, sites and lighting conditions; a blind relabelling of a sample to measure
  label bias (§7.6); more local varieties of pomegranate, the class that failed completely (§6.8.2).
- **A "no fruit" class.** Training with an explicit background class, to complement the energy threshold, which has
  been tested only on easy negatives.
- **More fruits.** Guava is already in the FruitNet archive (2,429 images) and was left out only to match the brief.
- **Locating the fruit first.** In the field photographs the fruit covers a few per cent of the picture, and a tighter crop
  recovers most apple and orange errors (Table 6.13). A small detector, or a camera mounted closer, would remove this
  source of error before classification.
- **Heatmaps against fruit masks.** The deletion test (§6.6.4) shows the maps are faithful to the model. The pointing test of
  §6.8.2 should be repeated with fruit placed away from the centre of the picture, where it can separate looking at the
  fruit from looking at the centre.
- **Better pruning.** Iterative pruning with longer fine-tuning or task-aware importance, to test whether the
  result of §6.4 is a property of pruning or of the one-shot recipe.
- **Calibration.** Refit the temperatures with the search restricted to T ≥ 1 in the next training run and report the
  resulting calibration error.
- **Accelerators.** The closed-form maps need only the feature map and the head weights, so the same explanations
  should carry over to a neural accelerator, such as the one on the sensor of the AI Camera, which was not used here.
- **Learning from corrections.** Periodic fine-tuning on operator-corrected captures, with held-out sessions as a
  guard against forgetting.
- **Integration.** Triggering, fruit presentation on a conveyor and an actuator, which turn a per-image latency into
  a throughput.
