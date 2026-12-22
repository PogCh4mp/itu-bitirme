# Figures

What each file in this folder shows, where it comes from, and where it is (or could be) used. Written by the helper
session on 2026-11-15 at commit `1fe5cb5`; captions marked *current* are the ones in the chapters, captions marked
*proposed* are suggestions. Sizes are in pixels.

## Used in the chapters

| Figure | File | Size | Source | Caption |
|---|---|---|---|---|
| 3.1 (§3.1) | `fig3_1_class_examples.png` | 834 × 1174 | made by the mac session from the test split | *current:* One held-out test image per class (rows: fruits; columns: good, mixed, bad). |
| 6.1 (§6.3.2) | `confusion_effnet_lite0.png` | 1874 × 710 | notebook report section | *current:* Confusion matrices of the deployed model, fruit and quality. — The notebook draws this for the FP32 model (see review note D2). *proposed:* Confusion matrices of EfficientNet-Lite0 on the test split, fruit (left) and quality (right); FP32 model, the INT8 model differs by two images. |
| 6.2 (§6.3.3) | `fig6_2_mistakes.jpg` | 1000 × 936 | `report/results/mistakes.jpg` | *current:* The sixteen test errors with the model's answer and confidence. |
| 6.3 (§6.3.4) | `calibration_effnet_lite0.png` | 1608 × 509 | notebook report section | *current:* Reliability diagrams of the deployed model before and after temperature scaling. — Same FP32 remark as Figure 6.1; "after" is the unconstrained fit (T = 0.20 / 0.39) that is *not* deployed. *proposed:* Reliability diagrams of EfficientNet-Lite0 (FP32) on the test split, raw and after the unconstrained temperature fit; the deployed engine uses the raw probabilities (T floored at 1). |
| 6.4 (§6.4) | `compression.png` | 1692 × 656 | notebook export section, **x86 numbers** | *current:* Accuracy vs. latency of all ten variants, and the compression ladder of the deployed family. The latency axis is the training machine's and is indicative only; Table 6.6 has the Pi's. — **Both axes are the x86 measurements**: INT8 accuracies are the wrong ones of Table 6.7 (0.97, 0.61, 0.85, 0.685) and INT8 appears slower than FP32 (review note D1). Regenerate from ARM accuracy and Pi latency before using it as the compression figure. |
| 6.5 (§6.6.2) | `gradcam_gallery_effnet_lite0.png` | 1142 × 2866 | notebook explainability section | *current:* Dual heatmaps on test images: crop, fruit Grad-CAM, quality Grad-CAM, quality Grad-CAM++. — Very tall (aspect 1 : 2.5); it will fill a page. Consider cropping to 6–8 rows. |
| 6.6 (§6.6.2) | `gradcam_paper_vs_ours.png` | 872 × 1609 | notebook explainability section | *current:* Baseline CNN vs. proposed model on the same images. *proposed:* Grad-CAM maps of the baseline CNN (back-propagated) and of the proposed model (closed form) on the same test images. |
| 6.7 (§6.8.2) | `fig6_7_field_before.png` | 1785 × 612 | `report/field_analysis.py` | *current:* Deployed model on the 592 field photographs: predicted fruits and energy scores. Regenerate when new field photographs are imported. |
| 6.8 (§6.8.2) | `fig6_8_field_heatmaps.jpg` | 1122 × 1564 | `report/field_analysis.py` | *current:* One field photograph per fruit with both heatmaps, selected by rule. |

## In the folder, not used yet

| File | Size | What it shows | Suggested place and caption |
|---|---|---|---|
| `augmentation.png` | 1638 × 761 | Eight training images (top row, with their class), the same images after the "ours" augmentation (middle) and after the "paper" augmentation (bottom). The "paper" row shows the strong rotation, shear and colour shift with black corners; the "ours" row shows mild crops, flips and blur. | §4.3, after the two recipes. *proposed:* Figure 4.2 — Training augmentation: original images (top), recipe "ours" (middle), recipe "paper" (bottom). The outline listed it under §3.2. |
| `training_effnet_lite0.png` | 1276 × 469 | Left: training loss of E1 over 25 epochs (1.30 → 0.69; the floor is high because of label smoothing). Right: validation fruit macro-F1, quality macro-F1, exact match and bad recall per epoch, with the selected epoch 17 marked. | §6.1 or Appendix A. *proposed:* Figure 6.x — Training of EfficientNet-Lite0 (E1): training loss and validation metrics; the dashed line marks the selected checkpoint (epoch 17). |
| `training_paper_cnn.png` | 1259 × 469 | The same two panels for the baseline CNN (E3), 50 epochs. Not opened in this pass: caption written from the file name and from `bundle.json` (best epoch 43). | §6.1, next to the reproduction of the baseline. *proposed:* Figure 6.x — Training of the FruitQ-GradeX CNN (E3): training loss and validation metrics; selected checkpoint at epoch 43. |

## Still to be made (placeholders in the chapters)

| Figure | Where | What is needed |
|---|---|---|
| 3.2 | §3.3.2 | Photo of the capture setup (Pi 5, camera, work surface) and a screenshot of the guided-capture screen. Yaman. |
| 4.1 | §4.1 | Pipeline diagram: camera frame → centre crop → 224 × 224 → backbone → two heads → decision rule → two heatmaps → dashboard. Mac session. |
| Table 3.2, `field_before_after.png` | §3.3, §6.8 | From the field study, notebook section 12. |
| Dashboard screenshots | Appendix C | Guided capture, result screen, live mode, an UNFAMILIAR case. |

## Notes for the build

- `gradcam_gallery_effnet_lite0.png` (2.5 MB), `fig3_1_class_examples.png` (1.3 MB), `gradcam_paper_vs_ours.png`
  (1.2 MB) and `augmentation.png` (1.2 MB) dominate the document size; they are photographs stored as PNG. Saving them
  as JPEG at quality 90 would shrink the Word/PDF file considerably without visible loss.
- Figures 3.1, 6.1 and 6.4 are not mentioned in the running text (review note E).
