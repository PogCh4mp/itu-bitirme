# Appendix A. Training configuration

All values are taken from `training/train_fruitqc.py`, the source of the notebook. Section 4.3 explains the choices.

**Table A.1 — Training recipes.**

| setting | ours (E1, E2) | paper (E3, E4) | finetune (after pruning) | finetune_field (field study) |
|---|---|---|---|---|
| initial weights | ImageNet | random | trained E1, pruned | trained E1 |
| epochs | 25 | 50 | 10 | 8 |
| early-stopping patience (epochs) | 8 | none | none | none |
| batch size | 64 | 32 | 64 | 64 |
| optimiser | AdamW | Adam | AdamW | AdamW |
| learning rate, backbone | 5 × 10⁻⁴ | 10⁻⁵ to 10⁻³ (whole network) | 2 × 10⁻⁴ | 10⁻⁴ |
| learning rate, heads | 3 × 10⁻³ | 10⁻⁵ to 10⁻³ (whole network) | 10⁻³ | 5 × 10⁻⁴ |
| schedule | cosine, 1 warm-up epoch | triangular cyclic, step 2,000 iterations | cosine, no warm-up | cosine, no warm-up |
| weight decay | 10⁻² | – | 10⁻² | 10⁻² |
| L2 penalty on the dense layer | – | 0.01 | – | – |
| label smoothing | 0.1 | 0 | 0.1 | 0.1 |
| loss weights (fruit, quality) | 1.0, 1.0 | 1.5, 1.0 | 1.0, 1.0 | 1.0, 1.0 |
| sampling exponent (class and group size) | 0.5 | 0 (uniform) | 0.5 | 0.5 |
| augmentation | ours | paper | ours | ours |

**Table A.2 — Augmentation.**

| operation | ours | paper |
|---|---|---|
| crop / zoom | random resized crop, scale 0.6–1.0, aspect 3:4–4:3 | zoom 0.7–1.3 |
| flips | horizontal and vertical | horizontal and vertical |
| rotation | ±20°, probability 0.3 | ±40° |
| shift | – | ±20 % in both directions |
| shear | – | 0.2 rad (11.3°) |
| brightness, contrast, saturation, hue | 0.3, 0.3, 0.2, 0.02 | brightness 0.3 only |
| per-channel shift | – | ±20 intensity levels |
| grayscale | probability 0.1 | – |
| Gaussian blur | 5 × 5, σ 0.1–1.5, probability 0.2 | – |

**Table A.3 — Export, quantization, pruning and evaluation.**

| step | setting |
|---|---|
| input | 224 × 224 × 3, unsigned 8-bit RGB; normalisation inside the graph |
| ONNX opset | 17 |
| INT8 format | static, QDQ, signed 8-bit activations and weights, weights per channel |
| INT8 calibration | 255 training images (17 per class), 99.99th percentile |
| pruning | structured, L2 magnitude, 30 % and 50 % of channels, one shot, widths rounded to multiples of 8 |
| checkpoint selection | validation: bad-fruit recall ≥ 0.95, then the mean of fruit and quality macro-F1 |
| confidence intervals | bootstrap over photo groups, 1,000 resamples |
| random seed | 42 |

In the field study the field-train photographs are repeated until they form about 15 % of the training images, one third
of the physical fruits of each type is held out for testing, and the bootstrap resamples physical fruits.
