# Appendix B. Detailed classification results

FruitNet test split, 2,565 images. Rows of the confusion matrices are the true classes, columns the predicted ones.

**Table B.1 — Deployed model (EfficientNet-Lite0 INT8, ARM): fruit.**

| true \ predicted | apple | banana | lime | orange | pomegranate |
|---|---:|---:|---:|---:|---:|
| apple | 344 | 0 | 0 | 0 | 0 |
| banana | 0 | 382 | 0 | 0 | 0 |
| lime | 0 | 0 | 299 | 1 | 0 |
| orange | 0 | 0 | 0 | 407 | 0 |
| pomegranate | 0 | 0 | 0 | 0 | 1,132 |

**Table B.2 — Deployed model (EfficientNet-Lite0 INT8, ARM): quality.**

| true \ predicted | good | mixed | bad |
|---|---:|---:|---:|
| good | 1,542 | 0 | 13 |
| mixed | 1 | 124 | 0 |
| bad | 1 | 0 | 884 |

**Table B.3 — The fifteen fruit × quality classes, FP32 models of experiments E1 and E2 (PyTorch).**

| class | images | EfficientNet-Lite0: precision | recall | F1 | MobileNetV3-Large: precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| apple, good | 181 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| apple, mixed | 13 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| apple, bad | 150 | 1.000 | 1.000 | 1.000 | 0.993 | 1.000 | 0.997 |
| banana, good | 191 | 0.995 | 1.000 | 0.997 | 0.995 | 1.000 | 0.997 |
| banana, mixed | 36 | 1.000 | 0.972 | 0.986 | 1.000 | 0.972 | 0.986 |
| banana, bad | 155 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lime, good | 76 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lime, mixed | 44 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| lime, bad | 180 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| orange, good | 177 | 0.994 | 0.989 | 0.992 | 0.994 | 0.983 | 0.989 |
| orange, mixed | 21 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| orange, bad | 209 | 0.990 | 0.995 | 0.993 | 0.986 | 0.995 | 0.990 |
| pomegranate, good | 930 | 1.000 | 0.989 | 0.995 | 1.000 | 0.991 | 0.996 |
| pomegranate, mixed | 11 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| pomegranate, bad | 191 | 0.950 | 1.000 | 0.974 | 0.965 | 1.000 | 0.982 |

The *mixed* classes hold 11 to 44 images each, so one image moves their recall by two to nine points.
