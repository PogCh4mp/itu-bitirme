# Calibration and UNCERTAIN threshold — effnet_lite0_int8, FruitNet test split (2565 images), measured on Darwin arm64

ECE with 15 equal-width bins. Fitted temperatures fruit 0.200, quality 0.390; the engine uses max(1, T). UNCERTAIN when p(fruit) x p(quality) < 0.5.

| setting | ECE fruit | ECE quality | ECE joint | coverage | UNCERTAIN | both right (answered) | both right (all) | errors caught by UNCERTAIN | fruit errors caught |
|---|---|---|---|---|---|---|---|---|---|
| T = 1 (raw) | 0.0803 | 0.0609 | 0.1353 | 99.8% | 4 | 99.45% | 99.38% | 2 of 16 | 1 of 1 |
| engine T = 1.00 / 1.00 | 0.0803 | 0.0609 | 0.1353 | 99.8% | 4 | 99.45% | 99.38% | 2 of 16 | 1 of 1 |
