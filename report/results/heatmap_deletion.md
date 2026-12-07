# Heatmap deletion test — effnet_lite0_int8, FruitNet test split (2565 images), measured on Darwin arm64

The k most highlighted cells of the closed-form Grad-CAM map (7 × 7) of the predicted class are replaced by a blurred copy of the image; the same with k random cells (3 draws). Probabilities at T = 1.

| head | cells deleted | prob. drop, Grad-CAM cells | prob. drop, random cells | answer changed, Grad-CAM | answer changed, random |
|---|---|---|---|---|---|
| fruit | 5 of 49 (10%) | 0.103 | 0.004 | 7.0% | 0.3% |
| fruit | 10 of 49 (20%) | 0.230 | 0.021 | 16.8% | 0.9% |
| fruit | 20 of 49 (40%) | 0.332 | 0.097 | 27.0% | 4.3% |
| quality | 5 of 49 (10%) | 0.086 | 0.006 | 7.7% | 0.2% |
| quality | 10 of 49 (20%) | 0.149 | 0.023 | 14.7% | 1.1% |
| quality | 20 of 49 (40%) | 0.243 | 0.102 | 23.9% | 6.2% |
