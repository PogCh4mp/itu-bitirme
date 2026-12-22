# Deployed EfficientNet-Lite0 INT8 on the field photos (before fine-tuning)

592 photos of 26 physical fruits, no mixed class; labels from field/labels.csv. 95 % ranges: bootstrap over physical fruits.

| subset | photos | fruits | fruit right | quality right | both right [95 %] | UNFAMILIAR | UNCERTAIN |
|---|---|---|---|---|---|---|---|
| **all** | 592 | 26 | 64.7 % | 80.1 % | 56.6 % [42.2, 70.4] | 72.0 % | 35.3 % |
| apple / good | 144 | 6 | 84.7 % | 65.3 % | 62.5 % [58.3, 66.7] | 79.2 % | 59.7 % |
| banana / bad | 8 | 1 | 100.0 % | 87.5 % | 87.5 % [87.5, 87.5] | 0.0 % | 12.5 % |
| banana / good | 144 | 6 | 100.0 % | 97.9 % | 97.9 % [96.5, 99.3] | 65.3 % | 8.3 % |
| orange / bad | 8 | 1 | 50.0 % | 37.5 % | 25.0 % [25.0, 25.0] | 100.0 % | 87.5 % |
| orange / good | 144 | 6 | 72.9 % | 91.0 % | 66.0 % [56.9, 73.6] | 95.1 % | 42.4 % |
| pomegranate / good | 144 | 6 | 0.0 % | 68.1 % | 0.0 % [0.0, 0.0] | 50.7 % | 29.2 % |
| cluttered | 296 | 26 | 64.2 % | 87.5 % | 58.4 % [44.1, 72.3] | 69.9 % | 31.8 % |
| white paper | 296 | 26 | 65.2 % | 72.6 % | 54.7 % [40.5, 68.6] | 74.0 % | 38.9 % |
| daylight | 208 | 26 | 65.9 % | 91.8 % | 63.5 % [48.1, 78.4] | 67.8 % | 29.8 % |
| warm fluorescent | 192 | 24 | 57.3 % | 69.8 % | 47.4 % [32.3, 63.5] | 78.1 % | 40.1 % |
| white light | 192 | 24 | 70.8 % | 77.6 % | 58.3 % [43.8, 73.4] | 70.3 % | 36.5 % |

| true | predicted | photos |
|---|---|---|
| banana/good | banana/good | 141 |
| pomegranate/good | apple/good | 96 |
| orange/good | orange/good | 95 |
| apple/good | apple/good | 90 |
| orange/good | apple/good | 26 |
| pomegranate/good | apple/bad | 23 |
| apple/good | apple/bad | 17 |
| apple/good | apple/mixed | 15 |
| apple/good | lime/bad | 12 |
| orange/good | lime/good | 10 |
| orange/good | orange/bad | 10 |
| pomegranate/good | lime/bad | 9 |
| banana/bad | banana/bad | 7 |
| pomegranate/good | apple/mixed | 6 |
| apple/good | banana/mixed | 5 |
| pomegranate/good | banana/mixed | 5 |
| apple/good | lime/good | 4 |
| orange/good | lime/bad | 3 |
| banana/good | banana/bad | 3 |
| orange/bad | orange/bad | 2 |
| orange/bad | orange/good | 2 |
| pomegranate/good | lime/mixed | 2 |
| orange/bad | apple/good | 2 |
| banana/bad | banana/mixed | 1 |
| orange/bad | lime/good | 1 |
| pomegranate/good | lime/good | 1 |
| pomegranate/good | orange/good | 1 |
| orange/bad | apple/bad | 1 |
| apple/good | orange/bad | 1 |
| pomegranate/good | orange/bad | 1 |

Exploratory: tighter centre crop of the same photos (the fruit fills more of the model's input).

| crop (share of the square's side) | both right | apple | banana | orange | pomegranate (fruit right) |
|---|---|---|---|---|---|
| 1 | 56.6 % | 84.7 % | 100.0 % | 71.7 % | 0.0 % |
| 0.75 | 66.6 % | 93.1 % | 97.4 % | 98.0 % | 1.4 % |
| 0.5 | 69.1 % | 95.1 % | 98.7 % | 100.0 % | 3.5 % |
| 0.3 | 68.6 % | 98.6 % | 96.1 % | 92.1 % | 20.1 % |
