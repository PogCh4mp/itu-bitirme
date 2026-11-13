| model | precision | pruned | size (MB) | compute (G MACs) | both right [95 % range] | fruit F1 | quality F1 | bad fruit caught | good↔bad swaps | time here (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-Lite0 | fp32 | none | 13.5 | 0.39 | 99.5% [98.4%, 99.9%] | 1.000 | 0.995 | 99.9% | 0.53% | 6.0 |
| EfficientNet-Lite0 | int8 | none | 3.8 | 0.39 | 99.4% [98.3%, 99.9%] | 0.999 | 0.994 | 99.9% | 0.57% | 1.8 |
| MobileNetV3-Large | fp32 | none | 11.9 | 0.22 | 99.5% [98.6%, 99.9%] | 1.000 | 0.995 | 99.9% | 0.49% | 4.0 |
| MobileNetV3-Large | int8 | none | 3.5 | 0.22 | 98.9% [97.9%, 99.5%] | 0.998 | 0.989 | 98.9% | 0.94% | 2.7 |
| FruitQ-GradeX CNN | fp32 | none | 2.1 | 0.75 | 95.2% [93.7%, 96.5%] | 0.976 | 0.933 | 98.5% | 1.68% | 4.8 |
| FruitQ-GradeX CNN | int8 | none | 0.6 | 0.75 | 95.5% [94.1%, 96.7%] | 0.977 | 0.934 | 98.4% | 1.52% | 2.0 |
| EfficientNet-Lite0 pruned 30% | fp32 | 30 % | 6.5 | 0.18 | 96.1% [94.3%, 97.4%] | 0.981 | 0.944 | 98.9% | 1.11% | 3.8 |
| EfficientNet-Lite0 pruned 30% | int8 | 30 % | 2.0 | 0.18 | 96.1% [94.3%, 97.4%] | 0.980 | 0.948 | 98.4% | 1.27% | 1.3 |
| EfficientNet-Lite0 pruned 50% | fp32 | 50 % | 3.6 | 0.11 | 89.5% [87.1%, 91.7%] | 0.932 | 0.891 | 97.4% | 2.58% | 2.6 |
| EfficientNet-Lite0 pruned 50% | int8 | 50 % | 1.2 | 0.11 | 88.8% [86.4%, 91.2%] | 0.925 | 0.888 | 96.6% | 2.54% | 1.1 |
