| CPU (x86_64), batch 1 | runtime | prediction (ms) | prediction + both heatmaps (ms) | heatmap overhead (ms) | works with INT8 / accelerators |
|---|---|---|---|---|---|
| FruitQ-GradeX CNN (backprop Grad-CAM) | PyTorch (needs autograd) | 11.3900 | 13.2608 | 1.8708 | no: gradients need a training framework on the device |
| EfficientNet-Lite0 (closed-form Grad-CAM) | ONNX Runtime (inference only) | 4.0272 | 4.5636 | 0.5364 | yes: maps come from the features output |
