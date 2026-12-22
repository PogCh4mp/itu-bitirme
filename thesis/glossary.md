# List of abbreviations and terms

The section where a term is introduced is given in brackets.

## Abbreviations

| Abbreviation | Meaning |
|---|---|
| AdamW | Adam optimiser with decoupled weight decay [§4.3] |
| ARM | Processor architecture of the Raspberry Pi 5 and of Apple-silicon laptops; where all INT8 accuracies are measured [§4.6.1] |
| CAM | Class activation map(ping): a heatmap of the image regions that support a class score [§2.5] |
| CE | Cross-entropy, the classification loss of each head [§4.2.3] |
| CI | Confidence interval; here a 95 % percentile interval from a bootstrap over photo groups [§5.2] |
| CNN | Convolutional neural network [§2.1] |
| CPU | Central processing unit |
| CSI | Camera Serial Interface, the connector of the Raspberry Pi camera [§4.8.1] |
| ECE | Expected calibration error: average gap between confidence and accuracy over confidence bins [§5.2] |
| FP32 | 32-bit floating-point weights and activations; the uncompressed model [§2.4.1] |
| FPS | Frames per second |
| GAP | Global average pooling: the mean of each feature-map channel over all spatial positions [§4.2.1] |
| GMACs | 10⁹ multiply-accumulate operations (see MACs) |
| GPU | Graphics processing unit; used for training only |
| Grad-CAM | Gradient-weighted class activation mapping [§2.5] |
| Grad-CAM++ | Variant of Grad-CAM with position-dependent weights [§2.5] |
| INT8 | 8-bit integer weights and activations; the quantized model [§2.4.1] |
| ISP | Image signal processor of the camera pipeline [§4.8.1] |
| MACs | Multiply-accumulate operations for one 224 × 224 image; a hardware-independent measure of model cost [§2.2] |
| MTL | Multi-task learning [§2.3] |
| NoIR | Raspberry Pi camera module without infrared filter [§4.8.1] |
| NPU | Neural processing unit: a hardware accelerator for neural-network inference [§4.5.1] |
| ONNX | Open Neural Network Exchange, the file format of the exported models [§4.1] |
| OOD | Out-of-distribution: an input unlike the training data, here an image without a known fruit [§2.6] |
| PTQ | Post-training quantization: quantizing a trained model without retraining [§2.4.1] |
| QDQ | Quantize–dequantize: ONNX representation of a quantized model with QuantizeLinear / DequantizeLinear pairs [§2.4.1] |
| ReLU, ReLU6 | Rectified linear unit; ReLU6 is clipped at 6 [§2.2] |
| RGB | Red, green, blue colour channels |
| RSS | Resident set size: the memory a process holds in RAM [§5.3] |
| S8S8, U8S8 | Quantization type pairs: signed 8-bit activations and signed weights; unsigned activations and signed weights [§2.4.1] |
| SE | Squeeze-and-excitation: a channel re-weighting module [§2.2] |
| VNNI | Vector Neural Network Instructions: x86 CPU instructions for 8-bit integer dot products [§2.4.1] |
| XAI | Explainable artificial intelligence [§2.5] |

## Terms used with a specific meaning in this thesis

| Term | Meaning |
|---|---|
| Both right (exact match) | An image counts as correct only if fruit *and* quality are predicted correctly [§5.2] |
| Bad-fruit recall | Share of truly bad images predicted bad [§5.2] |
| Good↔bad swap rate | Share of good-or-bad images in which good was called bad or bad was called good [§5.2] |
| Photo group | A set of near-duplicate images (augmented copies, bursts) that is kept on one side of the split [§3.2] |
| Group split / random split | Splitting photo groups (leak-free) vs. splitting image files (the baseline's protocol) [§3.2.3] |
| Physical fruit | One individual fruit, fresh or later spoiled; the unit by which field photographs are split and resampled [§3.3.4] |
| Session | One day and place of field capture [§3.3.2] |
| Head | A linear layer on the pooled features that produces the logits of one task (fruit or quality) [§4.2.1] |
| Closed-form CAM | Grad-CAM / Grad-CAM++ computed from the head weights and the feature map, without back-propagation [§4.5.2] |
| Temperature | Scalar that divides the logits before the softmax; fitted per head for calibration [§4.4.1] |
| Joint confidence | Product of the fruit and quality probabilities of the predicted labels [§4.4.2] |
| Energy score | −log Σ exp(logit) over the fruit logits; high when no logit is large [§2.6, §4.7] |
| ACCEPT / INSPECT / REJECT | Sorting actions for quality good / mixed / bad [§4.4.2] |
| UNCERTAIN | Action when the joint confidence is below the threshold [§4.4.2] |
| UNFAMILIAR | Action when the energy score is above the variant's threshold: no known fruit in view [§4.7] |
| Variant | One exported model file: a network in FP32 or INT8, unpruned or pruned [§4.6.3] |
| Bundle | The folder deployed to the device: model files, head weights, thresholds and metadata [§4.8] |
