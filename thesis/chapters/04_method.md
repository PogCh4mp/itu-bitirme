# 4. Method

This chapter describes the system end to end: the multi-task network and how it is trained (§4.1–4.3), how its
outputs are turned into calibrated probabilities and a sorting decision (§4.4), the closed-form Grad-CAM and
Grad-CAM++ that give one heatmap per decision without back-propagation (§4.5), the compression of the network for a
CPU-only device (§4.6), the energy-based check that rejects images that show no known fruit (§4.7), and the
deployment on a Raspberry Pi 5 with its field-data pipeline (§4.8). Design choices are stated together with the
reason for each; the measurements that justify them are reported in Chapter 6.

## 4.1 System overview

Figure 4.1 shows the pipeline. A frame from the Raspberry Pi camera (640 × 480 pixels, RGB) is cropped to its centred
square and resized to 224 × 224. The crop is fed, as an 8-bit RGB tensor, to a single convolutional network with a
shared backbone and two linear heads. The fruit head produces five logits (apple, banana, lime, orange, pomegranate),
the quality head three (good, mixed, bad). Each head's logits are turned into probabilities with a head-specific
temperature. The decision rule combines the two probabilities into a joint confidence and maps the quality class to a
sorting action: ACCEPT (good), INSPECT (mixed batch), REJECT (bad), or UNCERTAIN when the joint confidence is too low.
Before any of this, an energy score computed from the fruit logits can declare the picture UNFAMILIAR, meaning that it
does not look like any fruit the network knows. Finally, the network's last feature map and the two head matrices give
two class-discriminative heatmaps, one for the predicted fruit and one for the predicted quality, which are overlaid
on the crop and shown next to the decision in the dashboard.

![Figure 4.1 — Processing pipeline from camera frame to decision and heatmaps. Solid arrows: the prediction path; dashed: the energy check; dotted: the head weights reused by the closed-form heatmaps.](figures/fig4_1_pipeline.png)

Two properties of this pipeline matter for the rest of the chapter. First, everything after the camera runs inside
one ONNX Runtime session on the CPU: image normalisation is part of the exported graph, the heatmaps are computed from
the graph's outputs, and no training framework is installed on the device. Second, every component is shared between
the two tasks except the two 1-layer heads, so classifying fruit and quality costs the same as classifying one of them.

## 4.2 Multi-task network

### 4.2.1 Architecture

The network consists of an ImageNet-pretrained backbone, global average pooling, dropout and two linear heads:

$$
A = f_\theta(x) \in \mathbb{R}^{K \times h \times w}, \qquad
\bar{a}_k = \frac{1}{hw}\sum_{i,j} A_{k,i,j}, \qquad
z^{f} = W^{f}\bar{a} + b^{f}, \qquad z^{q} = W^{q}\bar{a} + b^{q},
$$

where $f_\theta$ is the backbone up to and including its last convolutional stage, $A$ is the last feature map
($K$ channels on an $h \times w$ grid, 7 × 7 for a 224-pixel input), $W^{f} \in \mathbb{R}^{5 \times K}$ and
$W^{q} \in \mathbb{R}^{3 \times K}$ are the head matrices, and $z^{f}$, $z^{q}$ are the fruit and quality logits.
Dropout (p = 0.3) is applied to the pooled vector during training only. The heads see the same pooled vector; there
is no task-specific branch inside the backbone. This is the simplest form of hard parameter sharing and it is also
what makes the closed-form heatmaps of §4.5 possible: each logit is a linear function of the spatially averaged
feature map.

Two backbones were trained and compared, both taken from the `timm` library with ImageNet weights:

- **EfficientNet-Lite0** (K = 1280 channels after the final 1 × 1 convolution, 3.4 M parameters, 0.39 GMACs at 224 × 224). The "Lite" family removes the
  squeeze-and-excitation blocks and replaces swish by ReLU6, precisely so that the network quantizes well and runs fast
  on mobile CPUs without special kernels.
- **MobileNetV3-Large** (K = 960, 4.2 M parameters, 0.22 GMACs). It has fewer multiply-accumulates but uses hard-swish
  and squeeze-and-excitation, which, as Chapter 6 shows, cost accuracy under INT8 quantization and speed on the Pi's
  ARM cores.

As the baseline, the FruitQ-GradeX CNN of Dutta et al. was re-implemented from the paper's description: four blocks
of 3 × 3 convolution (32, 64, 128, 256 channels) with batch normalisation, ReLU and 2 × 2 max-pooling, a 512-unit
dense layer with dropout 0.5 and L2 regularisation 0.01, and the same two heads. Keras defaults (Glorot-uniform
weights, zero biases) were reproduced so that the comparison is as faithful as possible. This network is trained
from scratch, as in the paper.

### 4.2.2 Input convention

The exported model takes an unsigned 8-bit RGB image of shape [N, 224, 224, 3]; subtraction of the ImageNet mean and
division by the standard deviation happen inside the graph. The device therefore never handles floating-point
pixels, and the exact same pre-processing (centre square crop, bilinear resize to 224 × 224) is used for training
images, test images and camera frames. The crop is the square the operator sees in the dashboard preview, so what the
model sees and what the person sees are identical.

### 4.2.3 Loss

Both heads are trained jointly with a weighted sum of cross-entropies,

$$
\mathcal{L} = w_f\,\mathrm{CE}(z^{f}, y^{f}) + w_q\,\mathrm{CE}(z^{q}, y^{q}),
$$

with label smoothing 0.1 in both terms and $w_f = w_q = 1$. The paper used $w_f = 1.5$, $w_q = 1$; with a pretrained
backbone the fruit task is learned almost immediately, so no extra weight is needed, and equal weights keep the
quality head, the harder of the two, from being under-trained.

## 4.3 Training recipe

Two recipes were used. The recipe "ours" trains the pretrained backbones; the recipe "paper" reproduces the baseline.

**Recipe "ours."** AdamW (Loshchilov & Hutter, 2019) with a learning rate of 5 × 10⁻⁴ for the backbone and 3 × 10⁻³ for the heads, weight decay
10⁻², batch size 64, 25 epochs, one epoch of linear warm-up followed by a cosine decay to zero, mixed precision on
the GPU. Early stopping with a patience of 8 epochs. Training images are drawn with a weighted sampler whose weight
for image $i$ is

$$
w_i \propto \big(n_{\text{class}(i)}\big)^{-1/2}\,\big(n_{\text{group}(i)}\big)^{-1/2},
$$

where $n_{\text{class}}$ is the size of the image's 15-way class and $n_{\text{group}}$ the size of its
near-duplicate group (§3.2). The first factor balances the classes (pomegranate/good alone is a third of the data),
the second stops a burst of twenty near-identical photos from counting twenty times. The square root is a compromise
between full balancing and the natural distribution.

Augmentation for "ours" (Figure 4.2): random resized crop (scale 0.6–1.0, aspect 3:4–4:3), horizontal and vertical flips, rotation
of up to 20° with probability 0.3, colour jitter (brightness 0.3, contrast 0.3, saturation 0.2, hue 0.02), random
grayscale with probability 0.1, and Gaussian blur with probability 0.2. Random grayscale is there for a specific
reason found in the data audit: every grayscale photo in FruitNet is a good pomegranate, so without this augmentation
"grayscale" would be a shortcut feature for that class.

![Figure 4.2 — Augmentation: eight training images as stored (top), under recipe "ours" (middle) and under the paper's recipe (bottom).](figures/fig4_2_augmentation.png)

**Recipe "paper."** Adam with a triangular cyclic learning rate (Smith, 2017) between 10⁻⁵ and 10⁻³ (step size 2000 iterations),
batch size 32, 50 epochs, no early stopping, loss weights (1.5, 1.0), and the paper's Keras-style augmentation:
rotation ±40°, shifts of 20 %, shear 0.2 rad, zoom 0.7–1.3, flips, brightness 0.7–1.3 and a per-channel shift of
±20 intensity levels.

**Model selection.** After every epoch the model is evaluated on the validation split. The checkpoint kept is the one
with the best value of the pair (bad-fruit recall ≥ 0.95, mean of fruit and quality macro-F1), compared
lexicographically: a checkpoint that lets more than 5 % of bad fruit through is never preferred, however good its
other numbers. This encodes the asymmetry of the application, where shipping a rotten fruit costs more than
re-inspecting a good one. The test split is touched exactly once per model, after selection.

**Pruned and fine-tuned models.** The recipe "finetune" (AdamW, learning rates 2 × 10⁻⁴ / 10⁻³, 10 epochs, cosine,
no warm-up) is used to recover accuracy after structured pruning (§4.6.2). A gentler variant, "finetune_field"
(10⁻⁴ / 5 × 10⁻⁴, 8 epochs), is used to adapt the deployed network to photos from the Raspberry Pi camera (§4.8.3).

## 4.4 Calibration and decision rule

### 4.4.1 Temperature scaling

A sorting system acts on the network's confidence, so the confidence must mean something. Each head gets one scalar
temperature $T$ fitted on the validation split by minimising the negative log-likelihood of
$\mathrm{softmax}(z / T)$ (Guo et al., 2017). The search is restricted to $T \ge 1$. This restriction is a lesson from
the first training run: the fruit head was correct on every validation image, so the unconstrained search drove
$T$ down to its lower bound of 0.2 and sharpened every output; on the device an empty table was then called
"apple" with 93 % confidence and a bar chart "banana / good" with 99 %. Calibration is only allowed to soften
probabilities, never to sharpen them. With $T \ge 1$ a correct validation answer still has a joint confidence of at
least 0.83, so the thresholds below remain usable.

### 4.4.2 Joint confidence and actions

Let $p^{f}$ and $p^{q}$ be the calibrated probability vectors. The predicted labels are their arg-maxima and the
joint confidence is

$$
c = \max_k p^{f}_k \cdot \max_l p^{q}_l ,
$$

the probability that both answers are right if the heads were independent. A threshold $\tau$ is chosen on the
validation split as the smallest value for which the accuracy of the answers with $c \ge \tau$ reaches 99 %, floored
at 0.5. The decision rule is then:

| condition | action | meaning for the operator |
|---|---|---|
| energy above the variant's limit (§4.7) | UNFAMILIAR | no known fruit in the square; check the scene |
| $c < \tau$ | UNCERTAIN | re-position or re-light the fruit, or inspect by hand |
| quality = good | ACCEPT | pass |
| quality = mixed | INSPECT | a batch containing both good and bad fruit; separate by hand |
| quality = bad | REJECT | remove |

The order matters: an image that does not show a fruit must not become a confident REJECT, so UNFAMILIAR is tested
first, then UNCERTAIN, then the quality class. The threshold $\tau$ is exposed as a slider in the dashboard so that an
operator can trade coverage for accuracy; the default is the calibrated value.

## 4.5 Closed-form dual Grad-CAM

### 4.5.1 Why not ordinary Grad-CAM

Grad-CAM (Selvaraju et al., 2017) explains a class score $z_c$ by weighting the channels of a feature map $A$ with
the spatially averaged gradient of the score with respect to that map,

$$
\alpha_{k}^{c} = \frac{1}{hw}\sum_{i,j} \frac{\partial z_c}{\partial A_{k,i,j}}, \qquad
\mathrm{CAM}^{c} = \mathrm{ReLU}\Big(\sum_k \alpha_{k}^{c} A_k\Big).
$$

Computing $\partial z_c / \partial A$ needs automatic differentiation, which is a facility of training frameworks
(PyTorch, TensorFlow). Inference engines for edge devices, ONNX Runtime, TensorFlow Lite, the vendor runtimes of
neural accelerators, do not expose gradients, and a graph of integer operations is not differentiable in the usual
sense. The baseline system therefore computes its heatmaps in the training framework on the serving machine. On a
Raspberry Pi that means a large extra dependency, a slower runtime, and no path to an accelerator.

### 4.5.2 The closed form

In the network of §4.2 the heads are linear in the *average* of the feature map, so the gradient is available
without differentiation. For the fruit head,

$$
z^{f}_c = \sum_k W^{f}_{ck}\,\frac{1}{hw}\sum_{i,j} A_{k,i,j} + b^{f}_c
\quad\Longrightarrow\quad
\frac{\partial z^{f}_c}{\partial A_{k,i,j}} = \frac{W^{f}_{ck}}{hw}
\quad\text{for every } (i,j).
$$

The gradient is the same at every spatial position, so the Grad-CAM weight is simply $\alpha^{c}_k = W^{f}_{ck}/hw$
and

$$
\mathrm{CAM}^{f}_{c} = \mathrm{ReLU}\Big(\sum_k W^{f}_{ck}\,A_k\Big)
$$

up to the positive constant $1/hw$, which disappears when the map is normalised for display. This is the class
activation map of Zhou et al. (2016) passed through a ReLU; the Grad-CAM paper itself notes that Grad-CAM reduces to
CAM for architectures that end in global average pooling and one linear layer (Selvaraju et al., 2017). The
observation is not new. What is used here is its consequence for deployment: the two maps need only the head weights
and the feature map, so they can be computed per head, from the exported INT8 graph, in any inference runtime. The quality heatmap is
the same expression with $W^{q}$. Dropout is inactive at inference, and the ReLU6 / hard-swish non-linearities of the
backbone are irrelevant because the derivative is taken with respect to $A$, which is *after* the last non-linearity.

Grad-CAM++ (Chattopadhay et al., 2018) weights the gradient at each position by a coefficient built from higher-order
derivatives of the exponentiated score. With $g_k = W_{ck}/hw$ constant over positions and $S_k = \sum_{i,j} A_{k,i,j}$
the per-channel sum, the standard expressions reduce to

$$
a^{c}_{k} = \frac{g_k^{2}}{2 g_k^{2} + S_k\, g_k^{3}}, \qquad
\alpha^{c}_{k} = hw \cdot a^{c}_{k}\cdot \mathrm{ReLU}(g_k),
$$

again a function of the head matrix and the feature map only. These are the Grad-CAM++ expressions for an exponential
output, $Y_c = \exp(z_c)$, the case in which the higher derivatives are powers of the first (§2.5); a small constant
(10⁻⁷) is added to the denominator in the implementation so that a channel with $g_k = 0$ contributes zero instead of
an undefined value. Both maps are therefore produced by one small matrix
product per head, from two quantities the inference engine already provides: the `features` output of the graph and
the head weights, which are stored next to the model as a small NumPy file (`*_heads.npz`).

### 4.5.3 Verification and cost

During training the closed-form map is checked against the autograd implementation on validation images; the two
agree to single-precision rounding (relative error at most 10⁻⁴ of the map's peak, checked for every class, head and method). Three figures for the
cost of the heatmaps appear in this thesis and measure different things. Computing both maps adds 4.4 ms to the 6.9 ms
prediction on the Raspberry Pi 5 (11.3 ms per frame in the live loop). Drawing them, that is, up-sampling the 7 × 7
maps to display size, colour-mapping and blending two overlays, brings the full per-frame path to 24.3 ms (Table 6.8).
On the x86 training machine the maps alone add 0.5 ms (Table 6.9).

The advantage to claim is neither novelty of the formula nor computation. Back-propagating through one linear layer is cheap in any framework. The
advantage is *runtime independence*: the same ONNX file, INT8-quantized, running in an inference-only engine or on an
NPU, yields its own explanations. The price is a constraint on the architecture, linear heads directly on pooled
features, which the two backbones used here satisfy and which many practical classifiers satisfy as well. The paper's
CNN does not: its heads sit behind a 512-unit dense layer with a ReLU, so for the baseline the heatmaps are computed
with autograd in PyTorch, exactly as in the original work.

### 4.5.4 Two maps, two questions

Because the two heads share $A$ but have different weight matrices, the two maps answer different questions about the
same pixels. The fruit map weights channels that separate fruits (shape, colour, texture of the skin); the quality map
weights channels that separate good from bad (dark spots, wrinkles, mould). On a bruised banana the fruit map covers
the whole fruit, the quality map concentrates on the bruise (Figure 6.5). Showing both lets the operator see not only
*where* the network looked but *for which decision*.

## 4.6 Compression for a CPU-only device

### 4.6.1 Post-training INT8 quantization

The FP32 ONNX model is quantized statically with ONNX Runtime's quantization tool: weights per channel, activations
per tensor, both as signed 8-bit integers in the QDQ (quantize–dequantize) format, with calibration on 256 training
images (17 per class, 255 in all, the integer division of the 256 planned) and the activation ranges taken at the 99.99th percentile of the calibration statistics rather
than the min–max. Three details were decided by measurement:

- **Signed activations (S8S8).** This is ONNX Runtime's recommended QDQ setting; the exported files were checked to
  carry INT8 zero-points for both activations and weights. It does *not* protect against the second point.
- **Measure where the model runs.** On the x86 CPUs without the VNNI instruction set that Google Colab provides, the
  integer kernels saturate and the accuracy of the very same INT8 files collapses (the baseline CNN fell to 61 %,
  Table 6.7); on an ARM CPU, Apple silicon or the Pi, the same file gives 95 %. Every INT8 accuracy in this thesis is
  therefore measured on an ARM CPU (the Mac for the full test set, the Pi for latency), never on Colab, and the
  notebook prints a warning to that effect when it detects an x86 host.
- **Percentile calibration, not MinMax.** For MobileNetV3 it reduced the INT8 accuracy loss on ARM from 2.6 to 0.6
  points; for EfficientNet-Lite0 and the baseline the two were equivalent.

### 4.6.2 Structured channel pruning

Pruning was applied to the deployed backbone with Torch-Pruning (Fang et al., 2023): whole output channels are removed
from every convolution according to the L2 norm of the channel's weights, with the dependency graph keeping
connected layers consistent, channel counts rounded to multiples of 8, and the two heads excluded so that their outputs,
and the closed-form heatmaps, are unchanged. Two ratios were tested, 30 % and 50 % of channels per layer, each in
one shot followed by a 10-epoch fine-tune (recipe "finetune"). Structured pruning was chosen over unstructured
(weight-level) pruning because dense CPU kernels do not skip zeros: only physically smaller layers reduce
multiply-accumulates, memory and latency on the Pi.

### 4.6.3 Choosing the variant for the device

Ten variants result (two backbones + baseline, each FP32 and INT8; two pruned ratios, each FP32 and INT8). The rule for
the device is: among the variants of the deployed family whose accuracy is within one point of the FP32 model on all
three headline metrics (exact match, fruit macro-F1, quality macro-F1), take the one with the fewest MACs, preferring
INT8 at equal MACs. Latency measured on the training machine is deliberately *not* used, because INT8 can be slower
than FP32 on an x86 laptop and three times faster on ARM; the Pi's own benchmark is the ground truth.

## 4.7 Unfamiliar-image check

A classifier trained on five fruits answers "one of the five" for every input, including an empty table or a wall. The
softmax confidence does not reliably reveal this (Hendrycks & Gimpel, 2017; W. Liu et al., 2020), and temperature
scaling, which is fitted on in-distribution images only, is not designed to. The system therefore uses the
energy score of W. Liu et al. (2020) on the fruit logits,

$$
E(x) = -\log \sum_{k=1}^{5} \exp\big(z^{f}_k(x)\big),
$$

which is low (very negative) when some logit is large, as for a recognised fruit, and higher when all logits are
small. For each model variant a threshold is set at the 99th percentile of $E$ over the validation split, so that
about 1 % of genuine fruit photos are flagged, and the setting is sanity-checked on synthetic images (solid colours,
noise, gradients), which must be flagged almost always. The check passed for every variant except the 50 %-pruned
models, whose logits are too small overall to separate the two cases; their thresholds are stored but not used. The
thresholds live in a small JSON file next to the model, and the score of every capture is logged so that the limit can
be re-judged on field data, where genuine fruit does score higher than on FruitNet (§6.8.2).

## 4.8 Edge deployment

### 4.8.1 Hardware and software

The target is a Raspberry Pi 5 (4 × Cortex-A76 at 2.4 GHz) with a Raspberry Pi camera on the CSI connector,
running Raspberry Pi OS (Debian 13, aarch64) and Python 3.13. Inference uses ONNX Runtime's CPU execution provider
with three intra-op threads, leaving one core for the camera thread and the web interface. The whole application
depends on ONNX Runtime, NumPy, Pillow, Picamera2 and Streamlit; no deep-learning framework is installed. It runs as
a `systemd` service that starts at boot and serves the dashboard on port 8501 to any browser on the network, including a
phone.

Two camera lessons are worth recording. The module used for the first field session reports itself as an IMX219
(Camera Module 2 class) but has no infrared filter (a "NoIR" unit): with the standard tuning file every picture is magenta and white
paper looks pink, which shifts the network's answers. Loading the NoIR tuning file restores neutral colours. Second,
the camera's 640 × 480 sensor mode is a centre crop of the sensor, so the preview looked zoomed in; the application
selects the smallest sensor mode that keeps the full field of view (1640 × 1232) and lets the image signal processor
scale it down. From 7 December the module is the Raspberry Pi AI Camera (Sony IMX500), which has an infrared
filter and therefore uses the standard tuning; the application again selects a full-field mode (2028 × 1520) and
scales it to 640 × 480. Its focus is set by hand, so the dashboard shows a live sharpness value (variance of the
Laplacian in the centre square) to find the sharpest ring position, and the white balance can be fixed once with a
sheet of white paper (the photographs of §6.8 were taken with automatic white balance). The camera's on-sensor neural accelerator is not used.

### 4.8.2 The dashboard

The Streamlit dashboard has four input modes. *Guided capture*, the default and the mode used for the field study,
walks the operator through a loop: a live preview of the square the model will see, a Capture button, a result screen
(action, fruit and quality with confidences, the crop and both heatmaps, the probability bars) and three answers:
*Continue* (the prediction was right), *Redo* (bad photo, not labelled) and *Wrong*, which opens a form for the true
fruit and quality. *Live camera* grades every frame continuously with temporal smoothing. *Upload images* and
*Browser snapshot* take still pictures from a file or from the phone's own camera. The sidebar holds the capture
conditions (session, light, background), the camera source, the model variant and the explanation settings
(Grad-CAM or Grad-CAM++, overlay opacity, uncertainty threshold, unfamiliar check), and a language switch
(English / Turkish). A colour section fixes the white balance from a sheet of white paper held in the centre square:
the red and blue gains that make it neutral are computed from linearised channel means, because the camera applies
them to linear sensor data before gamma encoding, and are sent to the image signal processor with automatic white
balance switched off; an exposure-compensation slider counters the brightening that a black background causes
`[TODO: confirm on the Pi camera; tested so far on a simulated linear-gain camera only]`. The
camera is owned by one background thread shared by all browser tabs, so two people can watch
the same camera without interfering with each other's captures.

Figure 4.3 shows the result screen of the guided loop for a mixed batch of oranges, and Figure 4.4 the same screen for a
frame that shows only an empty counter top, which the energy check reports as UNFAMILIAR instead of naming a fruit.
Further screens (preview, label form, live mode) are in Appendix C.

![Figure 4.3 — Guided capture, result screen: the crop the model saw, the fruit and quality heatmaps, the action card
with calibrated confidences, the probability bars, timings and the energy score, and the operator's three answers.
Input: a FruitNet test image of a mixed orange batch served through the folder source.](figures/screens/c2_result_inspect.jpg)

![Figure 4.4 — The same screen for a frame without fruit (an empty counter top): the energy score (−1.59) is above the
deployed model's limit (−2.35), so the action is UNFAMILIAR although the classifier's best guess is "banana, good".](figures/screens/c4_result_unfamiliar.jpg)

### 4.8.3 Field-data pipeline

Every capture in guided mode is recorded in a CSV log with the prediction, both confidences, the joint confidence,
the energy score, the action, the operator's decision, the true label when given, the inference time, the paths of
the crop and of the full frame, and the capture conditions. Accepted and corrected captures are also copied into a
folder per true class, which is exactly the layout the benchmark script reads to measure field accuracy. A `systemd`
timer copies the capture folder into a dedicated Git branch every night, so the field data set is backed up off the
device and reachable from the training notebook.

The notebook's field section closes the loop. An import script first merges the photographs shared with the paper
(§3.3.2) and the thesis' own captures into one folder and assigns every photograph to its physical fruit. The notebook
then holds out about one third of the *physical fruits* of each type as a field test set (§3.3.4),
measures the deployed INT8 model on them, fine-tunes the deployed network on FruitNet-train plus
the field-train photos (repeated so that they form about 15 % of the batches), re-exports FP32 and INT8, re-fits the
temperatures and the energy threshold, and writes a new model bundle. Checkpoints are still selected on the FruitNet
validation split, so a drop on FruitNet after fine-tuning, that is, forgetting, is visible immediately, and the field
test photos never influence training or model selection. The resulting bundle is deployed to the Pi through the same
Git pull that deploys code, and the before/after numbers of Chapter 6 are produced by this procedure.
