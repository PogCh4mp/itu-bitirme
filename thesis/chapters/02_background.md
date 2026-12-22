# 2. Background and Related Work

This chapter introduces the techniques the thesis builds on and places the work among earlier studies. Sections
2.1–2.6 cover the building blocks in the order in which Chapter 4 uses them: pretrained convolutional networks,
architectures designed for mobile processors, multi-task learning, model compression, visual explanations and
out-of-distribution detection. Section 2.7 reviews fruit quality grading with FruitNet and related datasets, and
Section 2.8 summarises how this thesis differs from the closest prior work.

## 2.1 Convolutional neural networks and transfer learning

A convolutional neural network (CNN) classifies an image by passing it through a stack of learned filters whose
outputs, the *feature maps*, become smaller in spatial size and richer in meaning from layer to layer, followed by a
classifier on the last feature map. Since the ImageNet result of Krizhevsky et al. (2017), CNNs trained on the
1.2 million labelled photographs of the ImageNet challenge (Russakovsky et al., 2015) have been the standard tool for
image classification, and residual connections (He et al., 2016) made it practical to train them much deeper.

For a task with only a few thousand labelled images, such a network is rarely trained from random weights. The
filters learned on ImageNet, edges and colour blobs in the first layers and object parts further up, are general
enough to be reused: Yosinski et al. (2014) showed that initialising a network with transferred features and
fine-tuning it improves generalisation, and Kornblith et al. (2019) found that architectures that are more accurate
on ImageNet also tend to transfer better to other datasets. *Transfer learning* in this sense, an ImageNet-pretrained
backbone with a new classifier, fine-tuned end to end, is the approach taken for the two candidate networks of this
thesis. The baseline CNN is instead trained from scratch, as in its original paper, and Chapter 6 shows what that
costs on a dataset of 17,097 images.

A caution that accompanies small, homogeneous datasets is *shortcut learning* (Geirhos et al., 2020): a network
minimises its loss with whatever feature separates the classes most easily, which may be a property of how the
dataset was collected rather than of the objects in it. The data audit of Chapter 3 found two candidates of this
kind in FruitNet (all grayscale and all very large images belong to one class), and the explanation methods of §2.5
are one way of checking which evidence a trained network actually uses.

## 2.2 Efficient architectures for edge devices

Networks designed for servers are too slow for a single-board computer. The MobileNet family reduced the cost of
convolution itself: MobileNetV1 replaced each standard convolution by a *depthwise* convolution (one filter per
channel) followed by a 1 × 1 *pointwise* convolution (Howard et al., 2017), and MobileNetV2 arranged these into
inverted residual blocks with linear bottlenecks (Sandler et al., 2018). Two later designs are used in this thesis.

**MobileNetV3** (Howard et al., 2019) was found by a hardware-aware architecture search and adds two components to
the MobileNetV2 block: squeeze-and-excitation modules, which re-weight the channels of a feature map with a small
gating network (Hu et al., 2018), and the *hard-swish* activation, a piecewise-linear approximation of swish.

**EfficientNet** (Tan & Le, 2019) starts from a searched baseline network, EfficientNet-B0, and scales depth, width
and input resolution together with one compound coefficient. **EfficientNet-Lite** (Liu, 2020) is the variant of that
family released for mobile CPUs, GPUs and accelerators: it removes the squeeze-and-excitation modules and replaces
the swish activations by ReLU6, because the former were poorly supported on some mobile accelerators and the latter
makes post-training quantization far better behaved. The smallest member, EfficientNet-Lite0, is the backbone
deployed in this thesis.

**Operations are not latency.** Model cost is usually reported in multiply-accumulate operations (MACs) or FLOPs, but
Ma et al. (2018) argued that this is an indirect metric: the speed measured on a device also depends on memory
access cost, on the degree of parallelism and on how well each operator is implemented on the target platform, so
that networks with equal FLOPs can differ markedly in speed. This thesis meets the effect directly: on the Raspberry
Pi 5, MobileNetV3-Large in INT8 has fewer MACs than EfficientNet-Lite0 (0.22 vs. 0.39 GMACs) but is slower (8.9 ms
vs. 6.9 ms per image, Chapter 6). For this reason the device's own benchmark, not the operation count, decides
which variant is deployed (§4.6.3).

## 2.3 Multi-task learning

Multi-task learning trains one model on several related tasks at once so that what is learned for one task helps the
others; Caruana (1997) described it as a form of inductive transfer in which the training signals of related tasks act
as an inductive bias. In deep networks the common form is *hard parameter sharing*: the tasks share the hidden layers
and each has its own output layer, as opposed to *soft* sharing, where every task keeps its own network and the
parameters are only encouraged to be similar (Ruder, 2017). The network of this thesis is the simplest instance of
hard sharing, one backbone and two linear heads.

Two practical points follow. First, the total loss is a weighted sum of the task losses, and the weights matter
when the tasks differ in difficulty or scale; Kendall et al. (2018) proposed learning them from each task's
uncertainty. With two classification losses of the same kind, fixed weights are sufficient here: the baseline paper
uses 1.5 for fruit and 1.0 for quality, this thesis uses equal weights (§4.2.3). Second, on an edge device the
benefit is as much computational as statistical: fruit type and quality are obtained from one forward pass through
one backbone rather than from two networks.

## 2.4 Model compression

### 2.4.1 Post-training quantization

Quantization replaces the 32-bit floating-point weights and activations of a network by 8-bit integers. In the
affine scheme of Jacob et al. (2018) a real value $r$ is represented by an integer $q$ through
$r = S\,(q - Z)$, with a real *scale* $S$ and an integer *zero-point* $Z$ per tensor, and the whole forward pass is
carried out in integer arithmetic. The file becomes about four times smaller and, on CPUs with suitable integer
instructions, inference becomes faster.

The scale and zero-point can be learned during training (quantization-aware training) or determined afterwards from
a trained network, *post-training quantization* (PTQ), which needs only a small set of unlabelled *calibration*
images to observe the range of every activation (Krishnamoorthi, 2018; Nagel et al., 2021). PTQ is the method used
in this thesis because it adds no training cost and, as Chapter 6 shows, loses almost nothing on the deployed
network. Three of its choices recur in the literature and in §4.6.1:

- **Per-channel weights.** Giving every output channel of a convolution its own scale, instead of one scale per
  layer, is the recommended setting for weights (Krishnamoorthi, 2018), because the weight ranges of different
  channels can differ widely, particularly in depthwise convolutions.
- **Range setting.** Taking the minimum and maximum seen during calibration lets a few outliers stretch the range
  and waste resolution; clipping the range, for example at a high percentile, trades a small clipping error for a
  finer step (Nagel et al., 2021). ONNX Runtime's tool offers MinMax, Entropy and Percentile calibration (ONNX
  Runtime developers, n.d.).
- **Format and integer types.** ONNX Runtime represents a quantized model either with dedicated integer operators
  (QOperator) or by inserting quantize–dequantize pairs around the original operators (QDQ). For the 8-bit types its
  documentation recommends signed activations and signed weights (S8S8) in QDQ format as the first choice, and it
  warns that the unsigned-activation format (U8S8) can suffer from saturation on x86-64 CPUs with AVX2 or AVX-512
  but without VNNI, a problem that does not exist on ARM (ONNX Runtime developers, n.d.). Section 6.4 reports a
  related observation made in this work: INT8 accuracies measured on such an x86 CPU were far below those of the
  same files on ARM, even though the files use the recommended S8S8 types.

Architecture matters as well. The EfficientNet-Lite release reports that removing squeeze-and-excitation and swish
was what made the family quantize well (Liu, 2020), which is consistent with the larger INT8 loss measured for
MobileNetV3 in Chapter 6.

### 2.4.2 Pruning

Pruning removes parameters that contribute little. *Unstructured* pruning sets individual weights to zero; Han et
al. (2016) combined it with quantization and entropy coding to shrink networks by large factors. The resulting
weight matrices are sparse but keep their shape, so a dense convolution kernel on a CPU executes the same number of
operations unless a sparse runtime is used. *Structured* pruning removes whole filters together with their feature
maps: Li et al. (2017) ranked filters by the magnitude of their weights, removed the smallest and retrained, which
yields a smaller dense network that is faster on any hardware. The difficulty in modern architectures is that layers
are coupled, through residual additions, depthwise convolutions and normalisation layers, so a channel cannot be
removed from one layer alone. DepGraph (Fang et al., 2023) models these dependencies explicitly and prunes coupled
parameters as groups; its implementation, the Torch-Pruning library, is the tool used in §4.6.2.

## 2.5 Explainable AI for CNNs

A classifier used for sorting should be able to show the evidence for a decision. For CNNs the most widely used
explanations are *class activation maps*: coarse heatmaps over the image that show which regions of the last
feature map supported a given class.

**CAM.** Zhou et al. (2016) observed that if a network ends in global average pooling followed by one linear layer,
the class score is a weighted sum of the pooled channels, $z_c = \sum_k w^{c}_{k}\,\bar{a}_k + b_c$, and that
applying the same weights to the un-pooled feature map gives a map of where the score comes from:

$$
M_c(i,j) = \sum_k w^{c}_{k}\, A_{k,i,j}.
$$

The map costs one weighted sum and needs nothing but the feature map and the classifier weights. Its limitation is
architectural: it is defined only for networks with exactly this ending.

**Grad-CAM.** Selvaraju et al. (2017) removed the restriction by obtaining the channel weights from gradients. For
any differentiable network and any convolutional feature map $A$, the weight of channel $k$ for class $c$ is the
spatially averaged gradient of the score, and the map is the positive part of the weighted sum:

$$
\alpha^{c}_{k} = \frac{1}{hw}\sum_{i,j}\frac{\partial z_c}{\partial A_{k,i,j}}, \qquad
\mathrm{CAM}^{c} = \mathrm{ReLU}\Big(\sum_k \alpha^{c}_{k}\,A_k\Big).
$$

The same paper shows that Grad-CAM is a strict generalisation of CAM: for a network with global average pooling and a
linear classifier, the Grad-CAM weights equal the classifier weights up to a constant factor. The price of the
generality is the gradient, which requires a framework with automatic differentiation at inference time.

**Grad-CAM++.** Chattopadhay et al. (2018) replaced the uniform spatial average by a pixel-wise weighting,

$$
\alpha^{c}_{k} = \sum_{i,j} \alpha^{kc}_{ij}\,\mathrm{ReLU}\Big(\frac{\partial Y_c}{\partial A_{k,i,j}}\Big), \qquad
\alpha^{kc}_{ij} = \frac{\dfrac{\partial^{2} Y_c}{\partial A_{k,i,j}^{2}}}
{2\,\dfrac{\partial^{2} Y_c}{\partial A_{k,i,j}^{2}} + \sum_{a,b} A_{k,a,b}\,\dfrac{\partial^{3} Y_c}{\partial A_{k,i,j}^{3}}},
$$

designed to localise better when several instances of a class are present or an object is only partly covered by
the standard map. If the class score is passed through an exponential, $Y_c = \exp(z_c)$, the higher derivatives
reduce to powers of the first derivative, so the method still needs only one backward pass.

**The special case used in this thesis.** The networks of Chapter 4 end in global average pooling and linear heads,
which is the CAM setting. The Grad-CAM gradient is then a constant read directly from the head matrix, and the
Grad-CAM++ coefficients follow from the same constant and the per-channel sums of the feature map (§4.5.2). The
closed-form maps of this thesis are therefore not a new attribution method: they are Grad-CAM and Grad-CAM++
evaluated analytically, and for Grad-CAM the result coincides with the CAM of Zhou et al. (2016) passed through a
ReLU. What the thesis adds is the use made of this equivalence: one map per head of a multi-task network, computed
outside the network from an exported feature map, so that explanations remain available in an inference-only
runtime and on an INT8 model, where gradients are not.

## 2.6 Out-of-distribution detection

A classifier with a softmax output distributes probability over its known classes for *any* input, including images
that show none of them. Detecting such *out-of-distribution* (OOD) inputs is a separate problem from classifying
well. Hendrycks and Gimpel (2017) established the baseline: use the maximum softmax probability as a score, since
correctly classified in-distribution examples tend to receive higher values than misclassified and OOD ones. The
baseline is weak precisely where it is needed, because networks often assign high softmax confidence to inputs far
from the training data. Calibration methods such as temperature scaling (Guo et al., 2017) correct the *average*
agreement between confidence and accuracy on in-distribution data; they are not designed to detect inputs from
another distribution. Label smoothing (Szegedy et al., 2016), used in training here, also affects confidence: Müller
et al. (2019) showed that it changes the calibration of a network, which is relevant to the calibration results of
§6.3.4.

Liu et al. (2020) proposed to score an input by its *free energy* computed from the logits,

$$
E(x) = -T \log \sum_{k} \exp\big(z_k(x)/T\big),
$$

and argued that, unlike the softmax confidence, this score is theoretically aligned with the probability density of
the input and less susceptible to over-confidence. It can be applied to an already trained classifier without
retraining and costs one log-sum-exp over the logits. An input is flagged when its energy exceeds a threshold
chosen on in-distribution data. This thesis uses the score in that training-free form, with $T = 1$, on the fruit
logits, and sets the threshold from the validation split (§4.7).

## 2.7 Fruit quality grading in the literature

**Scope of the field.** Automatic grading of fruit and vegetables by colour, size, shape, texture and surface defects
is a long-standing application of computer vision; Bhargava and Bansal (2021) review the pipeline of image
acquisition, segmentation, feature extraction and classification that dominated before deep learning. With CNNs the
hand-designed features were replaced by learned ones, and public image collections became the common benchmark.
Fruits-360 (Mureşan & Oltean, 2018) is a widely used one for recognising the *type* of fruit; it has no quality
labels. Datasets with freshness or quality labels are fewer; FruitQ (Abayomi-Alli et al., 2024) and FruitNet are two
of them.

**FruitNet.** Meshram and Patil (2022) published FruitNet as a data article: six Indian fruits (apple, banana,
guava, lime, orange, pomegranate), each in the three folders good, bad and mixed quality, more than 19,500 images in
processed form at 256 × 256 pixels, photographed with the rear cameras of three mobile phones against several
backgrounds in natural and artificial light. The article describes the capture and the folder structure. It does not
mention that the archive contains augmented copies of photographs, which the audit of Chapter 3 found to be 28 % of
the five-fruit subset used here.

**Classifiers trained on FruitNet.** Morshed et al. (2022) fine-tuned an ImageNet-pretrained DenseNet201 on the full
dataset (19,526 images) with a 60 : 20 : 20 split into training, validation and test sets and reported 99.67 %
accuracy on the 18-class problem (fruit × quality), with similar figures for fruit type alone and quality alone,
and Grad-CAM visualisations; the paper does not state whether duplicates were kept apart by the split, and it
contains no deployment or timing. Nafees et al. (2026) combined ResNet50V2 features with hand-crafted descriptors
(HOG, LBP, colour, texture and shape), feature selection and classical classifiers, and reported 97.3 % accuracy on
FruitNet with XGBoost. The baseline of this thesis, FruitQ-GradeX (Dutta et al., 2025), trained a small custom CNN
with a shared feature extractor and two heads on four fruits and two qualities of FruitNet, reported 97.71 % fruit
and 99.18 % quality accuracy on a random 80/20 split, explained the predictions with Grad-CAM and demonstrated them
in a Streamlit application with image upload; edge deployment is named as future work. Multi-task networks for
fruit have also been studied outside FruitNet, for example by Kang and Gwak (2022), who used an ensemble of
multi-task CNNs with transfer learning for freshness classification.

**Grading on embedded hardware.** Ismail and Malik (2022) built a real-time grading system for apples and bananas on a
Raspberry Pi with a camera and a touchscreen. Their best model reached 99.2 % and 98.6 % on the two test sets,
whereas in real-time testing on actual fruit the accuracies were 96.7 % and 93.8 %. This is the pattern this thesis
expects to see more strongly: a drop between the benchmark split and the live camera, here on the same kind of
device. That study is the closest in spirit to the deployment part of this work; its abstract mentions neither quantization
of the model nor explanations of its decisions.

**What is missing.** Taken together, the FruitNet studies report accuracies between 97 % and 99.7 % on splits of the
dataset's own files. None of them reports grouping near-duplicate images before splitting, none reports evaluating a
FruitNet model on images from a different camera, and none reports the combination of compression, measured latency
on an edge device and explanations that run on the compressed model. The importance of the first point is known from
general benchmarks: Barz and Denzler (2020) found near-duplicates between the training and test sets of CIFAR and
showed that removing them lowers measured accuracy. Whether the same holds for FruitNet, and by how much, is
measured in Chapter 6.

## 2.8 Related work versus this thesis

Table 2.1 summarises the comparison. An entry "n/s" means that the property is not stated in the part of the source
that could be read for this chapter (see the verification notes in the reference list); it does not assert that the
property is absent.

**Table 2.1 — Closest prior work and this thesis.**

| work | data | split protocol | tasks in one network | explanations | compression / edge device | test on another camera |
|---|---|---|---|---|---|---|
| Morshed et al. (2022) | FruitNet, 6 fruits × 3 qualities, 19,526 images | 60 : 20 : 20; grouping of duplicates n/s | n/s (fruit, quality and 18-class tasks evaluated) | Grad-CAM | none | none |
| Nafees et al. (2026) | FruitNet and a tomato dataset | n/s | no (feature fusion + XGBoost) | n/s | n/s | n/s |
| Dutta et al. (2025), baseline | FruitNet subset, 4 fruits × 2 qualities | random 80/20, no separate test set | yes, two heads | Grad-CAM (back-propagation) | none (future work) | none |
| Kang & Gwak (2022) | fruit freshness images | n/s | yes (ensemble of multi-task CNNs) | n/s | n/s | n/s |
| Ismail & Malik (2022) | apple and banana datasets | n/s | no | n/s | Raspberry Pi, real-time; quantization n/s | yes, live test on actual fruit |
| **This thesis** | FruitNet, 5 fruits × 3 qualities, 17,097 images; field photos from the Pi camera | near-duplicate groups split 70/15/15; held-out test set; field photos split by physical fruit | yes, two linear heads | closed-form Grad-CAM and Grad-CAM++, one map per head, on the INT8 model | INT8 PTQ and structured pruning compared; Raspberry Pi 5, 6.9 ms per image | yes, 26 physical fruits under three lights and two backgrounds `[TODO: final count]` |

The contribution of this thesis is thus not a more accurate FruitNet classifier, since several published models
already exceed 99 % on the dataset's own splits, but an evaluation that can be trusted (a leak-free test set and a
field test), a system that runs where it is needed (quantized, on a Raspberry Pi 5, with measured latency), and
explanations that survive the deployment.
