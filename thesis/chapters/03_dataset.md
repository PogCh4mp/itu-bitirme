# 3. Dataset

Two sources of images are used in this thesis. FruitNet, a public dataset of phone photographs, is the training and
benchmark material (§3.1–3.2). Photographs taken by the Raspberry Pi camera of the deployed system are the field
material, used to measure and then improve how the model behaves outside the dataset (§3.3). The chapter also
documents the audit of FruitNet that led to the leak-free evaluation protocol, because that protocol is one of the
differences between this work and the baseline.

## 3.1 FruitNet

FruitNet (Meshram & Patil, 2022) contains photographs of six Indian fruits taken with mobile phones under natural
conditions, each labelled with one of three quality grades: *good*, *bad*, and *mixed*, where a mixed image shows
several fruits of both qualities together. Five fruits are used here, matching the project brief: apple, banana, lime,
orange and pomegranate. The sixth fruit, guava, is present in the archive and was not used. The dataset's folders
labelled "Lemon" contain the lime class; they are mapped to *lime* throughout.

The archive holds 19,526 images; the five fruits used here account for 17,097 of them (the remaining 2,429 are
guava). The preparation of §3.2 removes none: it relabels, resizes the oversized images and groups near-duplicates,
so the working copy has the same 17,097 images in 15 classes (five fruits × three qualities). Table 3.1 gives the class counts and the split, Figure 3.1 one example per class. Three properties of the distribution shape the
training and evaluation decisions of Chapter 4:

- **Class imbalance.** Good pomegranate alone is 5,940 images, 35 % of the dataset; the five *mixed* classes together
  are 926 images, 5 %. The smallest class, apple/mixed, has 113 images. Balanced sampling (§4.3) compensates during
  training; macro-averaged F1 is reported next to accuracy so that the small classes count.
- **Resolution.** The native size is 256 pixels on the long side (median 256 × 256; the data article lists the mixed-quality images as 256 × 192). A few hundred images are much
  larger, up to 8000 × 6000, and all of them belong to one class (see §3.2).
- **Mixed images are different pictures.** Good and bad images typically show one fruit on a table or in a hand;
  mixed images show a heap, often on grass or on a blue sheet. Background is therefore a possible shortcut for the
  *mixed* class, which the heatmaps of Chapter 6 are used to check.

**Table 3.1 — FruitNet working copy: images per class and split (group split, §3.2).**

| fruit | quality | train | val | test | total |
|---|---|---:|---:|---:|---:|
| apple | good | 796 | 172 | 181 | 1,149 |
| apple | mixed | 88 | 12 | 13 | 113 |
| apple | bad | 771 | 220 | 150 | 1,141 |
| banana | good | 788 | 134 | 191 | 1,113 |
| banana | mixed | 210 | 39 | 36 | 285 |
| banana | bad | 769 | 163 | 155 | 1,087 |
| lime | good | 810 | 208 | 76 | 1,094 |
| lime | mixed | 187 | 47 | 44 | 278 |
| lime | bad | 782 | 123 | 180 | 1,085 |
| orange | good | 863 | 176 | 177 | 1,216 |
| orange | mixed | 90 | 14 | 21 | 125 |
| orange | bad | 795 | 155 | 209 | 1,159 |
| pomegranate | good | 4,135 | 875 | 930 | 5,940 |
| pomegranate | mixed | 98 | 16 | 11 | 125 |
| pomegranate | bad | 817 | 179 | 191 | 1,187 |
| **total** | | **11,999** | **2,533** | **2,565** | **17,097** |

![Figure 3.1 — One held-out test image per class (rows: fruits; columns: good, mixed, bad).](figures/fig3_1_class_examples.png)

## 3.2 Data audit and the leak-free split

### 3.2.1 What the audit found

Before any training, every image was inspected programmatically (file names, sizes, colour statistics, pairwise
similarity). Three findings changed the protocol.

**Pre-augmented copies.** 4,752 images, 28 % of the dataset, are augmented copies of other images, recognisable by
their file names (`IMG_..._01_27212.jpg` is a copy of `IMG_....jpg`) and by near-identical thumbnails: rotations,
flips, brightness changes and grayscale conversions that were produced offline before publication (the data article
describes 19,526 images for six fruits and does not mention these copies, so their origin is inferred from the files). Together with burst
shots of the same fruit, the 17,097 files form only 6,272 distinct photographs. The largest group has 120 variants of
one picture.

**Grayscale is a class.** All 1,188 grayscale images belong to good pomegranate; no other class has a single one.
A network trained on the raw folders can therefore learn "no colour → good pomegranate", a rule that is right on
FruitNet and meaningless on a camera.

**Resolution is a class.** All 564 images larger than 1,000 pixels, up to 8000 × 6000, also belong to good
pomegranate. Any pipeline that lets image size leak into the input, through interpolation artefacts, JPEG
statistics or simply sharper detail after downscaling, hands the network a second shortcut.

### 3.2.2 Cleaning

The preparation script (`data_prep/prepare_data.py`) builds a clean working copy:

1. Maps the 15 source folders to (fruit, quality) labels, with "Lemon" → lime.
2. Downsizes the 564 large images to the dataset's native 256 pixels on the long side with the same resampling as
   the rest; files that are already small are copied byte for byte (re-encoding only what must change, so JPEG
   statistics stay as uniform as the source allows).
3. Groups near-duplicates: images that share a file-name stem, or whose normalised 32 × 32 grayscale thumbnails
   correlate at 0.97 or more, are put in one group. The threshold is above the highest correlation ever observed
   between two images of *different* classes (0.964), so a group never mixes labels; the report confirms zero
   cross-folder near-duplicates at this setting.
4. Splits the *groups*, not the images, 70 / 15 / 15 into train / validation / test, stratified by class.
5. Writes a manifest with every image's path, labels, group, split and provenance flags (`is_gray`, `is_aug_copy`,
   `reencoded`, original size), and a zip for Colab.

Grayscale images are kept, because they are genuine photographs and the test set should resemble the published
dataset; the shortcut is neutralised on the training side instead, by applying random grayscale to all classes
(§4.3); §6.3.5 tests that this worked.

### 3.2.3 Why the split matters, and how much

The baseline paper draws a random stratified split of the image files, and none of the FruitNet studies reviewed in
§2.7 reports keeping near-duplicates on one side of its split. With 28 %
augmented copies and many bursts, a random split places a near-twin of most test images in the training set: in the
random split used for experiment E4 of this thesis, 75.1 % of the test images have a near-duplicate in train. Such a
test set partly measures memorisation.

The effect was quantified rather than assumed. The baseline CNN was trained twice with identical settings, once on
the group split and once on a random split of the same images. Accuracy on the random split is higher by about half
a point for fruit (98.7 % vs. 98.1 %) and for exact match, and not at all for quality (Table 6.2). Two conclusions
follow. First, the published FruitNet numbers are not materially inflated by leakage; this thesis does not claim
otherwise. Second, the deeper limitation is not leakage between files but between *sessions*: train, validation and
test all come from the same photo shoots, same phones, same tables and gardens, so even the group split cannot say
how a model behaves on a different camera in a different room. That question needs field data.

## 3.3 Field photographs from the Raspberry Pi camera

### 3.3.1 Purpose

The field set serves two purposes that FruitNet cannot: measuring the accuracy of the deployed model on the actual
camera, lighting and background of the target installation, and providing a small amount of in-domain data for the
fine-tuning study of §4.8.3. It is collected with the system itself, through the guided-capture screen of the
dashboard, so that the data pipeline is part of the deliverable rather than a one-off script.

### 3.3.2 Capture protocol

- **Fruits.** Apple, banana, orange and pomegranate, the four trained fruits that were available locally. Fruit the
  model has never seen (a pear) is shown to the dashboard only in the live demonstration of the UNFAMILIAR check
  (§4.7); it is not photographed or measured. Lime is not in the field
  set, so its field accuracy is not measured.
- **Shared photographs.** The *good* and *bad* photographs are shared with a separate conference paper on a different
  model, with the agreement of the thesis advisor and the paper's supervising co-author. They were taken with the same
  Raspberry Pi and camera, in the paper-capture mode of the dashboard. Only the photographs are shared: the models, the
  training and all results in this thesis are independent of the paper. The *mixed* photographs are taken for this
  thesis alone, because the paper has no such class.
- **Setup.** The Pi camera looks down at a work surface; the fruit is placed in the centre of the preview square,
  at a fixed working distance from the lens; the AI Camera's focus ring is turned once to the sharpest setting
  at that distance (the dashboard shows a live sharpness value) and then left alone `[TODO: distance in cm]`. For the shared photographs the focus had not been tuned to its
  optimum, the camera's automatic white balance was active and the exposure compensation was −0.25. For *mixed*, several fruits of both qualities
  are placed together, as in FruitNet.
- **Variation.** Two backgrounds (plain white paper; a cluttered table with a patterned cloth, a book and small
  objects), three lights (window daylight, white LED light from a phone, warm ceiling fluorescent light) and four
  orientations of the fruit are combined for every shared fruit: 24 photographs per fruit. The same two backgrounds are
  used for *mixed*, so that no class is tied to one background.
- **Good and bad are partly the same fruits.** Fruits were photographed fresh, left to spoil and photographed again; a
  few bad fruits were bought as such. A fruit's fresh photographs span up to three days (17 to 20 December 2026), during
  which the bananas developed brown spots.
- **Sessions.** Each combination of day and place is a *session*, named with the date
  first (for example `2026-11-20 kitchen lamp`); the session name, light and background are entered once in the
  dashboard and written into the log with every photo.
- **Labelling.** A shared photograph takes the quality label of its fruit, given by the operator. For the thesis' own
  photographs, after each capture the operator confirms the model's answer (*Continue*), discards a bad photo
  (*Redo*: blurred, badly framed, not labelled) or enters the true fruit and quality (*Wrong*). Only labels the
  operator is sure of are entered; a fruit that is neither clearly good nor clearly bad is not forced into a class.
  The label is the operator's judgement, with the same subjectivity as the original dataset's annotators.
- **Target size.** At least 30 photographs per fruit × quality for the four fruits (12 classes). *Good* and *bad* exceed
  this, but the number of independent fruits, not of photographs, limits what they can show: about six good and six bad
  fruits per type. The counts reached are in Table 6.11.

### 3.3.3 What is recorded

Every guided capture is one row of a CSV log with: timestamp and capture id; the model variant; predicted fruit and quality
with their calibrated confidences, the joint confidence, the energy score and the resulting action; the operator's
decision and, when given, the true labels and whether each head was right; inference time; the paths of the
224-pixel crop the model saw and of the whole camera frame (kept so that a different crop or resolution can be tried
later); and the capture conditions (session, light, background, camera source with any fixed white balance and exposure
offset, dashboard mode). Accepted and
corrected captures are also filed under `<fruit>_<quality>/`, the layout the field benchmark reads. The capture
folder is backed up nightly to a dedicated Git branch (§4.8.3).

### 3.3.4 Splitting field photographs

Field photographs are split by *physical fruit*, never at random. All photographs of one fruit, under every light and
background and both fresh and spoiled, stay on the same side. A physical fruit is the field equivalent of a FruitNet
near-duplicate group, and the same leakage argument applies. A *mixed* photograph belongs to the fruits it shows, and
fruits photographed together are placed in one group. About one third of the groups of each fruit type, drawn with a
fixed random seed, form the field test set; the rest are available for fine-tuning.

This split tests the model on fruits it has not seen, but not on a new scene: the same table, camera position and lights
occur on both sides. Accuracy after fine-tuning is therefore an estimate for this installation, not for another one.

*Figure 3.2 — The capture setup (Raspberry Pi 5, camera, work surface) and the guided-capture screen.*
`[TODO: photo + screenshot]`

### 3.3.5 Known differences from FruitNet

The field images differ from the training distribution in ways that are expected to cost accuracy and that the field
study is designed to expose: a different sensor and colour rendering (§4.8.1; the first session used a module without
infrared filter, later ones the AI Camera); a fixed camera distance and viewpoint instead of hand-held framing; indoor light; local fruit varieties
(the pale pomegranate of §6.8 is one example); and a 640 × 480 source frame cropped to 480 × 480
rather than a 256-pixel photograph. The first observations on the camera, before any fine-tuning, are reported in
§6.8.
