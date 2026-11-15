# Review notes — chapters 01, 03, 04, 05, 06

Proof-read by the helper session on 2026-11-15 against commit `bdf5fb1`. Nothing in those chapters was edited; the
mac session applies the fixes. Every number was compared with `report/results/`, `runs/v1/bundle/report/tables/`,
`runs/v1/pi5/benchmark_summary.md`, `runs/v1/bundle/unfamiliar.json`, `runs/v1/bundle/models/*_heads.npz` and
`training/train_fruitqc.py`. Severity: **A** = wrong or contradictory, fix before anyone reads it; **B** = unsupported
or unclear, an examiner may ask; **C** = small.

What was checked and found correct is listed at the end, so that it does not need to be checked again.

## A. Wrong or contradictory

| # | Where | Issue | Evidence | Suggested fix |
|---|---|---|---|---|
| A1 | §4.2.1 | "EfficientNet-Lite0 (K = 320 channels" is wrong. The feature map the heads and the heatmaps use has **1280** channels. | `effnet_lite0_heads.npz`: `fruit_W` is (5, 1280). Pruned models: 896 and 640. MobileNetV3: 960 (correct in the text). | K = 1280. If pruned K is mentioned anywhere, 896 / 640. |
| A2 | §6.3.3 | "two of the three good ones would be flagged UNCERTAIN at a threshold of 0.85" — it is **all three**. | `mistakes.csv`: the three good oranges called bad have confidence 0.53, 0.84, 0.82; all are below 0.85. | "all three" (or choose a threshold that gives the intended statement, e.g. two of three at 0.83). |
| A3 | §6.4 finding 2, §6.3.1, §1.4 item 4, CLAUDE.md §8, Pi summary | The cost of pruning is quoted as three different pairs: "5.1 / 10.4 points" (§6.4), "5–10 points" (§1.4), "3.4 / 10" (CLAUDE.md §8, outline), "3.4 / 10.6" (`pi5/benchmark_summary.md`). They are different metrics. | `compression.md`: the "drop" column is the largest drop over exact match, fruit F1 and quality F1 (for 30 % it is quality F1: 0.9947 → 0.9439 = 5.09). Exact match drops 99.45 → 96.10 = 3.4 (FP32) and → 89.47 = 10.0 (FP32) / 88.8 = 10.6 (INT8). | Pick one metric for the text. Recommended: exact match, because the reader can verify it from the same table row ("3.4 and 10 points of exact match; quality F1 falls by 5.1 and 10.4"). Then make §1.4 say the same. |
| A4 | Table 6.5, column "drop vs. FP32 (pts)" | The header does not say *which* FP32 model or *which* metric. A reader computes 99.5 − 96.1 = 3.4 and sees 5.09; the baseline CNN row shows 6.15 although its own INT8 − FP32 difference is +0.3. | same as A3 | Header: "largest drop vs. EfficientNet-Lite0 FP32 over the three metrics (pts)", or replace the column by "exact-match drop". |
| A5 | §4.6.1 vs. Table 6.6 / §6.4 finding 3 | §4.6.1 says the x86 collapse is a **U8S8** problem and that "S8S8 avoids the problem"; the chapter also says the deployed files are S8S8. Table 6.6 then shows "the same INT8 files" collapsing on x86 (60.9 %, 84.8 %, 68.5 %). Both cannot be true for the same files. | `train_fruitqc.py` line 969 comment: "U8S8 ... cut INT8 accuracy there by up to 34 points in run v1" → the x86 numbers appear to come from run v1's U8S8 export. The current code exports S8S8. I could not inspect the deployed `.onnx` (no `onnx` package in the venv). | Mac session: check whether `runs/v1/bundle/models/*_int8.onnx` are U8S8 or S8S8 (zero-point dtype of the activation QuantizeLinear nodes). Then state it in one place: either "run v1 files are U8S8; they saturate on x86 without VNNI and are correct on ARM; the next run uses S8S8" (and correct §4.6.1, which now describes the deployed model as S8S8), or, if the files are S8S8, drop the U8S8 explanation, because the ONNX Runtime documentation attributes the saturation to U8S8 only. |
| A6 | §5.3 | "about 50 min for each of E1–E3, 51 min for E4 and 21 min for each pruned fine-tune, 3.5 h in all" does not add up: 50 + 46 + 51 + 51 + 2 × 21 = 240 min = **4.0 h**. The outline says "≈ 1.5–2 h". | `experiments.md` train (min): 50.0, 45.6, 51.4, 51.4. The 21 min is not in a file I could find. | "about 4 h in all" (or give the source of 3.5 h); fix the outline too. |
| A7 | §4.6.1, CLAUDE.md §4 | "calibration on 256 training images (17 per class)": 17 × 15 = **255**. | `train_fruitqc.py` line 958: `per_class = 256 // 15 = 17`. | "255 training images (17 per class)". |
| A8 | §6.1 | "98.1 % fruit accuracy and 96.9 % quality accuracy on the test split (Table 6.1)" — Table 6.1 has no accuracy columns (it has macro-F1). The numbers are in Table 6.2. | Table 6.1 as written. | Point to Table 6.2, or add the two accuracy columns to Table 6.1 (they exist in `experiments.md`). |
| A9 | `thesis/build.sh` (not a chapter, but it affects all of them) | `--number-sections` plus headings that already carry numbers ("# 2. Background", "## 2.1 …") will print "2 2. Background", "2.1 2.1 …". | build.sh line 10 and every chapter heading. | Remove `--number-sections`, or strip the numbers from the headings. Also: `references.md` is not in the chapter glob, so the built thesis has no reference list. |

## B. Unsupported, unclear, or likely to be questioned

| # | Where | Issue | Suggested fix |
|---|---|---|---|
| B1 | §1.1 "hardware costing less than a hundred dollars" | No source, and the price of a Pi 5 + camera + power supply + SD card is not in any project file. Outline §1.1 says "< 100 USD" for the Pi alone. | Give the parts and prices actually paid (Yaman), or say "low-cost single-board computer" without a figure. |
| B2 | §4.5.1 "On a Raspberry Pi that means a 200 MB dependency, a slower runtime" | The 200 MB figure is not measured anywhere in the repository. | Measure it (size of a PyTorch aarch64 wheel install vs. onnxruntime) or drop the number. |
| B3 | §4.5.1 "INT8 graphs have no meaningful gradients at all"; "the baseline system, and most 'explainable' demonstrators, run the full training framework" | First claim is too absolute (rounding has zero gradient almost everywhere; straight-through estimators exist). Second has no source. | "Inference runtimes do not expose gradients, and an integer graph is not differentiable in the usual sense"; drop "most demonstrators" or limit it to the baseline. |
| B4 | §3.2.3 "The baseline paper, like most work on FruitNet, draws a random stratified split" | "Most work" is not supported: Morshed et al. (2022) state a 60 : 20 : 20 split without saying how it was drawn; the others were read only as abstracts (Chapter 2, Table 2.1). | "The baseline paper draws a random stratified split, and no FruitNet study read for Chapter 2 reports grouping near-duplicates". |
| B5 | §1.3 "reports results on the validation set that was also used to choose the model" | The paper's own abstract says "on the test set". The reader who opens the paper will see a contradiction unless the text explains it. | "…reports results on the 20 % held-out part, which it calls the test set, and which was also used to choose the model". Mac/Yaman: confirm against the paper's section on training. |
| B6 | §1.3 and §3.2.3, 75.1 % | The 75.1 % was measured on *this thesis's* random split of five fruits (E4), not on the paper's four-fruit subset with guava. §1.3 reads as if it were a fact about the paper's split. | Add "in a random split of the images used here". §3.2.3 already says it correctly. |
| B7 | §3.1 "After the cleaning described in §3.2 the working copy holds 17,097 images" | The data article gives 19,526 images for six fruits. If the guava folders hold 2,429 images, then 19,526 − 2,429 = 17,097, i.e. cleaning removed nothing and the sentence suggests otherwise. (The guava count 1,152 + 1,129 + 148 is from an old session note, not from a results file: verify against the zip.) | State the arithmetic once: "the five fruits used here account for 17,097 of the 19,526 images; no image was removed". |
| B8 | §3.1 definition of *mixed* ("several fruits of both qualities together") and the INSPECT action built on it | The data article, as far as I could read it, names the folder "Mixed quality fruits" but I did not find this definition in it. The whole meaning of INSPECT depends on it. | Quote the data article's definition if it has one, otherwise say "by inspection of the images, a mixed image shows …". |
| B9 | §3.1 "native size is 256 pixels … (median 256 × 256)" | The data article lists mixed-quality images as 256 × 192. | Mention it, or say "256 pixels on the long side" only. |
| B10 | §4.2.1 parameter counts (3.4 M, 4.2 M) | MobileNetV3's `forward_features` ends at the 960-channel map; timm's `conv_head` (960 → 1280) comes after pooling and is not used by this network. If the 4.21 M count includes that unused layer, the number is too high. Not verified (no torch in the Mac venv). | Mac session: check whether `conv_head` parameters are in the count; count only parameters on the path to the two heads. |
| B11 | §4.5.2 Grad-CAM++ formula | (a) It is valid for an exponential output $Y_c = \exp(z_c)$; the text says "the exponentiated score" only in passing. (b) The denominator $2g^2 + S g^3$ is zero when $g = 0$ or $S g = -2$; the text does not say what the code does then. | One sentence for each: the assumption, and the guard (`cam_maps` in `fruitqc_engine.py` adds ε = 10⁻⁷ to the denominator, which does not protect against $S g = -2$ exactly but makes division by zero impossible when $g = 0$). |
| B12 | §4.5.3 "the two heatmaps add about 5 ms to a 7 ms prediction on the Pi 5" vs. Table 6.7 (24.3 ms full path) vs. Table 6.8 (0.5 ms overhead on x86) | Three different "heatmap cost" numbers appear without a sentence relating them: 11.3 − 6.9 = 4.4 ms (maps, no drawing, Pi), 24.3 − 6.9 = 17.4 ms (with overlays at display size, Pi), 0.54 ms (x86, maps only). | In §6.6.1 add one sentence that names all three and what each includes. |
| B13 | Table 6.8 | Compares a different model in a different runtime on a third machine (x86); "heatmap overhead 0.5" while 4.6 − 4.0 = 0.6 by the rounded columns (file: 0.5364). | Say in the caption that the rows are not a like-for-like speed comparison; print one more decimal or round consistently. |
| B14 | §6.3.1 and §6.4 finding 1: "because its hard-swish and squeeze-and-excitation layers do not map onto fast integer kernels" | Stated as a cause; no ablation in the thesis supports it. | "consistent with the reason EfficientNet-Lite removed these components (Liu, 2020)". |
| B15 | §6.3.3 "none lets a clearly rotten fruit through" | One error is a bad orange called good at 0.87 (`IMG_2560.jpg`). Whether it is "clearly rotten" needs a look at the image. | Yaman/mac: look at the image in Figure 6.2 and reword if needed ("one bad orange was passed as good"). |
| B16 | §6.3.4 "Label smoothing … is the usual cause" | No citation. | Cite Müller et al. (2019) (in references.md); soften to "a known effect of label smoothing". |
| B17 | §6.3.4 temperatures 0.20 and 0.39, ECE 0.081 / 0.061 → 0.0002 / 0.005 | `experiments.md` shows only the after-scaling ECE (0.000 / 0.005). The raw ECE and the temperatures are presumably in `result.json`, which I did not find in the repository. | Mac session: confirm the four numbers against `result.json`. |
| B18 | §6.8 "the deployed model was right on 9 of them" | CLAUDE.md §10.1 says "18 captures, 9 corrected by hand". That equals "right on 9" only if no capture was retaken or left without decision. | Pi session: give the counts from `session_log.csv` (accepted / corrected / retaken). |
| B19 | §4.7 "The softmax confidence does not reliably reveal this, and after calibration even less so" | Unclear what "even less so" means; with T ≥ 1 calibration lowers confidence. | Cite Hendrycks & Gimpel (2017) for the first half and delete or explain the second. |
| B20 | §3.3.5 "paler pomegranates than the Indian ones in FruitNet" | Based on one fruit. | "for example the pale pomegranate of §6.8". |
| B21 | §5.2 "Targets set before training" | Cannot be verified by a reader. | Say where they were written down (project plan, date), or call them "design targets". |
| B22 | §1.4 item 4 "Ten variants (two backbones and the baseline, each in FP32 and INT8; two structured-pruning ratios)" | Reads as 6 + 2 = 8. §4.6.3 has the clear version. | "…; two pruning ratios, each in FP32 and INT8". |
| B23 | Tables 6.5 and 6.7 | Table 6.7 omits the two pruned FP32 rows that Table 6.5 uses (11.2 and 7.7 ms). | Add the rows (they are in `benchmark_summary.md`: p95 13.4 / 9.2, RAM 96 / 89) or say they are omitted. |
| B24 | `benchmark_summary.md` | "Transcribed by hand from the Pi's terminal output". Chapter 5 §5.5 says result tables are "generated files … not hand-typed numbers". | Pi session: commit `~/fruitqc/benchmark_results/benchmark.json`, or soften §5.5 for the Pi table. |
| B25 | `bundle.json` | `"recommended": "effnet_lite0_fp32"` while the thesis deploys INT8 (the notebook chose on x86 numbers). Harmless for the text, confusing for a reader of Appendix E. | Mention in §6.3.1 that the device-side re-evaluation overrode the notebook's choice, or fix in the next run. |

## C. Small

- §1.4 item 4 "by up to 35 points": 95.5 − 60.9 = 34.6; the code comment says "up to 34". Use one.
- §6.2 Table 6.2: the last column's "−0.2" is in F1 points × 100 while the column shows F1 as 0.931; say "(points)" applies to all.
- §6.3.3 "7 photographs in 921 groups": mixes photographs and groups; "7 of 921 photo groups".
- §5.3 "onnxruntime 1.30–1.32" vs. outline "1.30/1.31" vs. `run_info.json` 1.31.0.
- §4.8.1 says three intra-op threads, Tables 6.5/6.7 use four; §5.3 explains it, §4.8.1 could point there.
- §5.3 `[TODO: RAM size]`: the outline says 8 GB; the Pi reports "Model B Rev 1.1" only.
- §4.3 mentions early stopping with patience 8 for "ours" (matches the code); §5 does not say at which epoch E1/E2 stopped.
- "exact match" and "both right" are used interchangeably from Chapter 1 on; define once in §1.4 or use one term.
- "MACs", "GMACs", "INT8", "PTQ", "ECE", "NPU", "VNNI", "QDQ" are used before the list of abbreviations exists; VNNI and NPU are never expanded.

## Citations

- Every work cited in chapters 01, 03, 04, 05, 06 is in `references.md`: Dutta 2025, Selvaraju 2017, Zhou 2016,
  Meshram & Patil 2022, Chattopadhay 2018, Fang 2023, Guo 2017, Liu 2020. None is missing.
- **Baseline author order.** The IEEE/Crossref record gives Dutta, Neogi, Chanda, Pramanik, Girgin, Öncül. "Dutta et
  al., 2025" in the text is unaffected; only a full author list (front matter, slides) needs this order.
- Methods and tools used but not cited in the chapters. Verified today (arXiv records), ready to add to
  `references.md` if the mac session wants them cited:
  - AdamW (§4.3): Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. ICLR 2019.
    https://arxiv.org/abs/1711.05101
  - Label smoothing (§4.2.3): Szegedy et al. (2016), already in the list.
  - Hard-swish / squeeze-and-excitation / ReLU6 statements in §4.2.1: Howard et al. (2019), Hu et al. (2018), Liu (2020),
    already in the list.
  - Shortcut features (§3.2.1): Geirhos et al. (2020), already in the list.
  - Near-duplicate leakage (§3.2.3): Barz & Denzler (2020), already in the list.
- Cyclic learning rate (§4.3, "paper" recipe): Smith (2017), WACV, verified and added to `references.md` on the
  second pass, together with Loshchilov & Hutter (2019) for AdamW.
- Not verified, so marked here rather than guessed:
  `timm`, PyTorch, ONNX, Streamlit, Picamera2 software citations `[CITATION NEEDED]` if the department wants software
  cited.

## Checked and correct

- Table 3.1: every row, column and total sums correctly (11,999 / 2,533 / 2,565 / 17,097; test = 1,555 good, 885
  bad, 125 mixed; per-fruit test counts match Table 6.3). 5,940 / 17,097 = 35 %; mixed = 926 = 5 %; 4,752 = 28 %.
- Table 6.1 and Table 6.2 against `experiments.md` and `leakage.md`: all values match.
- Table 6.3 and 6.4 against the 16 rows of `mistakes.csv`: recalls, precisions, per-cell counts, the 0.57 % swap rate
  (14 / 2,440) and the count of 16 are all consistent with each other.
- Table 6.5 sizes, MACs and Pi latencies against `compression.md` and `benchmark_summary.md`; ratios 2.9×, 3.5×, 1.6×.
- Table 6.6 x86 column against `compression.md` (97.0, 98.9, 60.9, 84.8, 68.5).
- Table 6.7 against `benchmark_summary.md`, including p95, RAM, 46 → 57 °C, load time under 0.1 s, 11.3 ms live loop.
- Table 6.8 against `gradcam_cost.md`.
- §6.7 threshold −2.35 and 1.0 % flagged against `unfamiliar.json` (−2.3518, 0.0103).
- §5.2 ECE with 15 bins, 1,000 bootstrap resamples; §4.3 patience 8; §4.6.1 QDQ, per-channel, percentile 99.99
  against `train_fruitqc.py`.
- §5.5 "28 tests": the suite was run on the Mac on 2026-11-15, 28 passed.
- §6.6.2 "28 × 28 feature map" of the baseline CNN is consistent with the code (pooling after three of the four blocks
  before the map is taken).

---

# Second pass (2026-11-15, against commit `5446c4c`): B items resolved with repository facts

For each item: the fact, where it comes from, and a sentence to paste. Items that need Yaman or a measurement are
listed at the end and are not given a made-up sentence.

**B5 — §1.3, "results on the validation set that was also used to choose the model".**
Fact: `bundle.json → paper_reported.setup` records "random 80/20 split, validation set reported"; the paper's abstract
calls it "the test set".
> The paper splits the images at random into 80 % for training and 20 % for evaluation and reports its results on
> that 20 %, which it calls the test set but which was also the set used to choose the model; there is no third,
> untouched split.

**B6 — §1.3, the near-duplicate sentence.**
Fact: 75.1 % is `leakage.md`, measured on this thesis's random split (E4), five fruits.
> FruitNet contains thousands of pre-augmented copies and burst shots, so a random split places near-duplicates of
> most evaluation images in the training set (75.1 % of them in a random split of the images used in this thesis).

**B7 — §3.1, "After the cleaning described in §3.2 the working copy holds 17,097 images".**
Fact: `FruitNetDataset.zip` holds 19,526 image files, 2,429 of them guava (counted in the archive today);
19,526 − 2,429 = 17,097.
> The archive holds 19,526 images; the five fruits used here account for 17,097 of them (the remaining 2,429 are
> guava). The preparation of §3.2 removes none: it relabels, resizes the oversized images and groups near-duplicates,
> so the working copy has the same 17,097 images in 15 classes (five fruits × three qualities).

**B9 — §3.1, "(median 256 × 256)".**
Fact: the data article's table gives 256 × 256 for good and bad and 256 × 192 for mixed-quality images (PMC full text).
> The native size is 256 pixels on the long side (median 256 × 256; the data article lists the mixed-quality images
> as 256 × 192).

**B4 — §3.2.3, "like most work on FruitNet".**
Fact: Chapter 2, Table 2.1.
> The baseline paper draws a random stratified split of the image files, and none of the FruitNet studies reviewed in
> §2.7 reports keeping near-duplicates on one side of its split.

**B20 — §3.3.5, "paler pomegranates than the Indian ones in FruitNet".**
Fact: one fruit, §6.8.
> local fruit varieties (the pale pomegranate of §6.8 is one example);

**B3 — §4.5.1, "INT8 graphs have no meaningful gradients at all. This is why the baseline system, and most
'explainable' demonstrators, run the full training framework".**
> …do not expose gradients, and a graph of integer operations is not differentiable in the usual sense. The baseline
> system therefore computes its heatmaps in the training framework on the serving machine.

**B11 — §4.5.2, Grad-CAM++.**
Fact: `pi_app/fruitqc_engine.py`, `cam_maps`: `weights = (h*w) * max(g, 0) * g**2 / (2*g**2 + s*g**3 + eps)`, `eps = 1e-7`.
> These are the Grad-CAM++ expressions for an exponential output, $Y_c = \exp(z_c)$, the case in which the higher
> derivatives are powers of the first (§2.5). A small constant (10⁻⁷) is added to the denominator in the
> implementation so that a channel with $g_k = 0$ contributes zero instead of an undefined value.

**B12 — §4.5.3 "add about 5 ms to a 7 ms prediction", and §6.6.1.**
Facts: `benchmark_summary.md` (6.9 ms model; 11.3 ms model + both maps, no drawing; 24.3 ms with overlays);
`gradcam_cost.md` (0.54 ms on x86).
> Three figures for the cost of the heatmaps appear in this thesis and measure different things. Computing both maps
> adds 4.4 ms to the 6.9 ms prediction on the Raspberry Pi 5 (11.3 ms per frame in the live loop). Drawing them, that
> is, up-sampling the 7 × 7 maps to display size, colour-mapping and blending two overlays, brings the full per-frame
> path to 24.3 ms (Table 6.7). On the x86 training machine the maps alone add 0.5 ms (Table 6.8).

**B13 — Table 6.8 caption.**
> **Table 6.8 — Cost of one prediction with two heatmaps (x86 CPU, batch 1). The rows are two different networks in
> two different runtimes; the table shows that the overhead of the maps is small in both, not which system is
> faster.**
and print the overheads as 1.87 and 0.54 ms (`gradcam_cost.md`: 1.8708, 0.5364) so that they agree with the other columns.

**B14 — §6.3.1 (and §6.4 finding 1), "because its hard-swish and squeeze-and-excitation layers do not map onto fast
integer kernels".**
> …and is slower than EfficientNet-Lite0 INT8 on the Pi's CPU. No ablation was run to isolate the cause; the result
> is consistent with the reason EfficientNet-Lite removed squeeze-and-excitation and swish in the first place
> (Liu, 2020).

**B16 — §6.3.4, "Label smoothing … is the usual cause."**
> Label smoothing, which pulls the training targets towards uniform, is known to change a network's calibration
> (Müller et al., 2019) and is the likely cause.

**B17 — §6.3.4 numbers. Confirmed, no change needed.**
`bundle.json → experiments.effnet_lite0`: temperature fruit 0.200, quality 0.390; ECE raw 0.0814 / 0.0613, after
scaling 0.0002 / 0.0051. Cite `bundle.json` as the source, since `result.json` is not in the repository. For the
`[TODO]` in the same paragraph: the ECE "with T floored at 1" equals the raw ECE, 0.081 and 0.061, because T = 1 leaves
the logits unchanged; no new measurement is needed.
> With both temperatures floored at 1.0 the deployed probabilities are the raw ones, with an ECE of 0.081 (fruit)
> and 0.061 (quality) on the test split.

**B18 — §6.8, "right on 9 of them". Confirmed, wording can be exact.**
Fact: `captures/session_log.csv` on branch `origin/pi-data`: 19 rows; 18 from 2026-10-19, of which 9 accepted and 9
corrected; 1 from 2026-11-13, retaken, reported UNFAMILIAR.
> The first 18 labelled captures (one session, 19 October, NoIR camera after the colour correction) gave a first
> indication of the domain gap: the operator accepted the model's answer for 9 and corrected it for 9, …

**B19 — §4.7, "and after calibration even less so".**
> The softmax confidence does not reliably reveal this (Hendrycks & Gimpel, 2017; Liu et al., 2020), and
> temperature scaling, which is fitted on in-distribution images only, is not designed to.

**B21 — §5.2, "Targets set before training".**
Fact: I found the targets only in the thesis text, not in a dated file.
> Design targets, used only to check that the deployed model is fit for purpose:
(If a dated plan exists — the Oct 2 audit/plan in CLAUDE.md §9 — name it instead.)

**B22 — §1.4 item 4.**
> Ten variants (two backbones and the baseline, each in FP32 and INT8, and two structured-pruning ratios of the
> deployed backbone, again each in FP32 and INT8) …

**B23 — Table 6.7, two missing rows** (`benchmark_summary.md`):

| variant | model only (ms) | p95 (ms) | frames / s | crop + model + both heatmaps + overlays (ms) | peak RAM (MB) |
|---|---:|---:|---:|---:|---:|
| EffNet-Lite0 pruned 30 % FP32 | 11.2 | 13.4 | 90 | 28.2 | 96 |
| EffNet-Lite0 pruned 50 % FP32 | 7.7 | 9.2 | 130 | 24.9 | 89 |

**B25 — §6.3.1, the notebook's own recommendation.**
Fact: `bundle.json → recommended` is `effnet_lite0_fp32`; `compression.md` (x86) shows INT8 2.7 points below FP32 there.
> The notebook, which ran on an x86 CPU, recommended the FP32 model, because INT8 appeared 2.7 points worse there;
> the re-evaluation on ARM reversed that choice.

**C items with facts.**
- Epochs (§5 or Table 6.1), from `bundle.json`: E1 best epoch 17 of 25 run; E2 best 15, stopped early after 23; E3 and
  E4 best 43 of 50; pruned 30 % best 10 of 10, pruned 50 % best 7 of 10. Pruned fine-tunes took 21.7 and 20.9 min.
- Other models' temperatures, if §6.3.4 wants them: MobileNetV3 0.37 / 0.39; baseline CNN 0.82 / 0.73.

**B10 — parameter counts: arithmetic only, still needs a check with torch.**
`count_macs_params` uses Torch-Pruning's counter on the whole module. MobileNetV3: 4,209,720 parameters, of which the
two heads on 960 features are 8 × 960 + 8 = 7,688. Whether the remaining 4,202,032 include timm's `conv_head`
(960 → 1280), which `forward_features` does not execute, cannot be decided without loading the model; the Mac venv has
no torch. Mac session or Colab: `sum(p.numel() for n, p in model.named_parameters() if "conv_head" in n)`.
If it is non-zero, report the count without it and say so.

**Not resolvable from the repository (need Yaman or a measurement):**
- B1 price of the hardware; B2 size of a PyTorch install on the Pi (measure or drop "200 MB"); B8 the data article's
  definition of *mixed* (I found the folder name only); B15 look at `orange_bad/IMG_2560.jpg`; B24 the machine-readable
  Pi benchmark file is on the Pi, not in the repository.

---

# Third pass (2026-11-15, against commit `1fe5cb5`): consistency sweep over chapters 00–08

Method: a script extracted every table/figure definition and reference, every §-reference, every (Author, year) and
every image link from `chapters/0*.md`, and printed every occurrence of the recurring numbers with context; the
figures were opened and compared with the tables.

## Result in one paragraph

All §-references point to existing sections. Every (Author, year) in the nine files is in `references.md` (51
distinct citation strings, all matched). All image links resolve. The recurring numbers now agree everywhere:
pruning cost 3.4 / 10.6 (00, 01, 06, 07, 08), x86 gap "up to 35 points" (00, 01, 07, 08), 2.9× / 3.5× / 1.6× (00, 01,
06, 07, 08), 24.3 ms and 11.3 ms (04, 06, 07, 08), 75.1 % and "half a point" (00, 01, 03, 06, 07, 08), 95.2 % and the
4.3-point gap (00, 01, 06, 07, 08), 921 groups (06, 07), 19,526 / 17,097 / 2,429 (02, 03, 08), ECE 0.081 / 0.061 (06),
0.83 (04, 06), 28 tests (05). The items below are what is still inconsistent.

## D. Still inconsistent or broken

| # | Where | Issue | Suggested fix |
|---|---|---|---|
| D1 | **Figure 6.4** (`figures/compression.png`) | The figure plots the **x86 (Colab) INT8 accuracies**, not the ARM ones: it shows `effnet_lite0_int8` at 0.97, `paper_cnn_int8` at 0.61, `p30_int8` at 0.85, `p50_int8` at 0.685 (the values of `compression.md`), and INT8 slower than FP32. Table 6.5 next to it says 99.4, 95.5, 96.1, 88.8 and INT8 2.9× faster. The caption warns only about the latency axis. A reader who looks at the figure concludes the opposite of the text. | Regenerate the figure from `report/results/all_models.csv` (ARM accuracy) and the Pi latencies of `benchmark_summary.md`; or, until then, remove it from Chapter 6 and keep it only as an illustration of Table 6.6 with a caption that says "as measured on the x86 training machine: both axes are misleading, see Table 6.6". |
| D2 | Figures 6.1 and 6.3 captions, "of the deployed model" | `train_fruitqc.py` (comment at the report section, line 1046) produces the confusion matrices and reliability diagrams "for the deployed family's **FP32** model". The deployed model is INT8. The differences are small (FP32 has 14 test errors, INT8 16) but the captions are not exact. | "…of EfficientNet-Lite0 (FP32; the INT8 model differs by two test images)", or regenerate Figure 6.1 from `report/results/confusion_deployed.json`, which is the INT8 model on ARM. |
| D3 | §4.5.4 | "(Figure 6.x)" is a placeholder. | "(Figure 6.5)". |
| D4 | §4.6.1 | "calibration on 256 training images (17 per class, 255 in all)" contradicts itself. | "calibration on 255 training images (17 per class)". |
| D5 | §6.3.1, §6.4 finding 1, 00, 07, 08: "0.08 points" and "0.55 points" | Table 6.5 now shows these rows as 0.1 and (MobileNetV3) a value relative to **EfficientNet-Lite0** FP32. 0.08 is exact (2 of 2,565 images: 14 → 16 errors). 0.55 for MobileNetV3 is `compression.md`'s largest-of-three drop measured on **x86** relative to EfficientNet-Lite0 FP32; MobileNetV3's own ARM exact match goes 99.5 → 98.9. | Say "0.08 points (two test images)" once; for MobileNetV3 say "0.6 points of exact match (99.5 → 98.9 %, Table 6.5)" in 06 and 07. |
| D6 | 00, 01, 06, 08: "10.6 points" for 50 % pruning | 10.6 is the INT8 variant (88.8 %); the FP32 pruned model loses 10.0 (89.5 %). 3.4 is the same for both. Only Chapter 7 says "INT8 variants". | Add "(INT8 variants)" or "(10.0 before quantization)" at the first mention in 06; the others can stay. |
| D7 | §6.1 vs. §1.3 | §1.3 now says the paper reports on a 20 % part "which it calls the test set"; §6.1 says "on its own validation set". | Same wording in both ("its 20 % evaluation split"). |
| D8 | §5.3 "onnxruntime 1.30–1.32" | `report/results/run_info.json` records 1.31.0 for the ARM re-evaluation; the Pi has 1.30.0. No file records 1.32. | "1.31 on the laptop, 1.30 on the Pi", unless a 1.32 run exists. |
| D9 | Citations "Liu (2020)" and "Liu et al. (2020)" | Two different works by different first authors named Liu in the same year (R. Liu, the EfficientNet-Lite blog post; W. Liu et al., energy score). | Author–year styles disambiguate with initials: "R. Liu (2020)" and "W. Liu et al. (2020)". Affects 02, 04, 06, 07. |
| D10 | `references.md` | Loshchilov & Hutter (2019) is listed but not cited in any chapter. | Cite it at "AdamW" in §4.3, or delete the entry. |

## E. Floats that are never referenced from the text

A table or figure should be mentioned in the running text at least once.

- Never referenced: **Figure 3.1**, **Table 3.2** (pending), **Figure 3.2** (pending), **Table 5.1**, **Table 6.3**,
  **Figure 6.1**, **Figure 6.4**. Add "(Table 6.3)", "(Figure 6.1)" etc. to the sentence that discusses each.
- Files in `thesis/figures/` not used by any chapter: `augmentation.png`, `training_effnet_lite0.png`,
  `training_paper_cnn.png`. Suggested places are in `thesis/figures/README.md`.

## F. Open marks per file at `1fe5cb5`

| file | [TODO] | [FIELD RESULT PENDING] |
|---|---:|---:|
| 00_abstract | 0 | 1 |
| 01_introduction | 0 | 1 |
| 02_background | 0 | 1 |
| 03_dataset | 1 | 2 |
| 04_method | 2 | 0 |
| 05_experimental_setup | 2 | 2 |
| 06_results | 0 | 2 |
| 07_discussion | 7 | 11 |
| 08_conclusion | 1 | 4 |
