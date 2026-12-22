# Defence questions and model answers

Prepared on 2026-11-15 from the chapters and the review notes, field answers updated on 2026-12-22. 37 questions an examiner is
likely to ask, grouped by chapter, each with a short answer to practise from. Numbers are the thesis's own: FruitNet
held-out test split (2,565 images) measured on an ARM CPU; latency on the Raspberry Pi 5.

**[WEAK]** marks a question whose honest answer is currently a limitation. For those, the answer says what to concede
and what would close the gap. Do not try to argue them away; examiners reward a candidate who names the limit first.

`[FIELD RESULT PENDING]` marks answers that change when the camera study (§6.8) is finished.

---

## Chapter 1 — Motivation and contributions

**Q1. In one minute: what is new in this thesis?**
Not a more accurate FruitNet classifier; published models already exceed 99 % on that dataset. Three things are new.
An evaluation that can be trusted: near-duplicate images are grouped before splitting and the effect of not doing so
is measured. A system that runs where it is needed: an INT8 model of 3.8 MB at 6.9 ms per image on a Raspberry Pi 5,
with quantization and pruning compared on the device. And explanations that survive deployment: both heatmaps are
computed from the INT8 model's outputs in an inference-only runtime.

**Q2. Your baseline reports 97.7 % and 99.2 %. You report 99.4 %. Why is that an improvement worth a thesis?**
The headline number is not the contribution. On the same leak-free test set the re-implemented baseline reaches
95.2 % with both labels right and the proposed model 99.4 %, but most of that gap comes from ImageNet pretraining,
which is standard practice. The contribution is everything the baseline left out: a held-out test set, compression,
measured latency on an edge device, explanations on the compressed model, and a test on another camera.

**Q3. Why an edge device at all? A phone or a cloud API would be easier.**
A sorting station must work without a network connection, without per-image cost and without sending images
elsewhere, and it must have a fixed camera over a work surface. `[Yaman: add the actual hardware cost here; the
thesis no longer states a price.]`

**Q4. Is 6.9 ms "real time"? What throughput does that give on a line?** **[WEAK]**
6.9 ms is the model alone; with both heatmaps drawn the full path is 24.3 ms, and the camera delivers 30 frames per
second, so the software is faster than its input. Throughput of a sorting line was not measured: there is no
conveyor, trigger or actuator in this work. The claim is "faster than the camera", not "N fruits per minute".

---

## Chapter 2 — Background and related work

**Q5. Your "closed-form Grad-CAM" is just CAM from 2016, isn't it?** **[WEAK — concede immediately]**
Yes. For a network that ends in global average pooling and a linear layer, Grad-CAM reduces to the class activation
mapping of Zhou et al. (2016); the Grad-CAM paper itself proves this. The thesis says so in §2.5 and §4.5 and does not
claim a new attribution method. What it adds is the use: one map per head of a multi-task network, the Grad-CAM++
weights in the same closed form, numerical verification against autograd, and the fact that the maps are computed
outside the network from an exported feature map, so they work on an INT8 model in ONNX Runtime where gradients do
not exist.

**Q6. Why EfficientNet-Lite0 and not a newer or larger model?**
The target is a CPU and 8-bit arithmetic. EfficientNet-Lite removes squeeze-and-excitation and swish precisely so
that the network quantizes well. Both candidates reach 99.5 % in FP32, so accuracy did not decide; behaviour under
INT8 and speed on the Pi did.

**Q7. MobileNetV3 has fewer operations (0.22 vs. 0.39 GMACs). Why is it slower on the Pi?**
Operation counts do not determine latency (Ma et al., 2018). In INT8 on the Pi, MobileNetV3-Large takes 8.9 ms and
EfficientNet-Lite0 6.9 ms, and MobileNetV3 gains only 1.6× from quantization against 2.9×. This is consistent with
the hard-swish and squeeze-and-excitation layers being poorly served by integer kernels, but no ablation was run to
prove that cause.

**Q8. How does your work differ from Morshed et al., who report 99.67 % on the same dataset?**
They fine-tune DenseNet201 on a 60 : 20 : 20 split and do not state how duplicates were handled; there is no
compression, no device and no test on another camera. Their accuracy and ours are both near the ceiling of the
dataset, which is the point of §7.1: the dataset no longer discriminates between good models.

**Q9. Why is softmax confidence not enough to reject non-fruit images?**
A softmax distributes probability over the known classes for any input. Before the check was added, an empty table
was classified "apple, good" with 93 % confidence. The energy score uses the size of the logits, not only their
ratios.

---

## Chapter 3 — Dataset

**Q10. How did you find the near-duplicates, and why 0.97?**
Images that share a file-name stem, or whose normalised 32 × 32 grayscale thumbnails correlate at 0.97 or more, are
put in one group. The threshold sits above the highest correlation observed between images of different classes
(0.964), so no group mixes labels. Groups, not files, are split 70 / 15 / 15.

**Q11. You found that 75.1 % of test images have a near-twin in training under a random split. Then why is the
inflation only half a point?**
Because on this dataset a new photograph from the same session is almost as easy as a near-twin. Leakage between
files matters little when train and test already share the same phones, tables and lighting. That is why the real
limitation is the missing cross-session test, not the split.

**Q12. Could your grouping have missed duplicates?** **[WEAK]**
Yes. Two photographs of the same fruit from different angles fall below the threshold and can sit on both sides of
the split. The measured inflation is therefore a lower bound. A stricter protocol would split by capture session
or by physical fruit, which FruitNet's metadata does not allow.

**Q13. What is the "mixed" class, and is it a quality of a fruit?** **[WEAK]**
It is a property of a picture: several fruits of both qualities together. Its images also differ in background
(grass, blue sheet), so a model can score well on it for the wrong reason. It maps to INSPECT, which is meaningful
only when a batch is presented. `[Yaman: check how the data article defines "mixed" — review note B8.]`

**Q14. The dataset has shortcuts — all grayscale images are one class. How do you know the model did not learn them?**
The shortcut was countered by applying random grayscale to all classes in training, and this was tested directly
(§6.3.5): every colour test image of the other classes was converted to grayscale and classified again. Only 2 of
1,635 became "good pomegranate", and exact match on them stayed at 99.0 % (99.6 % in colour). A learned "no colour →
good pomegranate" rule would have flipped most of them. The heatmaps remain qualitative, but the shortcut itself is
measured.

**Q15. Who decides what "good" and "bad" mean?**
In FruitNet, the dataset's annotators; in the field set, the operator. Neither follows a grading standard, and
internal defects are invisible to a camera. The system reproduces a visual judgement.

---

## Chapter 4 — Method

**Q16. Why equal loss weights when the baseline used 1.5 and 1.0?**
With a pretrained backbone the fruit task is learned almost immediately (100 % validation accuracy), so extra weight
on it is unnecessary, and equal weights keep the harder quality head from being under-trained. No sweep over
weights was run.

**Q17. Derive the closed form on the board.**
Each logit is $z_c = \sum_k W_{ck}\,\frac{1}{hw}\sum_{i,j} A_{k,i,j} + b_c$. So
$\partial z_c / \partial A_{k,i,j} = W_{ck}/hw$ at every position. The Grad-CAM weight is the spatial mean of that
gradient, which is the same constant, and the map is $\mathrm{ReLU}(\sum_k W_{ck} A_k)$ up to $1/hw$. For Grad-CAM++
with an exponential output the higher derivatives are powers of the same constant, giving
$g^2 / (2g^2 + S_k g^3)$ per channel with $S_k$ the channel sum.

**Q18. When does the closed form not apply?**
When there is a hidden layer or non-linearity between pooling and the output (the baseline CNN has a 512-unit dense
layer, so its maps needed autograd), when maps are wanted from an earlier layer, or when pooling is not the average.

**Q19. Your temperature fit went to 0.2. What happened and what did you do?**
The fruit head was right on every validation image, so minimising the likelihood pushed the temperature to its lower
bound and sharpened all outputs, including those on non-fruit images. The engine now floors the temperature at 1, so
calibration can only soften. The consequence is that the deployed probabilities are the raw ones, slightly
under-confident: ECE 0.081 for fruit and 0.061 for quality on the test split.

**Q20. So your confidences are not calibrated. Does the UNCERTAIN threshold still mean anything?** **[WEAK]**
They are under-confident, which is the safe direction: every correct validation answer still has a joint confidence of
at least 0.83, and the single fruit-type error in the test set (0.45) falls below the 0.5 threshold. But the
threshold was not re-derived for the floored temperatures. On the field photographs 35.3 % fall below it and 63.7 % of the
rest are right, so there it reduces errors but does not make the remaining answers trustworthy.

**Q21. Why multiply the two confidences? The heads are not independent.**
The product is the probability that both answers are right *if* the heads were independent; it is used as a
conservative ranking score, not as a probability. A joint 15-class calibration would be the rigorous alternative.

**Q22. Why post-training quantization and not quantization-aware training?**
PTQ needs no retraining and 255 unlabelled calibration images, and it cost 0.08 points (two test images). There was
nothing left for quantization-aware training to recover.

**Q23. Why is your pruning result so poor? Others prune 50 % with little loss.** **[WEAK]**
With this recipe, 30 % of channels cost 3.4 points and 50 % cost 10.6 points (INT8 variants; 10.0 before
quantization). The recipe was one-shot magnitude pruning with a 10-epoch fine-tune on a backbone that is already
compact. Iterative pruning, longer fine-tuning or a task-aware importance score might do better; they were not tried.
The defensible claim is narrow: with this recipe on this backbone, quantization dominates pruning.

**Q24. How was the UNFAMILIAR threshold chosen, and what does it reject?** **[WEAK]**
The 99th percentile of the energy score on validation images, so about 1 % of genuine fruit is flagged. It rejects
all synthetic images (solid colours, noise, gradients) and an empty table on the real camera. It was not tested on
hard negatives: a tomato, a hand, a fruit outside the five classes. It fails for the 50 %-pruned models. And it does not
transfer to the Pi's camera: 72.0 % of genuine field fruit is flagged, and the flagged photographs are not the wrong ones
(58.5 % right among the flagged, 51.8 % among the others).

---

## Chapter 5 — Experimental setup

**Q25. You ran each experiment once. How do you know the differences are real?** **[WEAK]**
Single seed per experiment; the confidence intervals come from a bootstrap over photo groups, which captures
sampling variation of the test set but not run-to-run variation of training. Differences inside the intervals, such
as between the two pretrained backbones, are not claimed. The 4.3-point gap to the baseline is far outside them.

**Q26. Why a bootstrap over groups rather than images?**
One test group has up to 120 near-identical copies of one photograph. Resampling images would treat them as 120
independent pieces of evidence and give intervals that are too narrow.

**Q27. Why were INT8 accuracies measured on a laptop and not on the Pi?**
The full test set is not on the Pi. Both are ARM CPUs running the same ONNX Runtime kernels; latency and memory were
measured on the Pi itself. The Pi latency table in the repository was transcribed from the terminal output; the
machine-readable file is on the device (review note B24).

---

## Chapter 6 — Results

**Q28. Sixteen errors. What are they?**
Ten are one good pomegranate photographed twice plus eight augmented copies, called bad; counted as photographs
this is one error. Three good oranges called bad and one bad orange called good. One rotting lime called a bad
orange, the only fruit-type error, at confidence 0.45, so it is reported UNCERTAIN. One mixed banana batch called
good. In photo groups: 7 of 921.

**Q29. Your INT8 model was 35 points worse on Colab. Why, and how do you know ARM is the "right" answer?**
The same files gave 60.9 % on Colab's x86 CPU and 95.5 % on ARM for the baseline. On x86 CPUs without VNNI
instructions, ONNX Runtime's 8-bit kernels can saturate; this is documented for one quantization format (unsigned
activations with signed weights). Our files are S8S8, so for them the mechanism is observed, not explained: the
x86 result is wrong, but which kernel causes it was not traced. ARM is the right answer because it is where the
model runs, and because the ARM result agrees with FP32 to within 0.08 points.

**Q30. How do you know the heatmaps are faithful? They look nice, but so do many wrong explanations.**
Two separate things. That the closed-form maps *are* Grad-CAM is verified numerically (relative error at most 10⁻⁴).
That they show what the model relies on was tested by deletion over all 2,565 test images (§6.6.4): blurring the
10 % of cells a map ranks highest lowers the predicted probability by 0.103 (fruit) and 0.086 (quality), against
0.004 and 0.006 for random cells of the same area, and the gap holds at 20 % and 40 %. Concede the remaining limit:
whether that evidence lies on the fruit was checked only on field photographs, where the fruit is always near the centre
(Q36).

**Q31. Your baseline's heatmaps look at the background. Is that a fair comparison?**
It is the same images, the same method (back-propagated for the baseline) and each model's last convolutional map,
28 × 28 for the baseline and 7 × 7 for ours. It is consistent with the baseline's weaker quality accuracy, but it is
an illustration, not a measurement.

**Q32. What is the accuracy on your own camera?** **[WEAK — the central question]**
Say the number first. On 592 photographs of 26 fruits the deployed model gets both labels right on 56.6 % (95 % interval
42.2–70.4), against 99.4 % on FruitNet. Bananas are always recognised, pomegranates never; 125 of 144 pomegranate
photographs are called apple. This is a finding, not an accident to be excused: the benchmark's training and test images
come from the same sessions, so it could not show it. Concede the limits: almost all fruits in this set are good ones, so it
does not measure how well bad fruit is caught, and 26 fruits give a wide interval.
`[FIELD RESULT PENDING: accuracy on held-out fruits after fine-tuning.]`

**Q35. Why does the model fail on pomegranates? You had thousands of them in training.**
Number is not variety. FruitNet's pomegranates come from a few sessions, and the local ones look different to the network.
Three explanations were tested. Framing: a tighter crop repairs apples and oranges but raises pomegranates only from 0 to
20 %. Colour: in the October photographs, removing the colour gave the right fruit for only two of eight. Background: the maps
peak on the fruit in the wrong answers too. What remains is the appearance of the fruit itself, which is an inference by
elimination, not a proof; fine-tuning on local pomegranates is the direct test.

**Q36. Your heatmaps sit on the fruit even when the answer is wrong. What use are they, then?**
They answer "where did it look", not "is it right". They rule out one class of failure, looking at the border or background,
and so point the repair towards the training data. They must not be read as a confidence signal. Concede also that the
fruit was always near the centre: the centre cell alone touches it in 96 % of the photographs, so the 99 % is weak
evidence.

**Q37. Your safety checks failed in the field. Is the system safe to use?** **[WEAK]**
Not on this camera without adaptation. The two checks withhold 73.5 % of the answers, and 51.6 % of the rest are right; most of
the remaining errors are pomegranates accepted as good apples. The lesson the thesis draws is that thresholds fitted on
benchmark data need the same field validation as the classifier. `[FIELD RESULT PENDING: after re-fitting.]`

---

## Chapters 7–8 — Discussion, limitations, future work

**Q33. Your field labels are entered by someone who has just seen the model's answer. Isn't that biased?** **[WEAK]**
For the 592 photographs measured so far, no: they were taken without showing a prediction, and the label is given per fruit.
For the *mixed* photographs taken with the guided screen, yes. *Continue* confirms the prediction with one click, so doubtful cases drift towards the model's answer and field
accuracy may be over-estimated. Mitigations: the protocol says to label only sure cases and to use *Redo* otherwise;
a blind relabelling of a sample from the saved images would measure the bias and is listed as future work.

**Q34. If you had three more months, what would you do first?**
Extend the field study to several sites and more fruits per type, with a blind-labelled subset; add a background class instead
of relying on the energy threshold alone; test the heatmaps quantitatively; repeat the main experiments with three
seeds; and try iterative pruning to see whether the pruning result is a property of the method or of the recipe.

---

## The seven weak points on one page

| # | Topic | Concede | What would close it |
|---|---|---|---|
| Q32, Q37 | Field accuracy and safety checks | 56.6 % before fine-tuning; checks do not mark the errors | Fine-tuning on held-out fruits (§6.8.3); re-fitted thresholds |
| Q5 | CAM novelty | The closed form is CAM (2016) | Nothing to close; frame the contribution as use on INT8 in an inference-only runtime |
| Q25 | Single seed | No run-to-run variance | Three seeds for E1–E3 |
| Q33 | Operator-biased labels | Only the *mixed* labels are entered after seeing the prediction | Blind relabelling of a sample |
| Q30 | Heatmap location | Deletion test done (§6.6.4); field pointing test limited by the centred fruit (§6.8.2) | Photographs with the fruit off-centre |
| Q23 | Pruning | One-shot recipe only | Iterative pruning, longer fine-tune |
| Q24, Q20 | UNFAMILIAR / UNCERTAIN | Easy negatives only; the energy threshold does not transfer to the camera | Hard negatives; thresholds re-fitted on field data |

Also be ready for: Q4 (throughput not measured), Q12 (grouping can miss duplicates), Q13 (meaning of "mixed").
