# Field photos 2026-10-19, exploratory colour corrections — effnet_lite0_int8, today's engine, measured on ARM

Not the dashboard calibration: corrections are estimated from each photo itself. 18 photos, fewer distinct fruits (15–17 are the same pomegranate). Photos 0–14 were taken before the NoIR tuning fix.

| # | time | true | logged answer (Oct 19 engine) | R/B clipped in centre | none | greyworld | ring | grayscale |
|---|---|---|---|---:|---|---|---|---|
| 0 | 12:57 | apple/good | apple/good | 3% | apple/good ✓ UNFAMILIAR 0.77 | apple/good ✓ ACCEPT 0.79 | n/a (dark ring) | apple/good ✓ ACCEPT 0.83 |
| 1 | 12:57 | pomegranate/good | orange/good | 2% | orange/good ✗ UNFAMILIAR 0.35 | apple/good ✗ UNFAMILIAR 0.41 | n/a (dark ring) | pomegranate/good ✓ UNFAMILIAR 0.49 |
| 2 | 12:58 | apple/good | apple/good | 17% | apple/good ✓ UNFAMILIAR 0.7 | apple/good ✓ ACCEPT 0.79 | n/a (dark ring) | apple/good ✓ ACCEPT 0.85 |
| 3 | 12:58 | pomegranate/good | apple/bad | 12% | apple/bad ✗ UNFAMILIAR 0.35 | pomegranate/bad ✗ UNFAMILIAR 0.42 | n/a (dark ring) | pomegranate/bad ✗ UNFAMILIAR 0.63 |
| 4 | 13:00 | banana/good | banana/good | 6% | banana/good ✓ UNFAMILIAR 0.49 | banana/good ✓ UNFAMILIAR 0.48 | n/a (dark ring) | banana/good ✓ UNFAMILIAR 0.71 |
| 5 | 13:02 | apple/good | apple/good | 2% | apple/good ✓ UNFAMILIAR 0.75 | apple/good ✓ UNFAMILIAR 0.74 | n/a (dark ring) | apple/good ✓ UNFAMILIAR 0.78 |
| 6 | 13:02 | pomegranate/good | orange/bad | 0% | orange/bad ✗ UNFAMILIAR 0.44 | pomegranate/bad ✗ UNFAMILIAR 0.21 | n/a (dark ring) | orange/good ✗ UNFAMILIAR 0.28 |
| 7 | 13:02 | pomegranate/good | orange/bad | 0% | orange/bad ✗ UNFAMILIAR 0.71 | apple/good ✗ UNFAMILIAR 0.38 | n/a (dark ring) | apple/bad ✗ UNFAMILIAR 0.51 |
| 8 | 13:03 | lime/good | orange/good | 0% | apple/good ✗ UNFAMILIAR 0.28 | apple/good ✗ UNFAMILIAR 0.63 | n/a (dark ring) | orange/good ✗ UNFAMILIAR 0.41 |
| 9 | 13:04 | orange/good | orange/good | 0% | orange/good ✓ UNCERTAIN 0.49 | orange/good ✓ ACCEPT 0.53 | orange/good ✓ UNFAMILIAR 0.57 | orange/good ✓ UNFAMILIAR 0.69 |
| 10 | 13:04 | banana/good | banana/good | 0% | banana/good ✓ UNFAMILIAR 0.52 | banana/good ✓ UNFAMILIAR 0.57 | n/a (dark ring) | banana/good ✓ UNFAMILIAR 0.78 |
| 11 | 13:04 | banana/good | banana/good | 0% | banana/good ✓ UNFAMILIAR 0.28 | banana/good ✓ UNFAMILIAR 0.45 | n/a (dark ring) | banana/good ✓ UNFAMILIAR 0.42 |
| 12 | 13:05 | orange/bad | orange/bad | 3% | orange/bad ✓ UNFAMILIAR 0.37 | apple/good ✗ UNFAMILIAR 0.71 | n/a (dark ring) | orange/good ✗ UNFAMILIAR 0.39 |
| 13 | 13:13 | orange/good | orange/good | 11% | orange/good ✓ UNFAMILIAR 0.42 | apple/good ✗ ACCEPT 0.82 | n/a (dark ring) | apple/good ✗ UNFAMILIAR 0.49 |
| 14 | 13:13 | pomegranate/good | apple/good | 20% | apple/good ✗ ACCEPT 0.82 | apple/good ✗ ACCEPT 0.84 | n/a (dark ring) | apple/good ✗ UNFAMILIAR 0.72 |
| 15 | 13:19 | pomegranate/good | apple/good | 11% | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.83 |
| 16 | 13:21 | pomegranate/good | apple/good | 12% | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.83 | apple/good ✗ ACCEPT 0.82 | apple/good ✗ ACCEPT 0.82 |
| 17 | 13:21 | pomegranate/good | apple/good | 13% | apple/good ✗ UNFAMILIAR 0.76 | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.8 | apple/good ✗ ACCEPT 0.79 |

Both labels right, out of 18: none 9, greyworld 7, ring 1 (of 4 measurable), grayscale 8

Notes:
- Today's engine reproduces the logged fruit/quality for 17 of 18 photos; #8 (0.44 confidence on Oct 19) flips from orange to apple, most likely because the stored crop is a re-encoded JPEG.
- With the UNFAMILIAR check most of these photos are flagged (energy above the FruitNet threshold): the threshold does not transfer to this camera as it was then (magenta cast), which is itself a field finding.
- The pomegranate → apple error of #14–17 survives every variant, including grayscale: its cause is not colour, so no white balance fixes it; it needs field photos of this (pale, local) variety in training.
- Grey-world over-corrects the magenta photos into green: the infrared cast is not a uniform colour shift.
- 18 photos of fewer distinct fruits, one session, two tunings: not a field-accuracy measurement.
