# Appendix D. Field capture protocol and log format

## D.1 Capture protocol

**Preparation.** The Raspberry Pi and its camera are fixed above the work surface and not moved between photographs. The
focus ring is set once. Automatic white balance and an exposure compensation of −0.25 were used for the photographs of
§6.8.

**Good and bad fruit (shared photographs).** For every fruit:

1. The fruit gets an identifier: two letters for the type (AP apple, BN banana, OR orange, PG pomegranate) and a number.
   A spoiled fruit that is photographed again gets a new identifier; a table keeps the link to the same physical fruit.
2. It is placed near the centre of the preview square, alone.
3. It is photographed in the six combinations of light and background of Table D.1, four times in each, turned between
   photographs so that another side faces the camera: 24 photographs.
4. No prediction is shown during capture. The quality label is given per fruit, not per photograph.

**Table D.1 — Capture conditions.**

| code | condition |
|---|---|
| L1 | daylight from a window |
| L2 | white LED light of a phone |
| L3 | warm (yellow) ceiling fluorescent light |
| B1 | plain white paper |
| B2 | cluttered table: patterned cloth, a book, small objects |

**Mixed.** Several fruits of one type, both good and bad, are placed together and photographed with the guided-capture
screen. Their identifiers are written into the session name (for example `2026-12-28 AP07 AP13`), so that the photograph
can be assigned to its physical fruits. Fruits that were ever photographed together form one group and stay on the same
side of the split.

**Exclusions.** Blurred or badly framed photographs are retaken; only the last take is kept. A fruit that is neither
clearly good nor clearly bad is not forced into a class.

## D.2 Log of the guided-capture screen

One row per capture in `captures/session_log.csv`:

| columns | content |
|---|---|
| `time`, `capture_id` | time stamp and unique name of the capture |
| `decision` | `accepted` (prediction confirmed), `corrected` (label entered), `retaken` (not labelled), `imported` (shared photograph) |
| `model` | model variant that graded the capture |
| `pred_fruit`, `pred_fruit_conf`, `pred_quality`, `pred_quality_conf`, `joint_conf` | predictions and confidences |
| `action`, `uncertain`, `unfamiliar`, `unfamiliar_score` | resulting action, the two flags and the energy score |
| `true_fruit`, `true_quality`, `fruit_correct`, `quality_correct` | label given by the operator and whether the prediction agreed |
| `model_ms` | inference time in milliseconds |
| `image`, `full_image` | the square the model saw; the whole camera frame |
| `session`, `light`, `background`, `camera`, `mode` | capture conditions |

The import script adds `fruit_ids` (identifiers in the picture) and `group` (the physical fruit or fruits, the unit of the
split and of the bootstrap).

## D.3 Log of the shared photographs

One row per photograph in `captures_paper/capture_log.csv`: `relpath`, `fruit_id`, `fruit`, `lighting` (L1–L3),
`background` (B1–B2), `angle` (1–4), `capturer`, `timestamp`, `width`, `height`, `backend`. It holds no prediction and no
quality label; the labels are kept in a separate file, `field/labels.csv`.
