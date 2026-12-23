# Project history

Moved here from `CLAUDE.md` on 23 December 2026, word for word. These notes describe the state at the time and may be out of date:
the class list (lime, *mixed*), the camera, folder paths and the plans have changed since. Current state: `CLAUDE.md` §9 and §10.

## Timeline, 2 October to 24 November 2026

- Oct 2: dataset audit, plan. Oct 4–5: training run v1 on Colab, ARM re-evaluation, first Pi deployment + benchmark.
- Oct 18: 2-page progress report PDF (deleted Nov 14: not going to the tutor; `report/results/` kept for the thesis).
- Oct 19: guided-capture screen deployed; data-URI preview fix; zoom fix; NoIR colour fix (`local.env`);
  first real-camera captures. Pi then went offline (last seen around Oct 20).
- Nov 13: temperature floor + UNFAMILIAR check (`unfamiliar.json` fitted on the Mac's
  ARM CPU), richer capture log (full frame, conditions), live-mode saver merged into the log, camera restart race fixed,
  per-tab heartbeats, `selftest.py`. 28 tests pass. **Deployed to the Pi the same day** via GitHub
  (private repo `PogCh4mp/fruitqc`, branch `main`; the Pi's pre-git code + captures are backed up on branch
  `pi-snapshot`; the old folder is `~/fruitqc_old`). Claude Code runs on the Pi in tmux session `claude`.
  Verified on the real camera: an empty table now gives UNFAMILIAR (it used to be "apple 93 %").
  Deploy from now on = `git pull` in `~/fruitqc` + `sudo systemctl restart fruitqc` (Yaman types the password)
  + `selftest.py --no-camera`. Git credentials are stored on the Pi (`credential.helper store`).
- Nov 13 (later): `pi_app/start_claude.sh` + `pi_app/claude-tmux.service` so Claude Code starts in tmux with Remote
  Control at boot (§7); the Pi can be driven from the phone without logging in. Needs a one-time `sudo` install.
- Nov 14: reboot test passed: `claude-tmux.service` enabled, session visible as `pi-fruitqc` after the 00:53 reboot, no
  `/remote-control` needed. Project folder on the Mac moved to `~/Desktop/Academic/bitirme/archive/fruitqc` (venv rebuilt).
  Daily backup of `captures/` to GitHub branch `pi-data` (`backup_captures.sh` + `fruitqc-backup.timer`, 23:30; written by
  the Pi session on branch `pi-backup`, merged); first backup 8fd9d05 (19 rows, 61 files). Timer installed by Yaman the same day (first automatic run 23:30).
- Nov 15: thesis drafts on the Mac: outline + chapters 1, 3, 4, 5, 6 (field parts pending), figures, `thesis/build.sh`;
  dashboard EN/TR redesign deployed; progress-report PDF removed. The helper session (§10.7, other account, terminal) wrote Chapter 2 +
  `references.md` (41 verified entries, 27674a5), `thesis/review_notes.md` for chapters 01/03–06 (9 errors, 25 questionable
  points, 83a52b7) and the Chapter 7 skeleton (d9cb209); the 9 errors were fixed in 7c04b1d (head width 1280, run-v1 INT8
  files are S8S8, pruning cost = exact-match drop 3.4 / 10.6). 28 tests pass on the Mac.
- Nov 15 (later): helper also wrote the Abstract, Chapter 8, `glossary.md`, `figures/README.md`, `defence_qa.md`
  (34 examiner questions, 12 marked [WEAK]); all three review passes applied. Figure 6.4 redrawn from ARM accuracy + Pi
  latency (the notebook's version plotted wrong x86 INT8 numbers). **Grayscale-shortcut test** (`report/grayscale_shortcut.py`):
  2 of 1,635 colour test images of other classes flip to good pomegranate when grayed → shortcut not learned (thesis §6.3.5).
  Figure 4.1 redrawn (`thesis/figures/src/`), dashboard screenshots → Figures 4.3/4.4 + Appendix C. Yaman named the helper
  session **"Gözde"**. Yaman built `thesis/out/thesis.docx` with pandoc (out/ is git-ignored).
- Nov 23: camera decision unchanged — **Camera Module 3 Standard** (Robotistan ~1,006 TL). Until it arrives: shoot under
  **LED light only** (NoIR cast comes from IR in sunlight/incandescent light). Yaman's capture background is **black**:
  use matte black card, not synthetic cloth (looks grey/purple in IR); auto-exposure may wash fruit out. Built on Nov 24
  (see "Camera facts"): "black" in the background list, a white-calibration button and an exposure setting.
- Nov 24: Pi back on; camera controls deployed (`git pull` + restart twice: the first restart still served the cached old
  worker), new worker verified from the Mac. Calibration not pressed yet. `report/field_recolour.py` re-ran the 18 Oct 19
  photos with software corrections (none / grey-world / outer ring / grayscale; `report/results/field_recolour.md`): both
  right 9 / 7 / 1-of-4 measurable / 8 → software correction does not help, grey-world turns the magenta photos green, and
  the pomegranate→apple error survives even grayscale (not a colour problem → needs field photos in training). Today's
  engine flags most of these photos UNFAMILIAR. Exploratory only, not a field-accuracy number. Shared-folder rules for
  sessions added to §10.7; a root `~/Desktop/Academic/bitirme/CLAUDE.md` now points here.

## Open problems and roadmap as written in November and December (old §10.1–10.6)

### 10.1 Real-camera accuracy is poor (most important)
Even after the colour fix, a pale pomegranate was called **"apple / good" at 100 %**. By Oct 19 the log had
18 captures, 9 corrected by hand. Likely a domain gap: training photos are phone pictures (other colours,
light, backgrounds, distance). **Nov 24: colour ruled out for the pomegranate error** — it stays "apple" even with the
colour removed (`report/results/field_recolour.md`), so this pale local variety must be in the fine-tuning photos.
First job when you start:

```bash
cd ~/fruitqc/pi_app && .venv/bin/python - <<'PY'
import csv, collections
rows = list(csv.DictReader(open("captures/session_log.csv")))
print(len(rows), "captures", collections.Counter(r["decision"] for r in rows))
lab = [r for r in rows if r["true_fruit"]]
print("labelled", len(lab), "fruit right", sum(r["fruit_correct"] == "1" for r in lab),
      "quality right", sum(r["quality_correct"] == "1" for r in lab))
print(collections.Counter((r["true_fruit"] + "/" + r["true_quality"], r["pred_fruit"] + "/" + r["pred_quality"])
                          for r in lab if r["fruit_correct"] != "1" or r["quality_correct"] != "1"))
PY
```

Then look at the wrong images (`captures/all/<capture_id>.jpg`) and the heatmaps: is it colour, background,
distance/size, or the fruit itself (e.g. a pale pomegranate variety that looks unlike the dataset's red ones)?

### 10.2 Collect field photos
**Field fruits (final): apple, banana, orange, pomegranate; no lime, no pear** (Dec 10, Yaman: pear is not photographed
or measured, only shown live to demonstrate UNFAMILIAR). About 30 per fruit × quality for the four (≈360), with the Guided capture screen. Protocol:
- one fruit centred at 25–30 cm (for "mixed": a few fruits of different quality together, as in the dataset);
- vary background (table, white paper, black, cloth), light (daylight, lamp) and the fruit's side; under LED light with
  the NoIR camera, press "⚪ Calibrate white" once per light setting;
- label only what Yaman is sure of; use Redo for blurred or badly framed shots;
- note the session (date/place) so photos of the same session stay together when splitting later.

### 10.3 Measure field accuracy
`benchmark.py --field captures` → the key new thesis number next to the 99.4 %. Report it per class, with the
confusion matrix and a few heatmaps of failures.

### 10.4 Fine-tune on field photos (on Colab)
- **Keep a held-out field test set** (e.g. one third of the photos, split by session, never used for training);
  otherwise the before/after comparison means nothing.
- **Notebook section 12 does this** (Nov 14): finds the `pi-data` captures (Drive `archive/fruitqc/field/captures`
  or `$FRUITQC_FIELD`), holds out whole sessions (`split_field_sessions`), measures the deployed INT8 model, fine-tunes
  with recipe `finetune_field` (FruitNet-train + field-train repeated to ~15 %), re-exports FP32/INT8 as
  `effnet_lite0_field_*`, re-fits temperatures (now floored at 1.0) and the UNFAMILIAR threshold, and writes
  `runs/<run>/bundle_field/` + zip → unzip over `pi_app/bundle/`, test, commit, push, `git pull` here.
  Needs ≥ 40 labelled field photos in the train split to fine-tune; below that it only measures.
- Thesis result: test-set accuracy, field accuracy before, field accuracy after.

### 10.5 Optional
- "No fruit" check: done as UNFAMILIAR (energy score). Still worth a 6th "background" class in the next training run.
- Re-fit `unfamiliar.json` on the Pi itself once the dataset's validation images are copied there, or at least check
  the field captures' `unfamiliar_score` distribution against the thresholds (real fruit should mostly stay below).
- Add Pi speed and field accuracy to the report; a short next-steps paragraph.

### 10.6 Roadmap (agreed with Yaman on Nov 14, in priority order)

| # | Task | Who | When / condition |
|---|---|---|---|
| 1 | ~~Install the backup timer~~ **done Nov 14** | Yaman | — |
| 2 | **Field captures**: ~30 per fruit × quality (≈450); several days, lights (daylight/lamp), backgrounds; session name starts with the date; label only sure cases, Redo otherwise | Yaman | weeks, 10–15 min per evening |
| 3 | After every capture day: log analysis (§10.1) and share of real fruit flagged UNFAMILIAR | Pi session, from the phone | after each session |
| 4 | **Field accuracy**: `benchmark.py --field captures`, per class, confusion matrix, failure heatmaps → the thesis number next to 99.4 % | Pi session | at ~100 photos |
| 5 | **Colab notebook §12 fine-tune**: `pi-data` zip → Drive `archive/fruitqc/field/captures`, run; `bundle_field.zip` → `pi_app/bundle`, tests, push; Pi: pull + restart | Yaman (Colab), Mac session (bundle) | ≥ 40 labelled train photos, ≥ 2 sessions |
| 6 | After fine-tuning: `--testset` and `--field` on the Pi with the new INT8 variant; before/after table | Pi session | after 5 |
| 7 | **Camera: Raspberry Pi AI Camera (IMX500)**, installed Dec 7 (IR filter, manual focus ring; noir line already removed). Left: fix the camera, turn the focus ring to the highest sharpness at working distance, ⚪ Calibrate white, start a new capture session | Yaman | before new field captures |
| 8 | **Thesis text**: method (group split, closed-form Grad-CAM, INT8 vs pruning), results (§8), field before/after, UNFAMILIAR, Pi speed (tables from `report/results/`) | Mac session + Yaman | once results settle |
| 9 | Small: sudoers rule for passwordless `systemctl restart fruitqc` (optional), fixed white balance/exposure, re-fit `unfamiliar.json` on the Pi | Pi session | when idle |
| 10 | **Demo**: live camera + dual heatmaps + UNFAMILIAR; fallback `folder:` source with demo photos | Yaman + Mac session | 1–2 weeks before the deadline |

Critical path **2 → 5 → 6 → 8**: nothing else moves without photos. Photos taken with the NoIR camera stay useful, but a
second set may be needed after the camera upgrade because of the colour cast.
