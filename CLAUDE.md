# FruitQC: fruit type + quality grading on a Raspberry Pi 5

Graduation project (bitirme projesi) of **Yaman**. He writes Turkish or English; answer in the language of his message.
He is a student, not a professional developer: explain what you do in plain words, give commands he must run in
separate code blocks, and say clearly when something needs him (passwords, plugging hardware, pointing the camera).

**Title:** "Lightweight Multi-Task Deep Learning and Explainable AI for Automated Fruit Sorting on Edge Devices".
**Baseline:** the FruitQ-GradeX paper (custom CNN on the FruitNet dataset; it reported 97.7 % fruit / 99.2 % quality on
a random 80/20 split, validation set only, with apple/banana/guava/orange × good/bad).

**Goal:** one small CNN that, from one Pi Camera photo,
1. names the **fruit**: apple, banana, lime, orange, pomegranate,
2. grades its **quality**: good, mixed, bad (→ action ACCEPT / INSPECT / REJECT),
3. shows **two heatmaps** (Grad-CAM / Grad-CAM++): what made it say this fruit, what made it say this quality,
4. runs **on the Pi 5 CPU**, compressed (INT8 quantization + pruning experiments), in a **Streamlit** dashboard.

The brief's four objectives and how each is met:

| Objective | Status | Evidence |
|---|---|---|
| Shared backbone + two heads | done | `bundle.json`, models in `bundle/models/` |
| Pruning + post-training quantization | done | 10 variants compared; INT8 deployed |
| Dual Grad-CAM | done | closed-form Grad-CAM/++ in `fruitqc_engine.py` |
| Streamlit dashboard with live camera | done | `app.py`, systemd service `fruitqc` |
| **Works on real camera images** | **not yet** | see "Open problems" |

---

## 1. Where things are

This Pi holds only the app, the trained models and the field captures. Training notebook, dataset, report and full
results are on Yaman's Mac (`~/Desktop/Academic/project/bitirme/archive/fruitqc`, moved there on Nov 14; the Mac venv had to be
rebuilt after the move) and on Google Drive (`My Drive/BATU/archive/fruitqc`).
**The Mac copy of `pi_app/` is the source of truth.** When you change a file here, tell Yaman exactly which files
changed (or show `diff`) so they can be copied back.

### On the Pi (`/home/batu`, user `batu`, hostname `BATU`)

| Path | What |
|---|---|
| `~/fruitqc/CLAUDE.md` | this file |
| `~/fruitqc/pi_app/` | the app; also the service's working directory |
| `pi_app/app.py` | Streamlit dashboard (4 modes, see §6) |
| `pi_app/fruitqc_engine.py` | `Bundle`, `Engine`: ONNX Runtime inference, decision rule, closed-form CAMs, overlays |
| `pi_app/sources.py` | `PiCameraSource`, `WebcamSource`, `FolderSource`, `open_source(spec)`, `LiveWorker` thread |
| `pi_app/guided.py` | `SessionLog`: saves captures, decisions, labelled copies, `session_log.csv` |
| `pi_app/benchmark.py` | speed, RAM, accuracy (`--testset`, `--field`) |
| `pi_app/selftest.py` | one-command health check: packages, model speed, camera + colour cast, service, captures |
| `pi_app/fit_unfamiliar.py` | fits the "unfamiliar image" thresholds → `bundle/unfamiliar.json` (run on ARM; needs the dataset) |
| `pi_app/run.sh` | starts Streamlit on 0.0.0.0:8501; reads `local.env` |
| `pi_app/local.env` | per-device settings: `FRUITQC_SOURCE=picamera:noir` |
| `pi_app/camera.json` | fixed white balance + exposure set from the dashboard (git-ignored; absent = automatic) |
| `pi_app/install_pi.sh` | first-time setup (apt only if picamera2/venv missing, then pip) |
| `pi_app/.venv/` | Python 3.13 venv with system site-packages (picamera2 comes from apt) |
| `pi_app/bundle/` | `bundle.json`, `device_eval.json`, `unfamiliar.json`, `models/*.onnx`, `models/*_heads.npz` |
| `pi_app/captures/` | field data: `all/<id>.jpg`, `<fruit>_<quality>/<id>.jpg + .json`, `session_log.csv` |
| `pi_app/tests/` | pytest suite, if it was copied over (check) |
| `~/fruitqc/benchmark_results/` | Pi 5 benchmark output from 2026-10-05 |
| `~/fruitqc/backup_oct5/` | older app.py / sources.py |
| `/etc/systemd/system/fruitqc.service` | the service (User=batu, WorkingDirectory=pi_app, ExecStart=run.sh) |
| `pi_app/start_claude.sh`, `pi_app/claude-tmux.service` | start Claude Code in tmux with Remote Control at boot (see §7) |

### On the Mac (`~/Desktop/Academic/project/bitirme/archive/fruitqc`), for reference

| Path | What |
|---|---|
| `data_prep/prepare_data.py` | builds the clean dataset + `manifest.csv` + `data/fruitnet_clean.zip` |
| `training/train_fruitqc.ipynb` | the whole experiment (built by `build_notebook.py` from `train_fruitqc.py`); runs on Colab |
| `runs/v1/bundle/` | the bundle that is deployed here |
| `runs/v1/pi5/benchmark_summary.md`, `runs/v1/mac_arm64/benchmark.md` | Pi speed, ARM accuracy |
| `report/run_all_models.py` | re-evaluates every model on the test set → `report/results/` (thesis tables) |
| `report/results/` | `all_models.md`, `deployed_per_class.md`, `confusion_deployed.json`, `mistakes.csv/.jpg` |
| `demo_mac.sh` | runs the dashboard on the Mac with demo photos |
| `thesis/thesis_outline.md` | thesis outline + working draft (English, Markdown → pandoc); `[FIELD RESULT PENDING]` marks the field-study gaps |

---

## 2. Dataset (FruitNet, cleaned)

- 17,097 phone photos, 15 classes (5 fruits × 3 qualities), mostly 256 px. Split **by group**: train 11,999 /
  val 2,533 / test 2,565 (test = 1,555 good, 885 bad, 125 mixed; 921 photo groups).
- **Near-duplicates** (augmented copies, burst shots) were grouped with a perceptual hash so a group never crosses
  splits. With a random split 75 % of test images have a near-twin in train; the measured inflation was only
  ~0.5 points, so do **not** claim the paper's numbers are inflated by leakage.
- Quirks: Pomegranate_Good holds all grayscale and all huge images (shortcut risk → grayscale augmentation used);
  "mixed" = several fruits in one picture, often on grass or blue backgrounds (background shortcut risk);
  the dataset's "Lemon" folders are the lime class.
- Both splits still come from the same photo sessions, so real generalisation can only be shown with **field photos
  from this Pi camera**. That is the main remaining job.

## 3. Models and training (done on Colab, not here)

- Shared backbone → global average pool → two linear heads (`fruit_logits` 5, `quality_logits` 3). ONNX input
  `image`: uint8 RGB, shape [1, 224, 224, 3]; normalisation is inside the model. Outputs also `features` (for CAMs).
- Pre-processing everywhere: centred square crop of the frame → resize to 224×224.
- Experiments: EfficientNet-Lite0 and MobileNetV3-Large (timm, ImageNet-pretrained) with recipe "ours"
  (AdamW, backbone lr 5e-4, heads 3e-3, wd 1e-2, 25 epochs, 1 warm-up + cosine, label smoothing 0.1, balanced
  sampling, batch 64); the paper's CNN from scratch with the paper's recipe (Adam + cyclic LR, 50 epochs), on both the
  group split and a random split. Best epoch chosen on validation; one softmax **temperature per head** fitted on
  validation (calibration).
- Decision rule (`Engine.decide`): joint confidence = p(fruit) × p(quality); below `min_confidence` (0.5 for the
  deployed model, slider "Uncertain below" in the app) → **UNCERTAIN**; else good→ACCEPT, mixed→INSPECT, bad→REJECT.
- **Temperatures are floored at 1.0 in the engine** (Nov 13). The notebook's fit hit its lower bound (0.2) for the fruit
  head because validation fruit accuracy was 100 %, so every answer looked ~100 % sure (a chart scored 99 % "banana /
  good"). With T ≥ 1 correct validation answers still have joint confidence ≥ 0.83. The notebook's search range is already
  fixed to T ∈ [1, 5] (`fit_temperature` in `train_fruitqc.py`) for the next run.
- **UNFAMILIAR** (Nov 13): energy score `-logsumexp(fruit_logits)` above the variant's threshold in `unfamiliar.json`
  (99th percentile of validation → ~1 % of real fruit flagged; 100 % of solid colours / noise / gradients flagged for
  all but the 50 %-pruned models, whose thresholds are ignored). Beats UNCERTAIN. Checkbox "Flag unfamiliar images".
  Field photos may score high too (domain gap) — the score is logged per capture so the limit can be re-judged.

## 4. Compression

- **INT8**: ONNX Runtime static quantization, QDQ, S8S8, Percentile 99.99 calibration on 256 training images.
  INT8 accuracy measured on Colab's x86 CPUs is **wrong** (saturation without VNNI): always measure on ARM (Mac or
  this Pi). `benchmark.py --testset` writes `bundle/device_eval.json`, which the app shows.
- **Pruning**: structured channel pruning (Torch-Pruning, L2 magnitude), 30 % and 50 %, one-shot, then a 10-epoch
  fine-tune. Costs much more accuracy than INT8.

## 5. Explainability

- Because the heads are linear on pooled features, Grad-CAM and Grad-CAM++ have a **closed form**: weights come
  from the head matrix (`*_heads.npz`) and the `features` output; no backward pass. Verified equal to autograd
  Grad-CAM. Map is 7×7, upsampled and overlaid with a JET colour map.
- Real advantage to claim: works with inference-only runtimes, INT8 models and NPUs. Do not claim a big compute
  saving (backward pass at the last layer is cheap anyway).
- The paper CNN's heatmaps light up borders and grass; ours stay on the fruit (good thesis figure).

---

## 6. The app

Start: `run.sh` → `streamlit run app.py -- --bundle bundle --source $FRUITQC_SOURCE`.
App arguments: `--bundle`, `--source`, `--threads` (default cores − 1), `--captures` (default `captures`).

**Project switch** (sidebar, under the language; `--project thesis|paper`, `FRUITQC_PROJECT` in `local.env`, Dec 7):
"Graduation project" is everything below. "Paper (ACCEE 2027)" (`paper.py`, `paper_page.py`) captures the field set of
Yaman's ACCEE 2027 paper (separate project with Özgün Girgin; its code is `~/Desktop/Academic/project/bildiri/fruitpi_kit`):
fruit ID (AP/BN/OR/PR + number) → lights L1–L3 × backgrounds B1–B2 × 4 angles, no prediction shown (annotators label
per fruit later), same-day warning per fruit. Files: `pi_app/captures_paper/images/<ID>/…` + `capture_log.csv` in
fruitpi_kit's format; git-ignored, included in the `pi-data` backup. Never mix it with `captures/`.

Modes (sidebar "Input"):
1. **Guided capture** (default): live preview → **Capture** → result (labels, confidences, two heatmaps) →
   **Continue** (prediction was right, logged `accepted`), **Redo** (logged `retaken`, not labelled),
   **Mark as wrong** → choose true fruit + quality (logged `corrected`; "other" = not one of the 5 fruits).
2. **Live camera**: grades every frame continuously, with smoothing.
3. **Upload images**, 4. **Browser snapshot** (phone camera through the browser).

Sidebar (top to bottom): language switch English / Türkçe (`--lang`, `FRUITQC_LANG` in `local.env`; texts live in
`i18n.py`, the log and folder names stay English), Input mode, **Capture conditions** (session / light / background,
expanded), camera source text box, "Swap red/blue", **↻ Restart camera**, expander **"Colour & exposure"** (⚪ Calibrate
white / Automatic / exposure compensation −2…+2, saved in `pi_app/camera.json`), expander "Model & heatmaps" (variant,
Grad-CAM / Grad-CAM++, opacity, uncertainty threshold, unfamiliar check), "Photos & log" (download).
Result screen: three pictures across the width, verdict card beside the probability bars, one caption with timings.
Radio/selectbox widgets with translated options go through `choice()` (key includes the language, value kept in
`session_state["val_<name>"]`), because the browser keeps stale option labels otherwise.

Camera source specs: `auto` (Pi Camera if found, else webcam) · `picamera` · `picamera:noir` · `webcam[:N]` ·
`folder:/path` (cycles through images; useful for testing without the camera).

Internals worth knowing:
- `LiveWorker` owns the camera in a background thread; the page only reads `latest_frame()` / `snapshot()`.
  It is a `st.cache_resource`, so **it is shared by all browser tabs/viewers** and keeps running across page reloads.
  Two people using the dashboard at once share the camera but each has their own capture state.
- Refreshing images are embedded as data-URI JPEGs (`img_html()`), not `st.image`, because per-frame media files
  were aborted and the preview stayed blank. Preview fragment refreshes every 0.3 s, live mode 0.4 s.
- `SessionLog` columns in `captures/session_log.csv`:
  `time, capture_id, decision, model, pred_fruit, pred_fruit_conf, pred_quality, pred_quality_conf, joint_conf,
  action, uncertain, unfamiliar, unfamiliar_score, true_fruit, true_quality, fruit_correct, quality_correct, model_ms,
  image, full_image, session, light, background, camera, mode`. An older CSV is upgraded in place on the first new
  row (backup `session_log.csv.bak-<time>`). `all/<id>_full.jpg` is the whole camera frame. The sidebar's
  "Capture conditions" fill session/light/background — **split field photos by `session` when fine-tuning**.
  "Collect field images" in Live mode writes to the same log. `log.orphans()` lists captures without a decision.
- Tabs: the worker is shared; each tab sends `heartbeat(session_id, analyze)` and the model runs on every frame while
  any live tab is open. Stop in one tab does not stop the camera for another.
  Accepted and corrected captures are also copied to `captures/<true_fruit>_<true_quality>/`, which is exactly the
  layout `benchmark.py --field captures` reads. Retaken and "other" captures stay only in `all/`.

## 7. Operating the Pi

- Dashboard: http://<pi-ip>:8501 on the LAN, http://100.86.148.39:8501 over Tailscale (Mac is 100.71.100.58).
- Restart after code changes: `sudo systemctl restart fruitqc`. **sudo needs Yaman's password: ask him to type it.
  Never try to obtain, guess, store or bypass it.**
- Status / logs: `systemctl status fruitqc --no-pager`, `journalctl -u fruitqc -n 100 --no-pager`.
  A healthy start prints `camera: sensor mode (1640, 1232), 10-bit, output (640, 480), tuning noir`.
- **Only one process can use the camera.** "Device or resource busy" means the service holds it. For camera
  experiments ask Yaman to `sudo systemctl stop fruitqc` (and start it again afterwards), or test with
  `--source folder:...`.
- Port 8501 taken (e.g. a manual `./run.sh` still running) makes the service fail: `pkill -f "streamlit run"`, then restart.
- Tests: `cd ~/fruitqc/pi_app && FRUITQC_TEST_BUNDLE=bundle .venv/bin/python -m pytest tests -q` (20+ tests on the Mac).
- Benchmarks: `.venv/bin/python benchmark.py` (speed of all variants), `--field captures` (accuracy on labelled
  field photos), `--testset <fruitnet_clean folder>` (accuracy on the test set; the dataset is not on the Pi).
- The Pi's clock was wrong once after boot; check `date` before trusting timestamps.

### Claude Code at boot (Remote Control from the phone)

- `pi_app/start_claude.sh` starts `claude --remote-control pi-fruitqc` in a detached tmux session named `claude`
  (working dir `~/fruitqc`), after waiting for DNS. It does nothing if that tmux session already exists, so it is safe
  to run by hand. Env overrides: `CLAUDE_TMUX_SESSION`, `CLAUDE_PROJECT_DIR`, `CLAUDE_RC_NAME`, `CLAUDE_WAIT_NET`.
- `pi_app/claude-tmux.service` is a system unit (User=batu, After=network-online.target) that runs the script.
  Remote Control is enabled by the flag, so **no `/remote-control` command is needed after a reboot**; the session
  appears in the Claude app under the name `pi-fruitqc`. Install once (sudo → Yaman types the password):

  ```bash
  sudo cp ~/fruitqc/pi_app/claude-tmux.service /etc/systemd/system/
  sudo systemctl daemon-reload && sudo systemctl enable --now claude-tmux
  ```

- Check: `systemctl status claude-tmux --no-pager`, `tmux ls`, `tmux attach -t claude` (detach with Ctrl-b d).
  If Claude exits, the tmux window stays open with the exit code so the error can be read.
  Stop/restart: `sudo systemctl restart claude-tmux` (kills and recreates the tmux session).
- Claude Code must already be logged in as user `batu` (`~/.claude.json`); the unit cannot do the login.

### Daily backup of the field photos (branch `pi-data`)

- `pi_app/backup_captures.sh` copies `pi_app/captures/` into a second worktree (`~/fruitqc-data`, orphan branch
  `pi-data`: `captures/session_log.csv`, `captures/all/…`, `captures/<fruit>_<quality>/…`), commits only when
  something changed and pushes with the stored credentials. It never deletes anything (rsync without `--delete`).
  `fruitqc-backup.timer` runs it daily at 23:30 (`Persistent=true`: a missed run happens after the next boot).
  Install once (sudo → Yaman types the password):

  ```bash
  sudo cp ~/fruitqc/pi_app/fruitqc-backup.service ~/fruitqc/pi_app/fruitqc-backup.timer /etc/systemd/system/
  sudo systemctl daemon-reload && sudo systemctl enable --now fruitqc-backup.timer
  ```

- Check: `systemctl list-timers fruitqc-backup --no-pager`, `journalctl -u fruitqc-backup -n 20 --no-pager`,
  `git log --oneline origin/pi-data | head`. Run one now: `~/fruitqc/pi_app/backup_captures.sh`.
- The Colab notebook's field-photo section reads this branch (download it as a zip from GitHub or clone it on Drive).

### Camera facts (learned the hard way)

- **White balance and exposure from the dashboard** (Nov 24): "⚪ Calibrate white" measures white paper in the centre
  square and fixes the camera's `ColourGains` (AWB off); "Automatic" returns to AWB; the exposure slider sets
  `ExposureValue`. Stored in `pi_app/camera.json` (next to `app.py`), applied by `LiveWorker` and by `selftest.py`.
  Gains are computed from **linearised** channel means (`white_balance_gains`): the ISP applies them before gamma, so
  ratios of encoded means would half-correct. Nothing is sent to the camera while the settings are at their defaults.
  The logged `camera` field gets a suffix such as `picamera:noir wb=0.72/0.85 ev=-0.50`, so field photos before and after
  a calibration can be separated. Webcam/folder sources get the same correction in software. **Deployed on the Pi Nov 24**
  (new worker verified: warning gone, Calibrate enabled); **the white-paper calibration itself has not been pressed yet**,
  so the panel still says "automatic" and thesis §4.8.2 keeps its [TODO]. The real ISP applies a colour matrix and its own tone curve after the gains, so one
  press may not fully neutralise: press until the numbers stop changing. Deploy order: `git pull` → **`sudo systemctl
  restart fruitqc`** (the cached old worker has no calibration; the page then says so and disables the controls) →
  `selftest.py --no-camera` → white paper → Calibrate → check the page shows no camera warning. Exposure is shared by all
  tabs through `camera.json`; a tab writes it only when its own slider moves (stale tabs are pulled to the file value).
  38 tests pass on the Mac.

- Sensor reports as `imx219` (Camera Module v2 size, fixed focus) but behaves like **NoIR** (no IR filter): with
  the standard tuning everything is magenta, white paper looks pink. Fixed with `picamera:noir`
  (loads `/usr/share/libcamera/ipa/rpi/pisp/imx219_noir.json`), set in `local.env`. Colours are better but still
  a little washed out; under lamps with strong infrared (incandescent, sunlight) expect a remaining tint.
- The 640×480 sensor mode is a **centre crop** (looked zoomed). `pick_sensor_mode()` picks the smallest mode that
  keeps the full sensor area (1640×1232) and the ISP scales it down to 640×480.
- Fixed focus: put the fruit about 25–30 cm from the lens; the model sees only the centre square.
- `capture_array()` with format "RGB888" returns B,G,R order; `PiCameraSource.read()` reverses it.

---

## 8. Results so far

Leak-free test set (2,565 images), measured on ARM. "Both right" = fruit and quality both correct, with 95 % range
from a group bootstrap. Pi times: batch 1, 4 threads, 2026-10-05.

| variant | size | both right [95 %] | fruit F1 | quality F1 | bad caught | Pi 5 ms |
|---|---|---|---|---|---|---|
| **EfficientNet-Lite0 int8 (deployed)** | **3.8 MB** | **99.4 % [98.3, 99.9]** | 0.999 | 0.994 | 99.9 % | **6.9** (24.3 with heatmaps) |
| EfficientNet-Lite0 fp32 | 13.5 MB | 99.5 % [98.4, 99.9] | 1.000 | 0.995 | 99.9 % | 19.7 |
| MobileNetV3-Large int8 | 3.5 MB | 98.9 % [97.9, 99.5] | 0.998 | 0.989 | 98.9 % | 8.9 |
| MobileNetV3-Large fp32 | 11.9 MB | 99.5 % | 1.000 | 0.995 | 99.9 % | 14.1 |
| FruitQ-GradeX CNN int8 | 0.6 MB | 95.5 % | 0.977 | 0.934 | 98.4 % | 7.6 |
| FruitQ-GradeX CNN fp32 | 2.1 MB | 95.2 % | 0.976 | 0.933 | 98.5 % | 19.3 |
| EffNet-Lite0 pruned 30 % int8 | 2.0 MB | 96.1 % | 0.980 | 0.948 | 98.4 % | 4.5 |
| EffNet-Lite0 pruned 50 % int8 | 1.2 MB | 88.8 % | 0.925 | 0.888 | 96.6 % | 3.6 |

- INT8: −0.03 to −0.6 points on ARM, ~3× faster, ~3.5× smaller. Pruning: −3.4 (30 %) and −10.6 (50 %) points of exact match (quality F1 drops more: 5.1 / 10.7).
- Our re-implementation of the paper CNN gets 98.1 % fruit accuracy (paper: 97.7 %) → faithful baseline.
- Deployed model's 16 test errors: 10 pomegranate (one scene + its augmented copies), 4 orange, 1 lime→orange
  (the only fruit error), 1 mixed banana.
- Live loop on the Pi: 11 ms per frame for model + both heatmaps; 30 FPS with the camera (camera-limited).
  CPU stayed under 57 °C, no throttling.

## 9. Timeline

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

- Dec 7: **paper mode** (project switch, see §6) written by a desktop session of the ACCEE paper (folder `özgün`) in a
  separate worktree `../fruitqc-paper`, branch `paper-mode`; 52 tests pass on the Mac; fast-forwarded to `main` (01738c9),
  pulled on the Pi and the service restarted by Yaman; both projects verified in the browser over Tailscale. No paper
  photo taken yet. Pending: paper photos are 640×480 frames (paper text says 1280×960, to be fixed there); the
  same-day warning text is English only.

- Dec 7 (later): **new camera: Raspberry Pi AI Camera (Sony IMX500)**, with IR filter, fixed focus turned by hand
  (no focus motor). `local.env` is now `FRUITQC_SOURCE=picamera` (noir removed); journal shows sensor mode (2028, 1520)
  → 640×480. Pitfall: an open browser tab re-sends its old "Camera source" text after a service restart, so the worker
  came up with `picamera:noir` again; reload the tabs or press ↻ Restart camera after changing `local.env`.
  Focus feature (ba90a53): live sharpness under both previews; lens sweep only for cameras with LensPosition.
  **Pending (Yaman):** fix the camera in place, turn the lens to maximum sharpness at the working distance, then
  ⚪ Calibrate white. Old NoIR field photos have a colour cast: start a new capture session with this camera.

- Dec 8: folders moved on the Mac to `~/Desktop/Academic/project/{bitirme,bildiri}`; one desktop session now runs both
  the thesis and the paper (root `project/CLAUDE.md`). Thesis text updated for the camera change (chapters 03, 04, 05,
  06, 07 and the outline): IMX219 NoIR for the 19 Oct session, AI Camera IMX500 from 7 Dec, manual focus + sharpness
  meter, on-sensor NPU unused; old Camera Module 3 TODOs removed. Still open: `[TODO: distance in cm]` in §3.3.2
  (after Yaman sets the focus) and §4.8.2's calibration TODO. Paper: `fruitpi_kit` installed on the Pi
  (`~/fruitpi_kit`, `~/fruitpi-venv`, ai-edge-litert 2.4.1); the paper-mode capture files were dry-run through the
  whole kit chain on the Mac (`bildiri/fruitpi_kit/tests/smoke_paper_mode.sh`, passes).
- Dec 8 (later): `report/calibration_deployed.py` → `report/results/calibration_deployed.{md,json}` (ARM, test split):
  deployed INT8 at T = 1 has ECE 0.080 fruit / 0.061 quality; at min_confidence 0.5, 4 of 2,565 images are UNCERTAIN
  (catches the only fruit error and 2 of 16 errors), exact match on answered 99.45 % vs 99.38 % all. Used to fill the
  §7.2 and §7.4 TODOs (07_discussion.md). `defence_qa.md`: Q14 now cites the grayscale test (no longer WEAK), Q29 says
  the S8S8 mechanism is observed, not explained. §6.8 rewritten as a skeleton (6.8.1 field set, 6.8.2 before,
  6.8.3 after, 6.8.4 observations) with tables of placeholders, ready for notebook §12 output.
- Dec 8 (loop): `report/heatmap_deletion.py` → `report/results/heatmap_deletion.{md,csv,json}` (ARM, 2,565 test images):
  blurring the top 10 % of Grad-CAM cells drops the predicted probability by 0.103 fruit / 0.086 quality vs 0.004 /
  0.006 for random cells (gap holds at 20 % and 40 %). New thesis §6.6.4; §7.3, Chapter 8 and defence Q30 (no longer
  WEAK) updated. Thesis builds with pandoc. Paper side: `bildiri/etiketleme_kurali_ve_cekim_formu.md` (labelling rule
  draft + capture-day sheet) and an edited copy of the draft docx.
- Dec 8 (evening): paper-mode tip now says calibrate white once only (45ccb63); `run.sh` passes `FRUITQC_PROJECT` as
  `--project` (sourced local.env vars were not exported, 90d02ae). Pi `local.env` has `FRUITQC_PROJECT=paper`: the
  dashboard now starts in paper mode (verified).
  Field fruits shared with the paper (Yaman): apple, banana, orange, pomegranate, pear — **no lime** in the field set
  (thesis must say lime field accuracy is not measured); pear = unseen fruit (UNFAMILIAR check). Paper-mode ID PG = pomegranate.
- Dec 10: **pear dropped from both field sets** (Yaman): not photographed or measured, only used live to show UNFAMILIAR.
  Thesis §3.3.2 and §6.8.1 updated. First paper-mode photos taken today (L1/B1: BN01, AP01, OR01, PG01).
- Dec 22: **thesis field set = the paper's photos (both backgrounds, B1 + B2) + own *mixed* photos** (Yaman; advisor and Özgün
  Hoca agreed). `field/import_paper_photos.py` (branch `pi-data` → `field/captures/`, git-ignored), `field/labels.csv`
  (provisional: 01–06 good, BN07/OR07 bad; Yaman confirms), `field/pairs.csv`, `field/test_field_split.py`. Notebook §12
  now splits by physical fruit (`split_field_groups`), falls back to sessions for old logs. *Mixed* captures: write the fruit IDs
  in the session name ("2026-12-28 AP07 AP13"). First measurement of the deployed INT8 (`report/field_before.py` →
  `report/results/field_before.md`, ARM): both right 56.6 % [42.2, 70.4], pomegranate fruit 0 of 144, 72 % UNFAMILIAR; a tighter crop
  helps orange/apple, not pomegranate. Thesis §3.3, §4.8.3, §6.8, §7.6 text updated.
- Dec 22 (later): **field numbers are now in the thesis as a preliminary result** (§6.8.1–6.8.2, Tables 6.11–6.13, Figures 6.7–6.8,
  abstract, §1.4, Ch. 7–8, defence Q32–Q37). New `report/field_analysis.py` → `report/results/field_analysis.md`: the UNFAMILIAR
  flag does not mark errors (58.5 % right among flagged, 51.8 % among the others), only 51.6 % of the 157 answered photos are right
  (69 of the 76 wrong ones are pomegranates), heatmap peaks sit on the fruit in 99 % but the centre cell alone gives 96 % (weak evidence).
  Chapter 6 tables renumbered (6.4b → 6.5, old 6.5–6.8 → 6.6–6.9, deletion test 6.10). New: appendices A, B, D, E, `thesis/front/`
  (title, declaration, acknowledgements, özet; [TODO]s for Yaman), `build.sh` orders the parts and strips our reference notes.
  After importing new field photos: rerun `field_before.py` + `field_analysis.py`, then update §6.8, abstract, özet, Ch. 7–8.
  Left: Table 6.14 / Figure 6.9 (fine-tuning), distance in cm, Pi RAM, setup photo, department template.
- Dec 22 (evening): **thesis scope changed by Yaman: 4 fruits (apple, banana, orange, pomegranate) × good/bad; lime and *mixed* dropped; field
  photos = the paper's.** The original brief (pasted Oct 2) asks for good/bad and names apple, banana, quince [sic], orange; the five fruits and
  *mixed* were our choice, so "matching the project brief" (§3.1, §8.4) is wrong. No own *mixed* shoot; FruitNet's 648 *mixed* images of the
  4 fruits become a challenge test (not validation). Retraining E1–E4 + pruning on 4×2: **run v2, notebook ready, NOT started**
  (Yaman runs it on Colab, steps in `training/COLAB_v2.md`); the deployed model is still 5×3 (v1). Current INT8 with lime/mixed masked (ARM): FruitNet test 2,184 images both right 99.36 %; field 60.3 % [44.9, 74.5],
  pomegranate 0/144; 81 *mixed* test images: 41 good / 40 bad, 46 % below 0.5 confidence.
  **Label error also in our data**: 15 bananas in apple_good (`IMG20200730…`, train 10 / val 4 / test 1, seen by eye): fix before retraining.
- Dec 22 (run v2 prepared): `train_fruitqc.py` = 4×2 scope + label fix inside the notebook (`apply_scope`; same zip on Drive, splits unchanged:
  9,734 / 2,074 / 2,184 = 13,992, the paper's set), section 9b *mixed* challenge (648 photos), UNFAMILIAR threshold fitted per run (it used
  to fall back to v1's file: same variant names, wrong scale). `data_prep/make_scope.py` → `data/fruitnet_4x2/` for the Mac scripts;
  `benchmark.py`/`fit_unfamiliar.py` match classes by name and refuse the wrong dataset. Dashboard has texts without *mixed* (`*_2` keys);
  tests pass with v1 (59) and a v2 smoke bundle (57 + 2 skipped). Whole notebook smoke-run on the Mac incl. field fine-tuning
  (PyTorch needs the sandbox off). **After v2 arrives:** unzip to `runs/v2/bundle`, `benchmark.py --testset data/fruitnet_4x2`,
  `fit_unfamiliar.py`, adapt `report/*.py` (paths and *mixed*/lime are hard-coded to v1), Pi benchmark, then thesis Ch. 1–8, Tables, özet.
---

## 10. Open problems and next steps (in this order)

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

### 10.7 Thesis work split (from Nov 15: two Mac sessions + the Pi)

`thesis/thesis_outline.md` is the plan; chapters live in `thesis/chapters/NN_name.md`, English only, Markdown
(pandoc: `thesis/build.sh` → `thesis/out/thesis.docx`). Status Nov 23: all of 00–08 + Appendix C drafted, 43 verified
references; what is left needs field data (§6.7–6.8, parts of 7–8 and the Abstract, marked [FIELD RESULT PENDING]). Numbers come from
`report/results/` and `runs/v1/bundle/report/`; never type a number that is not in those files or in §8 here.

| Session | Owns (only these files) | Tasks |
|---|---|---|
| **Terminal session = "helper", named "Gözde"** (second account, `claude` in `~/Desktop/Academic/project/bitirme`) | by default `thesis/chapters/02_background.md`, `thesis/references.md`, `07_discussion.md`; any other file only when the task says so | General assistant to the mac session and to Yaman: literature and verified citations (Chapter 2 first), proof-reading the written chapters (notes, not edits), reviewing code and tests on a branch, dry-running notebook sections in smoke mode, research questions (hardware, papers, tools), small tooling. Takes tasks from Yaman directly or from the mac session by message; reports back by message. |
| **Desktop-app session** ("mac") | `thesis/figures/`, `thesis/build.sh` (pandoc), `thesis/chapters/01,03,04,05,06`, `thesis_outline.md`, this file | Figures 3.1 / 4.1 / dashboard screenshots, pandoc build, edits to the written chapters from Yaman's feedback, §6.7–6.8 when field data arrives |
| **Pi session** (`pi-fruitqc`) | `pi_app/` only | field log analysis, benchmarks (§10.6 tasks 3, 4, 6, 9) |
| Other desktop sessions in the same folder (`yaman_bitirme`, `mac-fork` "btw: tez ingilizce olucak") | nothing: **read-only** unless Yaman gives one a task | answer questions; if given a task, follow the rules below |

**Same-folder rules** (every session whose folder is `~/Desktop/Academic/project/bitirme` shares one working tree and one memory
folder, but not the conversation; a session knows only what is in this file, the memory and git):
- Start: read §9–10 of this file, then `git -C archive/fruitqc status -sb` and `git log --oneline -5`. Files modified but
  not committed belong to another session that is still working: do not edit, revert or commit them; ask Yaman.
- Commit by explicit path (`git add path/to/file`), never `git add -A`, `git add .` or `git commit -a`.
- Never `git stash`, `git reset`, `git checkout -- <file>` or `git clean` in the shared tree.
- Stop: commit your files, add a line to §9 (what changed, what is pending), push.
- The home session is "mac" (desktop app, Remote Control on); hand facts over by SendMessage, keep conclusions here.

Rules: pull before you start (`git pull`), commit only your own files, push after each finished piece; if you must
touch another session's file, say so in the commit message and tell Yaman. The mac session coordinates: when two tasks
collide, the mac session's plan wins; the helper works on a branch (`helper/<topic>`) for anything under `pi_app/` or
`training/`, and the mac session merges. Both Mac sessions may message each other
(ListAgents / SendMessage) to hand over facts, not to delegate blocked actions.

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Whole picture pink/magenta | not using NoIR tuning: check journal for `tuning noir`; `local.env` must exist |
| Picture looks zoomed in | old sources.py without `pick_sensor_mode`; journal must show sensor mode (1640, 1232) |
| Oranges look blue | R/B swapped: tick "Swap red/blue" or check `read()` reversal |
| Preview blank / frozen | press ↻ Restart camera; check journal for camera errors; only one camera user allowed |
| Service `failed` | port 8501 in use or Python error: `journalctl -u fruitqc -n 50 --no-pager` |
| "Device or resource busy" | the service holds the camera; stop it first (needs sudo → Yaman) |
| Dashboard unreachable from the Mac | Pi off/offline, or Tailscale off on either side: `tailscale status` |
| Strange timestamps | Pi clock not synced yet: `date`, `timedatectl` |

## 12. Working rules

- Small, tested changes. Run the tests after editing Python files; restart the service only after they pass.
- **Never delete or rewrite** `captures/` or `session_log.csv`: it is the field dataset. Back up before any
  migration.
- Do not log fake or guessed labels. If unsure what fruit/quality a capture is, use Redo or ask Yaman.
- Do not change system, network or security settings, and do not install system (apt) packages without asking.
  pip installs into `pi_app/.venv` are fine after telling Yaman what and why.
- Keep the old file before replacing it (`cp x.py x.py.bak` or `~/fruitqc/backup_*/`).
- When reporting numbers, say where they were measured (Mac ARM, Pi, Colab x86) and on which data
  (FruitNet test set vs field photos).
- At the end of a work session, update §9 (timeline) and §10 (open problems) of this file.
