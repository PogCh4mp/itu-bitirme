# FruitQC Pi app

Streamlit dashboard for real-time fruit type + quality grading with dual Grad-CAM explanations,
running on a Raspberry Pi 5 with a Pi Camera. Needs only `onnxruntime`, `numpy`, `Pillow` and
`streamlit` — no PyTorch.

| File | What it does |
|---|---|
| `app.py` | Dashboard: guided capture, live camera, image upload, browser snapshot; verdict (ACCEPT / INSPECT / REJECT / UNCERTAIN / UNFAMILIAR), probabilities, fruit + quality heatmaps |
| `guided.py` | The capture log (`captures/session_log.csv`) and the labelled field photos |
| `fruitqc_engine.py` | Loads the bundle, preprocesses, runs the ONNX model, closed-form Grad-CAM / Grad-CAM++, overlays |
| `sources.py` | Pi Camera / webcam / image-folder sources and the background live worker |
| `benchmark.py` | Latency, memory and (optionally) field accuracy of every model in the bundle — numbers for the report |
| `selftest.py` | One-command health check: packages, model speed, camera and colour cast, service, captures |
| `fit_unfamiliar.py` | Fits the thresholds for the UNFAMILIAR ("no fruit here") check → `bundle/unfamiliar.json` |
| `paper.py`, `paper_page.py` | Second capture mode: a fixed protocol of lights, backgrounds and angles per fruit, without showing a prediction |
| `install_pi.sh`, `run.sh` | Setup and start scripts |
| `backup_captures.sh`, `fruitqc-backup.service`, `fruitqc-backup.timer` | Daily 23:30 backup of `captures/` to the GitHub branch `pi-data` (see §5) |

## 1. Set up the Pi (once)

Raspberry Pi OS 64-bit (Bookworm or newer; used here: Debian 13), camera connected and detected (`rpicam-hello --list-cameras`).

```bash
scp -r pi_app <user>@<pi>.local:~/fruitqc/
scp -r runs/v1/bundle <user>@<pi>.local:~/fruitqc/pi_app/bundle
ssh <user>@<pi>.local
cd ~/fruitqc/pi_app
./install_pi.sh             # add --service to start the dashboard automatically at boot
```

## 2. Run

The default screen is **Guided capture**: a live preview, then **📸 Capture** freezes the picture and runs the
model, then you choose **✅ Continue** (the result is right), **🔁 Redo** (retake) or **✏️ Wrong** (enter the true
label). Every capture is logged to `captures/session_log.csv`; photos with a known true label are also saved under
`captures/<fruit>_<quality>/`, which is what `benchmark.py --field captures` reads. **Live camera** grades every
frame continuously instead.


```bash
./run.sh
```

The **project switch** in the sidebar (`FRUITQC_PROJECT=thesis` or `paper` in `local.env`) changes between guided capture and the fixed protocol
of the shared field photos.

Open `http://<pi>.local:8501` from any phone or laptop on the same network (or `http://localhost:8501`
on the Pi's own screen). Press **Start**.

Other sources: `./run.sh --source webcam` (USB webcam), `./run.sh --source folder:/path/to/images` (demo
without a camera). The sidebar has the language switch (English / Türkçe; start-up default `--lang tr` or
`FRUITQC_LANG=tr` in `local.env`), the input mode, the capture conditions, the camera source and, under
"Model & heatmaps", the model variant, heatmap method, opacity and the "uncertain" threshold. The log, the labels and the
folder names always stay in English whatever the language.

**Check the colours once:** show an orange. If it looks blue, tick **Swap red/blue** in the sidebar.
If white paper looks tinted, open **Colour & exposure**, hold white paper in the centre square and press **⚪ Calibrate
white** (saved in `camera.json`; **Automatic** undoes it). On a black background, an exposure of −0.5 to −1 keeps the
fruit from looking washed out.

**Is everything working?** `.venv/bin/python selftest.py` (add `--no-camera` while the dashboard holds the camera)
prints one OK / WARN / FAIL line per check.

**UNFAMILIAR** means the picture doesn't look like any fruit the model was trained on (empty table, wall, chart).
The limit comes from `bundle/unfamiliar.json` (about 1 % of real fruit photos get flagged). Real fruit flagged as
unfamiliar is useful information: label it with **✏️ Wrong** — those photos are what the next training run needs.

**Capture conditions** (sidebar): give each photo session a name and note light and background. They go into the
log, and photos of one session are kept together when the model is fine-tuned on them.

## 3. Measure on the Pi (for the report)

```bash
.venv/bin/python benchmark.py --bundle bundle --out benchmark_results
```

Writes `benchmark_results/benchmark.md` (table), `.csv` and `.json`: for every variant (including the
FruitQ-GradeX baseline) the model latency, p95, FPS, end-to-end time with both heatmaps, peak memory,
CPU temperature and throttling. Use `--threads 4` to measure with all cores (the app leaves one free).

Add `--testset <dataset>` (`data/fruitnet_clean` for run v1, `data/fruitnet_4x2` for run v2) to also measure test-set accuracy on the device. It writes
`bundle/device_eval.json`, which the app uses for its accuracy figures and recommended model. Always do this
on ARM (the Pi or an Apple-silicon Mac): INT8 accuracy measured on x86 Colab CPUs can be far too low.
`runs/v1/bundle` already contains a `device_eval.json` measured on an M2.

## 4. Field accuracy on your own camera setup

The dataset photos were taken with phones; your camera, lighting and background will differ. To measure
that gap:

1. In live mode, open **Collect field images** in the sidebar, pick the true fruit and quality, and press
   **Save current frame** for each fruit you present (aim for 50–100 per fruit/quality combination).
   Frames go to `captures/<fruit>_<quality>/`.
2. `.venv/bin/python benchmark.py --bundle bundle --field captures`

The table then also shows exact-match accuracy on your own images. The same folder can be used to fine-tune
the model if the gap is large.

## 5. Back up the field photos

`backup_captures.sh` copies `captures/` into a second git worktree (`~/fruitqc-data`, branch `pi-data`), commits only
if something changed (message `captures backup <date> (<n> rows)`) and pushes. It never deletes anything, neither in
`captures/` nor in the backup. On `pi-data` the files are at `captures/session_log.csv`, `captures/all/...`,
`captures/<fruit>_<quality>/...`.

Install the daily timer once (needs sudo):

```bash
sudo cp ~/fruitqc/pi_app/fruitqc-backup.service ~/fruitqc/pi_app/fruitqc-backup.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now fruitqc-backup.timer
```

Check: `systemctl list-timers fruitqc-backup --no-pager`, `journalctl -u fruitqc-backup -n 20 --no-pager`,
`git log --oneline origin/pi-data | head`. Run a backup now: `~/fruitqc/pi_app/backup_captures.sh`.

## Testing on a laptop

```bash
pip install -r requirements-dev.txt
streamlit run app.py -- --bundle path/to/bundle --source webcam      # or folder:PATH
FRUITQC_TEST_BUNDLE=path/to/bundle pytest tests
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `camera: ...` error on Start | `rpicam-hello --list-cameras` must list the camera; close other programs using it |
| Colours wrong | Tick **Swap red/blue** |
| White looks pink/green after `picamera:noir` | **Colour & exposure → ⚪ Calibrate white** with white paper, in the light you shoot in |
| "Calibrate white" says restart | the service still runs the old camera worker: `sudo systemctl restart fruitqc` |
| Whole picture pink / magenta (NoIR camera) | Camera source `picamera:noir`; to keep it after restarts put `FRUITQC_SOURCE=picamera:noir` in `local.env` |
| Always UNCERTAIN | Fill the frame with one fruit (or one batch), even light, plain background; or lower **Uncertain below** |
| Real fruit keeps getting UNFAMILIAR | Expected with a camera the model never saw; untick **Flag unfamiliar images** for the demo, label the photos, and re-fit after fine-tuning |
| Browser snapshot mode has no camera | Browsers only allow the camera on `localhost` or HTTPS; use live mode or upload instead |
| Slow | Pick an `_int8` or pruned model in the sidebar; check `vcgencmd get_throttled` (use a cooler + 5 A supply) |
