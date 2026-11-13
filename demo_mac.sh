#!/usr/bin/env bash
# Try the FruitQC dashboard on this Mac with demo photos instead of a camera.
#   ./demo_mac.sh                 then open http://localhost:8501   (Ctrl+C to stop)
#   ./demo_mac.sh --source webcam use the Mac's webcam instead of the demo photos
# First run installs the Python packages into ./.venv (about a minute) and picks 15 demo photos
# (one held-out test image per fruit × quality). Captures from the guided flow go to ./demo_captures.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/streamlit ]; then
    echo "setting up .venv (first run only) ..."
    python3 -m venv .venv
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r pi_app/requirements.txt
fi

BUNDLE="${FRUITQC_BUNDLE:-runs/v1/bundle}"
if [ ! -f "$BUNDLE/bundle.json" ]; then
    echo "model bundle not found at $BUNDLE (set FRUITQC_BUNDLE=path/to/bundle)" >&2
    exit 1
fi

if [ ! -d demo_photos ]; then
    .venv/bin/python - <<'PY'
import csv, random, shutil
from pathlib import Path

random.seed(3)
root = Path("data/fruitnet_clean")
rows = [r for r in csv.DictReader(open(root / "manifest.csv")) if r["split"] == "test" and r["is_gray"] == "0"]
by_class = {}
for r in rows:
    by_class.setdefault(f"{r['fruit']}_{r['quality']}", []).append(r)
Path("demo_photos").mkdir()
for name, items in sorted(by_class.items()):
    shutil.copy(root / random.choice(items)["path"], f"demo_photos/{name}.jpg")
print(f"picked {len(by_class)} demo photos -> demo_photos/")
PY
fi

SOURCE_ARGS=(--source folder:demo_photos)
if [ "${1:-}" = "--source" ]; then SOURCE_ARGS=(--source "$2"); fi

exec .venv/bin/streamlit run pi_app/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true \
    --browser.gatherUsageStats false -- --bundle "$BUNDLE" "${SOURCE_ARGS[@]}" --captures demo_captures
