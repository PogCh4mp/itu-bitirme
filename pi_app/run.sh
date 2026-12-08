#!/usr/bin/env bash
# Start the dashboard on port 8501, reachable from other devices on the network.
#   ./run.sh                       uses ./bundle and the Pi Camera
#   FRUITQC_BUNDLE=~/fruitqc_bundle.zip ./run.sh --source webcam
# Per-device settings go in local.env next to this file, e.g. a NoIR camera that shows a pink cast:
#   FRUITQC_SOURCE=picamera:noir
#   FRUITQC_LANG=tr                 language the dashboard starts in (en | tr)
#   FRUITQC_PROJECT=paper           project the dashboard starts in (thesis | paper)
set -euo pipefail
cd "$(dirname "$0")"
[ -f local.env ] && . ./local.env
exec .venv/bin/streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true \
    -- --bundle "${FRUITQC_BUNDLE:-bundle}" --source "${FRUITQC_SOURCE:-auto}" --lang "${FRUITQC_LANG:-en}" --project "${FRUITQC_PROJECT:-thesis}" "$@"
