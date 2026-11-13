#!/usr/bin/env bash
# One-time setup on Raspberry Pi OS (64-bit, Bookworm or newer).
#   ./install_pi.sh             install
#   ./install_pi.sh --service   also start the dashboard automatically at boot (systemd)
set -euo pipefail
cd "$(dirname "$0")"
DIR="$(pwd)"

# Raspberry Pi OS with desktop already ships picamera2 and venv; only ask for sudo if something is missing.
missing=()
python3 -c "import picamera2" 2>/dev/null || missing+=(python3-picamera2)
python3 -c "import venv, ensurepip" 2>/dev/null || missing+=(python3-venv)
if ((${#missing[@]})); then
    sudo apt update
    sudo apt install -y --no-install-recommends "${missing[@]}"
fi
# --system-site-packages: reuse apt's picamera2 and the numpy it was built against
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import numpy, onnxruntime, streamlit, picamera2; \
print('ok: numpy', numpy.__version__, '| onnxruntime', onnxruntime.__version__, '| streamlit', streamlit.__version__)"
chmod +x run.sh

if [[ "${1:-}" == "--service" ]]; then
    sudo tee /etc/systemd/system/fruitqc.service >/dev/null <<UNIT
[Unit]
Description=FruitQC Streamlit dashboard
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$DIR
ExecStart=$DIR/run.sh
Restart=on-failure

[Install]
WantedBy=multi-user.target
UNIT
    sudo systemctl daemon-reload
    sudo systemctl enable --now fruitqc
    echo "service installed: sudo systemctl status fruitqc"
fi
echo "done — start with ./run.sh, then open http://$(hostname).local:8501"
