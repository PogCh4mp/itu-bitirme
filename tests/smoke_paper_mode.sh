#!/usr/bin/env bash
# FruitQC panosunun "Bildiri" modunun yazdığı dosyalarla Pi setinin zincirini sınar:
# PaperLog (pi_app/paper.py) -> make_label_sheets -> kappa (+ hakem) -> pi_index -> evaluate -> make_tables field.
# Önce tests/smoke_test.sh çalışmış olmalı (eğitilmiş sahte model ondan gelir). Değerlerin anlamı yoktur.
#   SMOKE_DIR=/tmp/fruitpi_smoke FRUITQC_PI_APP=~/Desktop/Academic/project/bitirme/archive/fruitqc/pi_app \
#     bash tests/smoke_paper_mode.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=3
T=${SMOKE_DIR:-/tmp/fruitpi_smoke}
APP=${FRUITQC_PI_APP:-$HOME/Desktop/Academic/project/bitirme/archive/fruitqc/pi_app}
R=$T/paper_raw L=$T/labels_paper
[ -f "$T/runs/fruitq/best.keras" ] || { echo "Önce: bash tests/smoke_test.sh"; exit 1; }
rm -rf "$R" "$L"

echo "== 1) Pano biçiminde çekim: 8 meyve x 3 ışık x 2 arka plan x 4 açı, 640x480"
python - "$R" "$APP" <<'EOF'
import sys, numpy as np
sys.path.insert(0, sys.argv[2])
from paper import PaperLog, PAPER_LIGHTS, PAPER_BACKGROUNDS, ANGLES
log, rng = PaperLog(sys.argv[1]), np.random.default_rng(0)
for fid in ["AP01", "AP02", "BN01", "BN02", "OR01", "OR02", "PR01", "PR02"]:
    for L in PAPER_LIGHTS:
        for B in PAPER_BACKGROUNDS:
            for a in range(1, ANGLES + 1):
                log.save(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), fid, L, B, a,
                         capturer="yaman", camera="picamera wb=0.70/0.90")
print(len(log.rows()), "satır")
EOF
echo "== 2) Etiket sayfaları, iki etiketleyici (bir anlaşmazlık), kappa, hakem"
python src/make_label_sheets.py --capture-log "$R/capture_log.csv" --root "$R" --out-dir "$L" > /dev/null
python - "$L" <<'EOF'
import sys, pandas as pd
t = pd.read_csv(f"{sys.argv[1]}/labels_template.csv")
t["quality"] = ["bad" if int(f[2:]) % 2 == 0 else "good" for f in t.fruit_id]
t.to_csv(f"{sys.argv[1]}/labels_kayra.csv", index=False)
t.loc[0, "quality"] = "bad" if t.loc[0, "quality"] == "good" else "good"
t.to_csv(f"{sys.argv[1]}/labels_yaman.csv", index=False)
EOF
python src/kappa.py --a "$L/labels_kayra.csv" --b "$L/labels_yaman.csv" --out-dir "$L" | grep -i kappa
python - "$L" <<'EOF'
import sys, pandas as pd
p = f"{sys.argv[1]}/disagreements.csv"; d = pd.read_csv(p); d["final"] = "good"; d.to_csv(p, index=False)
EOF
echo "== 3) Pi indeksi, ince ayar bölmesi, değerlendirme, koşul kırılımı"
python src/pi_index.py --capture-log "$R/capture_log.csv" --agreed "$L/agreed.csv" --adjudicated "$L/disagreements.csv" \
  --out "$T/data/pi_index_paper.csv" --ft-dir "$T/data/splits/pi_ft_paper" | tail -1
python src/evaluate.py --model "$T/runs/fruitq/best.keras" --csv "$T/data/pi_index_paper.csv" --root "$R" \
  --group-col fruit_id --out-dir "$T/results/pi_paper" --n-boot 100 2>/dev/null | tail -3
test "$(tail -n +2 "$T/results/pi_paper/by_condition.csv" | wc -l | tr -d ' ')" = 6
echo "== 4) Tablo II satırları"
python tools/make_tables.py --fmt word field --row "FruitQ=$T/results/pi_paper/metrics.json,$T/results/pi_paper/metrics.json" \
  --cond-zs "$T/results/pi_paper/by_condition.csv" --cond-ft "$T/results/pi_paper/by_condition.csv" | head -3
echo "TAMAM: pano biçimi kitle uyumlu ($T)."
