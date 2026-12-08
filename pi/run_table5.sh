#!/usr/bin/env bash
# Tablo V (E deneyi) ölçümlerinin hepsini tek seferde, aynı Pi'de ve aynı koşulda çalıştırır.
# Pi üzerinde, kitin kök klasöründen:
#   bash pi/run_table5.sh export results/table5            # gecikme + bellek + sürekli test
#   SUSTAINED=600 CAMERA=60 bash pi/run_table5.sh export results/table5
# Güç ölçümü ölçer başında elle yapılır (aşağıdaki son nota bakın).
#
# Önce: kamerayı/CPU'yu kullanan başka süreç olmamalı. FruitQC panosu çalışıyorsa durdurun:
#   sudo systemctl stop fruitqc        (bitince: sudo systemctl start fruitqc)
set -euo pipefail
cd "$(dirname "$0")/.."
EXPORT=${1:-export}             # <EXPORT>/<model>/model_{fp32,int8}.tflite
OUT=${2:-results/table5}
RUNS=${RUNS:-500}
WARMUP=${WARMUP:-50}
THREADS=${THREADS:-4}
SUSTAINED=${SUSTAINED:-600}     # 0 = atla
CAMERA=${CAMERA:-0}             # >0 ise yalnız INT8 modellerde kamera hattı (s)
PY=${PY:-$HOME/fruitpi-venv/bin/python}
mkdir -p "$OUT"

if systemctl is-active --quiet fruitqc 2>/dev/null; then
  echo "UYARI: fruitqc servisi çalışıyor; ölçümler bozulur. Durdurun: sudo systemctl stop fruitqc" >&2
  [ "${FORCE:-0}" = 1 ] || exit 1
fi

{ date -Is; grep PRETTY /etc/os-release; uname -r; tr -d '\0' < /proc/device-tree/model; echo
  vcgencmd version 2>/dev/null | tail -1; echo "throttled: $(vcgencmd get_throttled 2>/dev/null)"
  echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "fan rpm: $(cat /sys/devices/platform/cooling_fan/hwmon/*/fan1_input 2>/dev/null || echo none)"
  echo "temp start: $(vcgencmd measure_temp 2>/dev/null)"
  "$PY" -m pip show ai-edge-litert numpy pillow 2>/dev/null | grep -E '^(Name|Version)'
  "$PY" -V
  echo "runs=$RUNS warmup=$WARMUP threads=$THREADS sustained=$SUSTAINED camera=$CAMERA"
} > "$OUT/system_info.txt"
cat "$OUT/system_info.txt"

cool() {  # her ölçümden önce CPU'yu 50 °C altına indir (en çok 3 dk)
  for _ in $(seq 36); do
    t=$(cat /sys/class/thermal/thermal_zone0/temp); [ "$t" -lt 50000 ] && return; sleep 5
  done
}

for dir in "$EXPORT"/*/; do
  m=$(basename "$dir")
  for p in fp32 int8; do
    f="$dir/model_$p.tflite"; [ -f "$f" ] || continue
    cool; echo "== $m $p: gecikme ($RUNS)"
    "$PY" pi/benchmark.py --model "$f" --threads "$THREADS" --warmup "$WARMUP" --runs "$RUNS" \
      --out "$OUT/${m}_${p}_latency.json" 2>&1 | grep -v '^INFO'
    if [ "$SUSTAINED" != 0 ]; then
      cool; echo "== $m $p: sürekli $SUSTAINED s"
      "$PY" pi/benchmark.py --model "$f" --threads "$THREADS" --runs 20 --sustained "$SUSTAINED" \
        --out "$OUT/${m}_${p}_sustained.json" 2>&1 | grep -v '^INFO'
    fi
    if [ "$CAMERA" != 0 ] && [ "$p" = int8 ]; then
      cool; echo "== $m $p: kamera hattı $CAMERA s"
      "$PY" pi/benchmark.py --model "$f" --threads "$THREADS" --runs 20 --camera "$CAMERA" --camera-size ${CAMERA_SIZE:-640 480} \
        --out "$OUT/${m}_${p}_camera.json" 2>&1 | grep -v '^INFO'
    fi
  done
done
echo "temp end: $(vcgencmd measure_temp 2>/dev/null)" >> "$OUT/system_info.txt"
echo "Bitti: $OUT"
echo "Güç (ölçer başında, her model için): önce 60 s boşta ortalama gücü okuyun (P_bos), sonra"
echo "  $PY pi/benchmark.py --model <model.tflite> --power-window 60 --p-idle <P_bos> --p-active <okunan> --out $OUT/<m>_<p>_power.json"
