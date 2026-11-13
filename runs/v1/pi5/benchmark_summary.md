# Raspberry Pi 5 benchmark (run 2026-10-05)

Device: Raspberry Pi 5 Model B Rev 1.1, 4 CPUs, Raspberry Pi OS (Debian 13 trixie, aarch64), Python 3.13.5,
onnxruntime 1.30.0, 4 inference threads, 100 timed runs per model, batch 1, 224x224 input.
CPU temperature 46.3 -> 56.75 C during the run, `get_throttled` = 0x0 (no throttling).
Camera: Raspberry Pi camera detected as imx219 (Camera Module v2, fixed focus).

*Transcribed by hand from the Pi's terminal output; the full machine-readable results
(benchmark.json / .csv / .md) are on the Pi in `~/fruitqc/benchmark_results/`.*

| variant | model (ms) | p95 (ms) | FPS | with crop + heatmaps + overlays (ms) | peak RAM (MB) | load (s) |
|---|---|---|---|---|---|---|
| effnet_lite0_fp32 | 19.7 | 20.6 | 51 | 36.7 | 104 | 0.03 |
| **effnet_lite0_int8 (recommended)** | **6.9** | **7.5** | **144** | **24.3** | **93** | 0.04 |
| mobilenetv3_fp32 | 14.1 | 14.6 | 71 | 31.3 | 103 | 0.03 |
| mobilenetv3_int8 | 8.9 | 9.4 | 113 | 26.0 | 93 | 0.08 |
| paper_cnn_fp32 | 19.3 | 22.3 | 52 | - | 94 | 0.01 |
| paper_cnn_int8 | 7.6 | 8.2 | 131 | - | 88 | 0.01 |
| effnet_lite0_p30_fp32 | 11.2 | 13.4 | 90 | 28.2 | 96 | 0.02 |
| effnet_lite0_p30_int8 | 4.5 | 5.2 | 221 | 21.3 | 87 | 0.04 |
| effnet_lite0_p50_fp32 | 7.7 | 9.2 | 130 | 24.9 | 89 | 0.02 |
| effnet_lite0_p50_int8 | 3.6 | 3.7 | 281 | 21.1 | 86 | 0.04 |

Test accuracy of each variant (2,565 held-out images, measured on ARM): see `../mac_arm64/benchmark.md`.

Live loop with the real camera (LiveWorker, effnet_lite0_int8, prediction + both heatmaps, no drawing):
11.3 ms/frame in a synthetic loop; 30.0 FPS with the camera (the camera's frame rate is the limit).

## Observations
- INT8 is 2.9x faster than FP32 for EfficientNet-Lite0 (19.7 -> 6.9 ms) and 3.5x smaller on disk.
- The FruitQ-GradeX CNN has ~2x the MACs of EfficientNet-Lite0 but runs at nearly the same speed on the Pi
  (19.3 vs 19.7 ms FP32, 7.6 vs 6.9 ms INT8): the speed advantage over the paper is small here;
  the accuracy advantage (99.4% vs 95.5% exact match, INT8) is the main difference.
- Pruning 30% / 50% of channels gives a further 1.5x / 1.9x speed-up (INT8) but costs 3.4 / 10.6 accuracy points.
- Memory use is ~90-105 MB for every model.
