Device: Raspberry Pi 5 Model B Rev 1.1, 4 CPUs, onnxruntime 1.30.0, 4 threads, 100 runs. CPU 46.3 → 56.75 °C, throttled: throttled=0x0. Test exact match measured by the training notebook / device_eval.json.

| variant | params (M) | MACs (G) | size (MB) | peak RAM (MB) | latency (ms) | p95 (ms) | FPS | with heatmaps (ms) | test exact match |
|---|---|---|---|---|---|---|---|---|---|
| effnet_lite0_fp32 | 3.38 | 0.390 | 13.5 | 104 | 19.7 | 20.6 | 50.8 | 36.7 | 0.995 |
| effnet_lite0_int8 | 3.38 | 0.390 | 3.8 | 93 | 6.9 | 7.5 | 144.1 | 24.3 | 0.994 |
| mobilenetv3_fp32 | 4.21 | 0.216 | 11.9 | 103 | 14.1 | 14.6 | 70.9 | 31.3 | 0.995 |
| mobilenetv3_int8 | 4.21 | 0.216 | 3.5 | 93 | 8.9 | 9.4 | 112.5 | 26.0 | 0.989 |
| paper_cnn_fp32 | 0.53 | 0.752 | 2.1 | 94 | 19.3 | 22.3 | 51.9 |  | 0.952 |
| paper_cnn_int8 | 0.53 | 0.752 | 0.6 | 88 | 7.6 | 8.2 | 131.1 |  | 0.955 |
| effnet_lite0_p30_fp32 | 1.63 | 0.184 | 6.5 | 96 | 11.2 | 13.4 | 89.6 | 28.2 | 0.961 |
| effnet_lite0_p30_int8 | 1.63 | 0.184 | 2.0 | 87 | 4.5 | 5.2 | 221.3 | 21.3 | 0.961 |
| effnet_lite0_p50_fp32 | 0.90 | 0.106 | 3.6 | 89 | 7.7 | 9.2 | 129.7 | 24.9 | 0.895 |
| effnet_lite0_p50_int8 | 0.90 | 0.106 | 1.2 | 86 | 3.6 | 3.7 | 281.4 | 21.1 | 0.888 |
