Device: Darwin arm64, 8 CPUs, onnxruntime 1.30.0, 4 threads, 50 runs. CPU None → None °C, throttled: None. Test exact match measured on this device.

| variant | params (M) | MACs (G) | size (MB) | peak RAM (MB) | latency (ms) | p95 (ms) | FPS | with heatmaps (ms) | test exact match |
|---|---|---|---|---|---|---|---|---|---|
| effnet_lite0_fp32 | 3.38 | 0.390 | 13.5 | 119 | 6.0 | 6.4 | 166.5 | 12.9 | 0.995 |
| effnet_lite0_int8 | 3.38 | 0.390 | 3.8 | 111 | 1.8 | 2.1 | 563.8 | 8.3 | 0.994 |
| mobilenetv3_fp32 | 4.21 | 0.216 | 11.9 | 120 | 3.9 | 4.2 | 258.1 | 10.5 | 0.995 |
| mobilenetv3_int8 | 4.21 | 0.216 | 3.5 | 109 | 2.3 | 3.1 | 431.4 | 8.9 | 0.989 |
| paper_cnn_fp32 | 0.53 | 0.752 | 2.1 | 96 | 4.7 | 5.3 | 213.0 |  | 0.952 |
| paper_cnn_int8 | 0.53 | 0.752 | 0.6 | 90 | 1.9 | 2.2 | 521.6 |  | 0.955 |
| effnet_lite0_p30_fp32 | 1.63 | 0.184 | 6.5 | 117 | 3.7 | 4.1 | 268.0 | 10.4 | 0.961 |
| effnet_lite0_p30_int8 | 1.63 | 0.184 | 2.0 | 104 | 1.3 | 1.5 | 799.1 | 7.7 | 0.961 |
| effnet_lite0_p50_fp32 | 0.90 | 0.106 | 3.6 | 107 | 2.6 | 2.8 | 387.0 | 9.1 | 0.895 |
| effnet_lite0_p50_int8 | 0.90 | 0.106 | 1.2 | 104 | 1.0 | 1.1 | 959.6 | 7.4 | 0.888 |
