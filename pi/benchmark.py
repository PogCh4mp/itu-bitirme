"""Raspberry Pi 5 üzerinde TFLite (LiteRT) ölçümleri (E deneyi).

Ölçülenler:
  1) Gecikme: ısınmadan sonra --runs çıkarımın medyan ve %90'lık değeri (ms)
  2) Bellek: sürecin en yüksek RSS değeri (MB)
  3) Sürekli test (--sustained S): S saniye boyunca çıkarım; saniyede bir CPU sıcaklığı ve frekansı
  4) Güç penceresi (--power-window S): S saniye kesintisiz çıkarım. Bu sırada güç ölçerdeki ORTALAMA gücü okuyun.
     Boştaki güç (P_bos) ve çıkarım sırasındaki güç (P_aktif) girilirse:
        çıkarım başına enerji (mJ) = (P_aktif - P_bos) [W] x süre [s] / çıkarım sayısı x 1000
  5) Kamera hattı (--camera S): Pi kameradan kare al -> ön işle -> çıkarım; uçtan uca kare hızı

Kullanım (Pi üzerinde):
    python pi/benchmark.py --model export/fruitq/model_int8.tflite --runs 500
    python pi/benchmark.py --model export/fruitq/model_int8.tflite --sustained 600
    python pi/benchmark.py --model export/fruitq/model_int8.tflite --power-window 120 --p-idle 2.9
    python pi/benchmark.py --model export/fruitq/model_int8.tflite --camera 60
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FRUITS, IMG_SIZE, QUALITIES, center_square_crop, load_image  # noqa: E402


def make_interpreter(path: str, threads: int):
    try:
        from ai_edge_litert.interpreter import Interpreter
        rt = "ai_edge_litert"
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
            rt = "tflite_runtime"
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
            rt = "tensorflow"
    itp = Interpreter(model_path=path, num_threads=threads)
    itp.allocate_tensors()
    return itp, rt


def read_sys(path: str, scale: float) -> float | None:
    try:
        return float(Path(path).read_text().strip()) / scale
    except (OSError, ValueError):
        return None


def cpu_temp_c() -> float | None:
    return read_sys("/sys/class/thermal/thermal_zone0/temp", 1000.0)


def cpu_freq_mhz() -> float | None:
    return read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000.0)


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB


class Runner:
    def __init__(self, itp):
        self.itp = itp
        self.inp = itp.get_input_details()[0]
        self.outs = {}
        for d in itp.get_output_details():
            n = int(d["shape"][-1])
            self.outs["fruit" if n == len(FRUITS) else "quality" if n == len(QUALITIES) else str(n)] = d["index"]

    def __call__(self, x: np.ndarray) -> dict[str, np.ndarray]:
        self.itp.set_tensor(self.inp["index"], x)
        self.itp.invoke()
        return {k: self.itp.get_tensor(i)[0] for k, i in self.outs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--image", default=None, help="Gerçek bir görüntüyle ölç (yoksa rastgele girdi)")
    ap.add_argument("--sustained", type=float, default=0, help="Sürekli test süresi (s)")
    ap.add_argument("--power-window", type=float, default=0, help="Güç ölçümü için kesintisiz çıkarım süresi (s)")
    ap.add_argument("--p-idle", type=float, default=None, help="Boştaki ortalama güç (W)")
    ap.add_argument("--p-active", type=float, default=None, help="Çıkarım sırasındaki ortalama güç (W)")
    ap.add_argument("--camera", type=float, default=0, help="Kamera hattı süresi (s)")
    ap.add_argument("--camera-size", type=int, nargs=2, default=[1280, 960], metavar=("W", "H"),
                    help="Kamera hattı kare boyutu; saha görüntüleriyle aynı olmalı (FruitQC panosu: 640 480)")
    ap.add_argument("--out", default=None, help="Sonuç JSON dosyası (varsayılan: results/bench_<model>.json)")
    args = ap.parse_args()

    itp, rt = make_interpreter(args.model, args.threads)
    run = Runner(itp)
    x = (load_image(args.image)[None] if args.image
         else np.random.default_rng(0).uniform(0, 255, (1, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32))

    res: dict = {"model": args.model, "runtime": rt, "threads": args.threads,
                 "machine": platform.machine(), "python": platform.python_version(),
                 "temp_start_c": cpu_temp_c()}

    for _ in range(args.warmup):
        run(x)
    lat = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        y = run(x)
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    res.update({"latency_ms_median": float(np.median(lat)), "latency_ms_p90": float(np.percentile(lat, 90)),
                "latency_ms_mean": float(lat.mean()), "fps_model_only": float(1000 / np.median(lat)),
                "runs": args.runs})
    print(f"[{rt}, {args.threads} iş parçacığı] medyan {res['latency_ms_median']:.2f} ms, "
          f"%90 {res['latency_ms_p90']:.2f} ms  (~{res['fps_model_only']:.1f} FPS yalnız model)")
    if args.image:
        print("  tahmin:", {k: (FRUITS if k == "fruit" else QUALITIES)[int(v.argmax())]
                            for k, v in y.items() if k in ("fruit", "quality")})

    if args.sustained > 0:
        print(f"Sürekli test: {args.sustained:.0f} s ...")
        log, n, t_end, next_log = [], 0, time.time() + args.sustained, time.time()
        while time.time() < t_end:
            t0 = time.perf_counter()
            run(x)
            dt = (time.perf_counter() - t0) * 1000
            n += 1
            if time.time() >= next_log:
                log.append({"t": round(args.sustained - (t_end - time.time()), 1), "lat_ms": round(dt, 2),
                            "temp_c": cpu_temp_c(), "freq_mhz": cpu_freq_mhz()})
                next_log += 1.0
        temps = [r["temp_c"] for r in log if r["temp_c"] is not None]
        freqs = [r["freq_mhz"] for r in log if r["freq_mhz"] is not None]
        res["sustained"] = {"seconds": args.sustained, "inferences": n, "log": log,
                            "temp_max_c": max(temps) if temps else None,
                            "freq_min_mhz": min(freqs) if freqs else None}
        print(f"  {n} çıkarım, en yüksek sıcaklık {res['sustained']['temp_max_c'] or 'okunamadı'} °C, "
              f"en düşük frekans {res['sustained']['freq_min_mhz'] or 'okunamadı'} MHz (düşüş = kısma)")

    if args.power_window > 0:
        msg = f"\nGüç ölçümü: ölçeri hazırlayın. Enter'a basınca {args.power_window:.0f} s kesintisiz çıkarım başlar..."
        if sys.stdin.isatty():
            input(msg)
        else:
            print(msg.replace("Enter'a basınca", "şimdi"))
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < args.power_window:
            run(x)
            n += 1
        dur = time.perf_counter() - t0
        p_active = args.p_active
        if p_active is None:
            p_active = float(input("Bu sürede ölçerde okunan ORTALAMA güç (W): ").replace(",", "."))
        p_idle = args.p_idle
        if p_idle is None:
            p_idle = float(input("Boştaki ortalama güç (W) (programlar kapalıyken ölçülen): ").replace(",", "."))
        e_mj = (p_active - p_idle) * dur / n * 1000
        res["power"] = {"window_s": dur, "inferences": n, "p_active_w": p_active, "p_idle_w": p_idle,
                        "energy_per_inference_mj": e_mj, "inferences_per_s": n / dur}
        print(f"  {n} çıkarım / {dur:.1f} s -> çıkarım başına enerji {e_mj:.2f} mJ")

    if args.camera > 0:
        from PIL import Image
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": tuple(args.camera_size), "format": "RGB888"}))
        cam.start()
        time.sleep(1.5)
        n, t_cap, t_pre, t_inf, t0 = 0, 0.0, 0.0, 0.0, time.perf_counter()
        while time.perf_counter() - t0 < args.camera:
            a = time.perf_counter()
            frame = cam.capture_array("main")[..., ::-1]  # Picamera2 "RGB888" -> bellekte BGR; RGB'ye çevir
            b = time.perf_counter()
            img = center_square_crop(Image.fromarray(frame)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            xx = np.asarray(img, dtype=np.float32)[None]
            c = time.perf_counter()
            run(xx)
            d = time.perf_counter()
            t_cap += b - a
            t_pre += c - b
            t_inf += d - c
            n += 1
        cam.stop()
        dur = time.perf_counter() - t0
        res["camera_pipeline"] = {"size": list(args.camera_size), "seconds": dur, "frames": n, "fps": n / dur,
                                  "ms_capture": 1000 * t_cap / n, "ms_preprocess": 1000 * t_pre / n,
                                  "ms_inference": 1000 * t_inf / n}
        print(f"Kamera hattı: {n / dur:.1f} FPS (kare alma {1000 * t_cap / n:.1f} ms, "
              f"ön işleme {1000 * t_pre / n:.1f} ms, çıkarım {1000 * t_inf / n:.1f} ms)")

    res["peak_rss_mb"] = peak_rss_mb()
    res["temp_end_c"] = cpu_temp_c()
    print(f"En yüksek bellek (RSS): {res['peak_rss_mb']:.1f} MB")
    out = Path(args.out or f"results/bench_{Path(args.model).parent.name}_{Path(args.model).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Yazıldı: {out}")


if __name__ == "__main__":
    main()
