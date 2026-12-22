"""Benchmark every model in a FruitQC bundle on this device — run it on the Raspberry Pi for the report.

Each variant runs in a fresh process, so memory numbers don't mix. Per variant:
  load time, peak memory (RSS), model latency (median / p95 / FPS), end-to-end latency
  (crop + resize + model + both heatmaps + overlays) for variants with heatmaps, and — with
  --field DIR — accuracy on your own labelled camera images (saved by the app's "Collect field images").

With --testset DATA (the fruitnet_clean folder) it also measures test-set accuracy on this device and writes
bundle/device_eval.json, which the app then uses for its accuracy figures and recommended model. Do this on an
ARM CPU (the Pi, or an Apple-silicon Mac — INT8 results are identical): INT8 accuracy measured on x86 Colab
CPUs can be far off.

    python benchmark.py --bundle ./bundle [--threads 3] [--runs 200] [--field captures] [--testset fruitnet_clean]
"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fruitqc_engine import Bundle, Engine, analyze  # noqa: E402


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3  # bytes on macOS, KiB on Linux


def cpu_temp():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    return int(p.read_text()) / 1000 if p.exists() else None


def device_info():
    model = Path("/proc/device-tree/model")
    import onnxruntime as ort

    return dict(
        device=model.read_text().strip("\x00") if model.exists() else f"{platform.system()} {platform.machine()}",
        machine=platform.machine(), cpus=os.cpu_count(), python=platform.python_version(), onnxruntime=ort.__version__,
    )


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def field_accuracy(engine, folder):
    """Folder layout written by the app: <folder>/<fruit>_<quality>/*.jpg"""
    b, rows = engine.bundle, []
    for d in sorted(Path(folder).iterdir()):
        if not d.is_dir() or "_" not in d.name:
            continue
        fruit, quality = d.name.rsplit("_", 1)
        if fruit not in b.fruits or quality not in b.qualities:
            continue
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            _, x = engine.prepare(Image.open(img))
            fp, qp, _, _, energy = engine.predict(x)
            rows.append((fruit, quality, engine.decide(fp, qp, energy=energy)))
    if not rows:
        return {}
    fruit_ok = np.array([d.fruit == f for f, _, d in rows])
    quality_ok = np.array([d.quality == q for _, q, d in rows])
    answered = np.array([not d.uncertain and not d.unfamiliar for _, _, d in rows])  # the app would show a plain verdict
    unfamiliar = np.array([d.unfamiliar for _, _, d in rows])
    both = fruit_ok & quality_ok
    return dict(field_n=len(rows), field_fruit_acc=fruit_ok.mean(), field_quality_acc=quality_ok.mean(),
                field_exact=both.mean(), field_answered=answered.mean(), field_unfamiliar=unfamiliar.mean(),
                field_exact_when_answered=both[answered].mean() if answered.any() else float("nan"))


def bench_variant(bundle_root, name, threads, runs, field, queue):
    try:
        bundle = Bundle(bundle_root)
        base_rss = peak_rss_mb()
        t0 = time.perf_counter()
        engine = Engine(bundle, name, threads)
        load_s = time.perf_counter() - t0
        frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        _, x = engine.prepare(frame)
        for _ in range(10):
            engine.predict(x)
        ms = np.array([engine.predict(x)[3] for _ in range(runs)])
        out = dict(variant=name, threads=engine.session.get_session_options().intra_op_num_threads,
                   load_s=load_s, median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                   fps=1000 / float(np.median(ms)))
        if engine.heads is not None:
            for _ in range(5):
                analyze(engine, frame)
            e2e = []
            for _ in range(max(runs // 4, 20)):
                t0 = time.perf_counter()
                analyze(engine, frame)
                e2e.append((time.perf_counter() - t0) * 1000)
            out.update(e2e_median_ms=float(np.median(e2e)), e2e_fps=1000 / float(np.median(e2e)))
        if field:
            out.update(field_accuracy(engine, field))
        out.update(peak_rss_mb=peak_rss_mb(), rss_increase_mb=peak_rss_mb() - base_rss)
        queue.put(out)
    except Exception as e:  # report instead of hanging the parent
        queue.put(dict(variant=name, error=f"{type(e).__name__}: {e}"))


def load_testset(folder, bundle):
    rows, size = [r for r in csv.DictReader(open(Path(folder) / "manifest.csv")) if r["split"] == "test"], bundle.size
    # Match classes by name: the numbers in the manifest follow the dataset's class order, which can differ from the model's
    # (run v1: 5 fruits x 3 qualities, run v2: 4 x 2).
    unknown = sorted({f"{r['fruit']}/{r['quality']}" for r in rows if r["fruit"] not in bundle.fruits or r["quality"] not in bundle.qualities})
    if unknown:
        raise SystemExit(f"{folder} has classes this model does not know: {', '.join(unknown)}. Use the matching dataset "
                         "(v2 models: data/fruitnet_4x2, made by data_prep/make_scope.py).")
    X = np.stack([np.asarray(Image.open(Path(folder) / r["path"]).convert("RGB").resize((size, size), Image.BILINEAR))
                  for r in rows])  # whole image squashed to size x size, as in the training notebook's evaluation
    return X, np.array([bundle.fruits.index(r["fruit"]) for r in rows]), np.array([bundle.qualities.index(r["quality"]) for r in rows])


def macro_f1(y, p, n):
    cm = np.bincount(y * n + p, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return float(f1[cm.sum(1) > 0].mean())


def test_metrics(bundle, name, X, yf, yq):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(bundle.root / bundle.variants[name]["onnx"]), providers=["CPUExecutionProvider"])
    out = [sess.run(["fruit_logits", "quality_logits"], {"image": X[i:i + 32]}) for i in range(0, len(X), 32)]
    pf, pq = np.concatenate([o[0] for o in out]).argmax(1), np.concatenate([o[1] for o in out]).argmax(1)
    good, bad = bundle.qualities.index("good"), bundle.qualities.index("bad")
    extremes = (yq == good) | (yq == bad)
    return dict(exact_match=float(np.mean((pf == yf) & (pq == yq))), fruit_acc=float(np.mean(pf == yf)),
                quality_acc=float(np.mean(pq == yq)), fruit_macro_f1=macro_f1(yf, pf, len(bundle.fruits)),
                quality_macro_f1=macro_f1(yq, pq, len(bundle.qualities)), bad_recall=float(np.mean(pq[yq == bad] == bad)),
                good_bad_swap=float(np.mean(((yq == good) & (pq == bad) | (yq == bad) & (pq == good))[extremes])))


def recommend(bundle, test, max_drop):
    """Same rule as the notebook: fewest MACs among the deployed family's variants within max_drop points of its
    FP32 model (exact match and both macro-F1s), INT8 preferred — but with accuracy measured on this device."""
    family = bundle.meta["deploy_family"]
    base = test.get(f"{family}_fp32")
    if base is None:
        return None
    drop = lambda m: max((base[k] - m[k]) * 100 for k in ("exact_match", "fruit_macro_f1", "quality_macro_f1"))
    ok = [n for n in test if bundle.variants[n]["experiment"].startswith(family) and drop(test[n]) <= max_drop]
    return min(ok, key=lambda n: (bundle.variants[n]["macs"], bundle.variants[n]["precision"] != "int8"))


def fmt(v, spec):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="bundle")
    ap.add_argument("--variants", help="comma-separated subset (default: all)")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (default: same as the app, cores - 1)")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--field", help="folder of labelled camera images saved by the app")
    ap.add_argument("--testset", help="fruitnet_clean folder: measure test accuracy here and write bundle/device_eval.json")
    ap.add_argument("--max-drop", type=float, default=1.0, help="accuracy points a recommended variant may lose")
    ap.add_argument("--out", default="benchmark_results")
    args = ap.parse_args()

    bundle = Bundle(args.bundle)
    names = args.variants.split(",") if args.variants else list(bundle.variants)
    info = dict(device_info(), temp_start_c=cpu_temp(), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"{info['device']} · {info['cpus']} CPUs · onnxruntime {info['onnxruntime']} · {info['temp_start_c']} °C")

    ctx = mp.get_context("spawn")
    results = []
    for name in names:
        q = ctx.Queue()
        p = ctx.Process(target=bench_variant, args=(str(bundle.root), name, args.threads, args.runs, args.field, q))
        p.start()
        r = q.get(timeout=1800)
        p.join()
        v = bundle.variants[name]
        r.update(precision=v["precision"], size_mb=v["size_mb"], params_m=v["params"] / 1e6, macs_g=v["macs"] / 1e9,
                 test_exact_match=v["test"]["exact_match"], heatmaps=v["closed_form_cam"])
        results.append(r)
        if "error" in r:
            print(f"{name:24s} ERROR {r['error']}")
        else:
            print(f"{name:24s} {r['median_ms']:7.1f} ms  p95 {r['p95_ms']:6.1f}  {r['fps']:5.1f} FPS  "
                  f"e2e {fmt(r.get('e2e_median_ms'), '6.1f'):>6s} ms  RAM {r['peak_rss_mb']:5.0f} MB")
    info.update(temp_end_c=cpu_temp(), throttled=throttled())

    test = {}
    if args.testset:
        X, yf, yq = load_testset(args.testset, bundle)
        print(f"\ntest-set accuracy on this device ({len(X)} images):")
        for name in names:
            test[name] = test_metrics(bundle, name, X, yf, yq)
            print(f"{name:24s} exact {test[name]['exact_match']:.4f}  fruit F1 {test[name]['fruit_macro_f1']:.4f}  "
                  f"quality F1 {test[name]['quality_macro_f1']:.4f}  bad recall {test[name]['bad_recall']:.4f}")
        for r in results:
            if r["variant"] in test:
                r["test_exact_match"] = test[r["variant"]]["exact_match"]
        rec = recommend(bundle, test, args.max_drop)
        if rec:
            (bundle.root / "device_eval.json").write_text(json.dumps(dict(
                device=info["device"], onnxruntime=info["onnxruntime"], time=info["time"], n_images=len(X), test=test,
                recommended=rec, recommended_by_export=bundle.meta["recommended"],
                rule=f"fewest MACs among {bundle.meta['deploy_family']} variants within {args.max_drop} points of its FP32 model, INT8 preferred",
            ), indent=2))
            print(f"\nrecommended on this device: {rec} (export machine said {bundle.meta['recommended']}) "
                  f"-> wrote {bundle.root / 'device_eval.json'}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(dict(info=info, results=results, test=test), indent=2, default=float))
    cols = ["variant", "precision", "params_m", "macs_g", "size_mb", "threads", "load_s", "peak_rss_mb", "median_ms", "p95_ms",
            "fps", "e2e_median_ms", "e2e_fps", "test_exact_match", "field_n", "field_exact", "field_answered", "error"]
    with open(out / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    header = ["variant", "params (M)", "MACs (G)", "size (MB)", "peak RAM (MB)", "latency (ms)", "p95 (ms)", "FPS",
              "with heatmaps (ms)", "test exact match"] + (["field exact match (n)"] if args.field else [])
    lines = [f"Device: {info['device']}, {info['cpus']} CPUs, onnxruntime {info['onnxruntime']}, "
             f"{results[0].get('threads', '?')} threads, {args.runs} runs. "
             f"CPU {info['temp_start_c']} → {info['temp_end_c']} °C, throttled: {info['throttled']}. "
             f"Test exact match measured {'on this device' if test else 'by the training notebook / device_eval.json'}.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in results:
        if "error" in r:
            continue
        row = [r["variant"], fmt(r["params_m"], ".2f"), fmt(r["macs_g"], ".3f"), fmt(r["size_mb"], ".1f"),
               fmt(r["peak_rss_mb"], ".0f"), fmt(r["median_ms"], ".1f"), fmt(r["p95_ms"], ".1f"), fmt(r["fps"], ".1f"),
               fmt(r.get("e2e_median_ms"), ".1f"), fmt(r["test_exact_match"], ".3f")]
        if args.field:
            row.append(f"{fmt(r.get('field_exact'), '.3f')} ({r.get('field_n', 0)})")
        lines.append("| " + " | ".join(row) + " |")
    (out / "benchmark.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}/benchmark.md, .csv, .json")


if __name__ == "__main__":
    main()
