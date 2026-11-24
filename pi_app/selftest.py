"""One-command health check for the FruitQC Pi: packages, model bundle, model speed, camera, colours, service, captures.

    cd ~/fruitqc/pi_app && .venv/bin/python selftest.py            # on the Pi
    .venv/bin/python selftest.py --source folder:demo_photos        # anywhere, without a camera
    .venv/bin/python selftest.py --no-camera                        # while the dashboard service holds the camera

Prints one OK / WARN / FAIL line per check and exits with 1 if anything FAILed. Safe to run at any time: it only reads.
"""

import argparse
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

STATUS = {"OK": 0, "WARN": 0, "FAIL": 0}


def say(status, check, detail=""):
    STATUS[status] += 1
    print(f"{status:4s} {check:18s} {detail}", flush=True)


def run(cmd):
    """stdout of a shell command, or None when the tool is missing or fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def local_env(folder):
    env = {}
    p = folder / "local.env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def check_packages():
    for mod, label in [("numpy", "numpy"), ("PIL", "Pillow"), ("onnxruntime", "onnxruntime"), ("streamlit", "streamlit")]:
        try:
            m = importlib.import_module(mod)
            say("OK", f"package {label}", getattr(m, "__version__", ""))
        except ImportError as e:
            say("FAIL", f"package {label}", str(e))
    try:
        importlib.import_module("picamera2")
        say("OK", "package picamera2", "present (Pi camera available to the app)")
    except ImportError:
        say("WARN", "package picamera2", "missing — fine on a laptop, not on the Pi")


def check_bundle(path, threads):
    from fruitqc_engine import Bundle, Engine, analyze

    try:
        bundle = Bundle(path)
    except Exception as e:
        say("FAIL", "bundle", f"{path}: {e}")
        return None
    say("OK", "bundle", f"{bundle.root} · {len(bundle.variants)} variants · recommended {bundle.recommended}")
    say("OK" if bundle.device_eval else "WARN", "device_eval.json",
        f"accuracy measured on {bundle.device_eval['device']}" if bundle.device_eval else "missing — test numbers are the export machine's")
    say("OK" if bundle.unfamiliar else "WARN", "unfamiliar.json",
        f"thresholds for {len(bundle.unfamiliar)} variants" if bundle.unfamiliar else "missing — the 'no fruit' check is off (run fit_unfamiliar.py)")
    try:
        engine = Engine(bundle, bundle.recommended, threads)
        frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        analyze(engine, frame)  # warm-up
        t0 = time.perf_counter()
        for _ in range(10):
            r = analyze(engine, frame)
        ms = (time.perf_counter() - t0) * 100
        say("OK" if ms < 150 else "WARN", "model speed", f"{bundle.recommended}: {ms:.0f} ms per frame with heatmaps "
            f"(noise image -> {r.decision.action}; UNFAMILIAR is the right answer when unfamiliar.json exists)")
    except Exception as e:
        say("FAIL", "model", f"{type(e).__name__}: {e}")
    return bundle


def tint_words(mean):
    r, g, b = mean
    if g <= 0:
        return "black"
    notes = []
    if r / g > 1.25 and b / g > 1.15:
        notes.append("MAGENTA cast (NoIR camera without picamera:noir?)")
    elif b / g > 1.3:
        notes.append("blue cast (red/blue swapped?)")
    elif r / g > 1.5:
        notes.append("strong red/orange cast")
    if max(mean) < 40:
        notes.append("very dark (lens covered / no light?)")
    if min(mean) > 235:
        notes.append("over-exposed")
    return ", ".join(notes) if notes else "neutral-ish"


def check_camera(spec):
    from sources import apply_software_controls, camera_settings_label, load_camera_settings, open_source

    cam = load_camera_settings()  # the dashboard's fixed white balance / exposure, so the colour check agrees with it

    try:
        src = open_source(spec)
    except Exception as e:
        msg = str(e)
        if "busy" in msg.lower() or "Device or resource busy" in msg:
            say("WARN", "camera", "in use by another process (the dashboard service?) — stop it or pass --no-camera")
        else:
            say("FAIL", "camera", f"{spec}: {type(e).__name__}: {msg}")
        return
    try:
        hardware = getattr(src, "hardware_controls", False)
        if hardware and (cam["colour_gains"] or cam["exposure_value"]):
            src.apply_controls(cam["colour_gains"], cam["exposure_value"])
        t0 = time.perf_counter()
        frames = [f for f in (src.read() for _ in range(8)) if f is not None]
        if not hardware:
            frames = [apply_software_controls(f, cam["colour_gains"], cam["exposure_value"]) for f in frames]
        dt = time.perf_counter() - t0
        if not frames:
            say("FAIL", "camera", f"{src.name}: no frames")
            return
        f = frames[-1]
        mean = f.reshape(-1, 3).mean(0)
        say("OK", "camera", f"{src.name} · {f.shape[1]}x{f.shape[0]} · {len(frames) / dt:.0f} fps · "
                            f"{camera_settings_label(cam).strip() or 'auto white balance, no exposure offset'}")
        words = tint_words(mean)
        say("OK" if words == "neutral-ish" else "WARN", "colour",
            f"mean RGB {mean[0]:.0f}/{mean[1]:.0f}/{mean[2]:.0f} -> {words}")
        if len(frames) > 2 and np.abs(frames[-1].astype(int) - frames[0].astype(int)).mean() < 0.5 and "folder" not in spec:
            say("WARN", "camera frames", "identical frames — picture may be frozen")
    finally:
        src.close()


def check_service():
    if not shutil.which("systemctl"):
        say("WARN", "service", "no systemctl here (not the Pi)")
    else:
        state = run(["systemctl", "is-active", "fruitqc"]) or "unknown"
        say("OK" if state == "active" else "WARN", "service fruitqc", state)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as r:
            say("OK", "dashboard :8501", r.read().decode().strip())
    except Exception as e:
        say("WARN", "dashboard :8501", f"not answering ({type(e).__name__}) — start the service or ./run.sh")


def check_captures(folder, bundle):
    from guided import SessionLog

    if bundle is None:
        return
    log = SessionLog(folder, bundle.fruits, bundle.qualities)
    rows = log.rows()
    if not rows:
        say("WARN", "captures", f"{folder}: no session_log.csv yet")
        return
    s = log.summary()
    counts = log.field_counts()
    low = [k for k, v in counts.items() if v < 30]
    say("OK", "captures", f"{s['captures']} photos · {s['accepted']} accepted · {s['corrected']} corrected · {s['retaken']} retaken"
        + (f" · {s['exact']:.0%} of {s['labelled']} labelled fully right" if s["labelled"] else "") + f" · last {rows[-1]['time']}")
    say("OK" if not low else "WARN", "field photos", f"{sum(counts.values())} labelled; {len(low)}/{len(counts)} classes under 30"
        + (f" (fewest: {min(counts, key=counts.get)} = {min(counts.values())})" if low else ""))


def check_system():
    say("OK", "machine", f"{platform.node()} · {platform.system()} {platform.machine()} · Python {platform.python_version()}")
    total, used, free = shutil.disk_usage(".")
    say("OK" if free > 1e9 else "WARN", "disk", f"{free / 1e9:.1f} GB free of {total / 1e9:.0f}")
    temp = run(["vcgencmd", "measure_temp"])
    if temp:
        deg = float(temp.split("=")[1].rstrip("'C\n"))
        say("OK" if deg < 75 else "WARN", "cpu temp", f"{deg:.0f} °C")
    thr = run(["vcgencmd", "get_throttled"])
    if thr:
        say("OK" if thr.endswith("0x0") else "WARN", "throttling", thr + ("" if thr.endswith("0x0") else " — under-voltage / overheating happened"))
    ip = run(["tailscale", "ip", "-4"])
    if ip is not None:
        first = ip.splitlines()[0] if ip else ""
        ok = first.count(".") == 3 and first.replace(".", "").isdigit()
        say("OK" if ok else "WARN", "tailscale", first if ok else f"not connected ({first[:60] or 'no address'})")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        say("OK", "lan ip", s.getsockname()[0])
        s.close()
    except OSError:
        say("WARN", "lan ip", "no network route")
    say("OK", "clock", datetime.now().isoformat(timespec="seconds") + ("" if datetime.now().year >= 2026 else " — looks unsynced"))


def main():
    here = Path(__file__).resolve().parent
    env = local_env(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=env.get("FRUITQC_BUNDLE", "bundle"))
    ap.add_argument("--source", default=env.get("FRUITQC_SOURCE", "auto"), help="camera spec, as for the app")
    ap.add_argument("--captures", default="captures")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--no-camera", action="store_true", help="skip the camera checks (e.g. while the service runs)")
    args = ap.parse_args()
    os.chdir(here)

    print(f"FruitQC self-test · {datetime.now():%Y-%m-%d %H:%M} · source {args.source} · local.env {env or '(none)'}\n")
    check_system()
    check_packages()
    bundle = check_bundle(args.bundle, args.threads)
    if args.no_camera:
        say("WARN", "camera", "skipped (--no-camera)")
    else:
        check_camera(args.source)
    check_service()
    check_captures(args.captures, bundle)
    print(f"\n{STATUS['OK']} ok · {STATUS['WARN']} warnings · {STATUS['FAIL']} failures")
    sys.exit(1 if STATUS["FAIL"] else 0)


if __name__ == "__main__":
    main()
