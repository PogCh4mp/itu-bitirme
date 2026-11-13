"""Frame sources (Pi Camera, USB/laptop webcam, image folder) and the background live-inference worker.

Source specs: "auto" | "picamera" | "webcam" | "webcam:<index>" | "folder:<path>"
"auto" uses the Pi Camera when picamera2 finds one, otherwise a webcam.
"""

import itertools
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from fruitqc_engine import Engine, Smoother, analyze, render_overlays


class PiCameraSource:
    name = "Pi Camera"

    def __init__(self, size=(640, 480)):
        from picamera2 import Picamera2

        self.cam = Picamera2()
        # "RGB888" frames come out of capture_array() in B, G, R order -> reversed in read()
        self.cam.configure(self.cam.create_video_configuration(main={"size": size, "format": "RGB888"}))
        self.cam.start()
        try:  # Camera Module 3: continuous autofocus
            from libcamera import controls

            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        except Exception:
            pass

    def read(self):
        return self.cam.capture_array("main")[..., ::-1]

    def close(self):
        self.cam.stop()
        self.cam.close()


class WebcamSource:
    """USB or laptop webcam through OpenCV (handy for testing the app on a laptop)."""

    def __init__(self, index=0):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open webcam {index}")
        self.name = f"Webcam {index}"

    def read(self):
        ok, frame = self.cap.read()
        return self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        self.cap.release()


class FolderSource:
    """A camera stand-in for demos and tests: each image in the folder is "held in front of the lens" for `dwell`
    seconds at `fps` frames per second, so smoothing behaves as it does with a real fruit."""

    def __init__(self, path, fps=10.0, dwell=2.5):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(p for p in Path(path).expanduser().rglob("*") if p.suffix.lower() in exts)
        if not files:
            raise RuntimeError(f"no images in {path}")
        self.name = f"Folder ({len(files)} images)"
        self.files = itertools.cycle(files)
        self.period, self.dwell = 1.0 / fps, dwell
        self.next_at = self.switch_at = 0.0
        self.current = None

    def read(self):
        wait = self.next_at - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        now = time.monotonic()
        self.next_at = now + self.period
        if self.current is None or now >= self.switch_at:
            self.current = np.asarray(ImageOps.exif_transpose(Image.open(next(self.files))).convert("RGB"))
            self.switch_at = now + self.dwell
        return self.current

    def close(self):
        pass


def open_source(spec="auto"):
    if spec.startswith("folder:"):
        return FolderSource(spec[len("folder:"):])
    if spec.startswith("webcam"):
        return WebcamSource(int(spec.split(":")[1]) if ":" in spec else 0)
    if spec == "picamera":
        return PiCameraSource()
    if spec == "auto":
        try:
            from picamera2 import Picamera2

            if Picamera2.global_camera_info():
                return PiCameraSource()
        except ImportError:
            pass
        return WebcamSource(0)
    raise ValueError(f"unknown source '{spec}'")


class LiveWorker:
    """Captures frames and runs prediction + heatmaps in a background thread.

    The Streamlit page only reads `snapshot()` and writes `settings`, so the UI never blocks the camera,
    and the model runs as fast as the CPU allows regardless of how often the page refreshes. Overlays are
    rendered lazily in `snapshot()`, so frames nobody looks at cost no drawing time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.running = False
        self.error = None
        self.source_name = None
        self.state = None
        self.settings = dict(variant=None, method="gradcam", alpha=0.45, min_confidence=None,
                             smoothing=0.6, swap_rb=False, threads=None)

    def update_settings(self, **kw):
        with self.lock:
            self.settings.update(kw)

    def start(self, bundle, spec):
        self.stop()
        self.error, self.state = None, None
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(bundle, spec), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None

    def snapshot(self):
        """Latest result; overlays are drawn here, only for frames someone actually looks at."""
        with self.lock:
            state, alpha = self.state, self.settings["alpha"]
        if state is not None and state["result"].alpha != alpha:
            render_overlays(state["result"], alpha)
        return state

    def _loop(self, bundle, spec):
        try:
            source = open_source(spec)
        except Exception as e:
            self.error, self.running = f"camera: {e}", False
            return
        self.source_name = source.name
        engine, smoother, fps, last = None, Smoother(), None, time.perf_counter()
        try:
            while self.running:
                with self.lock:
                    s = dict(self.settings)
                variant = s["variant"] or bundle.recommended
                if engine is None or engine.variant != variant:
                    engine = Engine(bundle, variant, s["threads"])
                    smoother.reset()
                frame = source.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                if s["swap_rb"]:
                    frame = frame[..., ::-1]
                smoother.strength = s["smoothing"]
                result = analyze(engine, frame, s["method"], min_confidence=s["min_confidence"], smoother=smoother, render=False)
                now = time.perf_counter()
                fps = 1 / (now - last) if fps is None else 0.8 * fps + 0.2 / (now - last)
                last = now
                with self.lock:
                    self.state = dict(result=result, fps=fps, variant=variant, source=source.name, time=time.time())
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.running = False
            source.close()
