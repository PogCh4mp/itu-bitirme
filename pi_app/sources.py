"""Frame sources (Pi Camera, USB/laptop webcam, image folder) and the background live-inference worker.

Source specs: "auto" | "picamera" | "picamera:noir" | "webcam" | "webcam:<index>" | "folder:<path>"
"auto" uses the Pi Camera when picamera2 finds one, otherwise a webcam.
"picamera:noir" loads the NoIR colour tuning (imx219_noir.json); use it when a NoIR camera shows a pink cast.
"""

import itertools
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from fruitqc_engine import Engine, Smoother, analyze, render_overlays


def pick_sensor_mode(modes):
    """The smallest sensor mode that still uses the whole sensor area.

    Small modes are centre crops: the IMX219's 640x480 mode sees only about 40 % of the full picture's width, which looks like
    a zoom. A binned full-area mode (1640x1232 on that sensor) keeps the whole field of view; the ISP scales it down for us."""
    area = lambda m: m["crop_limits"][2] * m["crop_limits"][3]
    widest = max(area(m) for m in modes)
    return min((m for m in modes if area(m) == widest), key=lambda m: m["size"][0] * m["size"][1])


def tuning_file(token):
    """'noir' -> imx219_noir.json; a full file name is kept as is."""
    return "imx219_noir.json" if token == "noir" else (token if token.endswith(".json") else token + ".json")


class PiCameraSource:
    name = "Pi Camera"

    def __init__(self, size=(640, 480), tuning=None):
        from picamera2 import Picamera2

        # A NoIR camera has no infrared filter; the standard colour tuning then leaves a pink cast.
        self.cam = Picamera2(tuning=Picamera2.load_tuning_file(tuning_file(tuning)) if tuning else None)
        mode = pick_sensor_mode(self.cam.sensor_modes)
        print(f"camera: sensor mode {mode['size']}, {mode['bit_depth']}-bit, output {size}, tuning {tuning or 'standard'}", flush=True)
        # "RGB888" frames come out of capture_array() in B, G, R order -> reversed in read()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": size, "format": "RGB888"}, sensor={"output_size": mode["size"], "bit_depth": mode["bit_depth"]}))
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
    if spec == "picamera" or spec.startswith("picamera:"):
        return PiCameraSource(tuning=spec.split(":", 1)[1] if ":" in spec else None)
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
    """Captures frames in a background thread; with settings["analyze"] it also runs prediction + heatmaps.

    The Streamlit page only reads `snapshot()` / `latest_frame()` and writes `settings`, so the UI never blocks
    the camera, and the model runs as fast as the CPU allows regardless of how often the page refreshes.
    Overlays are rendered lazily in `snapshot()`, so frames nobody looks at cost no drawing time.
    With analyze=False (guided capture) the worker only keeps the latest frame: the model runs on request."""

    VIEWER_TIMEOUT = 6.0  # seconds without a heartbeat before a browser tab counts as gone

    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()  # one per start(): an old loop that is slow to exit can't be revived by a new start()
        self.error = None
        self.source_name = None
        self.state = None
        self.settings = dict(variant=None, method="gradcam", alpha=0.45, min_confidence=None,
                             smoothing=0.6, swap_rb=False, threads=None, analyze=True, check_unfamiliar=True)
        self.viewers = {}  # session id -> (last heartbeat, wants analysis); the camera is shared by every open tab

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive() and not self.stop_event.is_set()

    def update_settings(self, **kw):
        with self.lock:
            self.settings.update(kw)

    def heartbeat(self, viewer, analyze):
        """Called by each page refresh. The model runs on every frame while any live tab is open, so one tab switching to
        the guided screen (which only needs frames) no longer freezes another tab's live grading."""
        now = time.monotonic()
        with self.lock:
            self.viewers[viewer] = (now, analyze)
            self.viewers = {k: v for k, v in self.viewers.items() if now - v[0] < self.VIEWER_TIMEOUT}
            self.settings["analyze"] = any(a for _, a in self.viewers.values())

    def other_viewers(self, viewer):
        now = time.monotonic()
        with self.lock:
            return [k for k, (t, _) in self.viewers.items() if k != viewer and now - t < self.VIEWER_TIMEOUT]

    def start(self, bundle, spec):
        self.stop()
        self.error, self.state = None, None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, args=(bundle, spec, self.stop_event), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
            self.thread = None

    def snapshot(self):
        """Latest result; overlays are drawn here, only for frames someone actually looks at."""
        with self.lock:
            state, alpha = self.state, self.settings["alpha"]
        if state is not None and state["result"] is not None and state["result"].alpha != alpha:
            render_overlays(state["result"], alpha)
        return state

    def latest_frame(self):
        """The newest raw camera frame (RGB uint8 array), or None before the first frame."""
        with self.lock:
            state = self.state
        return None if state is None else state["frame"].copy()

    def _loop(self, bundle, spec, stop_event):
        source = None
        for attempt in range(4):  # the previous loop may still be releasing the camera ("Device or resource busy")
            try:
                source = open_source(spec)
                break
            except Exception as e:
                if attempt == 3 or stop_event.is_set():
                    self.error = f"camera: {e}"
                    stop_event.set()
                    return
                time.sleep(0.5 * (attempt + 1))
        self.source_name = source.name
        engine, smoother, fps, last = None, Smoother(), None, time.perf_counter()
        try:
            while not stop_event.is_set():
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
                result = None
                if s["analyze"]:
                    result = analyze(engine, frame, s["method"], min_confidence=s["min_confidence"], smoother=smoother,
                                     render=False, check_unfamiliar=s["check_unfamiliar"])
                now = time.perf_counter()
                fps = 1 / (now - last) if fps is None else 0.8 * fps + 0.2 / (now - last)
                last = now
                with self.lock:
                    self.state = dict(result=result, frame=frame, fps=fps, variant=variant, source=source.name, time=time.time())
                if not s["analyze"]:
                    time.sleep(0.01)  # preview only: don't spin on sources that return instantly
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            stop_event.set()
            source.close()
