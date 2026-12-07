"""Frame sources (Pi Camera, USB/laptop webcam, image folder) and the background live-inference worker.

Source specs: "auto" | "picamera" | "picamera:noir" | "webcam" | "webcam:<index>" | "folder:<path>"
"auto" uses the Pi Camera when picamera2 finds one, otherwise a webcam.
"picamera:noir" loads the NoIR colour tuning (imx219_noir.json); use it when a NoIR camera shows a pink cast.
"""

import itertools
import json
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


# ---------------------------------------------------------------- camera colour and exposure
# Saved next to this file, so the Pi (run from pi_app/) and the laptop demo (run from the repo root) use the same place.
CAMERA_SETTINGS_FILE = Path(__file__).with_name("camera.json")
DEFAULT_CAMERA = {"colour_gains": None, "exposure_value": 0.0, "lens_position": None}
# colour_gains None = automatic white balance; lens_position None = autofocus (only cameras with a focus motor, e.g. Module 3)


def load_camera_settings(path=None):
    try:
        data = json.loads(Path(path or CAMERA_SETTINGS_FILE).read_text())
    except (OSError, ValueError):
        return dict(DEFAULT_CAMERA)
    gains = data.get("colour_gains")
    gains = (float(gains[0]), float(gains[1])) if gains else None
    lens = data.get("lens_position")
    return {"colour_gains": gains, "exposure_value": float(data.get("exposure_value", 0.0)),
            "lens_position": None if lens is None else float(lens)}


def save_camera_settings(settings, path=None):
    path = Path(path or CAMERA_SETTINGS_FILE)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"colour_gains": list(settings["colour_gains"]) if settings["colour_gains"] else None,
                               "exposure_value": float(settings["exposure_value"]),
                               "lens_position": settings.get("lens_position")}, indent=1))
    tmp.replace(path)


def camera_settings_label(settings):
    """Short text appended to the logged camera source, so field photos taken before and after a calibration can be told apart."""
    parts = []
    if settings.get("colour_gains"):
        parts.append("wb={:.2f}/{:.2f}".format(*settings["colour_gains"]))
    if settings.get("exposure_value"):
        parts.append(f"ev={settings['exposure_value']:+.2f}")
    if settings.get("lens_position") is not None:
        parts.append(f"lens={settings['lens_position']:.2f}")
    return (" " + " ".join(parts)) if parts else ""


def sharpness(frame, region=0.5):
    """Focus measure of the centre square (where the fruit sits): variance of the Laplacian of the grey image.

    Higher = sharper. Only comparable between frames of the same scene and light, which is how it is used: while turning
    a fixed-focus lens, or while the focus sweep moves the lens of a camera that has a motor."""
    f = np.asarray(frame, dtype=np.float32)
    g = f[..., :3].mean(axis=2) if f.ndim == 3 else f
    h, w = g.shape
    s = int(min(h, w) * region)
    top, left = (h - s) // 2, (w - s) // 2
    c = g[top:top + s, left:left + s]
    lap = c[1:-1, :-2] + c[1:-1, 2:] + c[:-2, 1:-1] + c[2:, 1:-1] - 4 * c[1:-1, 1:-1]
    return float(lap.var())


def best_lens_position(measure, lo, hi, steps=15, refine=8):
    """Coarse-to-fine search for the lens position (dioptres) with the sharpest centre.

    `measure(position)` moves the lens, waits for it and returns sharpness(). A coarse sweep over [lo, hi], then a finer
    one around the best coarse step: the focus curve of a fruit at a fixed distance has one clear peak."""
    coarse = [(measure(float(p)), float(p)) for p in np.linspace(lo, hi, steps)]
    _, best = max(coarse)
    step = (hi - lo) / (steps - 1)
    fine = [(measure(float(p)), float(p)) for p in np.linspace(max(lo, best - step), min(hi, best + step), refine)]
    score, best = max(coarse + fine)
    return round(best, 3), score


_SRGB_TO_LINEAR = np.where((v := np.arange(256) / 255.0) <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def srgb_to_linear(frame):
    """uint8 sRGB-encoded pixels -> linear light in [0, 1]."""
    return _SRGB_TO_LINEAR[np.asarray(frame, dtype=np.uint8)]


def linear_to_srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return np.round(enc * 255).astype(np.uint8)


def white_balance_gains(frame, current=(1.0, 1.0), region=0.5):
    """Red and blue gains that make the centre of `frame` neutral (white paper held in front of the camera).

    `current` are the gains the frame was taken with; the result replaces them. The camera applies colour gains to linear
    sensor data, but frames are gamma-encoded, so the channel means are linearised first; ratios of encoded means would
    correct only about half of the cast per press."""
    f = np.asarray(frame)
    h, w = f.shape[:2]
    dh, dw = int(h * (1 - region) / 2), int(w * (1 - region) / 2)
    crop = f[dh:h - dh, dw:w - dw, :3]
    if (crop.max(axis=2) >= 250).mean() > 0.05:
        raise ValueError("the white is over-exposed (clipped); lower the exposure or the light and try again")
    if crop[..., 1].mean() < 60:
        raise ValueError("too dark: hold white paper so it fills the centre square, in good light")
    r, g, b = srgb_to_linear(crop).reshape(-1, 3).mean(0)
    gains = (current[0] * g / max(r, 1e-6), current[1] * g / max(b, 1e-6))
    return tuple(round(float(np.clip(x, 0.25, 8.0)), 3) for x in gains)


def apply_software_controls(frame, colour_gains=None, exposure_value=0.0):
    """White balance and exposure for sources that cannot do it themselves (webcam, folder); identity at the defaults."""
    if not colour_gains and not exposure_value:
        return frame
    r, b = colour_gains or (1.0, 1.0)
    return linear_to_srgb(srgb_to_linear(frame) * np.array([r, 1.0, b]) * 2.0 ** exposure_value)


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
        lens = self.cam.camera_controls.get("LensPosition")  # (min, max, default) on cameras with a focus motor
        self.focus_range = (float(lens[0]), float(lens[1])) if lens and lens[1] > lens[0] else None
        if self.focus_range:
            self.set_focus(None)  # continuous autofocus until a fixed lens position is set

    def set_focus(self, lens_position):
        """None = continuous autofocus; a number = manual focus at that position (dioptres, 1/distance in metres).
        With the camera fixed in place, a manual position keeps every photo equally sharp: autofocus may hunt or lock on
        the background between shots."""
        from libcamera import controls

        if lens_position is None:
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        else:
            self.cam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": float(lens_position)})

    def read(self):
        return self.cam.capture_array("main")[..., ::-1]

    hardware_controls = True  # white balance and exposure are set in the ISP, before gamma, not on the RGB frame

    def apply_controls(self, colour_gains=None, exposure_value=0.0):
        controls = {"ExposureValue": float(exposure_value)}
        if colour_gains:
            controls.update(AwbEnable=False, ColourGains=(float(colour_gains[0]), float(colour_gains[1])))
        else:
            controls["AwbEnable"] = True
        self.cam.set_controls(controls)

    def read_with_gains(self):
        """One frame together with the colour gains it was taken with (for the white calibration)."""
        request = self.cam.capture_request()
        try:
            frame = request.make_array("main")[..., ::-1]
            gains = request.get_metadata().get("ColourGains")
        finally:
            request.release()
        return frame, (tuple(gains) if gains else None)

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
                             smoothing=0.6, swap_rb=False, threads=None, analyze=True, check_unfamiliar=True,
                             colour_gains=None, exposure_value=0.0, lens_position=None)
        self.warning = None  # camera controls that could not be applied (shown in the page, the loop keeps running)
        self.calib_request = False
        self.calib_result = None
        self.focus_request = False
        self.focus_result = None
        self.focus_range = None  # (min, max) lens position of the open camera; None = fixed focus (no motor)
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

    def request_white_calibration(self):
        """Ask the camera loop to measure the next frame (white paper in the centre) and compute new colour gains."""
        with self.lock:
            self.calib_request, self.calib_result = True, None

    def wait_white_calibration(self, timeout=3.0):
        """-> {"gains": (r, b)} or {"error": text}."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                if self.calib_result is not None:
                    return self.calib_result
            time.sleep(0.05)
        with self.lock:
            self.calib_request = False
        return {"error": "the camera did not deliver a frame in time"}

    def request_focus_sweep(self):
        """Ask the camera loop to find the sharpest lens position for whatever is in the centre square now."""
        with self.lock:
            self.focus_request, self.focus_result = True, None

    def wait_focus_sweep(self, timeout=30.0):
        """-> {"lens_position": x, "sharpness": s} or {"error": text}."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self.lock:
                if self.focus_result is not None:
                    return self.focus_result
            time.sleep(0.05)
        with self.lock:
            self.focus_request = False
        return {"error": "the focus sweep did not finish in time"}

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
        self.focus_range = getattr(source, "focus_range", None)
        applied_focus = None  # the camera starts in autofocus (or has no motor)
        engine, smoother, fps, last = None, Smoother(), None, time.perf_counter()
        hardware = getattr(source, "hardware_controls", False)
        applied = (None, 0.0)  # what the camera has been told; nothing is sent while the settings stay at the defaults
        try:
            while not stop_event.is_set():
                with self.lock:
                    s = dict(self.settings)
                    calibrate, self.calib_request = self.calib_request, False
                    sweep, self.focus_request = self.focus_request, False
                variant = s["variant"] or bundle.recommended
                if engine is None or engine.variant != variant:
                    engine = Engine(bundle, variant, s["threads"])
                    smoother.reset()
                wanted = (s["colour_gains"], s["exposure_value"])
                if hardware and wanted != applied:
                    try:
                        source.apply_controls(*wanted)
                        self.warning = None
                    except Exception as e:  # never stop the camera over a control it does not support
                        self.warning = f"camera controls: {type(e).__name__}: {e}"
                    applied = wanted
                if self.focus_range and s["lens_position"] != applied_focus:
                    try:
                        source.set_focus(s["lens_position"])
                    except Exception as e:
                        self.warning = f"focus: {type(e).__name__}: {e}"
                    applied_focus = s["lens_position"]
                if sweep:
                    if not self.focus_range:
                        result = {"error": "this camera has fixed focus (no focus motor): turn the lens by hand while "
                                           "watching the sharpness number, or move the camera to 25-30 cm"}
                    else:
                        try:
                            def measure(p):
                                source.set_focus(p)
                                time.sleep(0.12)  # lens travel
                                for _ in range(2):  # frames already in the pipeline were taken before the move
                                    source.read()
                                return sharpness(source.read())

                            pos, score = best_lens_position(measure, *self.focus_range)
                            result = {"lens_position": pos, "sharpness": score}
                        except Exception as e:
                            result = {"error": f"{type(e).__name__}: {e}"}
                        applied_focus = object()  # force the saved/next setting to be sent again
                    with self.lock:
                        self.focus_result = result
                if calibrate and hardware:
                    try:
                        frame, current = source.read_with_gains()
                        current = current or (1.0, 1.0)
                    except Exception as e:  # report it to the page, keep the camera running
                        with self.lock:
                            self.calib_result = {"error": f"{type(e).__name__}: {e}"}
                        calibrate = False
                        frame, current = source.read(), (1.0, 1.0)
                else:
                    frame, current = source.read(), (1.0, 1.0)  # software gains are applied below, after measuring
                if frame is None:
                    time.sleep(0.05)
                    continue
                if calibrate:
                    try:
                        result = {"gains": white_balance_gains(frame, current)}
                    except ValueError as e:
                        result = {"error": str(e)}
                    with self.lock:
                        self.calib_result = result
                if not hardware:
                    frame = apply_software_controls(frame, *wanted)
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
