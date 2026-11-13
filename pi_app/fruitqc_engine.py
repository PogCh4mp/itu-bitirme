"""FruitQC inference engine: ONNX Runtime model + closed-form dual Grad-CAM.

Needs only numpy, Pillow and onnxruntime (no PyTorch / OpenCV), so it runs on a Raspberry Pi
next to picamera2 without numpy version conflicts.

The heads of the deployable models are linear on globally-averaged features, so Grad-CAM and
Grad-CAM++ are computed from the model's `features` output and the head weights in the bundle —
no gradients, which is what lets them work with inference-only runtimes and INT8 models.
"""

import json
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ACTIONS = {"good": "ACCEPT", "mixed": "INSPECT", "bad": "REJECT"}
QUALITY_HELP = {
    "good": "fresh fruit, no visible defects",
    "mixed": "a batch with both good and bad fruit",
    "bad": "rotten, bruised or damaged fruit",
}
UNFAMILIAR_HELP = "Doesn't look like one of the fruits the model knows. If there is a fruit, label it — that is the data the model needs."


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def energy_score(logits):
    """Unfamiliarity of an image: -logsumexp of the fruit logits (Liu et al. 2020, "energy-based OOD").

    The network is far more confident on fruit than on anything else, so the raw logits are large for fruit and small for
    walls, charts or an empty table. Higher = less familiar. Thresholds per variant come from fit_unfamiliar.py."""
    z = np.asarray(logits, dtype=np.float64)
    m = z.max()
    return float(-(m + np.log(np.exp(z - m).sum())))


def cam_maps(A, W, method="gradcam", eps=1e-7):
    """Closed-form Grad-CAM / Grad-CAM++ for a linear head on average-pooled features.
    A: [K, h, w] features of one image, W: [C, K] head weights -> [C, h, w] maps (unnormalised).
    Same formula as the training notebook, which checks it against autograd."""
    K, h, w = A.shape
    flat = A.reshape(K, -1).astype(np.float64)
    g = W.astype(np.float64) / (h * w)  # [C, K] = d logit_c / d A_k (same at every pixel)
    if method == "gradcam":
        weights = g
    elif method == "gradcampp":
        s = flat.sum(1)
        weights = (h * w) * np.maximum(g, 0) * g**2 / (2 * g**2 + s[None] * g**3 + eps)
    else:
        raise ValueError(method)
    return np.maximum(weights @ flat, 0).reshape(-1, h, w).astype(np.float32)


def normalize_map(m):
    m = m - m.min()
    peak = m.max()
    return m / peak if peak > 0 else m


def jet(x):
    """Jet colormap for values in [0, 1] -> float RGB in [0, 1]."""
    x = x[..., None]
    return np.clip(1.5 - np.abs(4 * x - np.array([3.0, 2.0, 1.0])), 0, 1)


JET_LUT = (jet(np.linspace(0, 1, 256)) * 255).astype(np.uint8)  # [256, 3]


def overlay(img, heat, alpha=0.45):
    """img: uint8 [H, W, 3]; heat: [h, w] in [0, 1] -> uint8 [H, W, 3] with a jet heatmap blended on top.
    Upsampling, colouring and blending stay in uint8 / Pillow's C code: a few ms per frame on a Pi."""
    H, W = img.shape[:2]
    up = Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    colored = Image.fromarray(JET_LUT[np.asarray(up)])
    return np.asarray(Image.blend(Image.fromarray(img), colored, alpha))


def center_square(im):
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s))


class Bundle:
    """The training notebook's output: bundle.json + models/*.onnx + models/*_heads.npz."""

    def __init__(self, path):
        path = Path(path).expanduser()
        if path.suffix == ".zip":
            target = path.with_suffix("")
            if not (target / "bundle.json").exists():
                with zipfile.ZipFile(path) as z:
                    z.extractall(target)
            path = target
        if not (path / "bundle.json").exists():
            raise FileNotFoundError(f"no bundle.json in {path}")
        self.root = path
        self.meta = json.loads((path / "bundle.json").read_text())
        self.fruits = self.meta["labels"]["fruits"]
        self.qualities = self.meta["labels"]["qualities"]
        self.size = self.meta["input"]["shape"][1]
        self.variants = {v["name"]: v for v in self.meta["variants"]}
        self.recommended = self.meta["recommended"]
        # Accuracy re-measured on an ARM CPU (benchmark.py --testset) replaces the export machine's numbers: INT8
        # results on x86 Colab CPUs can be far off from what the Pi gets.
        self.device_eval = None
        if (path / "device_eval.json").exists():
            self.device_eval = json.loads((path / "device_eval.json").read_text())
            for name, metrics in self.device_eval["test"].items():
                if name in self.variants:
                    self.variants[name]["test"] = metrics
            self.recommended = self.device_eval["recommended"]
        # Per-variant thresholds for the "unfamiliar image" check (fit_unfamiliar.py). Without the file the check is off.
        self.unfamiliar = {}
        if (path / "unfamiliar.json").exists():
            fitted = json.loads((path / "unfamiliar.json").read_text())["variants"]
            # Keep only thresholds that actually separate non-fruit from fruit (the 50 %-pruned models flag none of the
            # synthetic non-fruit images, so for them the check would only ever flag real fruit).
            self.unfamiliar = {n: v for n, v in fitted.items()
                               if np.mean(list(v.get("synthetic_flagged", {"ok": 1.0}).values())) >= 0.5}

    def explainable_variants(self):
        """Variants with closed-form heatmaps (the paper's CNN is only kept for benchmarking)."""
        return [n for n, v in self.variants.items() if v["closed_form_cam"]]


@dataclass
class Decision:
    fruit: str
    quality: str
    fruit_conf: float
    quality_conf: float
    confidence: float  # p(fruit) * p(quality)
    uncertain: bool
    action: str  # ACCEPT / INSPECT / REJECT, or UNCERTAIN / UNFAMILIAR
    unfamiliar: bool = False  # the image doesn't look like any fruit the model knows (energy above the threshold)
    unfamiliar_score: float | None = None


@dataclass
class Analysis:
    decision: Decision
    fruit_probs: np.ndarray
    quality_probs: np.ndarray
    crop: Image.Image  # full-resolution square crop (what the model saw, before resizing)
    fruit_map: np.ndarray | None  # normalised [h, w] heatmaps, None for models without closed-form CAM
    quality_map: np.ndarray | None
    infer_ms: float
    explain_ms: float  # heatmaps (+ overlays once rendered)
    image: np.ndarray | None = None  # display-size crop and overlays, filled by render_overlays()
    fruit_overlay: np.ndarray | None = None
    quality_overlay: np.ndarray | None = None
    alpha: float | None = None


class Engine:
    def __init__(self, bundle, variant=None, threads=None):
        self.bundle = bundle
        self.variant = variant or bundle.recommended
        v = bundle.variants[self.variant]
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 2) - 1)  # leave a core for camera + UI
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(bundle.root / v["onnx"]), so, providers=["CPUExecutionProvider"])
        self.heads = None
        if v.get("heads"):
            h = np.load(bundle.root / v["heads"])
            self.heads = (h["fruit_W"], h["quality_W"])
        # Calibration may only soften the probabilities, never sharpen them. The notebook's temperature search ran into its
        # lower bound (0.2) for the fruit head because validation fruit accuracy was 100 %; that made every answer look
        # ~100 % sure (a chart scored 99 % "banana / good"). With T >= 1 correct validation answers still have a joint
        # confidence of 0.83 or more, so the 0.5 "uncertain" threshold keeps working.
        self.t_fruit = max(1.0, v["temperature"]["fruit"])
        self.t_quality = max(1.0, v["temperature"]["quality"])
        self.min_confidence = v["min_confidence"]
        self.unfamiliar_threshold = bundle.unfamiliar.get(self.variant, {}).get("threshold")

    def prepare(self, image):
        """PIL image or RGB uint8 array -> (square crop, model input [1, S, S, 3] uint8)."""
        im = image if isinstance(image, Image.Image) else Image.fromarray(np.ascontiguousarray(image))
        sq = center_square(im.convert("RGB"))
        x = np.asarray(sq.resize((self.bundle.size, self.bundle.size), Image.BILINEAR))[None]
        return sq, np.ascontiguousarray(x)

    def predict(self, x):
        """-> fruit probabilities, quality probabilities (temperature-calibrated), features [K, h, w], ms, energy score."""
        t0 = time.perf_counter()
        lf, lq, A = self.session.run(["fruit_logits", "quality_logits", "features"], {"image": x})
        ms = (time.perf_counter() - t0) * 1000
        return softmax(lf[0] / self.t_fruit), softmax(lq[0] / self.t_quality), A[0], ms, energy_score(lf[0])

    def heatmaps(self, features, fruit_idx, quality_idx, method="gradcam"):
        """Normalised [h, w] maps for the chosen fruit and quality classes, or (None, None)."""
        if self.heads is None:
            return None, None
        Wf, Wq = self.heads
        return (normalize_map(cam_maps(features, Wf[fruit_idx:fruit_idx + 1], method)[0]),
                normalize_map(cam_maps(features, Wq[quality_idx:quality_idx + 1], method)[0]))

    def decide(self, fruit_probs, quality_probs, min_confidence=None, energy=None, check_unfamiliar=True):
        """UNFAMILIAR (energy above the variant's threshold) beats UNCERTAIN (low joint confidence) beats the quality action."""
        threshold = self.min_confidence if min_confidence is None else min_confidence
        f, q = int(fruit_probs.argmax()), int(quality_probs.argmax())
        conf = float(fruit_probs[f] * quality_probs[q])
        quality = self.bundle.qualities[q]
        uncertain = conf < threshold
        unfamiliar = bool(check_unfamiliar and energy is not None and self.unfamiliar_threshold is not None
                          and energy > self.unfamiliar_threshold)
        action = "UNFAMILIAR" if unfamiliar else "UNCERTAIN" if uncertain else ACTIONS[quality]
        return Decision(self.bundle.fruits[f], quality, float(fruit_probs[f]), float(quality_probs[q]), conf,
                        uncertain, action, unfamiliar, energy)


class Smoother:
    """Exponential moving average of class probabilities across video frames, so labels don't flicker."""

    def __init__(self, strength=0.6):
        self.strength = strength
        self.state = None

    def update(self, fruit_probs, quality_probs):
        if self.state is None or self.strength <= 0:
            self.state = (fruit_probs, quality_probs)
        else:
            s = self.strength
            self.state = (s * self.state[0] + (1 - s) * fruit_probs, s * self.state[1] + (1 - s) * quality_probs)
        return self.state

    def reset(self):
        self.state = None


def render_overlays(result, alpha=0.45, display=384):
    """Draw the display image and both heatmap overlays (kept separate so a video loop can skip it)."""
    t0 = time.perf_counter()
    result.image = np.asarray(result.crop.resize((display, display), Image.BILINEAR))
    if result.fruit_map is not None:
        result.fruit_overlay = overlay(result.image, result.fruit_map, alpha)
        result.quality_overlay = overlay(result.image, result.quality_map, alpha)
    result.alpha = alpha
    result.explain_ms += (time.perf_counter() - t0) * 1000
    return result


def analyze(engine, image, method="gradcam", alpha=0.45, min_confidence=None, display=384, smoother=None, render=True,
            check_unfamiliar=True):
    """Full pipeline for one image or video frame: predict, decide, heatmaps (+ overlays if render)."""
    sq, x = engine.prepare(image)
    fruit_probs, quality_probs, features, infer_ms, energy = engine.predict(x)
    if smoother is not None:
        fruit_probs, quality_probs = smoother.update(fruit_probs, quality_probs)
    decision = engine.decide(fruit_probs, quality_probs, min_confidence, energy, check_unfamiliar)
    t0 = time.perf_counter()
    fmap, qmap = engine.heatmaps(features, int(fruit_probs.argmax()), int(quality_probs.argmax()), method)
    result = Analysis(decision, fruit_probs, quality_probs, sq, fmap, qmap, infer_ms, (time.perf_counter() - t0) * 1000)
    return render_overlays(result, alpha, display) if render else result
