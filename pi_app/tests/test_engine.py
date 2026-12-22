"""Engine tests.  pytest tests/            (end-to-end tests need FRUITQC_TEST_BUNDLE=<bundle dir or zip>)"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fruitqc_engine import Bundle, Engine, Smoother, analyze, cam_maps, center_square, energy_score, jet, normalize_map, overlay  # noqa: E402
from sources import FolderSource, LiveWorker  # noqa: E402

BUNDLE = os.environ.get("FRUITQC_TEST_BUNDLE")
needs_bundle = pytest.mark.skipif(not BUNDLE, reason="set FRUITQC_TEST_BUNDLE to a bundle from the training notebook")


def reference_cams(A, W, method, eps=1e-7):
    """pytorch-grad-cam's formulas, fed the explicit per-pixel gradient of a linear head on average pooling."""
    K, h, w = A.shape
    maps = []
    for c in range(W.shape[0]):
        grads = np.broadcast_to((W[c] / (h * w))[:, None, None], A.shape).astype(np.float64)
        if method == "gradcam":
            weights = grads.mean((1, 2))
        else:
            g2, g3 = grads**2, grads**3
            aij = g2 / (2 * g2 + A.sum((1, 2))[:, None, None] * g3 + eps)
            aij = np.where(grads != 0, aij, 0)
            weights = (np.maximum(grads, 0) * aij).sum((1, 2))
        maps.append(np.maximum((weights[:, None, None] * A).sum(0), 0))
    return np.stack(maps)


@pytest.mark.parametrize("method", ["gradcam", "gradcampp"])
def test_closed_form_cam_matches_reference(method):
    rng = np.random.default_rng(0)
    A = rng.uniform(0, 6, (64, 7, 7))  # non-negative like ReLU6 features
    W = rng.normal(0, 0.1, (3, 64))
    np.testing.assert_allclose(cam_maps(A, W, method), reference_cams(A, W, method), rtol=1e-4, atol=1e-7)


def test_normalize_and_jet():
    m = normalize_map(np.array([[1.0, 3.0], [2.0, 5.0]]))
    assert m.min() == 0 and m.max() == 1
    assert np.all(normalize_map(np.zeros((2, 2))) == 0)
    rgb = jet(np.array([0.0, 0.5, 1.0]))
    assert rgb.shape == (3, 3) and rgb[0].argmax() == 2 and rgb[2].argmax() == 0  # blue -> red


def test_overlay_and_crop():
    img = np.zeros((40, 40, 3), np.uint8)
    out = overlay(img, np.ones((7, 7)), alpha=1.0)
    assert out.shape == (40, 40, 3) and out[..., 0].mean() > 100  # max heat is red
    assert center_square(Image.new("RGB", (640, 480))).size == (480, 480)


def test_smoother():
    s = Smoother(0.5)
    s.update(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    f, q = s.update(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(f, [0.5, 0.5])
    s.strength = 0
    f, _ = s.update(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(f, [0.0, 1.0])


@needs_bundle
def test_every_variant_end_to_end():
    bundle = Bundle(BUNDLE)
    assert bundle.recommended in bundle.variants
    frame = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    for name in bundle.variants:
        engine = Engine(bundle, name, threads=2)
        _, x = engine.prepare(frame)
        assert x.shape == (1, bundle.size, bundle.size, 3) and x.dtype == np.uint8
        fp, qp, A, ms, energy = engine.predict(x)
        assert fp.shape == (len(bundle.fruits),) and qp.shape == (len(bundle.qualities),)
        assert abs(fp.sum() - 1) < 1e-5 and abs(qp.sum() - 1) < 1e-5 and ms > 0 and np.isfinite(energy)
        assert engine.t_fruit >= 1 and engine.t_quality >= 1  # calibration may soften, never sharpen
        r = analyze(engine, frame, "gradcampp", display=200)
        assert r.image.shape == (200, 200, 3)
        if name in bundle.explainable_variants():
            assert r.fruit_overlay.shape == r.quality_overlay.shape == (200, 200, 3)
        else:
            assert r.fruit_overlay is None
        assert r.decision.fruit in bundle.fruits and r.decision.quality in bundle.qualities


@needs_bundle
def test_engine_heatmaps_match_full_cam(tmp_path):
    bundle = Bundle(BUNDLE)
    engine = Engine(bundle, bundle.explainable_variants()[0], threads=2)
    _, x = engine.prepare(np.full((300, 300, 3), 128, np.uint8))
    _, _, A, _, _ = engine.predict(x)
    fmap, qmap = engine.heatmaps(A, 1, len(bundle.qualities) - 1, "gradcam")
    np.testing.assert_allclose(fmap, normalize_map(cam_maps(A, engine.heads[0])[1]), atol=1e-6)
    np.testing.assert_allclose(qmap, normalize_map(cam_maps(A, engine.heads[1])[-1]), atol=1e-6)


@needs_bundle
def test_live_worker_with_folder_source(tmp_path):
    for i in range(3):
        Image.fromarray(np.full((120, 160, 3), 60 * i, np.uint8)).save(tmp_path / f"{i}.jpg")
    assert FolderSource(tmp_path, fps=50).read().shape == (120, 160, 3)
    worker = LiveWorker()
    worker.update_settings(threads=2)
    worker.start(Bundle(BUNDLE), f"folder:{tmp_path}")
    import time

    for _ in range(100):
        if worker.snapshot() is not None:
            break
        time.sleep(0.1)
    worker.stop()
    assert worker.error is None
    snap = worker.snapshot()
    assert snap is not None and snap["fps"] > 0 and snap["result"].quality_overlay is not None


@needs_bundle
def test_device_eval_overrides_export_numbers():
    bundle = Bundle(BUNDLE)
    if bundle.device_eval is None:
        pytest.skip("bundle has no device_eval.json")
    assert bundle.recommended == bundle.device_eval["recommended"] in bundle.explainable_variants()
    for name, metrics in bundle.device_eval["test"].items():
        assert bundle.variants[name]["test"] == metrics


def test_energy_score_is_minus_logsumexp():
    z = np.array([2.0, -1.0, 0.5])
    assert abs(energy_score(z) + np.log(np.exp(z).sum())) < 1e-9
    assert energy_score([10.0, 0.0]) < energy_score([1.0, 0.0])  # a confident logit vector is "more familiar"
    assert np.isfinite(energy_score([1000.0, 999.0]))  # no overflow


@needs_bundle
def test_decide_flags_unfamiliar_above_the_threshold():
    bundle = Bundle(BUNDLE)
    engine = Engine(bundle, bundle.explainable_variants()[0], threads=2)
    fp, qp = np.array([0.9, 0.05, 0.03, 0.01, 0.01]), np.array([0.8, 0.1, 0.1])
    engine.unfamiliar_threshold = -3.0
    assert engine.decide(fp, qp, energy=-5.0).action == "ACCEPT"
    d = engine.decide(fp, qp, energy=-1.0)
    assert d.unfamiliar and d.action == "UNFAMILIAR" and d.unfamiliar_score == -1.0 and d.fruit == bundle.fruits[0]
    assert engine.decide(fp, qp, energy=-1.0, check_unfamiliar=False).action == "ACCEPT"
    assert engine.decide(fp, qp, energy=-1.0, min_confidence=0.9).action == "UNFAMILIAR"  # unfamiliar beats uncertain
    engine.unfamiliar_threshold = None  # no unfamiliar.json -> check is off
    assert not engine.decide(fp, qp, energy=100.0).unfamiliar


@needs_bundle
def test_fitted_thresholds_flag_non_fruit_but_keep_the_check_cheap():
    bundle = Bundle(BUNDLE)
    if not bundle.unfamiliar:
        pytest.skip("bundle has no unfamiliar.json (run fit_unfamiliar.py)")
    engine = Engine(bundle, bundle.recommended, threads=2)
    rng = np.random.default_rng(0)
    grey = np.full((480, 480, 3), 128, np.uint8)
    noise = rng.integers(0, 256, (480, 480, 3), dtype=np.uint8)
    for frame in (grey, noise):
        r = analyze(engine, frame, render=False)
        assert r.decision.unfamiliar and r.decision.action == "UNFAMILIAR", r.decision
    assert bundle.unfamiliar[bundle.recommended]["val_flagged"] <= 0.02  # at most ~1-2 % of real fruit photos
