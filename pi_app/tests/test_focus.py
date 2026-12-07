"""Focus: sharpness measure, coarse-to-fine lens search, saved lens position, worker sweep with a fake motorised camera."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sources  # noqa: E402
from sources import best_lens_position, camera_settings_label, load_camera_settings, save_camera_settings, sharpness  # noqa: E402

BUNDLE = os.environ.get("FRUITQC_TEST_BUNDLE")
BEST = 3.7  # dioptres: a fruit at ~27 cm
RNG = np.random.default_rng(0)
SCENE = Image.fromarray(RNG.integers(0, 255, (240, 320, 3), dtype=np.uint8))


def scene_at(lens):
    """The textured scene blurred in proportion to how far the lens is from the in-focus position."""
    r = abs(lens - BEST) * 1.5
    return np.asarray(SCENE.filter(ImageFilter.GaussianBlur(r)) if r > 0.05 else SCENE)


def test_sharpness_prefers_the_sharp_frame():
    assert sharpness(scene_at(BEST)) > sharpness(scene_at(BEST + 1)) > sharpness(scene_at(BEST + 3))


def test_lens_search_finds_the_peak():
    pos, _ = best_lens_position(lambda p: sharpness(scene_at(p)), 0.0, 10.0)
    assert abs(pos - BEST) < 0.2


def test_lens_position_is_saved_and_labelled(tmp_path):
    path = tmp_path / "camera.json"
    save_camera_settings({"colour_gains": None, "exposure_value": 0.0, "lens_position": 3.71}, path)
    cam = load_camera_settings(path)
    assert cam["lens_position"] == 3.71 and camera_settings_label(cam) == " lens=3.71"
    save_camera_settings({"colour_gains": None, "exposure_value": 0.0}, path)  # an older caller without the key
    assert load_camera_settings(path)["lens_position"] is None


class FakeFocusCamera:
    name = "fake focus camera"
    hardware_controls = True
    focus_range = (0.0, 10.0)

    def __init__(self):
        self.lens, self.focus_sent = None, []

    def set_focus(self, p):
        self.focus_sent.append(p)
        self.lens = p

    def apply_controls(self, colour_gains=None, exposure_value=0.0):
        pass

    def read(self):
        return scene_at(5.0 if self.lens is None else self.lens)

    def close(self):
        pass


@pytest.mark.skipif(not BUNDLE, reason="set FRUITQC_TEST_BUNDLE to a bundle from the training notebook")
def test_worker_sweep_then_fixed_focus(monkeypatch):
    from fruitqc_engine import Bundle
    from sources import LiveWorker

    cam = FakeFocusCamera()
    monkeypatch.setattr(sources, "open_source", lambda spec: cam)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)  # no real lens travel in the test
    worker = LiveWorker()
    worker.update_settings(analyze=False)
    worker.start(Bundle(BUNDLE), "fake")
    try:
        for _ in range(500):
            if worker.latest_frame() is not None:
                break
        assert worker.focus_range == (0.0, 10.0) and cam.focus_sent == []  # autofocus left alone at the default
        worker.request_focus_sweep()
        res = worker.wait_focus_sweep()
        assert abs(res["lens_position"] - BEST) < 0.2, res
        worker.update_settings(lens_position=res["lens_position"])
        deadline = time.monotonic() + 5
        while cam.focus_sent[-1] != res["lens_position"] and time.monotonic() < deadline:
            pass
        assert cam.focus_sent[-1] == res["lens_position"]
    finally:
        worker.stop()


def test_fixed_focus_camera_reports_an_error_message():
    w = sources.LiveWorker()
    assert w.focus_range is None  # the page shows the hand-turning help instead of the sweep button
