"""White-balance calibration, exposure compensation and the saved camera settings.

The fake Pi camera below behaves like the real ISP: colour gains multiply *linear* sensor values, the frame is then
gamma-encoded. A calibration that took ratios of gamma-encoded means would only half-correct such a camera, which a
flat synthetic frame without this model would not notice.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sources  # noqa: E402
from sources import (apply_software_controls, camera_settings_label, linear_to_srgb, load_camera_settings,  # noqa: E402
                     save_camera_settings, srgb_to_linear, white_balance_gains)

BUNDLE = os.environ.get("FRUITQC_TEST_BUNDLE")
SENSOR_WHITE = np.array([0.55, 0.40, 0.48])  # white paper as a NoIR sensor sees it: too much red and blue


def camera_frame(gains, scene=SENSOR_WHITE, ev=0.0):
    lin = np.ones((120, 160, 3)) * scene * np.array([gains[0], 1.0, gains[1]]) * 2.0 ** ev
    return linear_to_srgb(lin)


def test_srgb_round_trip():
    v = np.arange(256, dtype=np.uint8)
    assert np.array_equal(linear_to_srgb(srgb_to_linear(v)), v)


def test_one_calibration_neutralises_a_gamma_encoded_camera():
    gains = (1.0, 1.0)
    before = camera_frame(gains).reshape(-1, 3).mean(0)
    assert before[0] - before[1] > 15 and before[2] - before[1] > 10  # visibly pink to begin with
    gains = white_balance_gains(camera_frame(gains), gains)
    after = camera_frame(gains).reshape(-1, 3).mean(0)
    assert np.abs(after - after[1]).max() <= 2, after  # neutral after a single press


def test_calibration_is_stable_when_already_neutral():
    gains = white_balance_gains(camera_frame((1.0, 1.0)), (1.0, 1.0))
    again = white_balance_gains(camera_frame(gains), gains)
    assert np.allclose(again, gains, atol=0.02)


def test_dark_or_clipped_white_is_refused():
    with pytest.raises(ValueError, match="dark"):
        white_balance_gains(np.full((100, 100, 3), 20, np.uint8))
    with pytest.raises(ValueError, match="over-exposed"):
        white_balance_gains(np.full((100, 100, 3), 255, np.uint8))


def test_software_controls_are_identity_at_the_defaults():
    f = camera_frame((1.0, 1.0))
    assert apply_software_controls(f) is f
    brighter = apply_software_controls(f, None, 1.0).astype(int)
    assert (brighter >= f).all() and brighter.mean() > f.mean() + 10


def test_settings_round_trip_and_label(tmp_path):
    path = tmp_path / "camera.json"
    assert load_camera_settings(path) == {"colour_gains": None, "exposure_value": 0.0, "lens_position": None}
    assert camera_settings_label(load_camera_settings(path)) == ""
    save_camera_settings({"colour_gains": (1.82, 1.47), "exposure_value": -1.0}, path)
    cam = load_camera_settings(path)
    assert cam == {"colour_gains": (1.82, 1.47), "exposure_value": -1.0, "lens_position": None}
    assert camera_settings_label(cam) == " wb=1.82/1.47 ev=-1.00"
    (tmp_path / "broken.json").write_text("{not json")
    assert load_camera_settings(tmp_path / "broken.json")["colour_gains"] is None


def test_black_background_is_offered_and_translated():
    import i18n
    from guided import BACKGROUNDS

    assert "black" in BACKGROUNDS
    assert i18n.name("tr", "black") == "siyah"


class FakePiCamera:
    """Stands in for PiCameraSource: hardware gains, metadata, and a record of every control sent."""

    name = "fake Pi camera"
    hardware_controls = True

    def __init__(self):
        self.gains, self.ev, self.sent = (1.0, 1.0), 0.0, []

    def apply_controls(self, colour_gains=None, exposure_value=0.0):
        self.sent.append((colour_gains, exposure_value))
        self.gains, self.ev = colour_gains or (1.0, 1.0), exposure_value

    def read(self):
        time.sleep(0.01)
        return camera_frame(self.gains, ev=self.ev)

    def read_with_gains(self):
        return self.read(), self.gains

    def close(self):
        pass


@pytest.mark.skipif(not BUNDLE, reason="set FRUITQC_TEST_BUNDLE to a bundle from the training notebook")
def test_worker_calibrates_the_camera_and_sends_nothing_at_the_defaults(monkeypatch):
    from fruitqc_engine import Bundle
    from sources import LiveWorker

    cam = FakePiCamera()
    monkeypatch.setattr(sources, "open_source", lambda spec: cam)
    worker = LiveWorker()
    worker.update_settings(analyze=False)
    worker.start(Bundle(BUNDLE), "fake")
    try:
        for _ in range(100):
            if worker.latest_frame() is not None:
                break
            time.sleep(0.02)
        assert cam.sent == []  # default settings: the camera is left exactly as before this feature existed

        worker.request_white_calibration()
        res = worker.wait_white_calibration()
        assert "gains" in res, res
        worker.update_settings(colour_gains=res["gains"], exposure_value=-0.5)
        for _ in range(100):
            if cam.sent:
                break
            time.sleep(0.02)
        assert cam.sent[-1] == (res["gains"], -0.5)
        time.sleep(0.1)
        mean = worker.latest_frame().reshape(-1, 3).mean(0)
        assert np.abs(mean - mean[1]).max() <= 2, mean
    finally:
        worker.stop()
