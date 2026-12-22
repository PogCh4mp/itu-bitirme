"""Click through the guided capture screen with Streamlit's app tester (no browser needed).

    FRUITQC_TEST_BUNDLE=<bundle> pytest tests/test_app_flow.py
"""

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

BUNDLE = os.environ.get("FRUITQC_TEST_BUNDLE")
pytestmark = pytest.mark.skipif(not BUNDLE, reason="set FRUITQC_TEST_BUNDLE to a bundle from the training notebook")
APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(tmp_path):
    from streamlit.testing.v1 import AppTest

    frames = tmp_path / "frames"
    frames.mkdir()
    for i, colour in enumerate([(230, 120, 20), (30, 160, 40)]):  # an orange-ish and a green-ish picture
        Image.fromarray(np.full((240, 320, 3), colour, np.uint8)).save(frames / f"{i}.jpg")
    caps = tmp_path / "captures"
    sys.path.insert(0, str(APP.parent))
    old_argv = sys.argv
    sys.argv = ["app.py", "--bundle", str(Path(BUNDLE).resolve()), "--source", f"folder:{frames}", "--captures", str(caps)]
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.caps = caps
    yield at
    from streamlit.runtime import Runtime  # noqa: F401  (keeps the import graph warm for the next test)

    sys.argv = old_argv


def wait_for_frame(at):
    """Run the script until the camera worker has delivered a frame (the Capture button needs one)."""
    for _ in range(60):
        at.run()
        if not any("Starting the camera" in i.value for i in at.info) and at.button:
            return
        time.sleep(0.1)
    raise AssertionError("camera never produced a frame")


def click(at, label_part):
    button = next(b for b in at.button if label_part in b.label)
    button.click().run()


def labels(at):
    return [b.label for b in at.button]


def stop_worker(at):
    # the worker thread is shared through st.cache_resource; stop it so the test process can exit cleanly
    from streamlit import cache_resource

    cache_resource.clear()


def test_capture_continue_redo_and_correct(app):
    at = app
    wait_for_frame(at)
    assert at.subheader[0].value.startswith("1 ·")

    # capture -> result screen with the three choices
    click(at, "Capture")
    assert not at.exception, at.exception
    assert at.subheader[0].value.startswith("2 ·")
    assert any("Continue" in b for b in labels(at)) and any("Redo" in b for b in labels(at)) and any("Wrong" in b for b in labels(at))

    # continue -> back to the preview, logged as accepted with a labelled copy
    click(at, "Continue")
    assert at.subheader[0].value.startswith("1 ·")
    rows = list(csv.DictReader(open(at.caps / "session_log.csv")))
    assert [r["decision"] for r in rows] == ["accepted"] and rows[0]["true_fruit"] == rows[0]["pred_fruit"]
    labelled = [p for p in at.caps.iterdir() if p.is_dir() and p.name != "all"]
    assert len(labelled) == 1 and len(list(labelled[0].glob("*.jpg"))) == 1

    # redo -> logged as retaken, no new labelled folder
    click(at, "Capture")
    click(at, "Redo")
    assert at.subheader[0].value.startswith("1 ·")
    assert [r["decision"] for r in csv.DictReader(open(at.caps / "session_log.csv"))] == ["accepted", "retaken"]
    assert len([p for p in at.caps.iterdir() if p.is_dir() and p.name != "all"]) == 1

    # wrong -> label form -> corrected
    click(at, "Capture")
    click(at, "Wrong")
    assert at.subheader[0].value.startswith("3 ·")
    next(x for x in at.selectbox if x.label == "True fruit").select("pomegranate")
    next(x for x in at.selectbox if x.label == "True quality").select("bad")
    next(b for b in at.button if "Save label" in b.label).click().run()
    assert at.subheader[0].value.startswith("1 ·")
    rows = list(csv.DictReader(open(at.caps / "session_log.csv")))
    assert [r["decision"] for r in rows] == ["accepted", "retaken", "corrected"]
    assert (rows[2]["true_fruit"], rows[2]["true_quality"]) == ("pomegranate", "bad")
    assert len(list((at.caps / "pomegranate_bad").glob("*.jpg"))) == 1
    assert len(list((at.caps / "all").glob("*[!l].jpg"))) == 3  # every capture is kept ...
    assert len(list((at.caps / "all").glob("*_full.jpg"))) == 3  # ... together with the whole camera frame
    assert rows[2]["full_image"].endswith("_full.jpg") and rows[2]["mode"] == "guided_capture" and rows[2]["session"]
    assert not at.exception
    stop_worker(at)


def test_white_calibration_button_fixes_the_colours(app, tmp_path, monkeypatch):
    import sources
    from sources import linear_to_srgb, load_camera_settings

    settings = tmp_path / "camera.json"
    monkeypatch.setattr(sources, "CAMERA_SETTINGS_FILE", settings)
    pink = tmp_path / "frames" / "pink"
    pink.mkdir()
    for f in (tmp_path / "frames").glob("*.jpg"):
        f.unlink()
    Image.fromarray(linear_to_srgb(np.ones((240, 320, 3)) * [0.55, 0.40, 0.48])).save(pink / "white_paper.png")
    at = app
    wait_for_frame(at)
    click(at, "Calibrate white")
    assert not at.exception, at.exception
    gains = load_camera_settings(settings)["colour_gains"]
    assert gains is not None and gains[0] < 1 and gains[1] < 1  # red and blue were too strong
    at.run()
    assert any("fixed" in c.value for c in at.caption), [c.value for c in at.caption]
    stop_worker(at)


def test_a_stale_tab_does_not_overwrite_the_exposure_set_in_another_tab(app, tmp_path, monkeypatch):
    import sources
    from sources import load_camera_settings
    from streamlit.testing.v1 import AppTest

    settings = tmp_path / "camera.json"
    monkeypatch.setattr(sources, "CAMERA_SETTINGS_FILE", settings)
    laptop = app  # an old tab, opened while the exposure was 0
    wait_for_frame(laptop)
    phone = AppTest.from_file(str(APP), default_timeout=60)
    phone.run()
    phone.slider(key="exposure_value").set_value(-1.0).run()
    assert load_camera_settings(settings)["exposure_value"] == -1.0
    laptop.run()  # the old tab refreshes (any click)
    assert load_camera_settings(settings)["exposure_value"] == -1.0  # not reset to the old tab's 0
    assert laptop.slider(key="exposure_value").value == -1.0  # and its slider shows the shared value
    stop_worker(laptop)
