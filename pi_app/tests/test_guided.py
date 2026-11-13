"""Guided capture tests.  pytest tests/   (the worker test needs FRUITQC_TEST_BUNDLE like the engine tests)"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guided import LOG_COLUMNS, META_COLUMNS, OTHER, SessionLog  # noqa: E402

FRUITS = ["apple", "banana", "lime", "orange", "pomegranate"]
QUALITIES = ["good", "mixed", "bad"]


def fake_result(fruit="orange", quality="good", conf=0.9, uncertain=False):
    d = SimpleNamespace(fruit=fruit, quality=quality, fruit_conf=0.95, quality_conf=conf, confidence=0.95 * conf,
                        action="ACCEPT", uncertain=uncertain)
    return SimpleNamespace(decision=d, infer_ms=7.2, crop=Image.new("RGB", (480, 480), (200, 120, 20)))


@pytest.fixture
def log(tmp_path):
    return SessionLog(tmp_path / "captures", FRUITS, QUALITIES)


def test_accepted_saves_a_labelled_copy_with_the_predicted_label(log):
    r = fake_result("orange", "good")
    cid = log.new_capture(r)
    assert (log.images / f"{cid}.jpg").exists()
    log.record(cid, r, "effnet_lite0_int8", "accepted")
    rows = log.rows()
    assert len(rows) == 1 and list(rows[0]) == LOG_COLUMNS
    assert rows[0]["decision"] == "accepted" and rows[0]["true_fruit"] == "orange" and rows[0]["fruit_correct"] == "1"
    assert (log.folder / "orange_good" / f"{cid}.jpg").exists() and (log.folder / "orange_good" / f"{cid}.json").exists()


def test_corrected_uses_the_users_label(log):
    r = fake_result("orange", "good")
    cid = log.new_capture(r)
    log.record(cid, r, "m", "corrected", true_fruit="lime", true_quality="bad")
    row = log.rows()[0]
    assert (row["true_fruit"], row["true_quality"], row["fruit_correct"], row["quality_correct"]) == ("lime", "bad", "0", "0")
    assert (log.folder / "lime_bad" / f"{cid}.jpg").exists()
    assert not (log.folder / "orange_good").exists()


def test_only_the_quality_wrong(log):
    r = fake_result("banana", "good")
    cid = log.new_capture(r)
    log.record(cid, r, "m", "corrected", true_fruit="banana", true_quality="mixed")
    row = log.rows()[0]
    assert (row["fruit_correct"], row["quality_correct"]) == ("1", "0")


def test_retaken_is_logged_but_not_labelled(log):
    r = fake_result()
    cid = log.new_capture(r)
    log.record(cid, r, "m", "retaken")
    row = log.rows()[0]
    assert row["decision"] == "retaken" and row["true_fruit"] == "" and row["fruit_correct"] == ""
    assert not any(p.is_dir() and p.name != "all" for p in log.folder.iterdir())


def test_other_fruit_is_logged_but_kept_out_of_the_field_set(log):
    r = fake_result("apple", "good")
    cid = log.new_capture(r)
    log.record(cid, r, "m", "corrected", true_fruit=OTHER, true_quality="good")
    assert log.rows()[0]["true_fruit"] == OTHER and log.rows()[0]["fruit_correct"] == "0"
    assert not any(p.is_dir() and p.name != "all" for p in log.folder.iterdir())


def test_summary_and_field_counts(log):
    for fruit, quality, decision, labels in [("orange", "good", "accepted", {}), ("orange", "good", "accepted", {}),
                                             ("apple", "bad", "corrected", dict(true_fruit="lime", true_quality="bad")),
                                             ("banana", "good", "retaken", {})]:
        r = fake_result(fruit, quality)
        log.record(log.new_capture(r), r, "m", decision, **labels)
        time.sleep(0.002)  # distinct ids
    s = log.summary()
    assert (s["captures"], s["accepted"], s["corrected"], s["retaken"], s["labelled"]) == (4, 2, 1, 1, 3)
    assert s["exact"] == pytest.approx(2 / 3)
    c = log.field_counts()
    assert c["orange_good"] == 2 and c["lime_bad"] == 1 and sum(c.values()) == 3 and len(c) == 15


def test_old_log_gets_the_new_columns_without_losing_rows(log):
    """A session_log.csv written by the previous app version (no unfamiliar columns) is upgraded in place, with a backup."""
    old_cols = [c for c in LOG_COLUMNS if c not in ("unfamiliar", "unfamiliar_score")]
    log.folder.mkdir(parents=True)
    with open(log.csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=old_cols)
        w.writeheader()
        w.writerow({c: "x" for c in old_cols} | {"decision": "accepted", "fruit_correct": "1", "quality_correct": "1"})
    r = fake_result("lime", "bad")
    log.record(log.new_capture(r), r, "m", "accepted")
    rows = log.rows()
    assert len(rows) == 2 and list(rows[0]) == LOG_COLUMNS
    assert rows[0]["decision"] == "accepted" and rows[0]["unfamiliar"] == "" and rows[0]["image"] == "x"
    assert rows[1]["unfamiliar"] == "0" and rows[1]["true_fruit"] == "lime"
    assert len(list(log.folder.glob("session_log.csv.bak-*"))) == 1
    assert log.summary()["captures"] == 2 and log.summary()["exact"] == 1.0


def test_bad_decision_rejected(log):
    r = fake_result()
    with pytest.raises(ValueError):
        log.record(log.new_capture(r), r, "m", "maybe")


def test_benchmark_field_reader_accepts_the_saved_layout(log):
    """benchmark.py --field expects <folder>/<fruit>_<quality>/*.jpg and must skip 'all' and the CSV."""
    r = fake_result("lime", "mixed")
    log.record(log.new_capture(r), r, "m", "accepted")
    names = sorted(p.name for p in log.folder.iterdir())
    assert names == ["all", "lime_mixed", "session_log.csv"]
    valid = [d.name for d in log.folder.iterdir() if d.is_dir() and "_" in d.name
             and d.name.rsplit("_", 1)[0] in FRUITS and d.name.rsplit("_", 1)[1] in QUALITIES]
    assert valid == ["lime_mixed"]


BUNDLE = os.environ.get("FRUITQC_TEST_BUNDLE")


@pytest.mark.skipif(not BUNDLE, reason="set FRUITQC_TEST_BUNDLE to a bundle from the training notebook")
def test_worker_preview_mode_keeps_frames_without_running_the_model(tmp_path):
    from fruitqc_engine import Bundle
    from sources import LiveWorker

    for i in range(2):
        Image.fromarray(np.full((120, 160, 3), 80 * i, np.uint8)).save(tmp_path / f"{i}.jpg")
    worker = LiveWorker()
    worker.update_settings(threads=2, analyze=False)
    worker.start(Bundle(BUNDLE), f"folder:{tmp_path}")
    for _ in range(100):
        if worker.latest_frame() is not None:
            break
        time.sleep(0.05)
    frame = worker.latest_frame()
    snap = worker.snapshot()
    assert worker.error is None and frame is not None and frame.shape == (120, 160, 3)
    assert snap["result"] is None  # no prediction was made while previewing
    worker.update_settings(analyze=True)  # switching on analysis later (Live camera mode) works
    for _ in range(100):
        snap = worker.snapshot()
        if snap and snap["result"] is not None:
            break
        time.sleep(0.05)
    worker.stop()
    assert snap["result"] is not None and snap["result"].decision.fruit


def test_pick_sensor_mode_keeps_the_full_field_of_view():
    """IMX219-like mode list: the 640x480 mode is a centre crop (zoomed); the binned 1640x1232 mode keeps the whole sensor."""
    from sources import pick_sensor_mode

    full = (0, 0, 3280, 2464)
    modes = [
        dict(size=(640, 480), bit_depth=10, crop_limits=(1000, 752, 1280, 960)),
        dict(size=(1640, 1232), bit_depth=10, crop_limits=full),
        dict(size=(1920, 1080), bit_depth=10, crop_limits=(680, 692, 1920, 1080)),
        dict(size=(3280, 2464), bit_depth=10, crop_limits=full),
    ]
    assert pick_sensor_mode(modes)["size"] == (1640, 1232)
    assert pick_sensor_mode(modes[:1])["size"] == (640, 480)  # a camera with a single mode still works


def test_picamera_source_spec_picks_the_colour_tuning(monkeypatch):
    import sources

    made = []
    monkeypatch.setattr(sources, "PiCameraSource", lambda tuning=None: made.append(tuning) or "cam")
    assert sources.open_source("picamera") == "cam" and sources.open_source("picamera:noir") == "cam"
    assert made == [None, "noir"]
    assert sources.tuning_file("noir") == "imx219_noir.json"
    assert sources.tuning_file("imx219_noir") == "imx219_noir.json" and sources.tuning_file("x.json") == "x.json"


def test_full_frame_and_capture_conditions_are_kept(log):
    r = fake_result("apple", "bad")
    frame = np.zeros((480, 640, 3), np.uint8)
    cid = log.new_capture(r, frame)
    assert (log.images / f"{cid}_full.jpg").exists() and Image.open(log.images / f"{cid}_full.jpg").size == (640, 480)
    meta = dict(session="2026-11-20 kitchen", light="lamp", background="white paper", camera="picamera:noir",
                mode="guided_capture", ignored="x")
    log.record(cid, r, "m", "accepted", meta=meta)
    row = log.rows()[0]
    assert row["full_image"] == f"all/{cid}_full.jpg" and row["image"] == f"all/{cid}.jpg"
    assert [row[k] for k in META_COLUMNS] == ["2026-11-20 kitchen", "lamp", "white paper", "picamera:noir", "guided_capture"]
    side = json.loads((log.folder / "apple_bad" / f"{cid}.json").read_text())
    assert side["conditions"]["session"] == "2026-11-20 kitchen" and side["full_image"] == f"all/{cid}_full.jpg"
    # no frame, no conditions -> empty fields, nothing breaks
    r2 = fake_result("lime", "good")
    log.record(log.new_capture(r2), r2, "m", "accepted")
    row2 = log.rows()[1]
    assert row2["full_image"] == "" and row2["session"] == ""
    assert log.sessions() == {"2026-11-20 kitchen": 1, "(no session)": 1}


def test_worker_runs_the_model_while_any_tab_needs_it():
    from sources import LiveWorker

    w = LiveWorker()
    w.VIEWER_TIMEOUT = 0.2
    w.heartbeat("guided-tab", analyze=False)
    assert w.settings["analyze"] is False
    w.heartbeat("live-tab", analyze=True)
    assert w.settings["analyze"] is True and w.other_viewers("live-tab") == ["guided-tab"]
    w.heartbeat("guided-tab", analyze=False)  # the guided tab refreshing must not switch the model off
    assert w.settings["analyze"] is True
    time.sleep(0.3)
    w.heartbeat("guided-tab", analyze=False)  # the live tab went away
    assert w.settings["analyze"] is False and w.other_viewers("guided-tab") == []


def test_orphans_are_listed_but_not_counted(log):
    r = fake_result()
    kept = log.new_capture(r, np.zeros((8, 8, 3), np.uint8))
    log.record(kept, r, "m", "accepted")
    lost = log.new_capture(r)  # tab closed before a decision
    assert log.orphans() == [lost] and log.summary()["captures"] == 1
