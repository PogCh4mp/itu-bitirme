"""Paper mode tests (pytest tests/). The log must stay readable by fruitpi_kit's pi_index.py / make_label_sheets.py."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper import ANGLES, FIELDS, PaperLog, parse_fruit_id  # noqa: E402


def frame():
    return np.full((480, 640, 3), 128, dtype=np.uint8)


@pytest.mark.parametrize("raw,fid,fruit", [("AP01", "AP01", "apple"), ("ap 7", "AP07", "apple"),
                                           ("pr12", "PR12", "pear"), ("pg7", "PG07", "pomegranate"), ("OR003", "OR03", "orange")])
def test_fruit_ids_are_normalised(raw, fid, fruit):
    assert parse_fruit_id(raw) == (fid, fruit)


@pytest.mark.parametrize("raw", ["", "XX01", "AP", "apple1", "GV01"])
def test_bad_fruit_ids_are_refused(raw):
    with pytest.raises(ValueError):
        parse_fruit_id(raw)


def test_save_writes_the_kit_layout(tmp_path):
    log = PaperLog(tmp_path)
    rel = log.save(frame(), "bn2", "L2", "B1", 3, capturer="yaman", camera="picamera")
    assert rel.parts[:2] == ("images", "BN02") and rel.name.startswith("BN02_L2_B1_a3_")
    assert (tmp_path / rel).exists()
    with open(log.csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == FIELDS
    assert rows[0]["fruit"] == "banana" and rows[0]["width"] == "640" and rows[0]["relpath"] == rel.as_posix()


def test_next_angle_walks_through_the_four_angles(tmp_path):
    log = PaperLog(tmp_path)
    for a in range(1, ANGLES + 1):
        assert log.next_angle("AP01", "L1", "B1") == a
        log.save(frame(), "AP01", "L1", "B1", a)
    assert log.next_angle("AP01", "L1", "B1") is None
    assert log.next_angle("AP01", "L1", "B2") == 1  # other conditions are independent
    log.save(frame(), "AP01", "L1", "B1", 2)  # a retake does not add a fifth angle
    assert log.progress()["AP01"]["taken"] == ANGLES


def test_bad_conditions_are_refused(tmp_path):
    with pytest.raises(ValueError):
        PaperLog(tmp_path).save(frame(), "AP01", "daylight", "B1", 1)
    with pytest.raises(ValueError):
        PaperLog(tmp_path).save(frame(), "AP01", "L1", "B1", 5)


def test_thesis_log_is_never_touched(tmp_path):
    PaperLog(tmp_path / "captures_paper").save(frame(), "AP01", "L1", "B1", 1)
    assert not (tmp_path / "captures").exists()


def test_span_warning_same_day_rule(tmp_path):
    log = PaperLog(tmp_path)
    assert log.span_warning("AP01") is None  # no photos yet
    log.save(frame(), "AP01", "L1", "B1", 1)
    assert log.span_warning("AP01") is None
    with open(log.csv_path, "a", newline="") as f:  # a photo of the same fruit two days later
        csv.DictWriter(f, fieldnames=FIELDS).writerow(
            {"relpath": "images/AP01/x.jpg", "fruit_id": "AP01", "fruit": "apple", "lighting": "L3",
             "background": "B2", "angle": 1, "timestamp": "20991231-235959"})
    assert "AP01" in log.span_warning("AP01")
    assert log.span_warning("AP01", max_hours=10**7) is None


def test_span_warning_text_exists_in_both_languages():
    import i18n
    for lang in i18n.LANGUAGES:
        assert "AP01" in i18n.text(lang, "paper_span_warning", id="AP01", first="07.12 10:00", last="08.12 09:00")
