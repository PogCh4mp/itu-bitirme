"""Paper mode (ACCEE 2027 field set): capture log in the format of fruitpi_kit's pi/capture.py (no Streamlit, testable).

The paper's protocol differs from the thesis' guided capture:
  - every physical fruit has an ID (AP01 apple, BN01 banana, OR01 orange, PR01 pear, PG01 pomegranate) and is photographed under
    3 lights (L1 window daylight, L2 white light, L3 warm ceiling fluorescent) x 2 backgrounds (B1 plain white,
    B2 cluttered) x 4 angles = 24 photos;
  - quality is labelled per FRUIT later, by two annotators who do not see each other's labels, so nothing is labelled
    here and no model prediction is shown (it would bias the annotators);
  - the files are what fruitpi_kit reads: <folder>/images/<ID>/<ID>_<L>_<B>_a<k>_<time>.jpg and
    <folder>/capture_log.csv with the columns of pi/capture.py (pi_index.py, make_label_sheets.py use it as is).

The thesis' captures/ folder and session_log.csv are never touched by this module.
"""

import csv
import re
from datetime import datetime
from pathlib import Path

from PIL import Image

PREFIX_TO_FRUIT = {"AP": "apple", "BN": "banana", "OR": "orange", "PR": "pear", "PG": "pomegranate"}
PAPER_LIGHTS = ("L1", "L2", "L3")
PAPER_BACKGROUNDS = ("B1", "B2")
ANGLES = 4
FIELDS = ["relpath", "fruit_id", "fruit", "lighting", "background", "angle",
          "capturer", "timestamp", "width", "height", "backend"]  # = fruitpi_kit/pi/capture.py


def parse_fruit_id(text):
    """'ap 7' / 'AP07' -> ('AP07', 'apple'). Raises ValueError with a readable message otherwise."""
    s = re.sub(r"\s+", "", str(text)).upper()
    m = re.match(r"^(AP|BN|OR|PR|PG)(\d{1,3})$", s)
    if not m:
        raise ValueError(f"{text!r}: expected AP/BN/OR/PR/PG followed by a number, e.g. AP01")
    fid = f"{m.group(1)}{int(m.group(2)):02d}"
    return fid, PREFIX_TO_FRUIT[m.group(1)]


class PaperLog:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.csv_path = self.folder / "capture_log.csv"

    def rows(self):
        if not self.csv_path.exists():
            return []
        with open(self.csv_path, newline="") as f:
            return list(csv.DictReader(f))

    def save(self, frame, fruit_id, light, background, angle, capturer="", camera=""):
        """Save the whole camera frame (the kit crops the centre square itself) and append one log row."""
        fid, fruit = parse_fruit_id(fruit_id)
        if light not in PAPER_LIGHTS or background not in PAPER_BACKGROUNDS or not 1 <= int(angle) <= ANGLES:
            raise ValueError(f"bad condition: {light} {background} angle {angle}")
        im = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        rel = Path("images") / fid / f"{fid}_{light}_{background}_a{int(angle)}_{ts}.jpg"
        k = 1
        while (self.folder / rel).exists():  # two presses within one second
            rel = rel.with_name(f"{fid}_{light}_{background}_a{int(angle)}_{ts}-{k}.jpg")
            k += 1
        (self.folder / rel).parent.mkdir(parents=True, exist_ok=True)
        im.convert("RGB").save(self.folder / rel, quality=95)
        new_file = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow({"relpath": rel.as_posix(), "fruit_id": fid, "fruit": fruit, "lighting": light,
                        "background": background, "angle": int(angle), "capturer": capturer, "timestamp": ts,
                        "width": im.width, "height": im.height, "backend": camera})
        return rel

    def done(self, fruit_id):
        """{(light, background): set of angles} already captured for this fruit (a retake keeps the same angle)."""
        fid, _ = parse_fruit_id(fruit_id)
        out = {}
        for r in self.rows():
            if r["fruit_id"] == fid:
                out.setdefault((r["lighting"], r["background"]), set()).add(int(r["angle"]))
        return out

    def next_angle(self, fruit_id, light, background):
        """First angle not yet taken for this fruit in this condition, or None when all four are done."""
        have = self.done(fruit_id).get((light, background), set())
        return next((a for a in range(1, ANGLES + 1) if a not in have), None)

    def progress(self):
        """Per fruit ID: photos taken (distinct condition x angle) out of 24, and when it was first/last photographed."""
        out = {}
        for r in self.rows():
            p = out.setdefault(r["fruit_id"], {"fruit": r["fruit"], "shots": set(), "first": r["timestamp"], "last": r["timestamp"]})
            p["shots"].add((r["lighting"], r["background"], r["angle"]))
            p["first"], p["last"] = min(p["first"], r["timestamp"]), max(p["last"], r["timestamp"])
        return {fid: {"fruit": p["fruit"], "taken": len(p["shots"]), "first": p["first"], "last": p["last"]}
                for fid, p in sorted(out.items())}

    def span_info(self, fruit_id, max_hours=None):
        """(first, last) datetimes when this fruit's photos are spread over too long a time, else None (see span_warning)."""
        fid, _ = parse_fruit_id(fruit_id)
        p = self.progress().get(fid)
        if p is None:
            return None
        first, last = parse_ts(p["first"]), parse_ts(p["last"])
        if max_hours is not None:
            too_long = (last - first).total_seconds() > max_hours * 3600
        else:  # default rule: all photos of one fruit on the same calendar day
            too_long = first.date() != last.date()
        return (first, last) if too_long else None

    def span_warning(self, fruit_id, max_hours=None):
        """A warning text if this fruit's photos are spread over too long a time, else None.

        The paper gives each fruit ONE quality label. A fruit left to decay can change between its first and its last
        photo, so all 24 shots of one fruit must be taken close together in time.
        """
        span = self.span_info(fruit_id, max_hours)
        if span is None:
            return None
        (first, last), (fid, _) = span, parse_fruit_id(fruit_id)
        return (f"{fid}: photos span {first:%d.%m %H:%M} – {last:%d.%m %H:%M}. One fruit gets one quality label, so take "
                f"all 24 shots on the same day; otherwise note it for the labellers or retake the fruit.")


def parse_ts(ts):
    return datetime.strptime(ts.split("-")[0] + "-" + ts.split("-")[1][:6], "%Y%m%d-%H%M%S")
