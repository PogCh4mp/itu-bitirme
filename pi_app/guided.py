"""Guided capture: the session log and the labelled field images (no Streamlit, so it can be tested on its own).

For every photo taken in the guided flow:
  <folder>/all/<id>.jpg           the square crop the model saw (every capture, kept for the log)
  <folder>/session_log.csv        one row per decision: accepted / corrected / retaken
  <folder>/<fruit>_<quality>/     a labelled copy (+ .json) when the true label is known — what
                                  `benchmark.py --field <folder>` reads to measure accuracy on this camera.
"""

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

DECISIONS = ("accepted", "corrected", "retaken")
OTHER = "other (not one of these)"
LOG_COLUMNS = [
    "time", "capture_id", "decision", "model", "pred_fruit", "pred_fruit_conf", "pred_quality", "pred_quality_conf",
    "joint_conf", "action", "uncertain", "true_fruit", "true_quality", "fruit_correct", "quality_correct",
    "model_ms", "image",
]


class SessionLog:
    def __init__(self, folder, fruits, qualities):
        self.folder = Path(folder)
        self.fruits, self.qualities = list(fruits), list(qualities)
        self.csv_path = self.folder / "session_log.csv"
        self.images = self.folder / "all"

    def new_capture(self, result):
        """Save the crop the model saw and return its id. Called right after a capture."""
        self.images.mkdir(parents=True, exist_ok=True)
        cid = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result.crop.save(self.images / f"{cid}.jpg", quality=95)
        return cid

    def record(self, cid, result, variant, decision, true_fruit=None, true_quality=None):
        """Append one row to the log and, when the true label is known, save a labelled copy of the photo.

        accepted  -> the user confirmed the prediction, so the true label is the predicted one
        corrected -> the user entered the true label (true_fruit may be OTHER: logged, not added to the field set)
        retaken   -> photo thrown away; logged only
        """
        if decision not in DECISIONS:
            raise ValueError(decision)
        d = result.decision
        if decision == "accepted":
            true_fruit, true_quality = d.fruit, d.quality
        elif decision == "retaken":
            true_fruit = true_quality = None
        image = self.images / f"{cid}.jpg"
        row = {
            "time": datetime.now().isoformat(timespec="seconds"), "capture_id": cid, "decision": decision,
            "model": variant, "pred_fruit": d.fruit, "pred_fruit_conf": round(d.fruit_conf, 4),
            "pred_quality": d.quality, "pred_quality_conf": round(d.quality_conf, 4),
            "joint_conf": round(d.confidence, 4), "action": d.action, "uncertain": int(d.uncertain),
            "true_fruit": true_fruit or "", "true_quality": true_quality or "",
            "fruit_correct": "" if not true_fruit else int(true_fruit == d.fruit),
            "quality_correct": "" if not true_quality else int(true_quality == d.quality),
            "model_ms": round(result.infer_ms, 1), "image": str(image.relative_to(self.folder)),
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        new_file = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        if true_fruit in self.fruits and true_quality in self.qualities and image.exists():
            self._save_labelled(cid, image, d, variant, true_fruit, true_quality)

    def _save_labelled(self, cid, image, d, variant, fruit, quality):
        folder = self.folder / f"{fruit}_{quality}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, folder / f"{cid}.jpg")
        (folder / f"{cid}.json").write_text(json.dumps({
            "true": {"fruit": fruit, "quality": quality},
            "predicted": {"fruit": d.fruit, "quality": d.quality, "confidence": d.confidence, "uncertain": d.uncertain},
            "variant": variant,
        }, indent=2))

    def rows(self):
        if not self.csv_path.exists():
            return []
        with open(self.csv_path, newline="") as f:
            return list(csv.DictReader(f))

    def summary(self):
        """Counts for the session header, plus accuracy over the photos with a known true label."""
        rows = self.rows()
        out = {d: sum(r["decision"] == d for r in rows) for d in DECISIONS}
        out["captures"] = len(rows)
        known = [r for r in rows if r["fruit_correct"] != ""]
        out["labelled"] = len(known)
        out["exact"] = (sum(r["fruit_correct"] == "1" and r["quality_correct"] == "1" for r in known) / len(known)
                        if known else None)
        return out

    def field_counts(self):
        """Labelled photos per fruit_quality folder, for the 'how many more do I need' hint."""
        return {f"{f}_{q}": len(list((self.folder / f"{f}_{q}").glob("*.jpg")))
                for f in self.fruits for q in self.qualities}
