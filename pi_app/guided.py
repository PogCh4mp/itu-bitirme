"""Guided capture: the session log and the labelled field images (no Streamlit, so it can be tested on its own).

For every photo taken in the guided flow (and for frames saved from the live view):
  <folder>/all/<id>.jpg           the square crop the model saw (every capture, kept for the log)
  <folder>/all/<id>_full.jpg      the whole camera frame, when available (lets us re-crop or re-train differently later)
  <folder>/session_log.csv        one row per decision: accepted / corrected / retaken, with the capture conditions
                                  (session name, light, background, camera) so field photos can be split by session
  <folder>/<fruit>_<quality>/     a labelled copy (+ .json) when the true label is known — what
                                  `benchmark.py --field <folder>` reads to measure accuracy on this camera.
"""

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image

DECISIONS = ("accepted", "corrected", "retaken")
OTHER = "other (not one of these)"
LIGHTS = ("daylight", "lamp", "daylight + lamp", "dim")
BACKGROUNDS = ("table", "white paper", "black", "cloth", "other")
META_COLUMNS = ["session", "light", "background", "camera", "mode"]  # capture conditions, filled from the sidebar
LOG_COLUMNS = [
    "time", "capture_id", "decision", "model", "pred_fruit", "pred_fruit_conf", "pred_quality", "pred_quality_conf",
    "joint_conf", "action", "uncertain", "unfamiliar", "unfamiliar_score", "true_fruit", "true_quality",
    "fruit_correct", "quality_correct", "model_ms", "image", "full_image", *META_COLUMNS,
]


class SessionLog:
    def __init__(self, folder, fruits, qualities):
        self.folder = Path(folder)
        self.fruits, self.qualities = list(fruits), list(qualities)
        self.csv_path = self.folder / "session_log.csv"
        self.images = self.folder / "all"

    def _upgrade_columns(self):
        """A log written by an older app version gets the new columns (empty) so every row has the same fields.

        The old file is kept next to it as session_log.csv.bak-<timestamp>; nothing is ever dropped."""
        if not self.csv_path.exists():
            return
        with open(self.csv_path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == LOG_COLUMNS:
                return
            old = list(reader)
        backup = self.csv_path.with_name(f"session_log.csv.bak-{datetime.now():%Y%m%d_%H%M%S}")
        shutil.copyfile(self.csv_path, backup)
        with open(self.csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS, restval="", extrasaction="ignore")
            w.writeheader()
            w.writerows(old)

    def new_capture(self, result, frame=None):
        """Save the crop the model saw (and the whole camera frame, if given) and return the capture id."""
        self.images.mkdir(parents=True, exist_ok=True)
        cid = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        result.crop.save(self.images / f"{cid}.jpg", quality=95)
        if frame is not None:
            im = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            im.convert("RGB").save(self.images / f"{cid}_full.jpg", quality=92)
        return cid

    def record(self, cid, result, variant, decision, true_fruit=None, true_quality=None, meta=None):
        """Append one row to the log and, when the true label is known, save a labelled copy of the photo.

        accepted  -> the user confirmed the prediction, so the true label is the predicted one
        corrected -> the user entered the true label (true_fruit may be OTHER: logged, not added to the field set)
        retaken   -> photo thrown away; logged only
        meta      -> capture conditions, keys from META_COLUMNS (session, light, background, camera, mode)
        """
        if decision not in DECISIONS:
            raise ValueError(decision)
        meta = {k: str(v) for k, v in (meta or {}).items() if k in META_COLUMNS and v is not None}
        d = result.decision
        if decision == "accepted":
            true_fruit, true_quality = d.fruit, d.quality
        elif decision == "retaken":
            true_fruit = true_quality = None
        image = self.images / f"{cid}.jpg"
        full = self.images / f"{cid}_full.jpg"
        row = {
            "time": datetime.now().isoformat(timespec="seconds"), "capture_id": cid, "decision": decision,
            "model": variant, "pred_fruit": d.fruit, "pred_fruit_conf": round(d.fruit_conf, 4),
            "pred_quality": d.quality, "pred_quality_conf": round(d.quality_conf, 4),
            "joint_conf": round(d.confidence, 4), "action": d.action, "uncertain": int(d.uncertain),
            "unfamiliar": int(getattr(d, "unfamiliar", False)),
            "unfamiliar_score": "" if getattr(d, "unfamiliar_score", None) is None else round(d.unfamiliar_score, 3),
            "true_fruit": true_fruit or "", "true_quality": true_quality or "",
            "fruit_correct": "" if not true_fruit else int(true_fruit == d.fruit),
            "quality_correct": "" if not true_quality else int(true_quality == d.quality),
            "model_ms": round(result.infer_ms, 1), "image": str(image.relative_to(self.folder)),
            "full_image": str(full.relative_to(self.folder)) if full.exists() else "",
            **{k: "" for k in META_COLUMNS}, **meta,
        }
        self.folder.mkdir(parents=True, exist_ok=True)
        self._upgrade_columns()
        new_file = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        if true_fruit in self.fruits and true_quality in self.qualities and image.exists():
            self._save_labelled(cid, image, d, variant, true_fruit, true_quality, meta)

    def _save_labelled(self, cid, image, d, variant, fruit, quality, meta):
        folder = self.folder / f"{fruit}_{quality}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, folder / f"{cid}.jpg")
        (folder / f"{cid}.json").write_text(json.dumps({
            "true": {"fruit": fruit, "quality": quality},
            "predicted": {"fruit": d.fruit, "quality": d.quality, "confidence": d.confidence, "uncertain": d.uncertain,
                          "unfamiliar": getattr(d, "unfamiliar", False)},
            "variant": variant, "conditions": meta, "full_image": f"all/{cid}_full.jpg" if (self.images / f"{cid}_full.jpg").exists() else None,
        }, indent=2))

    def orphans(self):
        """Capture ids saved in all/ that never got a decision (the tab was closed between Capture and Continue/Redo).
        They stay on disk but are not in the log, so they count nowhere; shown in the sidebar so nobody wonders."""
        logged = {r["capture_id"] for r in self.rows()}
        return sorted(p.stem for p in self.images.glob("*.jpg") if not p.stem.endswith("_full") and p.stem not in logged) \
            if self.images.exists() else []

    def sessions(self):
        """Labelled photos per session name — the unit to split by when fine-tuning (photos of one session stay together)."""
        out = {}
        for r in self.rows():
            if r.get("true_fruit") in self.fruits:
                out[r.get("session") or "(no session)"] = out.get(r.get("session") or "(no session)", 0) + 1
        return out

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
