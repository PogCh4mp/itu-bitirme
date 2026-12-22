"""python -m pytest field -q : the import and the notebook's split never put one physical fruit on both sides."""
import ast
import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pd = pytest.importorskip("pandas")
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("imp", HERE / "import_paper_photos.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


def notebook():
    """The notebook's own field functions, without running the notebook."""
    import os
    ns = dict(np=np, pd=pd, os=os, Path=Path, FIELD_TEST_SHARE=1 / 3, FRUITS=list(imp.FRUITS), QUALITIES=list(imp.QUALITIES))
    want = {"load_field", "split_field_sessions", "split_field_groups", "split_field"}
    tree = ast.parse((HERE.parent / "training" / "train_fruitqc.py").read_text())
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], []), "nb", "exec"), ns)
    return ns


@pytest.fixture
def src(tmp_path):
    im = Image.new("RGB", (640, 480), "white")
    for d in ("captures/all", "captures_paper/images"):
        (tmp_path / "src" / d).mkdir(parents=True)
    root, paper = tmp_path / "src", []
    for p, fruit in imp_prefix().items():
        for i in range(1, 13):
            for k, ts in ((1, "20261217-100000"), (2, "20261217-100001"), (2, "20261217-100009")):  # angle 2 retaken
                rel = f"images/{p}{i:02d}_L1_B1_a{k}_{ts}.jpg"
                im.save(root / "captures_paper" / rel)
                paper.append(dict(relpath=rel, fruit_id=f"{p}{i:02d}", fruit=fruit, lighting="L1", background="B1", angle=k,
                                  timestamp=ts, backend="picamera"))
    thesis = []
    for j, (day, session, q) in enumerate([("2026-10-19", "", "good"), ("2026-12-28", "2026-12-28 AP07 AP02", "mixed"),
                                           ("2026-12-29", "2026-12-29 AP09 AP04", "mixed"), ("2026-12-29", "2026-12-29 masa", "mixed")]):
        im.save(root / f"captures/all/t{j}.jpg")
        thesis.append(dict(time=f"{day}T10:00:00", capture_id=f"t{j}", decision="corrected", true_fruit="apple", true_quality=q,
                           pred_fruit="apple", pred_quality="good", image=f"all/t{j}.jpg", session=session))
    for path, rows in ((root / "captures_paper/capture_log.csv", paper), (root / "captures/session_log.csv", thesis)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
    return root


def imp_prefix():
    return {"AP": "apple", "BN": "banana", "OR": "orange", "PG": "pomegranate"}


def test_no_fruit_on_both_sides(src, tmp_path):
    pairs = {r["fruit_id"]: r["physical_id"] for r in imp.read_csv(HERE / "pairs.csv")}
    labels = {f"{p}{i:02d}": "good" if i <= 6 else "bad" for p in imp_prefix() for i in range(1, 13)}
    labels["PG12"] = ""
    out = tmp_path / "captures"
    for _ in range(2):  # a second run replaces the first
        imp.build(src, out, labels, pairs, "2026-12-17")
    nb = notebook()
    f = nb["split_field"](nb["load_field"](out))
    assert len(f) == 47 * 2 + 3  # retakes, the unlabelled fruit and the October photo are left out
    side = {}
    for ids, s, g in zip(f.fruit_ids, f.field_split, f.group):
        for i in re.findall(r"\w+", ids):
            side.setdefault(pairs.get(i, i), set()).add((s, g))
    assert all(len(v) == 1 for v in side.values()), side
    assert f[f.fruit_ids == "AP01"].group.iloc[0] == f[f.fruit_ids == "AP02"].group.iloc[0]  # photographed together
    for fruit in ("banana", "orange", "pomegranate"):
        assert set(f[(f.fruit == fruit) & (f.field_split == "test")].quality) >= {"good", "bad"}
    assert Image.open(f.path[0]).size == (480, 480)


def test_old_log_still_splits_by_session():
    nb = notebook()
    f = pd.DataFrame(dict(session=["a", "a", "b", "c"], by_fruit=False, group=list("aabc"), fruit="apple", quality="good"))
    assert list(nb["split_field"](f).field_split) == ["train", "train", "train", "test"]
