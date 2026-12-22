"""The notebook and data_prep/make_scope.py must define the same data (run: python -m pytest training/test_scope.py)."""
import csv
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_prep"))
import make_scope  # noqa: E402

RAW = ROOT / "data/fruitnet_clean/manifest.csv"


def notebook_scope():
    src = (ROOT / "training/train_fruitqc.py").read_text()
    ns = {"pd": pd}
    for name in ("FRUITS", "QUALITIES", "LABEL_FIXES"):
        exec(re.search(rf"^{name} = .*$", src, re.M)[0], ns)
    exec(re.search(r"^def apply_scope.*?^    return d, mixed$", src, re.M | re.S)[0], ns)
    return ns


@pytest.mark.skipif(not RAW.exists(), reason="dataset not on this machine")
def test_same_tables():
    ns = notebook_scope()
    a, a_mixed = ns["apply_scope"](pd.read_csv(RAW))
    b, b_mixed = make_scope.scope(csv.DictReader(open(RAW, encoding="utf-8")))
    cols = ["path", "fruit", "quality", "fruit_id", "quality_id", "combo_id", "split", "group"]
    assert a[cols].astype(str).to_numpy().tolist() == [[str(r[c]) for c in cols] for r in b]
    assert a_mixed.path.tolist() == [r["path"] for r in b_mixed]
    assert (a.fruit == "banana")[a.path.str.contains("apple_good")].sum() == 15
    groups = a.groupby("group")
    assert (groups.split.nunique() == 1).all() and (groups.combo_id.nunique() == 1).all()  # no group crosses splits or classes
    assert not set(a_mixed.group) & set(a.group)


def test_wrong_dataset_version_is_refused():
    ns = notebook_scope()
    raw = pd.DataFrame([dict(path="images/apple_good/IMG20200730_1.jpg", fruit="apple", quality="good", split="train", group="g1", label15=0)])
    with pytest.raises(AssertionError, match="expected 15"):
        ns["apply_scope"](raw)
    with pytest.raises(SystemExit, match="expected 15"):
        make_scope.scope(raw.to_dict("records"))
