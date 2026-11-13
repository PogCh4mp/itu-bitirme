"""Convert the percent-format script (train_fruitqc.py) into a Jupyter notebook.

    python build_notebook.py   ->   train_fruitqc.ipynb
"""

import json
import re
from pathlib import Path

src = Path(__file__).with_name("train_fruitqc.py")
cells = []
for i, chunk in enumerate( re.split(r"^# %%", src.read_text(), flags=re.M)[1:]):
    header, _, body = chunk.partition("\n")
    body = body.strip("\n")
    if header.strip() == "[markdown]":
        text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        cells.append({"cell_type": "markdown", "id": f"cell-{i}", "metadata": {}, "source": text.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "id": f"cell-{i}", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(keepends=True)})

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "cells": cells,
}
out = src.with_suffix(".ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote {out} ({len(cells)} cells)")
