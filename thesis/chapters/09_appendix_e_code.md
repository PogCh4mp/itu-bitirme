# Appendix E. Source code and reproducibility

The code, the notebook, the result tables and the source of this text are in one repository,
`https://github.com/PogCh4mp/itu-bitirme`. The dataset is not included; it is available from its authors (Meshram and
Patil, 2022).

**Table E.1 — Repository layout.**

| path | content |
|---|---|
| `data_prep/prepare_data.py` | cleaning, near-duplicate grouping and the leak-free split (§3.2) |
| `training/train_fruitqc.py`, `.ipynb` | all experiments, pruning, export, quantization and the field fine-tuning (Chapters 4 and 5) |
| `runs/v1/bundle/` | exported models, head weights, thresholds and the notebook's tables and figures |
| `pi_app/` | the dashboard, the inference engine, the benchmark and their tests (§4.8) |
| `report/` | scripts that evaluate the exported models; their tables are in `report/results/` |
| `field/` | import, labels and grouping of the field photographs (§3.3) |
| `thesis/` | this text and its figures |

**Table E.2 — Where the results come from.**

| result | command or script |
|---|---|
| Tables 6.1, 6.2, 6.9 | `training/train_fruitqc.ipynb` |
| Tables 6.3, 6.4, 6.6, 6.7 | `report/run_all_models.py` (ARM); the x86 column of Table 6.7 is from the notebook |
| Table 6.5 | `report/grayscale_shortcut.py` |
| Table 6.8 | `pi_app/benchmark.py` on the Raspberry Pi 5 |
| Table 6.10 | `report/heatmap_deletion.py` |
| calibration of the deployed model (§7.4) | `report/calibration_deployed.py` |
| Tables 6.12 and 6.13 | `report/field_before.py` |
| Figures 6.7 and 6.8, heatmap positions (§6.8.2) | `report/field_analysis.py` |

**Running the dashboard without a Raspberry Pi.** The application accepts a folder of pictures in place of the camera:

```bash
cd pi_app
streamlit run app.py -- --bundle ../runs/v1/bundle --source folder:../demo_photos
```

**Repeating the training.** The notebook runs on Google Colab with a T4 GPU. Setting `FRUITQC_SMOKE=1` runs the same steps
on a few images per class, which checks an installation in minutes but gives no meaningful accuracy.
