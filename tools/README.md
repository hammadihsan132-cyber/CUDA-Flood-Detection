# tools/

## New (this upgrade)
| Script | Purpose |
|---|---|
| `make_figures.py` | All report charts from `results/benchmark_results.csv` and legacy CSVs (+ `figure_data/` sidecars). Refuses emulated data. |
| `verify_results.py` | Independent re-derivation of every plotted number from the raw CSV (standard library only). |
| `analyze_legacy_benchmark.py` | Audit of the original benchmark data -> `results/legacy_benchmark_audit.{json,md}` |
| `audit_unet_model.py` | U-Net audit from the stored confusion matrix -> `results/unet_audit.{json,md}` |
| `make_diagrams.py` | Architecture / decomposition / memory diagrams |
| `build_report.py`, `build_presentation.py` | Technical report (.docx/.md), slides (.pptx) and speaker script; data-driven. `docgen.py`, `report_data.py`, `compliance.py`, `common_plot.py` are helpers. |

## Original scripts (kept; written for the FloodNet layout in `dataset/README.md` and a Windows checkout)
Dataset/label audits (`audit_dataset.py`, `audit_all_splits.py`, `class_distribution.py`, `inspect_flood_masks.py`, `analyze_water_colors.py`, ...), U-Net (`train_unet.py`, `evaluate_unet.py`, `diagnose_unet_sampling.py`, `test_unet_gpu.py`, notebook), logistic model (`train_water_model.py`, `evaluate_water.py`), batch accuracy run (`run_batch_25.py`: set `FLOOD_EXE=build/<preset>/flood_highlight[.exe]`), `legacy_plot_results.py`. They need `requirements-legacy.txt`, the dataset, and were **not re-run** during this upgrade. Some may still write absolute paths into their outputs.
