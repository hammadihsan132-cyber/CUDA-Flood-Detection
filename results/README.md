# results/

| Path | What it is | Origin |
|---|---|---|
| `legacy/` | Everything produced by the ORIGINAL project (benchmark CSVs from the RTX 3050 Laptop runs, U-Net metrics, colour analysis, old charts) | Original repo. Only edit: the original author's absolute Windows project path in `selected_water_test_samples.csv` and `unet_sampling_diagnostics.json` was replaced by `<original-project-root>` (privacy); numbers untouched |
| `legacy_benchmark_audit.*` | Re-analysis of the legacy benchmark | `tools/analyze_legacy_benchmark.py` |
| `unet_audit.*` | U-Net audit | `tools/audit_unet_model.py` |
| `graphs/` (+ `figure_data/`) | Charts regenerated from raw CSVs | `tools/make_figures.py`, checked by `tools/verify_results.py` |
| `test_logs/` | Verbose CTest logs (machine paths replaced by `<project>`) | `scripts/run_tests.*` |
| `benchmark_results.csv`, `system_info.json`, `benchmark_log.txt`, `gpu_info.csv`, `profiling/`, `demo_runs/` | **Created when you run `scripts/run_all_experiments.*` on a CUDA machine.** Absent in this package on purpose. | `flood_benchmark`, `nvidia-smi`, Nsight |

`legacy/block_configuration_comparison.png` has no underlying data anywhere in the repository and is not used as evidence.
