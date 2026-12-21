# Execution evidence

| Folder / file | What it is | GPU evidence? |
|---|---|---|
| `cpu_only_run_macos_arm64/` + `.log` | `flood_highlight --cpu-only` on `dataset/samples/synthetic_1600x1200.png`, Apple M5 (macOS arm64), real CPU timings | No (CPU only) |
| `EMULATED_host_run_not_gpu/` + `.log` | The same pipeline on the **host emulation** of CUDA, synthetic 640x480. Shows the output files and a 0-pixel mismatch; its "GPU" timings are meaningless | **No - never cite its timings** |
| `../../results/test_logs/ctest_cpu-only_*.txt` | Verbose CTest log of the 6 tests that ran on the preparation machine | No |
| `../../results/legacy/` | Real RTX 3050 Laptop measurements from the original project | Yes (original author's runs) |

**To add on a CUDA machine:** the screenshots listed in `docs/demo/DEMO_GUIDE.md`, saved under `docs/demo/evidence/gpu/`. No GPU screenshots exist in this package because none could be taken in the preparation environment; none were fabricated.
