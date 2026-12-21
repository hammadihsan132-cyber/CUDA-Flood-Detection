# GPU-Accelerated Flood-Region Highlighting with CUDA

COMP-460 Parallel and Distributed Computing - Complex Computing Problem (PAF-IAST, Fall 2026).
A C++17 CPU reference and a CUDA C++ implementation of an HSV-threshold + morphology pipeline that highlights *candidate* flood-water regions in aerial images for **human review**, with a measurement harness that separates kernel, transfer and end-to-end time.

> **Read this first - what is and is not verified in this package**
> - Real NVIDIA-GPU measurements that exist: the *original* project's runs on an RTX 3050 Laptop GPU (`results/legacy/`, re-analysed, not re-measured).
> - The *new* benchmark sweep (block shapes, resolutions, kernel variants, pinned memory) and the real-GPU test-suite **were not run** where this package was prepared (macOS, no NVIDIA GPU, no `nvcc`). They run with one command on a CUDA machine (below). Until then the report, charts and slides say "not yet measured" instead of showing numbers.
> - What *was* run here: 17 CPU tests, 16 CUDA-logic tests on a host emulation of the CUDA runtime, CLI smoke tests, a clang CUDA-frontend syntax check of the `.cu` file (not `nvcc`). See `docs/TEST_STATUS.md`.
> - CPU/GPU agreement is not flood-detection accuracy. The colour rule finds ~1/3 of ground-truth water on average and nothing in muddy images; it is a screening aid.

## 1. Requirements
| Need | Version | Notes |
|---|---|---|
| NVIDIA GPU + driver | compute capability >= 7.5 for the default build | other GPUs: `-DCMAKE_CUDA_ARCHITECTURES=<cc>` or `native` |
| CUDA Toolkit | >= 11.8 (original project used 12.6) | provides `nvcc`; Nsight tools optional |
| CMake | >= 3.24 | |
| C++17 compiler | MSVC 2019/2022 (Windows), GCC >= 9 (Linux) | must be supported by your CUDA version |
| Python | >= 3.9 | only for charts / report / slides: `pip install -r requirements.txt` |

No OpenCV is needed any more (image I/O uses the bundled public-domain `stb` headers). OpenMP is used automatically if the compiler has it.

## 2. Build
**Linux / WSL**
```bash
scripts/build.sh linux-cuda            # architectures 75;80;86;89
# or: scripts/build.sh linux-cuda-native   # exactly the installed GPU
```
**Windows** (open *x64 Native Tools Command Prompt for VS 2022*; `nvcc` must be on PATH)
```bat
scripts\build.bat windows-nmake-cuda   # sm_86 = RTX 30xx; edit CMakePresets.json for another GPU
```
**Any machine, no GPU** (CPU reference + emulated CUDA logic tests only)
```bash
scripts/build.sh cpu-only
```
Equivalent plain CMake: `cmake --preset <name> && cmake --build --preset <name>`. Binaries land in `build/<preset>/`.

## 3. Test
```bash
scripts/run_tests.sh linux-cuda         # Windows: scripts\run_tests.bat windows-nmake-cuda
```
Logs are saved in `results/test_logs/`. With a GPU you get `cpu_unit_tests`, `gpu_tests` (real CUDA), `emulated_gpu_logic_tests`, CLI smoke tests; `gpu_tests` reports *Skipped* (exit code 77) if no device is found. Details: `docs/TEST_STATUS.md`.

## 4. Run
```bash
# one image, CPU vs GPU, outputs in results/run1 (legacy positional form <image> [width] [outdir] also works)
build/linux-cuda/flood_highlight dataset/samples/synthetic_1600x1200.png --out results/run1
# options: --block 8x8|16x16|32x8   --morph global|shared   --pinned   --repeats N   --cpu-threads N   --cpu-only
#          --gt <FloodNet *_lab.png> (accuracy vs ground truth)   --synthetic WxH   --device N
```
Outputs: `input.png`, `cpu_mask.png`, `gpu_mask.png`, `cpu_highlighted.png`, `gpu_highlighted.png`, `diff_mask.png` (black = identical), `comparison.png`, `performance.csv`. The exit code is 2 if the GPU result differs from the CPU reference.

## 5. Reproduce all measurements, charts, report and slides (needs a GPU)
```bash
scripts/run_all_experiments.sh linux-cuda        # add --quick for a 3-resolution smoke run
# Windows: scripts\run_all_experiments.bat windows-nmake-cuda
```
It runs: tests -> hardware capture -> `flood_benchmark` sweep (`results/benchmark_results.csv`, `results/system_info.json`) -> demo runs -> `tools/make_figures.py` -> `tools/verify_results.py` (charts re-derived from the CSV) -> `tools/build_report.py` -> `tools/build_presentation.py`.
Close other heavy programs first; on a laptop use AC power and the high-performance profile. Optional profiling: `scripts/profile_nsight.sh` (Nsight Systems/Compute).

Manual benchmark example: `build/linux-cuda/flood_benchmark --widths 1024,4096 --blocks 8x8,16x16,32x8 --morph global,shared --pinned off,on`.

## 6. Layout
```
include/flood/   public headers (image, params, cpu_pipeline, gpu_pipeline, metrics, ...)
src/             cpu_pipeline.cpp  gpu_pipeline.cu  metrics.cpp  image_io.cpp  synthetic.cpp  main.cpp (flood_highlight)
benchmarks/      benchmark.cpp (flood_benchmark)
tests/           test_cpu.cpp  test_gpu.cpp  emulation/ (host CUDA emulation)  syntax_check/ (clang CUDA parse)
tools/           make_figures, verify_results, build_report, build_presentation, audits, original dataset/U-Net scripts (see tools/README.md)
scripts/         build / test / experiments / profiling (.sh and .bat)
models/          original U-Net checkpoint (31 MB) + logistic-regression files + class weights
dataset/         README (how to get FloodNet) + synthetic samples
results/         legacy/ (original measurements), graphs/, audits, test_logs/, (benchmark_results.csv after your run)
docs/            report/ presentation/ demo/ viva/ + AUDIT_REPORT, COMPLIANCE_MATRIX, TEST_STATUS
original_history/ git bundle of the original repository
```

## 7. Documents (start here for assessment)
- `docs/report/Technical_Report.docx` (+ `.md`): the technical report. Regenerated by `python tools/build_report.py`.
- `docs/presentation/CUDA_Flood_Detection_CCP.pptx`, `SPEAKER_SCRIPT.md`
- `docs/demo/DEMO_GUIDE.md` (live demo script and screenshot checklist), `docs/viva/VIVA_QA.md`
- `docs/AUDIT_REPORT.md` (what was found in the original repository and what changed), `docs/COMPLIANCE_MATRIX.md`

## 8. Verification status of the commands in this README
| Command | Run during preparation? |
|---|---|
| `cmake --preset cpu-only`, build, `ctest` (6 tests) | Yes - macOS arm64, Apple clang 21, CMake 4.5.1: all passed |
| `flood_highlight` (CPU-only and emulated GPU), invalid path / invalid block rejection | Yes |
| `flood_benchmark` (emulated GPU, small sizes) -> CSV -> `make_figures --allow-emulated` -> `verify_results` | Yes (pipeline check only; output discarded, not GPU data) |
| `tools/analyze_legacy_benchmark.py`, `audit_unet_model.py`, `make_figures.py` (legacy charts), `build_report.py`, `build_presentation.py` | Yes |
| `linux-cuda` / `windows-nmake-cuda` presets, `nvcc` compile, `gpu_tests`, real `flood_benchmark`, Nsight scripts, `.bat` files | **No** - need a CUDA machine / Windows |

## 9. Troubleshooting
- *"No CUDA compiler found: building CPU-only"* - install the CUDA Toolkit and put `nvcc` on PATH (Windows: use the VS x64 prompt and check `where nvcc cl`).
- *Unsupported GNU/MSVC version* - use a host compiler supported by your CUDA release (see NVIDIA's installation guide).
- *`no kernel image is available`* - the GPU's compute capability is not in `CMAKE_CUDA_ARCHITECTURES`; reconfigure with `-DCMAKE_CUDA_ARCHITECTURES=native`.
- *`gpu_tests` skipped* - no device visible (check `nvidia-smi`, container GPU flags, driver).
- *Benchmark noise* - close browsers/other GPU users, use AC power, re-run; check the standard deviations in the CSV.
