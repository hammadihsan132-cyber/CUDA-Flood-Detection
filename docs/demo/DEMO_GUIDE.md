# Live demonstration guide

Goal: show in ~8 minutes that (1) the system builds and its tests pass, (2) CPU and GPU produce identical output, (3) where the time goes, (4) errors are handled. Rehearse once beforehand; have `results/legacy` charts as fallback if the GPU misbehaves.

## Before the session
- Plug in the laptop, high-performance power profile, close browsers/IDEs, `nvidia-smi` shows the GPU idle.
- Build once: `scripts/build.sh linux-cuda` (Windows: `scripts\build.bat windows-nmake-cuda` from the VS x64 prompt).
- `export B=build/linux-cuda` (Windows: `set B=build\windows-nmake-cuda`; use `flood_highlight.exe`).
- Optional real image: `dataset/validation/input_images/6332.jpg` and its `_lab.png` (see `dataset/README.md`).

## Script
1. **Tests (1 min).** `scripts/run_tests.sh linux-cuda`. Say: "17 CPU tests, the CUDA tests against the CPU reference - every size/block/kernel combination and all 16.7 million colours - and the error-handling tests." Expect `100% tests passed` (`gpu_tests` must say *Passed*, not *Skipped*).
2. **One image, CPU vs GPU (2 min).** `$B/flood_highlight dataset/samples/synthetic_1600x1200.png --out results/demo`
   Point out: GPU name; launch configuration (block 16x16, grid 100x75); H2D / kernels / D2H / end-to-end; "CPU/GPU mask agreement 100 %, 0 mismatching pixels, 0 byte mismatches"; the note "agreement is not accuracy".
   Show `results/demo/comparison.png` (input | mask | highlight) and `diff_mask.png` (all black = identical).
3. **Block shape and kernel variant (2 min).** Run three times: `--block 8x8`, `--block 16x16`, `--block 32x8`; then `--morph shared`. Say what to look at: kernel time changes a little, end-to-end barely changes because transfers dominate. Quote only differences larger than the run-to-run spread (rerun if unsure).
4. **Pinned memory (30 s).** `--pinned`: H2D/D2H shrink, but "host staging memcpy" appears - explain the trade-off.
5. **Benchmark + charts (1.5 min).** `$B/flood_benchmark --quick` then `python tools/make_figures.py && python tools/verify_results.py` (prints `VERIFIED`). Show `results/graphs/gpu_time_breakdown.png` and `speedup_by_resolution.png`: "small images - GPU does not pay off; large - kernels fast, copies dominate".
6. **Robustness (1 min).** `$B/flood_highlight /no/such.png` -> clear error, exit 1. `$B/flood_highlight dataset/samples/synthetic_640x480.png --block 99x99` -> rejected before any work. (Optional with a real image: `--gt ..._lab.png` to show IoU/recall and say why they differ from agreement.)
7. **Profiling (optional).** `scripts/profile_nsight.sh` or open an existing `.nsys-rep`.

## Things you must be able to explain (examiners ask)
Why one thread per pixel; how the grid is computed and why threads guard `x<W`; what a warp reads; why shared memory needs the halo and the barrier; why transfers dominate; how kernel time differs from end-to-end; why CPU/GPU agree bit-exactly (`--fmad=false`); why agreement is not accuracy; what the emulation is and is not. See `docs/viva/VIVA_QA.md`.

## Screenshot / evidence checklist (take these on the GPU machine and put them in `docs/demo/evidence/gpu/`)
- [ ] `nvidia-smi` output (GPU model, driver, CUDA version)
- [ ] `scripts/run_tests` all passed incl. `gpu_tests`
- [ ] `flood_highlight` console output for 1600x1200 and a real FloodNet image
- [ ] `comparison.png` and an all-black `diff_mask.png`
- [ ] `flood_benchmark` console output / `results/benchmark_results.csv` opened
- [ ] charts from `results/graphs/`
- [ ] Nsight Systems timeline (H2D, six kernels, D2H) and Nsight Compute summary of one morphology kernel, if the tools are installed
After taking screenshots, re-run `python tools/build_report.py` (nothing to embed automatically - add the images to the report/slides manually if required by your instructor).
Do **not** screenshot or present emulator runs as GPU runs.

## If something fails
| Symptom | Action |
|---|---|
| `gpu_tests` Skipped | no GPU visible: `nvidia-smi`; in WSL/containers enable GPU passthrough |
| Mask mismatch / exit code 2 | stop, do not present speedups; run `test_gpu` and note the failing case - this is a real bug |
| Timings jump around | background load / power saving; rerun, increase `--repeats` |
| Out of memory | smaller image; the pipeline needs 8 bytes per pixel of free device memory |
