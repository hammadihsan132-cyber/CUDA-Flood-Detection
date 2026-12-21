# Host emulation of the CUDA runtime

`cuda_emulation.h` implements the few CUDA runtime calls and language keywords the project uses (`__global__`, `__shared__`, `__syncthreads`, `threadIdx`..., `cudaMalloc`, `cudaMemcpy2D`, events, ...) on the CPU. `src/gpu_pipeline.cu` is compiled **unchanged** as C++ against it (CMake copies it to `build/*/emulation/` and defines `FLOOD_CUDA_EMULATION`).

Purpose: check kernel *logic* without a GPU - index arithmetic, bounds guards, the shared-memory tile and halo, barrier structure (kernels that use `__syncthreads` run one OS thread per CUDA thread with a real barrier), error propagation, RAII cleanup, and fault injection (`failAllocationAfter`, `failNextLaunch`) that a real GPU cannot provide on demand.

It is **not** a GPU: no warps, no coalescing, no real timing, no device floating-point behaviour. Anything built with it is labelled `emulated`, benchmark rows carry `gpu_emulated=1`, and `tools/make_figures.py` / `tools/verify_results.py` refuse such data.

A mutation check was done during development: changing the halo padding value from 0 to 255 made 4 of the 16 emulated tests fail, i.e. the tests do detect a broken shared-memory kernel.
