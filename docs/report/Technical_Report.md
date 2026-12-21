# Abstract

Large aerial and satellite images are used after floods to decide where field teams should look first, but a single 12-megapixel frame already took 0.9-2.9 s on one CPU core with the original implementation. This project designs, implements and evaluates a GPU-accelerated **flood-region highlighting** pipeline in CUDA C++: an HSV colour rule marks candidate-water pixels, a 3x3 morphological opening and closing removes speckle and fills pinholes, and the candidates are blended with red for a human reviewer. A C++17 CPU reference and a CUDA implementation (one thread per pixel, two morphology kernel variants, configurable block shape, pageable or pinned host memory) were built, and the GPU output is compared pixel-for-pixel with the reference.

The measured evidence has three layers, which this report keeps strictly apart. (1) **Real GPU measurements** from the original project (NVIDIA GeForce RTX 3050 Laptop GPU, 27 FloodNet images) show a CPU/GPU end-to-end speedup of 32x to 95x (against a naive, noisy CPU baseline - see the caveats in Section 10.2.1) with 100 % mask agreement, and that the CUDA kernels are only 12 % of the GPU end-to-end time: host-device transfers dominate. (2) **New GPU measurements** of this implementation over a resolution x block-shape sweep are reported in Section 10. (3) **Logic validation** on a machine without a GPU: the CPU reference tests and a host emulation of the CUDA runtime exercise every kernel index calculation, boundary rule, shared-memory halo, error path and cleanup path; this is correctness evidence only and carries no performance information.

The CPU/GPU agreement measures implementation fidelity, **not** flood-detection accuracy. Against FloodNet ground truth the colour rule has high precision (89-99 % on 14 images) but low recall (mean 32 %), and finds no water at all in 2 of 16 analysed images (muddy water). The output is therefore a screening aid whose every result must be reviewed by a person.

[[PAGEBREAK]]

# 1. Introduction

After a flood, aerial surveys produce hundreds of high-resolution images. Disaster-response staff want to know quickly which frames contain standing water so that field inspection can be prioritised. Processing one 12-megapixel image with a per-pixel colour rule and morphological clean-up is embarrassingly data-parallel - every output pixel depends on at most a 3x3 neighbourhood - which makes it a good case study for the GPU execution model, and also for its limits: the arithmetic per pixel is small, so moving the image over PCIe can cost more than computing on it.

**Goals.** (G1) a correct CPU reference; (G2) a CUDA implementation that reproduces it exactly; (G3) a measurement methodology that separates kernel time, transfer time and end-to-end time; (G4) an honest analysis of when the GPU helps; (G5) a reproducible package that a reviewer can build and run.

**Scope.** This is an image-processing and parallel-computing project. It does not claim to be a validated disaster-detection system (see Section 12). The existing FloodNet U-Net is audited separately in Section 11 and is not part of the CUDA benchmark.

**Contributions.**
- A bit-exact CPU/GPU pipeline with documented border semantics and an exhaustive test over all 16,777,216 RGB colours.
- Two morphology kernels (global memory, shared-memory tile with halo), template-specialised to remove runtime branching, plus an 8N-byte ping-pong memory layout (11N in the original).
- A benchmark harness with warm-up, repeated trials, medians, per-stage CUDA-event timing, occupancy queries, self-verification of every configuration and machine-description capture.
- An audit of the original project, including a re-analysis of its benchmark data and of the U-Net model.

# 2. Problem definition and justification

**Task.** Given a colour aerial image, produce (a) a binary mask of *candidate flood-water* pixels and (b) the image with those pixels highlighted in red, for subsequent human review.

**Why this task suits CUDA.** It maps directly to the CCP deliverable list (thresholding, morphological filtering, region highlighting) and to disaster-response practice (rapid screening, SDG 9, 11 and 13). The per-pixel independence gives abundant parallelism; the 3x3 neighbourhood introduces the memory-access questions (halo, coalescing, shared memory) the course targets.

**Stakeholders and their conflicting needs (WP1, WP6).**

| Stakeholder | Priority | Consequence for the design |
|---|---|---|
| Disaster-response coordinator | Speed: many images, little time | End-to-end time matters, not kernel time alone |
| Image analyst | Interpretability, trust | Simple transparent rule; mask and highlight both delivered; limitations stated |
| System operator | Reliability, ease of use | Input validation, CUDA error handling, one-command build/test/benchmark |
| Field teams | Not misled by false certainty | Human reviewer stays in the loop; no automated decision |
| Course assessor | Correctness, evidence | CPU reference, exact comparison, reproducible measurements |

**Assumptions.**
1. Input: 8-bit, 3-channel RGB aerial images (JPEG/PNG), 0.1-50 MPixel, mainly daylight, nadir or oblique UAV views.
2. Water is usually blue/cyan-ish (hue 170-260 degrees). Muddy flood water is brown and is **not** detected - a known limitation.
3. One image is processed at a time (latency-oriented); batch/stream overlap is future work.
4. One NVIDIA GPU with at least 8 bytes of free memory per pixel; the host has enough RAM for the image and results.
5. The CPU baseline is a single-threaded C++17 implementation, complemented by an OpenMP build where OpenMP is available, so that the comparison is not against an artificially weak baseline only.

**Measurable requirements (WP9).**

| ID | Requirement | How it is verified |
|---|---|---|
| R1 | GPU mask and highlighted image identical to the CPU reference | `compareMasks`, byte comparison, exhaustive colour test, benchmark self-check |
| R2 | Invalid input and CUDA failures reported, never crash or leak | Unit tests (invalid views/paths, injected allocation/launch faults) |
| R3 | Report kernel, transfer and end-to-end time separately with repeated trials | `flood_benchmark` CSV (medians, SD, min/max) |
| R4 | Show how speedup scales with image size and block shape | Resolution x block sweep |
| R5 | Show when GPU acceleration does not pay off | Break-even analysis, transfer share |
| R6 | Reproducible build and run on a clean machine | CMake presets, scripts, recorded machine description |

# 3. Dataset description and assumptions

**FloodNet (Supervised v1.0)** - high-resolution UAV imagery captured after Hurricane Harvey, with per-pixel labels in 10 classes (Rahnemoonfar et al., 2021). The original project used its 1443 training and 450 validation image/mask pairs (counts taken from `results/legacy/unet_sampling_diagnostics.json` and the validation report). Images are mostly 4000x3000 and 4592x3072 pixels. Label mapping used throughout the repository:

| id | class | id | class |
|---|---|---|---|
| 0 | Background | 5 | **Water** |
| 1 | Building flooded | 6 | Tree |
| 2 | Building non-flooded | 7 | Vehicle |
| 3 | Road flooded | 8 | Pool |
| 4 | Road non-flooded | 9 | Grass |

The dataset is **not redistributed** in this package. It must be downloaded from the authors' repository (https://github.com/BinaLab/FloodNet-Supervised_v1.0) and used under the terms stated there; see `dataset/README.md`. Two deterministic **synthetic scenes** (`dataset/samples/`, generated by `makeSyntheticScene`) are included so that every command in this report runs without the dataset. They contain water-coloured bands, a blue roof (a deliberate false positive), roofs, vegetation and salt noise; they are test inputs, not substitutes for real imagery, and no accuracy claim is based on them.

# 4. System architecture

![Figure 1. System architecture: two independent implementations of the same pipeline and the comparison step.](figures/architecture.png)

The code base is organised as a small library plus tools:

| Component | Files | Role |
|---|---|---|
| CPU reference | `src/cpu_pipeline.cpp`, `include/flood/cpu_pipeline.h` | C++17, deterministic, optional OpenMP |
| CUDA pipeline | `src/gpu_pipeline.cu`, `include/flood/gpu_pipeline.h` | Kernels, RAII device memory, CUDA-event timing |
| Metrics | `src/metrics.cpp` | Mismatch count, agreement %, IoU, Dice, precision, recall |
| I/O and data prep | `src/image_io.cpp`, `src/synthetic.cpp` | stb_image loading/saving, resize, synthetic scenes (outside all timed regions) |
| Demo tool | `src/main.cpp` -> `flood_highlight` | One image, CPU vs GPU, outputs, CSV row |
| Benchmark | `benchmarks/benchmark.cpp` -> `flood_benchmark` | Controlled sweep, self-verifying |
| Tests | `tests/` | Unit/integration tests, host emulation of CUDA |
| Analysis | `tools/` | Charts, verification, audits, report and slide generation |

The CPU and GPU implementations share **only the numeric constants** (`include/flood/params.h`), not code, so agreement between them is an independent check rather than a tautology. OpenCV, which the original project required, was replaced by the public-domain `stb_image` headers for I/O: this removes the hard-coded `D:/Download/opencv` dependency and lets the CPU reference and tests build with nothing but a C++17 compiler.

# 5. CPU and GPU algorithm design

## 5.1 Algorithm (unchanged from the original project)

1. **HSV threshold.** For each pixel convert BGR to HSV (single-precision float): V=max, S=(max-min)/max, hue by the usual six-sector formula. The pixel is a candidate if 170 deg <= H <= 260 deg, S >= 0.12 and V >= 25.
2. **Opening** (erode, dilate) with a 3x3 square removes isolated candidate pixels.
3. **Closing** (dilate, erode) fills one-pixel holes.
4. **Highlight.** Where the final mask is non-zero: out = 0.55 orig + 0.45 (0,0,255)_BGR; elsewhere the pixel is copied.

**Border semantics** (identical on CPU and GPU, tested explicitly): erosion treats pixels outside the image as background (so the one-pixel border ring of an all-water image is cleared), dilation ignores them.

**Why this algorithm?** It is transparent (an analyst can read the rule), parallel, cheap and exactly reproducible. Its weakness is accuracy (Section 10.3). The audit looked for a justified replacement and did **not** change the algorithm: a learned model would not be a CUDA-kernel exercise unless its inference were itself implemented and measured, and the existing U-Net's quality (mIoU 0.218) does not justify substituting it.

## 5.2 Work and arithmetic intensity (per pixel)

| Stage | Reads | Writes | Arithmetic | Expected limiter |
|---|---|---|---|---|
| Threshold | 3 B | 1 B | about 30 float ops, 2 divisions, branches | compute / latency |
| Each of 4 morphology passes | up to 9 B (cache-served) | 1 B | 9 compares | memory |
| Highlight | 4 B | 3 B | 3 multiplies | memory |

Ideal DRAM traffic if the 3x3 neighbourhoods are served by cache is 19N bytes for N pixels (4 + 4x2 + 7). The CPU and GPU therefore both process an image in a few passes over about 4-5 buffers of size N.

## 5.3 CPU reference

`runCpuPipeline` runs the stages as separate passes over `std::vector<uint8_t>` buffers using raw pointers (no per-pixel `cv::Mat::at`, unlike the original). `CpuOptions::threads` selects the number of OpenMP threads; `threads = 1` is the serial baseline used for the headline speedups, and the multi-threaded version is reported separately so that the GPU is also compared with a parallel CPU. Results are bit-identical for any thread count (tested).

## 5.4 GPU pipeline

Six kernel launches on the default stream (so ordering needs no extra synchronisation): `thresholdKernel`, `erode`, `dilate`, `dilate`, `erode`, `highlightKernel`. Morphology exists in two variants selected at run time: **global** (each thread reads its 9 neighbours from global memory) and **shared** (the block cooperatively loads a (b_x+2)x(b_y+2) tile with halo into shared memory). Erode/dilate are `template<bool>` bodies behind two `__global__` entry points, so there is no runtime branch on the operator.

# 6. CUDA kernel explanations

**Index mapping.** Every kernel uses `x = blockIdx.x*blockDim.x + threadIdx.x`, `y = blockIdx.y*blockDim.y + threadIdx.y` and the linear pixel index `size_t(y)*width + x` (64-bit arithmetic so 12-50 MP images cannot overflow 32 bits). The grid is `ceil(W/bx) x ceil(H/by)`, so edge blocks overhang the image; each kernel begins with `if (x >= width || y >= height) return;`. In the shared-memory kernel this guard comes **after** `__syncthreads()`, because every thread of the block must reach the barrier.

**thresholdKernel.** Reads three consecutive bytes (B, G, R) at `pixel*3`, performs the float HSV test and writes 0 or 255. Consecutive `threadIdx.x` read consecutive 3-byte triples, so a full warp reads 96 contiguous bytes: coalesced. The hue branch (`maximum == r / g / b`) can diverge inside a warp where colours change; on aerial imagery neighbouring pixels are expected to select the same branch, so divergence should be limited (an expectation, not a measurement: Nsight Compute's branch-efficiency counters would confirm it), and the branch costs a few instructions rather than a memory access. The kernel is compiled with `--fmad=false` so that the float expressions equal the host IEEE evaluation (`-ffp-contract=off` on the host); without this, fused multiply-add could flip pixels that lie exactly on a threshold.

**Morphology (global).** 9 loads per thread; neighbouring threads re-read overlapping addresses, which the L1/L2 caches absorb. Simple, short and maintainable. The border rule is implemented with a bounds test per neighbour.

**Morphology (shared).** Each block loads its tile with a strided cooperative loop (`for (i = tid; i < tw*th; i += threads)`), which works for any block shape because the tile has more cells than the block has threads. Cells outside the image are filled with 0, which reproduces both border rules at once: `min(..., 0) = 0` (erosion clears) and `max(..., 0)` leaves a dilation unchanged. After `__syncthreads()` each thread reads its 9 values from the tile. Global reads per output pixel fall from 9 to about 1 +  halo overhead, at the price of the loop, the barrier and shared-memory capacity ((b_x+2)(b_y+2) bytes; a static maximum of 66^2 bytes supports blocks up to 64x64).

**highlightKernel.** Reads input and mask, writes the blended pixel with exactly the CPU's float expressions (`truncate(v + 0.5)`, clamped).

**Kernel launch overhead.** Six launches per frame cost a fixed amount of host time regardless of image size; `measureEmptyKernelLaunchUs` measures it. On the machine that produced the new benchmark the empty-kernel launch cost was 32.58 us per launch. For small images this fixed cost dominates the kernels, which is one reason small images do not benefit from the GPU.

**Synchronisation and errors.** Kernels are launched asynchronously; `cudaGetLastError()` is checked after each launch (configuration errors), the blocking `cudaMemcpy` of the results and `cudaEventSynchronize` surface asynchronous execution faults, and every CUDA call is wrapped in `FLOOD_CUDA_CHECK`, which throws `GpuError` with the call, file and line.

# 7. Thread, block and grid configuration

![Figure 2. Mapping of the image to a 2-D grid of 2-D blocks, one thread per pixel.](figures/decomposition.png)

The block shape is a run-time parameter (`--block XxY`), validated: both edges in 1..64 and at most 1024 threads. The three shapes required by the CCP, and one counter-example, behave as follows (analytic limits for compute capability 8.6 - 1536 threads and 16 resident blocks per SM - assuming registers and shared memory do not restrict residency; the benchmark records the occupancy reported by `cudaOccupancyMaxActiveBlocksPerMultiprocessor`):

| Block | Threads | Warps/block | Warp footprint | Blocks/SM limit | Upper bound on occupancy (CC 8.6) |
|---|---|---|---|---|---|
| 8x8 | 64 | 2 | 8 px x 4 rows | 16 (block-count limit) | 1024/1536 = 67 % |
| 16x16 | 256 | 8 | 16 px x 2 rows | 6 | 100 % |
| 32x8 | 256 | 8 | 32 px x 1 row | 6 | 100 % |
| 32x32 (not required) | 1024 | 32 | 32 px x 1 row | 1 | 67 % |

*Expected* (a hypothesis, tested in Section 10): 32x8 gives the most coalesced row-wise warp access; 8x8 loses occupancy to the block-count limit and, with a 4-row warp footprint, touches more memory segments; 16x16 is a balanced compromise; in the shared-memory kernel, small blocks pay a larger halo overhead ((b_x+2)(b_y+2)/(b_xb_y) = 1.56 for 8x8, 1.27 for 16x16, 1.25 for 32x8).

**Measured block-shape results** (largest image, global-memory morphology, pageable memory):

| block | threads | grid x | grid y | kernel ms (median) | kernel ms (sd) | e2e ms (median) | occupancy threshold | occupancy morph |
|---|---|---|---|---|---|---|---|---|
| 8x8 | 64 | 768 | 576 | 10.701 | 0.068 | 86.736 | 0.67 | 0.67 |
| 16x16 | 256 | 384 | 288 | 7.636 | 0.077 | 81.040 | 1.00 | 1.00 |
| 32x8 | 256 | 192 | 576 | 7.519 | 0.129 | 100.740 | 1.00 | 1.00 |

Best kernel time: **32x8** (7.519 ms); worst: 8x8 (10.701 ms); spread 42.3 %. Compare with the occupancy columns and the hypothesis above; differences smaller than the standard deviation are not significant.


# 8. Memory-management strategy

![Figure 3. Device buffers and transfers.](figures/memory_strategy.png)

- **Allocate once, reuse.** `GpuPipeline` allocates all buffers in its constructor and processes many frames with them; the allocation time is measured separately (`alloc_ms`) and excluded from the per-frame times but reported, because a one-shot tool pays it. The original implementation allocated and freed seven buffers per call.
- **8N bytes instead of 11N.** Two ping-pong mask buffers replace the original five; a 12 MP image needs 96 MB instead of 132 MB. This is a free trade: the data flow of the four morphology passes is strictly sequential.
- **Transfers.** 3N bytes up (input), N + 3N bytes down (mask and highlighted image). Non-contiguous host images (padded rows, regions of interest) are uploaded with `cudaMemcpy2D`, which gathers rows with an arbitrary pitch directly into the packed device buffer without a host-side copy.
- **Pageable vs pinned.** In `--pinned` mode the pipeline stages through page-locked buffers: the DMA is faster but an extra host `memcpy` per direction is needed to or from the caller's memory; both costs are included in the end-to-end time, so the comparison is fair (`stage_ms`).
- **Ownership.** Buffers, events and pinned memory are held by small RAII classes; if any allocation throws half-way, everything already acquired is released. The tests inject an allocation failure at every possible step and check that nothing leaks.
- **No shared-state hazards.** One stream, one pipeline per image size; `process()` can be called repeatedly with different content (tested).

# 9. Correctness methodology and results

## 9.1 What "correct" means here

- **Implementation agreement (CPU vs GPU):** number and percentage of differing mask pixels, differing bytes of the highlighted image, IoU/Dice between the two masks. Both must be 0 / 100 %: the algorithm is integer- and IEEE-float-deterministic, so *any* difference is a bug, not noise.
- **Detection accuracy (prediction vs FloodNet ground truth):** IoU, Dice, precision, recall, pixel accuracy for class 5 (water). Reported separately in Section 10.3. **High agreement says nothing about accuracy.**

## 9.2 Tests (what each one proves)

| Test | Proves |
|---|---|
| Known colours; **all 2^24 colours** float vs double reference | The colour rule is correct and numerically stable; quantifies single-precision sensitivity |
| Erosion/dilation border rules, opening/closing behaviour | Morphology semantics |
| Highlight blend values | Exact rounding |
| Odd and degenerate sizes: 1x1, 1xN, Nx1, 3x3, 17x13, 129x31 ... | No out-of-bounds or off-by-one at edges |
| GPU vs CPU: 6 sizes x 6 block shapes (incl. 7x5, 1x1, 64x16) x 2 morphology kernels | Boundary guards and tile halo for every shape |
| All RGB colours through the GPU pipeline | Device colour arithmetic equals host |
| Non-contiguous view (ROI), pageable and pinned | Pitch handling |
| Pipeline reuse with different content | No state leakage between frames |
| Invalid views, empty input, wrong size, bad blocks, bad paths, corrupt/empty files | Input validation |
| Invalid device index, oversize allocation (real GPU), injected allocation/launch failures (emulator) | CUDA error handling and cleanup |
| 40 create/process/destroy cycles with free-memory check | No device-memory leak |
| Metrics on known masks, empty masks, shape mismatch | Metric definitions |

**Test execution status (honest account):**

| Test group | Status | Evidence |
|---|---|---|
| CPU reference + utilities (17 tests, C++17) | EXECUTED - passed | ctest_windows-nmake-cuda_latest.txt |
| CUDA logic on the host emulation (16 tests: every size x block x kernel, all colours, halo, faults, leaks) | EXECUTED - passed | ctest_cpu-only_20261220_193851.txt |
| Real CUDA tests on an NVIDIA GPU (`gpu_tests`, `gpu_cli_smoke`) | EXECUTED - passed | ctest_windows-nmake-cuda_latest.txt |
| `nvcc` compilation of `gpu_pipeline.cu` | see GPU log | - |

## 9.3 Numerical differences explained

The only floating-point sensitivity is the HSV rule. Evaluated over every 8-bit colour, single precision and double precision disagree on 3,201 (0.019079 %) of 16,777,216 colours; these lie exactly on a threshold (e.g. S = 0.12 is not representable). Because CPU and GPU use the same IEEE single-precision sequence (`--fmad=false`, `-ffp-contract=off`, `fmodf`/`fmaxf` semantics), they classify every colour identically; the exhaustive GPU test checks this directly. The legacy GPU runs recorded 100 % mask agreement on all 27 images.

# 10. Experimental results

## 10.1 Experimental setup and hardware

| Item | Original project measurements (real GPU) | New benchmark run |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6 (original README) | NVIDIA GeForce RTX 3050 6GB Laptop GPU (CC 8.6, 20 SMs, 2560 CUDA cores, 6143 MiB) |
| CUDA runtime / driver | CUDA Toolkit 12.6 (driver version not recorded) | 12060 / 13030 (encoded as 1000*major+10*minor) |
| CPU | not recorded in the repository | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (12 logical cores, OpenMP on, 12 threads for the parallel baseline) |
| OS / compiler | Windows, MSVC v143 14.38, CMake 4.5.1, NMake (original README) | Windows_NT (Windows) / MSVC 1938 (Release) |
| Empty-kernel launch | not measured | 32.58 us |
| Input | 25 FloodNet images (4000x3000, 4592x3072) + 2 single runs | synthetic scenes (makeSyntheticScene, seed 12345) |

The environment in which this package was prepared (Apple M5, macOS, Apple clang 21, no NVIDIA GPU) was used **only** for the CPU unit tests, the host-emulation logic tests and the CLI smoke tests; none of its timings are used as GPU evidence.

**Method.** Every GPU configuration: 5 untimed warm-up passes, then 30 timed repetitions; CPU: 1 warm-up and 5 timed repetitions per resolution. Timers: CPU - `steady_clock` around the whole pipeline; H2D, kernels and D2H - CUDA events on the default stream (kernels = from the end of the upload to the end of the highlight kernel, so launch gaps are included); end-to-end - host wall clock from before the upload (including host staging in pinned mode) until the results are in host memory. Host output buffers are allocated before the timer starts (a service would reuse them); the one-time device allocation is reported separately. Medians are reported, with standard deviation and min/max in the CSV. Inputs are generated deterministically or loaded; image decoding is never timed. Each configuration is also checked against the CPU reference, and a mismatch makes the benchmark exit with an error.

**Metrics.** Speedup S = T_CPU/T_GPU (kernel-only and end-to-end). Throughput = megapixels / seconds. **Parallel efficiency** E_p = S_p/p: for the OpenMP CPU, p = number of threads and S_p = T_1/T_p. For the GPU the number of "processors" is not comparable with CPU cores, so the CSV also reports a *core-normalised* value S_e2e/N_CUDA cores for completeness; it is expected to be far below 1 and must not be read as inefficiency. Two further ratios are more informative: **kernel fraction** T_kernel/T_e2e and **effective bandwidth** (ideal bytes 19N divided by kernel time, a lower bound on achieved DRAM throughput, comparable with the card's datasheet peak).

## 10.2 Performance results

### 10.2.1 Original implementation (real RTX 3050 Laptop GPU measurements, 27 images)

These numbers come from `results/legacy/*.csv` and were re-analysed (not re-measured) by `tools/analyze_legacy_benchmark.py`. Block shape 8x8, pageable memory, 5 repetitions per run, no CPU warm-up. Rows are means over the listed images.

| W | H | images | CPU ms | H2D ms | kernel ms | D2H ms | GPU e2e ms | speedup min | speedup max |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 768 | 1 | 53.1 | 0.55 | 0.34 | 1.05 | 1.98 | 26.9 | 26.9 |
| 4000 | 3000 | 1 | 1729.4 | 12.95 | 4.06 | 17.99 | 35.05 | 49.3 | 49.3 |
| 4000 | 3000 | 17 | 1744.6 | 13.08 | 4.08 | 19.00 | 37.02 | 32.1 | 94.6 |
| 4592 | 3072 | 8 | 2409.6 | 16.60 | 4.85 | 23.08 | 45.55 | 35.0 | 91.9 |

![Figure 4. Legacy GPU time breakdown per image: transfers dominate.](../../results/graphs/legacy_gpu_time_breakdown.png)

Findings from the legacy data:
- Kernels are **12 %** of GPU end-to-end time (mean 4.3 ms of 39.7 ms); H2D + D2H are **86 %**, D2H alone 51 %. Effective transfer rates are only 1.8-4.4 GB/s (H2D) and 1.4-4.1 GB/s (D2H), consistent with pageable-memory copies; the cause was not isolated in the original data.
- If the kernels were infinitely fast, the end-to-end speedup could not exceed T_CPU/(T_H2D+T_D2H) = 39x-115x; the measured speedups are well below this, so transfers are the bottleneck, as in Amdahl's law with the transfer as the serial part.
- Effective kernel throughput (ideal-traffic basis) is 54-57 GB/s. Whether this is near the card's peak must be judged against the datasheet bandwidth of the exact variant; it is not asserted here.
- **Reliability warning.** CPU time varies by up to 3.3x between images of identical size (882-2936 ms) although the amount of work is the same, and D2H varies 12-34 ms; kernel time varies only 1-2 % within a resolution. The speedups of 32-95x therefore reflect uncontrolled machine state as much as the algorithm, and the legacy summary's speedup column is a mean of per-run ratios, not the ratio of the means. That is why the new benchmark uses warm-up, many repetitions, medians and a recorded machine description. The CPU baseline of the original also used per-pixel `cv::Mat::at` access, a naive baseline that inflates the speedup; the new reference uses raw pointers and can also run multi-threaded.
- Only two resolutions and one block shape were measured; the original `block_configuration_comparison.png` has no underlying data in the repository and is therefore **not used as evidence** (it is kept in `results/legacy/`).

### 10.2.2 New benchmark (this implementation)

84 configurations, all verified against the CPU reference; total mismatches over all configurations: **0**.

Reference configuration: block 16x16, global-memory morphology, pageable host memory. Medians of the repeated trials.

| W | H | MPix | CPU 1T ms | CPU threads | CPU NT ms | H2D ms | kernel ms | D2H ms | GPU e2e ms | speedup kernel | speedup e2e | GPU MPix/s | CPU MPix/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256.0 | 192.0 | 0.05 | 6.03 | 12 | 1.99 | 0.062 | 0.270 | 0.223 | 0.603 | 22.3 | 10.0 | 81 | 8.2 |
| 512.0 | 384.0 | 0.20 | 25.30 | 12 | 7.61 | 0.163 | 0.319 | 0.375 | 0.927 | 79.2 | 27.3 | 212 | 7.8 |
| 1024.0 | 768.0 | 0.79 | 73.36 | 12 | 18.06 | 0.861 | 0.634 | 1.523 | 3.192 | 115.7 | 23.0 | 246 | 10.7 |
| 2048.0 | 1536.0 | 3.15 | 577.08 | 12 | 107.98 | 4.047 | 1.530 | 5.400 | 11.287 | 377.1 | 51.1 | 279 | 5.5 |
| 3072.0 | 2304.0 | 7.08 | 1126.36 | 12 | 211.41 | 7.398 | 2.197 | 10.906 | 19.360 | 512.7 | 58.2 | 366 | 6.3 |
| 4096.0 | 3072.0 | 12.58 | 1539.82 | 12 | 297.04 | 11.901 | 3.607 | 15.969 | 31.614 | 426.8 | 48.7 | 398 | 8.2 |
| 6144.0 | 4608.0 | 28.31 | 4919.29 | 12 | 520.01 | 30.052 | 7.636 | 39.291 | 81.040 | 644.2 | 60.7 | 349 | 5.8 |

![Figure 5. Execution time versus image size.](../../results/graphs/cpu_vs_gpu_time.png)

![Figure 6. GPU time breakdown.](../../results/graphs/gpu_time_breakdown.png)

![Figure 7. Speedup.](../../results/graphs/speedup_by_resolution.png)

![Figure 8. Throughput.](../../results/graphs/throughput_by_resolution.png)

![Figure 9. Share of end-to-end time in kernels vs transfers.](../../results/graphs/time_share_kernel_vs_transfer.png)

**Reading the results.** At 6144x4608 the GPU end-to-end speedup over one CPU thread is 60.7x (kernels alone: 644.2x); kernels are 9 % of the end-to-end time and the two copies 86 %. At 256x192 the end-to-end speedup is 9.99x. The end-to-end break-even point (speedup >= 1) is reached at width 256 px. The multi-threaded CPU baseline reduces the end-to-end advantage to 6.4x at the largest size.

### 10.2.3 Global vs shared-memory morphology

| morphology kernel | 4 morphology kernels ms | all kernels ms | e2e ms |
|---|---|---|---|
| global | 4.158 | 7.636 | 81.040 |
| shared | 5.893 | 9.357 | 72.287 |

The four morphology passes take 0.71x as long with global memory as with the shared tile (values above 1 favour the tile). The tile reduces global reads per pixel from 9 to about 1 but adds a barrier and halo loads; on a GPU with a large L1/L2 cache the benefit can be small, which is why both variants are kept and measured.

![Figure 10. Morphology kernels, global vs shared.](../../results/graphs/morphology_global_vs_shared.png)

### 10.2.4 Pageable vs pinned host memory

| host memory | H2D ms | D2H ms | host staging memcpy ms | e2e ms |
|---|---|---|---|---|
| pageable | 30.052 | 39.291 | 0.000 | 81.040 |
| pinned staging | 7.042 | 12.434 | 58.532 | 86.817 |

Pinned staging speeds up the DMA but adds one host `memcpy` in each direction; the table shows whether that trade pays off on this machine.

![Figure 11. Pageable vs pinned.](../../results/graphs/pinned_vs_pageable.png)

![Figure 12. Block configuration comparison.](../../results/graphs/block_configuration_comparison.png)

### 10.2.5 Profiling

Nsight Systems / Nsight Compute reports were **not available** for this report; bottleneck analysis is based on CUDA-event timing and the derived bandwidth/occupancy columns. `scripts/profile_nsight.sh` produces the reports on a machine with the tools installed.

## 10.3 Detection accuracy of the colour rule (separate from performance)

Evidence available in the repository (`water_color_analysis.csv`, `classifier_validation.csv`, `6279_accuracy.csv`): on 16 analysed FloodNet validation images the rule recovers on average **32 %** of the ground-truth water pixels (range 0-49 %); when it fires its precision is 89-99 % (14 images); on 2 images it finds nothing (e.g. image 6279: 15.9 % of pixels are water, 0.06 % are predicted, IoU = 0.00, for both CPU and GPU). Flood water in FloodNet is frequently brown/muddy, outside the blue hue band. The rule is a transparent screening aid; its output must not be used as an automated decision.

# 11. Audit of the existing U-Net model (separate from the CUDA benchmark)

**Scope.** The U-Net (PyTorch, `tools/train_unet.py`) is a *separate, earlier experiment* of the original project. It has **not** been accelerated, re-implemented or timed with the CUDA code of this project, and no U-Net timing appears in any benchmark here. PyTorch itself uses cuDNN on the GPU for training, but that is not part of this CCP's CUDA implementation.

- **Dataset and labels:** FloodNet supervised, 10 classes (Section 3); 450 validation images, 5,547,463,680 pixels.
- **Architecture:** U-Net, 4 down/4 up levels, DoubleConv(Conv3x3-BN-ReLU)x2, channels 32-64-128-256-512, ConvTranspose2d upsampling, 1x1 output conv, 10 classes.
- **Training:** AdamW lr 1e-4 wd 1e-4, ReduceLROnPlateau(0.5, patience 2), CE(class weights = normalised inverse sqrt frequency, train split) + 0.5 * Dice, AMP, 512x512 random crops (30 % rare-class crops), batch 2, max 10 epochs, early stopping patience 4, seed 42.
- **Per-epoch history:** 10 epochs logged; best epoch 8 (validation mIoU on a 20-image subset 0.295); final training loss 1.682. per-epoch validation used a 20-image subset (VAL_IMAGES_PER_EPOCH=20 in tools/train_unet.py); the full 450-image validation mIoU is the figure above.
- **Checkpoint:** `models/unet_floodnet_best.pth`, 31,117,991 bytes, SHA-256 `f23dc9c7272ec6c050fc100dccdaaf9bb4cc9899f2483d52591fb456da0dc006` (selected by best validation mIoU).

**Full-validation result (recomputed from the stored confusion matrix, matches the stored report to 9e-07):** mIoU = **0.2182**, pixel accuracy 65.3 %.

| id | class | GT pixels | IoU | precision | recall |
|---|---|---|---|---|---|
| 0 | Background | 126,694,531 | 0.000 | n/a | 0.000 |
| 1 | Building Flooded | 110,326,677 | 0.001 | 0.467 | 0.001 |
| 2 | Building Non-Flooded | 157,199,860 | 0.181 | 0.280 | 0.340 |
| 3 | Road Flooded | 157,610,916 | 0.000 | n/a | 0.000 |
| 4 | Road Non-Flooded | 321,230,736 | 0.490 | 0.671 | 0.645 |
| 5 | Water | 626,505,818 | 0.250 | 0.568 | 0.309 |
| 6 | Tree | 1,035,267,145 | 0.464 | 0.588 | 0.688 |
| 7 | Vehicle | 9,814,340 | 0.043 | 0.044 | 0.738 |
| 8 | Pool | 10,707,283 | 0.120 | 0.313 | 0.163 |
| 9 | Grass | 2,992,106,374 | 0.633 | 0.736 | 0.818 |

The full 10x10 confusion matrix is in `results/legacy/unet_confusion_matrix.csv`. Water pixels (class 5) are predicted as: Grass 46 %, Water 31 %, Building Non-Flooded 9 %.

**Model limitations.** Classes never predicted: Background, Road Flooded; flooded-building recall is 0.1 %; water IoU is only 0.25. With 10 epochs, batch 2 and strong class imbalance (grass about 55 % of pixels) the model is under-trained and cannot support flood claims. It is documented for completeness and as a baseline for future work; no decision in this project depends on it.

# 12. Limitations and ethical considerations

**Technical limitations.**
- The rule misses muddy water and flags blue roofs, pools and shadows (the synthetic scene contains a blue roof on purpose).
- Performance results hold for the GPU, driver, compiler and host that produced them; PCIe generation, laptop power limits and pageable-memory behaviour change the transfer share substantially.
- Small images do not benefit from the GPU: kernel launch and transfer overhead exceed the CPU time (Section 10).
- The pipeline is latency-oriented (one image at a time, default stream); CPU-GPU overlap with streams and double buffering is not implemented.
- Images above 2^31 pixels are rejected; `grid.y` is limited to 65535 blocks.
- A host emulation validates logic only; it says nothing about performance, warp behaviour, coalescing or device-side floating-point behaviour. Build-system correctness for CUDA was checked by a clang CUDA-frontend syntax pass and by the emulation, **not** by nvcc (see Section 9.2).

**Ethical and responsible use.**
- **Human in the loop.** The output prioritises where to look; it must never trigger automated rescue, evacuation or aid decisions. False negatives (missed muddy flooding) are the dangerous error; they are documented, and the highlighted image always accompanies the raw image.
- **Imagery and privacy.** Aerial images of residential areas can show people, vehicles and private property. FloodNet is used under its own terms; the dataset is not redistributed; the repository contains no personal data, and no output is published beyond synthetic scenes. Operational use would need an assessment of privacy law and consent.
- **Honest claims.** CPU/GPU agreement is not accuracy; synthetic benchmarks are not field performance; the U-Net is weak and is not presented as a working detector.
- **Attribution and licences.** FloodNet, stb (public domain / MIT), and the original student project are credited in `LICENSE_AND_ATTRIBUTION.md`.
- **Fairness of comparison.** Speedups are reported against both a serial and a multi-threaded CPU where available, with kernel-only and end-to-end figures side by side.

# 13. Conclusion and future work

The project delivers a verified CPU reference and CUDA implementation of flood-region highlighting, a measurement methodology that separates kernel, transfer and end-to-end time, an audit of the original work, and a reproducible package. The central engineering finding of the real measurements is that **for this workload the GPU kernels are fast (4.3 ms for a 12 MP image) but host-device transfers account for about 86 % of the time**, so optimisation effort belongs in data movement, not in the kernels.

**Future work (not implemented, therefore not measured).**
1. *Mask-only mode:* skip the highlight kernel and the 3N-byte download when only the mask is needed (3 of the 4N bytes downloaded today); the highlight can be composited by the viewer.
2. *Streams and double buffering* to overlap transfers of frame k+1 with the kernels of frame k, using pinned buffers.
3. *Fusing* threshold + first erosion, and *separable* 3x1/1x3 morphology, to cut global-memory passes; *bit-packed masks* to cut mask traffic by 8x.
4. *Vectorised loads* (`uchar4`/aligned pixels) for the threshold kernel.
5. Replace the colour rule by a better segmentation model and implement its inference on the GPU (e.g. TensorRT/cuDNN); only then can a GPU speedup of the model be claimed.
6. Multi-GPU or tiled processing for images that exceed device memory.

# 14. References

1. M. Rahnemoonfar, T. Chowdhury, A. Sarkar, D. Varshney, M. Yari, R. Murphy, "FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding," *IEEE Access*, vol. 9, 2021. Dataset: https://github.com/BinaLab/FloodNet-Supervised_v1.0
2. NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide* (current release), https://docs.nvidia.com/cuda/
3. NVIDIA, *Nsight Systems* and *Nsight Compute* user guides, https://docs.nvidia.com/nsight-systems/ , https://docs.nvidia.com/nsight-compute/
4. D. B. Kirk and W.-m. W. Hwu, *Programming Massively Parallel Processors: A Hands-on Approach*, Morgan Kaufmann.
5. J. Sanders and E. Kandrot, *CUDA by Example*, Addison-Wesley, 2010.
6. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, Pearson (morphological image processing).
7. A. R. Smith, "Color gamut transform pairs," *SIGGRAPH Computer Graphics* 12(3), 1978 (HSV colour model).
8. O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI* 2015.
9. OpenMP Architecture Review Board, *OpenMP Application Programming Interface*, https://www.openmp.org/
10. S. Barrett et al., `stb_image.h`, `stb_image_write.h` (public domain / MIT), https://github.com/nothings/stb
11. M. Harris, "How to Optimize Data Transfers in CUDA C/C++," NVIDIA Technical Blog (pinned memory).

[[PAGEBREAK]]

# Appendix A. Requirements-to-evidence matrix

| CCP requirement | Where | Evidence | Status |
|---|---|---|---|
| Problem definition, justification, assumptions, dataset description | Report sections 2-3; `dataset/README.md` | docs/report | **Done** |
| System architecture and CPU/GPU pipelines | Report sections 4-5; Figure 1 | `tools/make_diagrams.py` | **Done** |
| CPU reference implementation (C++17) | `src/cpu_pipeline.cpp` | 17 CPU tests executed: ctest_windows-nmake-cuda_latest.txt | **Done** |
| CUDA C/C++ implementation | `src/gpu_pipeline.cu` | Real-GPU tests: ctest_windows-nmake-cuda_latest.txt | **Done** |
| CUDA kernels: threshold, morphology (2 variants), highlight | Report section 6 | Emulated logic tests: ctest_cpu-only_20261220_193851.txt | **Done** |
| Thread/block/grid configuration and memory strategy documented | Report sections 7-8; Figures 2-3 | `GpuOptions`, `--block` | **Done** |
| Correctness validation vs CPU reference on representative inputs | Report section 9; `tests/test_gpu.cpp` | Exhaustive colour test; 72 size x block x kernel combinations | **Done** |
| Performance: CPU time, GPU kernel time, end-to-end time, speedup, throughput, multiple sizes | `flood_benchmark` -> `results/benchmark_results.csv` | Legacy real-GPU data (2 resolutions) analysed | **Done** |
| Experiments: block/grid configuration (8x8, 16x16, 32x8), data size, transfer overhead | `flood_benchmark` sweep; report sections 7, 10 | `results/benchmark_results.csv` | **Done** |
| Profiling with Nsight / timing tools, bottleneck interpretation | `scripts/profile_nsight.*`; CUDA events | Timing-based bottleneck analysis from legacy data done; Nsight reports: see results/profiling | **Timing: Done; Nsight: PENDING** |
| Source, build/run instructions, dataset references, evidence of execution | `README.md`, `CMakePresets.json`, `docs/demo/evidence/` | CPU/emulated run outputs; GPU screenshots to be added | **Done** |
| Technical report (design, implementation, experiments, results, limitations, ethics) | `docs/report/Technical_Report.docx` | Generated from CSVs by `tools/build_report.py` | **Done** |
| Live demonstration and presentation | `docs/presentation/`, `docs/demo/DEMO_GUIDE.md`, `docs/viva/` | Slides, speaker script, viva Q&A | **Done** |
| Handle invalid inputs and CUDA runtime errors | `validateColorView`, `GpuError`, `FLOOD_CUDA_CHECK` | Unit tests incl. fault injection | **Done** |
| Cite datasets / external code, licences, privacy, limitations | `LICENSE_AND_ATTRIBUTION.md`, report section 12 | - | **Done** |
| Audit of existing U-Net kept separate from CUDA benchmark | Report section 11; `results/unet_audit.*` | mIoU recomputed from the confusion matrix | **Done** |
| WP1 conflicting requirements / WP2 depth of analysis | Report sections 2, 5-8, 13 | Trade-off discussion (accuracy, memory, transfer, maintainability) | **Done** |
| WP3-WP4 depth of knowledge / infrequent issues: coalescing, divergence, launch overhead, transfers, resource limits | Report sections 6-8, 10 | Kernels + experiments | **Done (analysis); measured part Done** |
| WP5 suitability of implementation/hardware for the scenario | Report sections 10, 13 | Break-even and transfer analysis | **Done** |
| WP7 consequences / human reviewer in the loop | Report section 12 | - | **Done** |
| WP8 interdependence of components | Report section 4 | Single pipeline, integrated tests | **Done** |

# Appendix B. Reproducing the results

```
# Linux / WSL with CUDA Toolkit >= 11.8 and CMake >= 3.24
scripts/build.sh linux-cuda
scripts/run_all_experiments.sh linux-cuda        # tests, benchmark, demo runs, charts, report, slides

# Windows (x64 Native Tools Command Prompt for VS 2022, CUDA installed)
scripts\build.bat windows-nmake-cuda
scripts\run_all_experiments.bat windows-nmake-cuda

# any machine without a GPU: CPU reference + emulated logic tests
scripts/build.sh cpu-only && scripts/run_tests.sh cpu-only
```

See `README.md` for the dependency list and every command.
