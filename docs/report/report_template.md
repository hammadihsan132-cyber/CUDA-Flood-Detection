# Abstract

Large aerial and satellite images are used after floods to decide where field teams should look first, but a single 12-megapixel frame already took {{L_CPU_TYPICAL}} on one CPU core with the original implementation. This project designs, implements and evaluates a GPU-accelerated **flood-region highlighting** pipeline in CUDA C++: an HSV colour rule marks candidate-water pixels, a 3x3 morphological opening and closing removes speckle and fills pinholes, and the candidates are blended with red for a human reviewer. A C++17 CPU reference and a CUDA implementation (one thread per pixel, two morphology kernel variants, configurable block shape, pageable or pinned host memory) were built, and the GPU output is compared pixel-for-pixel with the reference.

The measured evidence has three layers, which this report keeps strictly apart. (1) **Real GPU measurements** from the original project (NVIDIA GeForce RTX 3050 Laptop GPU, {{LEGACY_IMAGES}} FloodNet images) show a CPU/GPU end-to-end speedup of {{L_SPEEDUP_MIN}}x to {{L_SPEEDUP_MAX}}x (against a naive, noisy CPU baseline - see the caveats in Section 10.2.1) with 100 % mask agreement, and that the CUDA kernels are only {{L_KERNEL_SHARE}} % of the GPU end-to-end time: host-device transfers dominate. (2) {{ABSTRACT_NEW}} (3) **Logic validation** on a machine without a GPU: the CPU reference tests and a host emulation of the CUDA runtime exercise every kernel index calculation, boundary rule, shared-memory halo, error path and cleanup path; this is correctness evidence only and carries no performance information.

The CPU/GPU agreement measures implementation fidelity, **not** flood-detection accuracy. Against FloodNet ground truth the colour rule has high precision ({{RULE_PREC_MIN}}-{{RULE_PREC_MAX}} % on {{RULE_PREC_N}} images) but low recall (mean {{RULE_RECALL_MEAN}} %), and finds no water at all in {{RULE_ZERO}} of {{RULE_IMAGES}} analysed images (muddy water). The output is therefore a screening aid whose every result must be reviewed by a person.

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

1. **HSV threshold.** For each pixel convert BGR to HSV (single-precision float): $V=\max$, $S=(\max-\min)/\max$, hue by the usual six-sector formula. The pixel is a candidate if $170^\circ \le H \le 260^\circ$, $S \ge 0.12$ and $V \ge 25$.
2. **Opening** (erode, dilate) with a 3x3 square removes isolated candidate pixels.
3. **Closing** (dilate, erode) fills one-pixel holes.
4. **Highlight.** Where the final mask is non-zero: $out = 0.55\,orig + 0.45\,(0,0,255)_{BGR}$; elsewhere the pixel is copied.

**Border semantics** (identical on CPU and GPU, tested explicitly): erosion treats pixels outside the image as background (so the one-pixel border ring of an all-water image is cleared), dilation ignores them.

**Why this algorithm?** It is transparent (an analyst can read the rule), parallel, cheap and exactly reproducible. Its weakness is accuracy (Section 10.3). The audit looked for a justified replacement and did **not** change the algorithm: a learned model would not be a CUDA-kernel exercise unless its inference were itself implemented and measured, and the existing U-Net's quality (mIoU {{UNET_MIOU}}) does not justify substituting it.

## 5.2 Work and arithmetic intensity (per pixel)

| Stage | Reads | Writes | Arithmetic | Expected limiter |
|---|---|---|---|---|
| Threshold | 3 B | 1 B | about 30 float ops, 2 divisions, branches | compute / latency |
| Each of 4 morphology passes | up to 9 B (cache-served) | 1 B | 9 compares | memory |
| Highlight | 4 B | 3 B | 3 multiplies | memory |

Ideal DRAM traffic if the 3x3 neighbourhoods are served by cache is $19N$ bytes for $N$ pixels (4 + 4x2 + 7). The CPU and GPU therefore both process an image in a few passes over about 4-5 buffers of size $N$.

## 5.3 CPU reference

`runCpuPipeline` runs the stages as separate passes over `std::vector<uint8_t>` buffers using raw pointers (no per-pixel `cv::Mat::at`, unlike the original). `CpuOptions::threads` selects the number of OpenMP threads; `threads = 1` is the serial baseline used for the headline speedups, and the multi-threaded version is reported separately so that the GPU is also compared with a parallel CPU. Results are bit-identical for any thread count (tested).

## 5.4 GPU pipeline

Six kernel launches on the default stream (so ordering needs no extra synchronisation): `thresholdKernel`, `erode`, `dilate`, `dilate`, `erode`, `highlightKernel`. Morphology exists in two variants selected at run time: **global** (each thread reads its 9 neighbours from global memory) and **shared** (the block cooperatively loads a $(b_x+2)\times(b_y+2)$ tile with halo into shared memory). Erode/dilate are `template<bool>` bodies behind two `__global__` entry points, so there is no runtime branch on the operator.

# 6. CUDA kernel explanations

**Index mapping.** Every kernel uses `x = blockIdx.x*blockDim.x + threadIdx.x`, `y = blockIdx.y*blockDim.y + threadIdx.y` and the linear pixel index `size_t(y)*width + x` (64-bit arithmetic so 12-50 MP images cannot overflow 32 bits). The grid is `ceil(W/bx) x ceil(H/by)`, so edge blocks overhang the image; each kernel begins with `if (x >= width || y >= height) return;`. In the shared-memory kernel this guard comes **after** `__syncthreads()`, because every thread of the block must reach the barrier.

**thresholdKernel.** Reads three consecutive bytes (B, G, R) at `pixel*3`, performs the float HSV test and writes 0 or 255. Consecutive `threadIdx.x` read consecutive 3-byte triples, so a full warp reads 96 contiguous bytes: coalesced. The hue branch (`maximum == r / g / b`) can diverge inside a warp where colours change; on aerial imagery neighbouring pixels are expected to select the same branch, so divergence should be limited (an expectation, not a measurement: Nsight Compute's branch-efficiency counters would confirm it), and the branch costs a few instructions rather than a memory access. The kernel is compiled with `--fmad=false` so that the float expressions equal the host IEEE evaluation (`-ffp-contract=off` on the host); without this, fused multiply-add could flip pixels that lie exactly on a threshold.

**Morphology (global).** 9 loads per thread; neighbouring threads re-read overlapping addresses, which the L1/L2 caches absorb. Simple, short and maintainable. The border rule is implemented with a bounds test per neighbour.

**Morphology (shared).** Each block loads its tile with a strided cooperative loop (`for (i = tid; i < tw*th; i += threads)`), which works for any block shape because the tile has more cells than the block has threads. Cells outside the image are filled with 0, which reproduces both border rules at once: `min(..., 0) = 0` (erosion clears) and `max(..., 0)` leaves a dilation unchanged. After `__syncthreads()` each thread reads its 9 values from the tile. Global reads per output pixel fall from 9 to about $1 + $ halo overhead, at the price of the loop, the barrier and shared-memory capacity ($(b_x+2)(b_y+2)$ bytes; a static maximum of $66^2$ bytes supports blocks up to 64x64).

**highlightKernel.** Reads input and mask, writes the blended pixel with exactly the CPU's float expressions (`truncate(v + 0.5)`, clamped).

**Kernel launch overhead.** Six launches per frame cost a fixed amount of host time regardless of image size; `measureEmptyKernelLaunchUs` measures it. {{LAUNCH_SENTENCE}} For small images this fixed cost dominates the kernels, which is one reason small images do not benefit from the GPU.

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

*Expected* (a hypothesis, tested in Section 10): 32x8 gives the most coalesced row-wise warp access; 8x8 loses occupancy to the block-count limit and, with a 4-row warp footprint, touches more memory segments; 16x16 is a balanced compromise; in the shared-memory kernel, small blocks pay a larger halo overhead ($(b_x+2)(b_y+2)/(b_xb_y)$ = 1.56 for 8x8, 1.27 for 16x16, 1.25 for 32x8).

{{BLOCK_RESULTS}}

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

{{TEST_STATUS}}

## 9.3 Numerical differences explained

The only floating-point sensitivity is the HSV rule. Evaluated over every 8-bit colour, single precision and double precision disagree on {{FLOAT_DISAGREE}} of 16,777,216 colours; these lie exactly on a threshold (e.g. $S = 0.12$ is not representable). Because CPU and GPU use the same IEEE single-precision sequence (`--fmad=false`, `-ffp-contract=off`, `fmodf`/`fmaxf` semantics), they classify every colour identically; the exhaustive GPU test checks this directly. The legacy GPU runs recorded 100 % mask agreement on all {{LEGACY_IMAGES}} images.

# 10. Experimental results

## 10.1 Experimental setup and hardware

{{HARDWARE_TABLE}}

**Method.** Every GPU configuration: {{METHOD_GPU}}. Timers: CPU - `steady_clock` around the whole pipeline; H2D, kernels and D2H - CUDA events on the default stream (kernels = from the end of the upload to the end of the highlight kernel, so launch gaps are included); end-to-end - host wall clock from before the upload (including host staging in pinned mode) until the results are in host memory. Host output buffers are allocated before the timer starts (a service would reuse them); the one-time device allocation is reported separately. Medians are reported, with standard deviation and min/max in the CSV. Inputs are generated deterministically or loaded; image decoding is never timed. Each configuration is also checked against the CPU reference, and a mismatch makes the benchmark exit with an error.

**Metrics.** Speedup $S = T_{CPU}/T_{GPU}$ (kernel-only and end-to-end). Throughput = megapixels / seconds. **Parallel efficiency** $E_p = S_p/p$: for the OpenMP CPU, $p$ = number of threads and $S_p = T_1/T_p$. For the GPU the number of "processors" is not comparable with CPU cores, so the CSV also reports a *core-normalised* value $S_{e2e}/N_{CUDA\;cores}$ for completeness; it is expected to be far below 1 and must not be read as inefficiency. Two further ratios are more informative: **kernel fraction** $T_{kernel}/T_{e2e}$ and **effective bandwidth** (ideal bytes $19N$ divided by kernel time, a lower bound on achieved DRAM throughput, comparable with the card's datasheet peak).

## 10.2 Performance results

### 10.2.1 Original implementation (real RTX 3050 Laptop GPU measurements, {{LEGACY_IMAGES}} images)

These numbers come from `results/legacy/*.csv` and were re-analysed (not re-measured) by `tools/analyze_legacy_benchmark.py`. Block shape 8x8, pageable memory, 5 repetitions per run, no CPU warm-up. Rows are means over the listed images.

{{LEGACY_TABLE}}

![Figure 4. Legacy GPU time breakdown per image: transfers dominate.](../../results/graphs/legacy_gpu_time_breakdown.png)

Findings from the legacy data:
- Kernels are **{{L_KERNEL_SHARE}} %** of GPU end-to-end time (mean {{L_KERNEL_MS}} ms of {{L_E2E_MS}} ms); H2D + D2H are **{{L_TRANSFER_SHARE}} %**, D2H alone {{L_D2H_SHARE}} %. Effective transfer rates are only {{L_H2D_GBS}} GB/s (H2D) and {{L_D2H_GBS}} GB/s (D2H), consistent with pageable-memory copies; the cause was not isolated in the original data.
- If the kernels were infinitely fast, the end-to-end speedup could not exceed $T_{CPU}/(T_{H2D}+T_{D2H})$ = {{L_AMDAHL}}; the measured speedups are well below this, so transfers are the bottleneck, as in Amdahl's law with the transfer as the serial part.
- Effective kernel throughput (ideal-traffic basis) is {{L_EFF_KERNEL_GBS}} GB/s. Whether this is near the card's peak must be judged against the datasheet bandwidth of the exact variant; it is not asserted here.
- **Reliability warning.** CPU time varies by up to {{L_CPU_SPREAD}}x between images of identical size ({{L_CPU_MIN}}-{{L_CPU_MAX}} ms) although the amount of work is the same, and D2H varies {{L_D2H_MIN}}-{{L_D2H_MAX}} ms; kernel time varies only 1-2 % within a resolution. The speedups of {{L_SPEEDUP_MIN}}-{{L_SPEEDUP_MAX}}x therefore reflect uncontrolled machine state as much as the algorithm, and the legacy summary's speedup column is a mean of per-run ratios, not the ratio of the means. That is why the new benchmark uses warm-up, many repetitions, medians and a recorded machine description. The CPU baseline of the original also used per-pixel `cv::Mat::at` access, a naive baseline that inflates the speedup; the new reference uses raw pointers and can also run multi-threaded.
- Only two resolutions and one block shape were measured; the original `block_configuration_comparison.png` has no underlying data in the repository and is therefore **not used as evidence** (it is kept in `results/legacy/`).

{{BENCH_RESULTS}}

## 10.3 Detection accuracy of the colour rule (separate from performance)

Evidence available in the repository (`water_color_analysis.csv`, `classifier_validation.csv`, `6279_accuracy.csv`): on {{RULE_IMAGES}} analysed FloodNet validation images the rule recovers on average **{{RULE_RECALL_MEAN}} %** of the ground-truth water pixels (range {{RULE_RECALL_MIN}}-{{RULE_RECALL_MAX}} %); when it fires its precision is {{RULE_PREC_MIN}}-{{RULE_PREC_MAX}} % ({{RULE_PREC_N}} images); on {{RULE_ZERO}} images it finds nothing (e.g. image 6279: 15.9 % of pixels are water, 0.06 % are predicted, IoU = 0.00, for both CPU and GPU). Flood water in FloodNet is frequently brown/muddy, outside the blue hue band. The rule is a transparent screening aid; its output must not be used as an automated decision.

# 11. Audit of the existing U-Net model (separate from the CUDA benchmark)

{{UNET_SECTION}}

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

The project delivers a verified CPU reference and CUDA implementation of flood-region highlighting, a measurement methodology that separates kernel, transfer and end-to-end time, an audit of the original work, and a reproducible package. The central engineering finding of the real measurements is that **for this workload the GPU kernels are fast ({{L_KERNEL_MS}} ms for a 12 MP image) but host-device transfers account for about {{L_TRANSFER_SHARE}} % of the time**, so optimisation effort belongs in data movement, not in the kernels.

**Future work (not implemented, therefore not measured).**
1. *Mask-only mode:* skip the highlight kernel and the 3N-byte download when only the mask is needed (3 of the 4N bytes downloaded today); the highlight can be composited by the viewer.
2. *Streams and double buffering* to overlap transfers of frame $k+1$ with the kernels of frame $k$, using pinned buffers.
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

{{COMPLIANCE_TABLE}}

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
