# Viva questions and answers

Answers are short on purpose; the numbers quoted come from this project's files. Where a number depends on your own GPU run, the answer says "look at your CSV".

## A. Problem and design
**1. What does the system do, and what does it not do?** It highlights candidate flood-water pixels (HSV colour rule + morphological clean-up) for human review and compares a CPU and a CUDA implementation. It is not a validated flood detector: on FloodNet the rule has high precision (~89-99 %) but low recall (mean ~32 %) and misses muddy water.

**2. Why is this problem suited to a GPU?** Every output pixel depends on at most a 3x3 neighbourhood, so ~12 million independent work items per image; same instruction sequence for every pixel (SIMT-friendly).

**3. Why did you keep the HSV algorithm?** It is transparent, parallel and reproducible, it keeps legacy results comparable, and no alternative was justified within scope (the existing U-Net has mIoU 0.218 and would need its own GPU implementation and measurement to count as CUDA work).

**4. Which trade-offs did you face?** Speed vs accuracy (simple rule is fast, not accurate); memory vs throughput (8N vs 11N bytes, pinned memory); kernel complexity vs maintainability (shared-memory tile vs 9 plain loads); transfer vs compute (copies dominate).

**5. Why 4-5 kernels instead of one?** Each stage needs the *complete* previous result in its neighbourhood: morphology reads neighbours produced by other blocks, and there is no grid-wide barrier inside a kernel; kernel boundaries are the global synchronisation. Fusing threshold with the first erosion is possible (future work) using a tile with halo and recomputing the threshold in the halo.

## B. CUDA execution model
**6. How is the image mapped to threads?** One thread per pixel; 2-D blocks (bx,by), 2-D grid `ceil(W/bx) x ceil(H/by)`; `x = blockIdx.x*blockDim.x+threadIdx.x`, same for y; linear index `size_t(y)*W+x`.

**7. Why `if (x >= W || y >= H) return;`?** The grid is rounded up, so edge blocks contain threads outside the image. Without the guard they would read/write out of bounds. (In the shared-memory kernel the guard is after `__syncthreads()`: all threads must reach the barrier, otherwise undefined behaviour/deadlock.)

**8. What is a warp? How does it matter here?** 32 threads executed in lock-step, numbered row-major within a block. A 32x8 block makes a warp one contiguous row segment (96 bytes of BGR input); an 8x8 block makes a warp span 4 rows with 8 pixels each, i.e. four separate shorter segments: less efficient coalescing.

**9. What is coalescing? Is your threshold kernel coalesced?** Adjacent threads accessing adjacent addresses are served by few memory transactions. Yes: consecutive `threadIdx.x` read consecutive 3-byte pixels. (Byte loads are narrower than ideal; `uchar4` loads are a possible improvement - not implemented.)

**10. What is thread divergence and where can it happen?** Threads of a warp taking different branch paths serialise. Candidates: the hue branches in the threshold kernel and the border tests in morphology. Only the border blocks diverge in morphology; hue divergence depends on image content. I would confirm with Nsight Compute's branch-efficiency metric - I did not measure it unless your profiling folder contains it.

**11. What is occupancy? What limits it for 8x8 blocks?** Resident warps / maximum warps per SM. On compute capability 8.6 an SM holds at most 16 blocks and 1536 threads: 8x8 = 64 threads x 16 blocks = 1024 threads (67 %); 16x16 and 32x8 (256 threads) fit 6 blocks = 1536 threads (100 %) if registers allow. The benchmark records the API-reported theoretical occupancy per configuration. High occupancy is not a goal in itself; it hides latency.

**12. Why is `erode`/`dilate` a template parameter?** The choice is known at compile time; the compiler emits two specialised kernels without a runtime branch in the inner loop.

**13. Explain the shared-memory kernel.** The block loads a (bx+2)x(by+2) tile (its pixels + a 1-pixel halo) from global memory with coalesced, strided cooperative loads; `__syncthreads()`; each thread then reads its 3x3 neighbourhood from shared memory. Out-of-image halo cells are 0, which gives exactly the reference border behaviour for both operators. It reduces global reads per pixel from 9 to about 1.2-1.6 but adds a barrier and shared-memory use; with caches, the gain may be small - that is what the experiment measures.

**14. Where could a race or deadlock occur?** Race: reading the tile before all threads have written it - prevented by the barrier. Deadlock/UB: a thread returning before `__syncthreads()` - prevented by placing the bounds guard after it. Between kernels, the default stream orders execution.

**15. Why 64-bit indices?** `y*W+x` with 12-50 MP and `*3` for BGR can approach/overflow 32-bit ranges for very large images; `size_t` is safe.

## C. Memory and transfers
**16. Describe the memory layout.** Device: input 3N, mask A N, mask B N (ping-pong), output 3N = 8N bytes. Allocated once per image size and reused. The original used 11N and allocated per call.

**17. Why are transfers the bottleneck?** Per frame 3N bytes go up and 4N down over PCIe; the kernels do ~19N bytes of device-memory traffic at hundreds of GB/s. In the original data the kernels were ~12 % of the GPU time (4.3 ms of 39.7 ms for ~12 MP). Effective copy rates were 1.4-4.4 GB/s.

**18. Pageable vs pinned?** Pageable copies go through a driver staging buffer; pinned (page-locked) memory can be DMA'd directly (faster) but is a scarce resource and, in my implementation, needs an extra host `memcpy` because the caller's image is in pageable memory - both are timed. Whether pinned wins is shown by the benchmark's `pinned_vs_pageable` data.

**19. What would you do to cut the transfer cost?** (Not implemented, so not measured.) Download only the mask (N instead of 4N, -75 % D2H); overlap copy and compute with streams and double buffering; keep data on the GPU across pipeline stages; bit-pack the mask.

**20. Why `cudaMemcpy2D` for the input?** It gathers rows with an arbitrary source pitch into the packed device buffer, supporting non-contiguous images (ROI views) without a host-side copy.

## D. Measurement
**21. How do you time things? Why events?** Kernels/copies run asynchronously, so a host clock around a launch measures only the launch. CUDA events are recorded in the stream and measure the GPU-side interval. End-to-end uses the host clock from before the upload to results in host memory, which also captures launch latency and host staging.

**22. Why warm-up and medians?** The first call pays context creation, module loading, page faults and clock ramp-up; medians resist outliers from OS noise. I also report SD, min, max and p95.

**23. Kernel time vs end-to-end time - which speedup matters?** End-to-end for the user; kernel-only shows the compute capability and the best case if transfers were hidden. I report both.

**24. Define speedup, throughput and efficiency.** Speedup = T_CPU/T_GPU. Throughput = megapixels per second. Parallel efficiency = speedup/processors; meaningful for OpenMP (S/threads, measured). For the GPU I report speedup divided by CUDA cores for completeness, but "cores" are not comparable with CPU cores, so I rely on kernel fraction and effective bandwidth.

**25. Your legacy speedup was 32-95x. Do you trust it?** No, not as a headline: CPU time varied 3.3x between same-size images, the CPU baseline used per-pixel `Mat::at` with no multithreading, and the summary column is a mean of ratios. It is real data from a real GPU, kept with those caveats. The new harness controls those factors; read your own CSV.

**26. When does the GPU not help?** Small images, where launch + copy overhead exceed the CPU time; the break-even width is in your benchmark output. Also when data must come and go for every small operation.

**27. How do you know CPU and GPU agree?** Pixel-exact comparison of masks and highlighted images in tests, in every benchmark configuration, and in the CLI (exit code 2 on difference); exhaustive test over all 16.7M colours; float arithmetic made identical with `--fmad=false`/`-ffp-contract=off`.

## E. Correctness, honesty, ethics
**28. CPU/GPU agreement is 100 %. Is the flood detection 100 % accurate?** No. Agreement measures that two implementations compute the same function; accuracy compares the function with ground truth. IoU on image 6279 was 0.0 for both.

**29. What was *not* run in your environment?** The real-GPU tests, `nvcc` compilation, and the new benchmark sweep; they were prepared and logic-tested on a host emulation, and the report states this. (If you have run them since, say so and show the logs.)

**30. What is the host emulation and why is it legitimate?** A CPU implementation of the CUDA API subset that runs the *same source file* with real block barriers. It checks logic (indices, halo, cleanup, error paths, fault injection). It cannot say anything about speed, warps, coalescing or device floating point; its results are never used as GPU data and the tools refuse emulated CSVs.

**31. Why did you remove OpenCV?** The hard-coded OpenCV path made the build non-portable; image I/O is not part of the CUDA work; `stb` is public-domain and lets the CPU reference and tests build anywhere. JPEG decoders can differ slightly from OpenCV's, which only changes inputs, not the CPU/GPU comparison.

**32. Is the U-Net GPU-accelerated by you?** No. It was trained with PyTorch (which uses cuDNN) in the original project; I audited it (mIoU 0.218, two classes never predicted) and kept it out of every timing.

**33. Ethical issues?** False negatives (muddy water) could misdirect responders -> human review, documented limits; privacy of aerial imagery; dataset licence and citation; no unsupported claims.

**34. What would you do next?** Mask-only download, streams with pinned double buffering, kernel fusion/separable morphology, vectorised loads, a better segmentation model with GPU inference - each to be implemented *and measured* before any claim.

## F. Quick numbers to remember (original RTX 3050 Laptop data; check your own CSV for the new ones)
12 MP image: kernels ~4.3 ms, end-to-end ~39.7 ms, CPU ~0.9-2.9 s; kernels ~12 % of GPU time; masks agreed on 27/27 images; colour rule recall ~32 %, precision ~89-99 % when it fires; U-Net mIoU 0.218.
