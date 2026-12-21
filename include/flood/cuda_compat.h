// Selects the real CUDA runtime or the host emulation used for logic testing on
// machines without an NVIDIA GPU (see tests/emulation/README.md).
//
// FLOOD_LAUNCH / FLOOD_LAUNCH_SYNC are the only way kernels are launched. With
// nvcc they expand to the normal <<<grid, block>>> launch; in emulation they
// run the kernel body on the host (FLOOD_LAUNCH_SYNC: one OS thread per CUDA
// thread, required for kernels that call __syncthreads()).
#pragma once

#ifdef FLOOD_CUDA_EMULATION
#include "cuda_emulation.h"
#else
#include <cuda_runtime.h>
#define FLOOD_LAUNCH(kernel, grid, block, ...) kernel<<<(grid), (block)>>>(__VA_ARGS__)
#define FLOOD_LAUNCH_SYNC(kernel, grid, block, ...) kernel<<<(grid), (block)>>>(__VA_ARGS__)
#endif
