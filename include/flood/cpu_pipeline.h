// CPU reference implementation (plain C++17, optional OpenMP).
//
// Pipeline (identical to the original project):
//   1. HSV colour threshold      -> binary candidate-water mask (0/255)
//   2. Opening  = erode, dilate  -> removes isolated noise pixels
//   3. Closing  = dilate, erode  -> fills small holes
//   4. Highlight = 55 % original + 45 % red where mask != 0
//
// Border semantics (the GPU kernels reproduce them exactly):
//   * erosion : a pixel whose 3x3 neighbourhood leaves the image becomes 0
//   * dilation: out-of-image neighbours are ignored
#pragma once

#include <cstdint>
#include <vector>

#include "flood/image.h"

namespace flood {

struct CpuOptions {
    // Number of OpenMP threads. 1 = strictly serial baseline (default).
    // Values > 1 only have an effect when the build has OpenMP support.
    int threads = 1;
};

// True if this binary was compiled with OpenMP.
bool cpuHasOpenMP();
// Maximum number of threads OpenMP would use (1 without OpenMP).
int cpuMaxThreads();

// Full pipeline. `mask` becomes a 1-channel 0/255 image, `highlighted` a
// 3-channel BGR image, both packed (contiguous) and the same size as `input`.
// Throws std::invalid_argument for empty / malformed input.
void runCpuPipeline(const ImageView& input, Image& mask, Image& highlighted,
                    const CpuOptions& options = CpuOptions());

// ---- individual stages (exposed for unit tests) ---------------------------
void cpuThreshold(const ImageView& input, std::vector<std::uint8_t>& mask,
                  const CpuOptions& options = CpuOptions());
void cpuMorphology3x3(const std::vector<std::uint8_t>& src, std::vector<std::uint8_t>& dst,
                      int width, int height, bool erode,
                      const CpuOptions& options = CpuOptions());
void cpuHighlight(const ImageView& input, const std::vector<std::uint8_t>& mask,
                  Image& output, const CpuOptions& options = CpuOptions());

// Classification of a single BGR pixel (exposed so tests can sweep all colours).
bool cpuIsCandidateWater(std::uint8_t b, std::uint8_t g, std::uint8_t r);

}  // namespace flood
