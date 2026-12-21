// CUDA implementation of the flood-region highlighting pipeline.
//
// This header contains no CUDA types, so it can be included from plain C++
// translation units (apps, tests). The implementation lives in
// src/gpu_pipeline.cu.
#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "flood/image.h"

namespace flood {

// Thrown for every CUDA failure (allocation, launch, copy, device missing ...).
class GpuError : public std::runtime_error {
public:
    explicit GpuError(const std::string& what) : std::runtime_error(what) {}
};

struct GpuDeviceInfo {
    int deviceIndex = 0;
    std::string name;
    int computeMajor = 0;
    int computeMinor = 0;
    std::size_t totalGlobalMemBytes = 0;
    std::size_t freeGlobalMemBytes = 0;
    int multiprocessorCount = 0;
    int cudaCoresPerSm = 0;  // 0 = unknown architecture
    int maxThreadsPerBlock = 0;
    int warpSize = 0;
    std::size_t sharedMemPerBlockBytes = 0;
    int runtimeVersion = 0;  // e.g. 12060
    int driverVersion = 0;
    bool emulated = false;   // true if running on the host emulation, not a GPU
};

// Fills `info` for device `deviceIndex`. Returns false and sets `error` when no
// usable CUDA device exists (never throws).
bool queryGpuDevice(int deviceIndex, GpuDeviceInfo& info, std::string* error);

enum class MorphKernel {
    Global,  // every thread reads its 3x3 neighbourhood from global memory
    Shared   // block cooperatively stages a (bx+2)x(by+2) tile in shared memory
};
const char* toString(MorphKernel k);

struct GpuOptions {
    int blockX = 16;
    int blockY = 16;
    MorphKernel morph = MorphKernel::Global;
    // Stage host data through page-locked (pinned) buffers. Faster PCIe copies,
    // but costs one extra host memcpy per direction (included in timings).
    bool pinned = false;
    int deviceIndex = 0;
};

// Throws std::invalid_argument for unusable block shapes.
void validateGpuOptions(const GpuOptions& options);

struct GpuTimings {
    // All values in milliseconds for ONE processing pass.
    double h2dMs = 0;        // host->device copy of the input (CUDA events)
    double thresholdMs = 0;  // threshold kernel
    double morphMs = 0;      // 4 morphology kernels (open + close)
    double highlightMs = 0;  // highlight kernel
    double kernelMs = 0;     // h2d-end .. highlight-end (all kernels + launch gaps)
    double d2hMs = 0;        // device->host copy of mask + highlighted image
    double stageMs = 0;      // host-side memcpy into/out of pinned staging (0 if !pinned)
    double totalMs = 0;      // host wall clock: start of upload .. results in host memory
};

// Owns all device buffers for one image size and block configuration. Buffers
// are allocated once (constructor) and reused across process() calls, which is
// how a real service would amortise cudaMalloc. RAII: the destructor releases
// everything, even if the constructor throws half-way.
class GpuPipeline {
public:
    GpuPipeline(int width, int height, const GpuOptions& options);
    ~GpuPipeline();
    GpuPipeline(const GpuPipeline&) = delete;
    GpuPipeline& operator=(const GpuPipeline&) = delete;

    // Upload -> kernels -> download. `input` may be non-contiguous. Outputs are
    // (re)allocated as packed images. Throws GpuError / std::invalid_argument.
    GpuTimings process(const ImageView& input, Image& mask, Image& highlighted);

    // One-off cost of cudaMalloc/cudaMallocHost + event creation (constructor).
    double allocMs() const;
    // Bytes of device memory held by this pipeline.
    std::size_t deviceBytes() const;
    const GpuOptions& options() const;
    int width() const;
    int height() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Theoretical occupancy (resident warps / max warps per SM) for each kernel at
// the given options, from cudaOccupancyMaxActiveBlocksPerMultiprocessor.
struct OccupancyReport {
    double threshold = 0;
    double morph = 0;
    double highlight = 0;
    bool available = false;  // false on the host emulation
};
OccupancyReport queryOccupancy(const GpuOptions& options);

// Average host-side cost of launching an empty kernel (microseconds): launch
// overhead of the CUDA runtime, independent of any useful work.
double measureEmptyKernelLaunchUs(int iterations);

// Debug/testing helper: free device memory in bytes (cudaMemGetInfo).
std::size_t gpuFreeMemoryBytes();

}  // namespace flood
