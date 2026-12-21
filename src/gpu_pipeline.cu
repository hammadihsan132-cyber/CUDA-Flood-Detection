// CUDA implementation of the flood-region highlighting pipeline.
//
// Decomposition: one CUDA thread per pixel, 2-D blocks, 2-D grid that covers
// the image (ceil-division, every kernel bounds-checks). Six kernel launches:
//
//   thresholdKernel  : BGR -> 0/255 candidate-water mask         (compute bound)
//   erode/dilate x4  : 3x3 morphology, open then close           (memory bound)
//   highlightKernel  : blend red overlay where mask != 0         (memory bound)
//
// All launches go to the default stream, so ordering is guaranteed without
// extra synchronisation; the only host synchronisation points are the blocking
// cudaMemcpy calls and the final cudaEventSynchronize.
#include "flood/gpu_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>

#include "flood/cuda_compat.h"
#include "flood/params.h"

namespace flood {

const char* toString(MorphKernel k) { return k == MorphKernel::Shared ? "shared" : "global"; }

namespace {

#define FLOOD_CUDA_CHECK(call)                                                          \
    do {                                                                                \
        const cudaError_t flood_err__ = (call);                                         \
        if (flood_err__ != cudaSuccess) {                                               \
            throw GpuError(std::string("CUDA error: ") + cudaGetErrorString(flood_err__) + \
                           " [" #call "] at " + __FILE__ + ":" + std::to_string(__LINE__)); \
        }                                                                               \
    } while (0)

// ============================================================================
// Device code
// ============================================================================

__device__ __forceinline__ bool isCandidateWaterDevice(unsigned char b8, unsigned char g8,
                                                       unsigned char r8) {
    const float b = b8 / 255.0f;
    const float g = g8 / 255.0f;
    const float r = r8 / 255.0f;

    const float maximum = fmaxf(r, fmaxf(g, b));
    const float minimum = fminf(r, fminf(g, b));
    const float delta = maximum - minimum;

    float hue = 0.0f;
    if (delta > 1.0e-6f) {
        if (maximum == r) {
            hue = 60.0f * fmodf((g - b) / delta, 6.0f);
        } else if (maximum == g) {
            hue = 60.0f * (((b - r) / delta) + 2.0f);
        } else {
            hue = 60.0f * (((r - g) / delta) + 4.0f);
        }
        if (hue < 0.0f) hue += 360.0f;
    }

    const float saturation = (maximum <= 1.0e-6f) ? 0.0f : delta / maximum;
    const float value = maximum * 255.0f;

    return hue >= kHueMinDeg && hue <= kHueMaxDeg && saturation >= kSaturationMin &&
           value >= kValueMin;
}

// Thread (x, y) <-> pixel (x, y). Consecutive threadIdx.x -> consecutive pixels,
// so a warp reads 32 consecutive pixels (96 contiguous bytes) = coalesced.
__global__ void thresholdKernel(const unsigned char* bgr, unsigned char* mask, int width,
                                int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;  // grid is rounded up: guard the overhang

    const size_t pixel = static_cast<size_t>(y) * width + x;
    const size_t byteIndex = pixel * 3;
    mask[pixel] = isCandidateWaterDevice(bgr[byteIndex + 0], bgr[byteIndex + 1],
                                         bgr[byteIndex + 2])
                      ? 255
                      : 0;
}

// ---- morphology, variant A: straight from global memory --------------------
// The erode/dilate choice is a template parameter (resolved at compile time),
// so there is no runtime branch and therefore no warp divergence on it.
template <bool Erode>
__device__ __forceinline__ void morphGlobalBody(const unsigned char* src, unsigned char* dst,
                                                int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char result = Erode ? 255 : 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                if (Erode) result = 0;  // erosion: outside the image counts as background
                continue;               // dilation: outside is ignored
            }
            const unsigned char v = src[static_cast<size_t>(ny) * width + nx];
            result = Erode ? (v < result ? v : result) : (v > result ? v : result);
        }
    }
    dst[static_cast<size_t>(y) * width + x] = result;
}

__global__ void erodeGlobalKernel(const unsigned char* src, unsigned char* dst, int w, int h) {
    morphGlobalBody<true>(src, dst, w, h);
}
__global__ void dilateGlobalKernel(const unsigned char* src, unsigned char* dst, int w, int h) {
    morphGlobalBody<false>(src, dst, w, h);
}

// ---- morphology, variant B: shared-memory tile with 1-pixel halo ------------
// Each block loads a (blockDim.x+2) x (blockDim.y+2) tile ONCE (coalesced,
// row-major), then every thread reads its 9 neighbours from fast shared memory.
// Global reads per output pixel drop from 9 to ~1 + halo overhead.
// Out-of-image halo cells are filled with 0, which reproduces the reference
// border rule for BOTH operators: min(...,0)=0 (erosion -> background) and
// max(...,0) leaves a dilation unchanged (outside ignored).
constexpr int kTileCells = (kMaxBlockDim + 2) * (kMaxBlockDim + 2);

template <bool Erode>
__device__ __forceinline__ void morphSharedBody(const unsigned char* src, unsigned char* dst,
                                                int width, int height) {
    __shared__ unsigned char tile[kTileCells];

    const int tw = blockDim.x + 2;
    const int th = blockDim.y + 2;
    const int threadsInBlock = blockDim.x * blockDim.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int gx0 = blockIdx.x * blockDim.x - 1;
    const int gy0 = blockIdx.y * blockDim.y - 1;

    // Strided cooperative load: handles any block shape (tile is larger than the block).
    for (int i = tid; i < tw * th; i += threadsInBlock) {
        const int tx = i % tw;
        const int ty = i / tw;
        const int gx = gx0 + tx;
        const int gy = gy0 + ty;
        tile[i] = (gx >= 0 && gx < width && gy >= 0 && gy < height)
                      ? src[static_cast<size_t>(gy) * width + gx]
                      : static_cast<unsigned char>(0);
    }
    __syncthreads();  // every thread of the block must reach this barrier -> no early return above

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char result = Erode ? 255 : 0;
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            const unsigned char v = tile[(threadIdx.y + dy) * tw + threadIdx.x + dx];
            result = Erode ? (v < result ? v : result) : (v > result ? v : result);
        }
    }
    dst[static_cast<size_t>(y) * width + x] = result;
}

__global__ void erodeSharedKernel(const unsigned char* src, unsigned char* dst, int w, int h) {
    morphSharedBody<true>(src, dst, w, h);
}
__global__ void dilateSharedKernel(const unsigned char* src, unsigned char* dst, int w, int h) {
    morphSharedBody<false>(src, dst, w, h);
}

__global__ void highlightKernel(const unsigned char* input, const unsigned char* mask,
                                unsigned char* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const size_t pixel = static_cast<size_t>(y) * width + x;
    const size_t i = pixel * 3;
    const unsigned char b = input[i + 0];
    const unsigned char g = input[i + 1];
    const unsigned char r = input[i + 2];

    if (mask[pixel] != 0) {
        // Same float expressions as the CPU reference: truncate(v + 0.5), clamped.
        const float vb = b * kOriginalWeight + 0.5f;
        const float vg = g * kOriginalWeight + 0.5f;
        const float vr = r * kOriginalWeight + kRedBoost + 0.5f;
        output[i + 0] = static_cast<unsigned char>(vb >= 255.0f ? 255.0f : vb);
        output[i + 1] = static_cast<unsigned char>(vg >= 255.0f ? 255.0f : vg);
        output[i + 2] = static_cast<unsigned char>(vr >= 255.0f ? 255.0f : vr);
    } else {
        output[i + 0] = b;
        output[i + 1] = g;
        output[i + 2] = r;
    }
}

__global__ void emptyKernel(int /*unused*/) {}

// ============================================================================
// Host-side RAII helpers
// ============================================================================

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer() {
        if (ptr_) cudaFree(ptr_);  // destructors never throw
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void allocate(size_t bytes) {
        FLOOD_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes));
        bytes_ = bytes;
    }
    unsigned char* get() const { return ptr_; }
    size_t bytes() const { return bytes_; }

private:
    unsigned char* ptr_ = nullptr;
    size_t bytes_ = 0;
};

class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer() {
        if (ptr_) cudaFreeHost(ptr_);
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    void allocate(size_t bytes) {
        FLOOD_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&ptr_), bytes));
    }
    unsigned char* get() const { return ptr_; }

private:
    unsigned char* ptr_ = nullptr;
};

class EventHandle {
public:
    EventHandle() = default;
    ~EventHandle() {
        if (e_) cudaEventDestroy(e_);
    }
    EventHandle(const EventHandle&) = delete;
    EventHandle& operator=(const EventHandle&) = delete;
    void create() { FLOOD_CUDA_CHECK(cudaEventCreate(&e_)); }
    cudaEvent_t get() const { return e_; }

private:
    cudaEvent_t e_ = nullptr;
};

double elapsedMs(const EventHandle& a, const EventHandle& b) {
    float ms = 0.0f;
    FLOOD_CUDA_CHECK(cudaEventElapsedTime(&ms, a.get(), b.get()));
    return static_cast<double>(ms);
}

using Clock = std::chrono::steady_clock;
double msBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int coresPerSm(int major, int minor) {
    // Same table as NVIDIA's CUDA samples helper (_ConvertSMVer2Cores).
    switch (major) {
        case 2: return 32;
        case 3: return 192;
        case 5: return 128;
        case 6: return minor == 0 ? 64 : 128;
        case 7: return 64;
        case 8: return minor == 0 ? 64 : 128;
        case 9: return 128;
        case 10: return 128;
        case 12: return 128;
        default: return 0;
    }
}

}  // namespace

// ============================================================================
// Public API
// ============================================================================

void validateGpuOptions(const GpuOptions& o) {
    if (o.blockX < 1 || o.blockY < 1)
        throw std::invalid_argument("block dimensions must be >= 1");
    if (o.blockX > kMaxBlockDim || o.blockY > kMaxBlockDim)
        throw std::invalid_argument("block dimension exceeds supported maximum of " +
                                    std::to_string(kMaxBlockDim));
    if (o.blockX * o.blockY > kMaxThreadsPerBlock)
        throw std::invalid_argument("block has more than 1024 threads");
    if (o.deviceIndex < 0) throw std::invalid_argument("device index must be >= 0");
}

bool queryGpuDevice(int deviceIndex, GpuDeviceInfo& info, std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) return fail(std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(e));
    if (count == 0) return fail("no CUDA-capable device found");
    if (deviceIndex < 0 || deviceIndex >= count)
        return fail("device index " + std::to_string(deviceIndex) + " out of range (found " +
                    std::to_string(count) + " device(s))");
    cudaDeviceProp prop{};
    e = cudaGetDeviceProperties(&prop, deviceIndex);
    if (e != cudaSuccess) return fail(std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(e));
    e = cudaSetDevice(deviceIndex);
    if (e != cudaSuccess) return fail(std::string("cudaSetDevice failed: ") + cudaGetErrorString(e));

    info = GpuDeviceInfo();
    info.deviceIndex = deviceIndex;
    info.name = prop.name;
    info.computeMajor = prop.major;
    info.computeMinor = prop.minor;
    info.totalGlobalMemBytes = prop.totalGlobalMem;
    info.multiprocessorCount = prop.multiProcessorCount;
    info.cudaCoresPerSm = coresPerSm(prop.major, prop.minor);
    info.maxThreadsPerBlock = prop.maxThreadsPerBlock;
    info.warpSize = prop.warpSize;
    info.sharedMemPerBlockBytes = prop.sharedMemPerBlock;
    size_t freeB = 0, totalB = 0;
    if (cudaMemGetInfo(&freeB, &totalB) == cudaSuccess) info.freeGlobalMemBytes = freeB;
    cudaRuntimeGetVersion(&info.runtimeVersion);
    cudaDriverGetVersion(&info.driverVersion);
#ifdef FLOOD_CUDA_EMULATION
    info.emulated = true;
#endif
    return true;
}

std::size_t gpuFreeMemoryBytes() {
    size_t freeB = 0, totalB = 0;
    FLOOD_CUDA_CHECK(cudaMemGetInfo(&freeB, &totalB));
    return freeB;
}

// ---------------------------------------------------------------------------
struct GpuPipeline::Impl {
    GpuOptions opt;
    int width = 0;
    int height = 0;
    size_t pixels = 0;
    double allocMs = 0.0;

    // Device buffers. Two ping-pong mask buffers replace the five of the
    // original implementation (8N bytes instead of 11N for N pixels).
    DeviceBuffer dIn;     // 3N  input BGR (packed)
    DeviceBuffer dMaskA;  //  N  threshold result / final mask
    DeviceBuffer dMaskB;  //  N  morphology ping-pong partner
    DeviceBuffer dOut;    // 3N  highlighted BGR
    // Optional pinned staging (host).
    PinnedBuffer hIn, hMask, hOut;

    EventHandle evStart, evH2D, evThr, evMorph, evHl, evD2H;

    dim3 block;
    dim3 grid;

    Impl(int w, int h, const GpuOptions& o) : opt(o), width(w), height(h) {
        if (w <= 0 || h <= 0) throw std::invalid_argument("GpuPipeline: image size must be positive");
        validateGpuOptions(o);
        pixels = static_cast<size_t>(w) * h;
        block = dim3(static_cast<unsigned>(o.blockX), static_cast<unsigned>(o.blockY));
        grid = dim3(static_cast<unsigned>((w + o.blockX - 1) / o.blockX),
                    static_cast<unsigned>((h + o.blockY - 1) / o.blockY));
        if (grid.y > 65535u)
            throw std::invalid_argument("grid.y exceeds 65535; use a taller block or smaller image");

        const auto t0 = Clock::now();
        FLOOD_CUDA_CHECK(cudaSetDevice(o.deviceIndex));
        dIn.allocate(pixels * 3);
        dMaskA.allocate(pixels);
        dMaskB.allocate(pixels);
        dOut.allocate(pixels * 3);
        if (o.pinned) {
            hIn.allocate(pixels * 3);
            hMask.allocate(pixels);
            hOut.allocate(pixels * 3);
        }
        evStart.create();
        evH2D.create();
        evThr.create();
        evMorph.create();
        evHl.create();
        evD2H.create();
        allocMs = msBetween(t0, Clock::now());
    }

    void launchKernels() {
        const bool shared = opt.morph == MorphKernel::Shared;
        auto check = [] { FLOOD_CUDA_CHECK(cudaGetLastError()); };
        unsigned char* a = dMaskA.get();
        unsigned char* b = dMaskB.get();

        FLOOD_LAUNCH(thresholdKernel, grid, block, dIn.get(), a, width, height);
        check();
        FLOOD_CUDA_CHECK(cudaEventRecord(evThr.get()));

        // opening = erode, dilate ; closing = dilate, erode (ping-pong a <-> b)
        if (shared) {
            FLOOD_LAUNCH_SYNC(erodeSharedKernel, grid, block, a, b, width, height);
            check();
            FLOOD_LAUNCH_SYNC(dilateSharedKernel, grid, block, b, a, width, height);
            check();
            FLOOD_LAUNCH_SYNC(dilateSharedKernel, grid, block, a, b, width, height);
            check();
            FLOOD_LAUNCH_SYNC(erodeSharedKernel, grid, block, b, a, width, height);
            check();
        } else {
            FLOOD_LAUNCH(erodeGlobalKernel, grid, block, a, b, width, height);
            check();
            FLOOD_LAUNCH(dilateGlobalKernel, grid, block, b, a, width, height);
            check();
            FLOOD_LAUNCH(dilateGlobalKernel, grid, block, a, b, width, height);
            check();
            FLOOD_LAUNCH(erodeGlobalKernel, grid, block, b, a, width, height);
            check();
        }
        FLOOD_CUDA_CHECK(cudaEventRecord(evMorph.get()));  // final mask is in `a`

        FLOOD_LAUNCH(highlightKernel, grid, block, dIn.get(), a, dOut.get(), width, height);
        check();
        FLOOD_CUDA_CHECK(cudaEventRecord(evHl.get()));
    }
};

GpuPipeline::GpuPipeline(int width, int height, const GpuOptions& options)
    : impl_(new Impl(width, height, options)) {}
GpuPipeline::~GpuPipeline() = default;

double GpuPipeline::allocMs() const { return impl_->allocMs; }
const GpuOptions& GpuPipeline::options() const { return impl_->opt; }
int GpuPipeline::width() const { return impl_->width; }
int GpuPipeline::height() const { return impl_->height; }
std::size_t GpuPipeline::deviceBytes() const {
    return impl_->dIn.bytes() + impl_->dMaskA.bytes() + impl_->dMaskB.bytes() + impl_->dOut.bytes();
}

GpuTimings GpuPipeline::process(const ImageView& input, Image& mask, Image& highlighted) {
    Impl& s = *impl_;
    validateColorView(input, "GpuPipeline::process");
    if (input.width != s.width || input.height != s.height)
        throw std::invalid_argument("GpuPipeline::process: image size differs from pipeline size");

    // Host output buffers are (re)allocated outside the timed region; a service
    // would reuse them between frames.
    if (mask.width != s.width || mask.height != s.height || mask.channels != 1)
        mask.allocate(s.width, s.height, 1);
    if (highlighted.width != s.width || highlighted.height != s.height || highlighted.channels != 3)
        highlighted.allocate(s.width, s.height, 3);

    const size_t rowBytes = static_cast<size_t>(s.width) * 3;
    const size_t imageBytes = rowBytes * s.height;
    GpuTimings t;

    const auto wallStart = Clock::now();

    // ---- host -> device -------------------------------------------------
    double stageMs = 0.0;
    const unsigned char* uploadSrc = nullptr;
    if (s.opt.pinned) {
        const auto a = Clock::now();
        for (int y = 0; y < s.height; ++y) {  // handles non-contiguous input rows
            std::memcpy(s.hIn.get() + static_cast<size_t>(y) * rowBytes,
                        input.data + static_cast<size_t>(y) * input.stride, rowBytes);
        }
        stageMs += msBetween(a, Clock::now());
        uploadSrc = s.hIn.get();
    }
    FLOOD_CUDA_CHECK(cudaEventRecord(s.evStart.get()));
    if (s.opt.pinned) {
        FLOOD_CUDA_CHECK(cudaMemcpy(s.dIn.get(), uploadSrc, imageBytes, cudaMemcpyHostToDevice));
    } else {
        // cudaMemcpy2D gathers rows with an arbitrary source pitch directly into
        // the packed device buffer: no host-side repacking for non-contiguous views.
        FLOOD_CUDA_CHECK(cudaMemcpy2D(s.dIn.get(), rowBytes, input.data, input.stride, rowBytes,
                                      static_cast<size_t>(s.height), cudaMemcpyHostToDevice));
    }
    FLOOD_CUDA_CHECK(cudaEventRecord(s.evH2D.get()));

    // ---- kernels --------------------------------------------------------
    s.launchKernels();

    // ---- device -> host -------------------------------------------------
    unsigned char* maskDst = s.opt.pinned ? s.hMask.get() : mask.data.data();
    unsigned char* outDst = s.opt.pinned ? s.hOut.get() : highlighted.data.data();
    FLOOD_CUDA_CHECK(cudaMemcpy(maskDst, s.dMaskA.get(), s.pixels, cudaMemcpyDeviceToHost));
    FLOOD_CUDA_CHECK(cudaMemcpy(outDst, s.dOut.get(), imageBytes, cudaMemcpyDeviceToHost));
    FLOOD_CUDA_CHECK(cudaEventRecord(s.evD2H.get()));
    FLOOD_CUDA_CHECK(cudaEventSynchronize(s.evD2H.get()));  // also surfaces async kernel faults

    if (s.opt.pinned) {
        const auto a = Clock::now();
        std::memcpy(mask.data.data(), s.hMask.get(), s.pixels);
        std::memcpy(highlighted.data.data(), s.hOut.get(), imageBytes);
        stageMs += msBetween(a, Clock::now());
    }
    const auto wallStop = Clock::now();

    t.h2dMs = elapsedMs(s.evStart, s.evH2D);
    t.thresholdMs = elapsedMs(s.evH2D, s.evThr);
    t.morphMs = elapsedMs(s.evThr, s.evMorph);
    t.highlightMs = elapsedMs(s.evMorph, s.evHl);
    t.kernelMs = elapsedMs(s.evH2D, s.evHl);
    t.d2hMs = elapsedMs(s.evHl, s.evD2H);
    t.stageMs = stageMs;
    t.totalMs = msBetween(wallStart, wallStop);
    return t;
}

OccupancyReport queryOccupancy(const GpuOptions& options) {
    validateGpuOptions(options);
    OccupancyReport r;
#ifdef FLOOD_CUDA_EMULATION
    return r;  // not meaningful without a GPU
#else
    int device = 0;
    FLOOD_CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    FLOOD_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    const int threads = options.blockX * options.blockY;
    auto occ = [&](auto kernel) {
        int blocks = 0;
        FLOOD_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
        return static_cast<double>(blocks) * threads / prop.maxThreadsPerMultiProcessor;
    };
    r.threshold = occ(thresholdKernel);
    r.highlight = occ(highlightKernel);
    r.morph = options.morph == MorphKernel::Shared ? occ(erodeSharedKernel) : occ(erodeGlobalKernel);
    r.available = true;
    return r;
#endif
}

double measureEmptyKernelLaunchUs(int iterations) {
    if (iterations < 1) throw std::invalid_argument("iterations must be >= 1");
    const dim3 grid(1), block(1);
    FLOOD_LAUNCH(emptyKernel, grid, block, 0);  // warm-up: loads the module / creates the context
    FLOOD_CUDA_CHECK(cudaGetLastError());
    FLOOD_CUDA_CHECK(cudaDeviceSynchronize());
    const auto a = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        FLOOD_LAUNCH(emptyKernel, grid, block, 0);
    }
    FLOOD_CUDA_CHECK(cudaGetLastError());
    FLOOD_CUDA_CHECK(cudaDeviceSynchronize());
    return msBetween(a, Clock::now()) * 1000.0 / iterations;
}

}  // namespace flood
