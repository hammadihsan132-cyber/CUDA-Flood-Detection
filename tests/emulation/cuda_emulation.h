// Host emulation of the small subset of the CUDA runtime used by this project.
//
// PURPOSE: let the kernel *logic* (index arithmetic, boundary handling,
// shared-memory tile + halo, synchronisation structure, resource cleanup,
// error paths) be exercised on machines that have no NVIDIA GPU or nvcc.
//
// WHAT IT IS NOT: it does not run on a GPU, tells nothing about performance,
// warp behaviour, memory coalescing, floating-point contraction on the device
// or real-hardware timing. Results obtained with it must never be reported as
// GPU measurements. Tests built against it are named "emulated_*".
#pragma once

#include <math.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

// ---- CUDA language keywords -------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static

struct uint3 {
    unsigned x = 0, y = 0, z = 0;
};
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};

inline thread_local uint3 threadIdx;
inline thread_local uint3 blockIdx;
inline thread_local uint3 blockDim;
inline thread_local uint3 gridDim;

// ---- error handling -----------------------------------------------------------
enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorLaunchFailure = 719
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};

struct cudaDeviceProp {
    char name[256];
    int major, minor;
    size_t totalGlobalMem;
    int multiProcessorCount;
    int maxThreadsPerBlock;
    int maxThreadsPerMultiProcessor;
    int warpSize;
    size_t sharedMemPerBlock;
};

struct CUevent_st {
    std::chrono::steady_clock::time_point t;
};
typedef CUevent_st* cudaEvent_t;

namespace flood_emu {

class Barrier {
public:
    explicit Barrier(unsigned n) : count_(n) {}
    void wait() {
        std::unique_lock<std::mutex> lk(m_);
        const unsigned gen = generation_;
        if (++waiting_ == count_) {
            waiting_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return gen != generation_; });
        }
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    unsigned count_, waiting_ = 0, generation_ = 0;
};

inline thread_local Barrier* currentBarrier = nullptr;

struct State {
    std::mutex m;
    std::map<void*, size_t> deviceAllocs;
    std::map<void*, size_t> hostAllocs;
    size_t deviceBytes = 0;
    size_t totalMemory = size_t(4) << 30;  // pretend 4 GiB
    int deviceCount = 1;
    int currentDevice = 0;
    int failAllocAfter = -1;  // >=0: that many more allocations succeed, then one fails
    bool failNextLaunch = false;
    cudaError_t lastError = cudaSuccess;
    unsigned long long launches = 0;
};
inline State& state() {
    static State s;
    return s;
}

// ---- hooks for tests --------------------------------------------------------
inline void setDeviceCount(int n) { state().deviceCount = n; }
inline void failAllocationAfter(int successes) { state().failAllocAfter = successes; }
inline void failNextLaunch() { state().failNextLaunch = true; }
inline size_t liveDeviceAllocations() { return state().deviceAllocs.size(); }
inline size_t liveHostAllocations() { return state().hostAllocs.size(); }
inline size_t liveDeviceBytes() { return state().deviceBytes; }
inline unsigned long long launchCount() { return state().launches; }
inline void reset() {
    State& s = state();
    s.failAllocAfter = -1;
    s.failNextLaunch = false;
    s.lastError = cudaSuccess;
    s.deviceCount = 1;
}

// Shared by cudaMalloc and cudaMallocHost: true if this allocation must fail.
inline bool injectedAllocFailure() {
    State& s = state();
    if (s.failAllocAfter == 0) {
        s.failAllocAfter = -1;
        return true;
    }
    if (s.failAllocAfter > 0) --s.failAllocAfter;
    return false;
}

inline void setLast(cudaError_t e) {
    if (state().lastError == cudaSuccess) state().lastError = e;
}

// Executes a "kernel". `needsThreads` = kernel calls __syncthreads(): then each
// CUDA thread of a block becomes an OS thread so the barrier is real.
template <class F>
void launch(dim3 grid, dim3 block, bool needsThreads, F&& body) {
    State& s = state();
    ++s.launches;
    if (s.failNextLaunch) {
        s.failNextLaunch = false;
        setLast(cudaErrorLaunchFailure);
        return;
    }
    if (block.x == 0 || block.y == 0 || block.z == 0 || grid.x == 0 || grid.y == 0 ||
        grid.z == 0 || uint64_t(block.x) * block.y * block.z > 1024 || grid.y > 65535u ||
        grid.z > 65535u || block.x > 1024 || block.y > 1024 || block.z > 64) {
        setLast(cudaErrorInvalidConfiguration);
        return;
    }
    const unsigned nthreads = block.x * block.y * block.z;
    for (unsigned bz = 0; bz < grid.z; ++bz)
        for (unsigned by = 0; by < grid.y; ++by)
            for (unsigned bx = 0; bx < grid.x; ++bx) {
                auto setIds = [&](unsigned tx, unsigned ty, unsigned tz) {
                    threadIdx.x = tx; threadIdx.y = ty; threadIdx.z = tz;
                    blockIdx.x = bx; blockIdx.y = by; blockIdx.z = bz;
                    blockDim.x = block.x; blockDim.y = block.y; blockDim.z = block.z;
                    gridDim.x = grid.x; gridDim.y = grid.y; gridDim.z = grid.z;
                };
                if (!needsThreads) {
                    for (unsigned tz = 0; tz < block.z; ++tz)
                        for (unsigned ty = 0; ty < block.y; ++ty)
                            for (unsigned tx = 0; tx < block.x; ++tx) {
                                setIds(tx, ty, tz);
                                body();
                            }
                } else {
                    Barrier barrier(nthreads);
                    std::vector<std::thread> pool;
                    pool.reserve(nthreads);
                    for (unsigned tz = 0; tz < block.z; ++tz)
                        for (unsigned ty = 0; ty < block.y; ++ty)
                            for (unsigned tx = 0; tx < block.x; ++tx)
                                pool.emplace_back([&, tx, ty, tz] {
                                    setIds(tx, ty, tz);
                                    currentBarrier = &barrier;
                                    body();
                                    currentBarrier = nullptr;
                                });
                    for (auto& t : pool) t.join();
                }
            }
}

}  // namespace flood_emu

inline void __syncthreads() {
    if (!flood_emu::currentBarrier) {
        std::fprintf(stderr,
                     "cuda_emulation: __syncthreads() called from a kernel launched with "
                     "FLOOD_LAUNCH (needs FLOOD_LAUNCH_SYNC)\n");
        std::abort();
    }
    flood_emu::currentBarrier->wait();
}

#define FLOOD_LAUNCH(kernel, grid, block, ...) \
    flood_emu::launch((grid), (block), false, [&]() { kernel(__VA_ARGS__); })
#define FLOOD_LAUNCH_SYNC(kernel, grid, block, ...) \
    flood_emu::launch((grid), (block), true, [&]() { kernel(__VA_ARGS__); })

// ---- runtime API ----------------------------------------------------------------
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorInvalidPitchValue: return "invalid pitch argument";
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
    }
    return "unknown error";
}
inline cudaError_t cudaGetLastError() {
    auto& s = flood_emu::state();
    cudaError_t e = s.lastError;
    s.lastError = cudaSuccess;
    return e;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

inline cudaError_t cudaGetDeviceCount(int* n) {
    *n = flood_emu::state().deviceCount;
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int d) {
    auto& s = flood_emu::state();
    if (d < 0 || d >= s.deviceCount) return cudaErrorInvalidDevice;
    s.currentDevice = d;
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* d) {
    *d = flood_emu::state().currentDevice;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    auto& s = flood_emu::state();
    if (d < 0 || d >= s.deviceCount) return cudaErrorInvalidDevice;
    std::memset(p, 0, sizeof(*p));
    std::snprintf(p->name, sizeof(p->name), "HOST EMULATION (not a GPU)");
    p->major = 0;
    p->minor = 0;
    p->totalGlobalMem = s.totalMemory;
    p->multiProcessorCount = 1;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsPerMultiProcessor = 2048;
    p->warpSize = 32;
    p->sharedMemPerBlock = 48 * 1024;
    return cudaSuccess;
}
inline cudaError_t cudaRuntimeGetVersion(int* v) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaDriverGetVersion(int* v) { *v = 0; return cudaSuccess; }

inline cudaError_t cudaMemGetInfo(size_t* freeB, size_t* totalB) {
    auto& s = flood_emu::state();
    *totalB = s.totalMemory;
    *freeB = s.totalMemory - s.deviceBytes;
    return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** p, size_t n) {
    auto& s = flood_emu::state();
    std::lock_guard<std::mutex> lk(s.m);
    *p = nullptr;
    if (flood_emu::injectedAllocFailure()) return cudaErrorMemoryAllocation;
    if (n == 0) return cudaSuccess;
    if (s.deviceBytes + n > s.totalMemory) return cudaErrorMemoryAllocation;
    void* mem = std::malloc(n);
    if (!mem) return cudaErrorMemoryAllocation;
    std::memset(mem, 0xCD, n);  // poison: catches reads of uninitialised device memory
    s.deviceAllocs[mem] = n;
    s.deviceBytes += n;
    *p = mem;
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto& s = flood_emu::state();
    std::lock_guard<std::mutex> lk(s.m);
    auto it = s.deviceAllocs.find(p);
    if (it == s.deviceAllocs.end()) return cudaErrorInvalidValue;  // double free / foreign pointer
    s.deviceBytes -= it->second;
    s.deviceAllocs.erase(it);
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) {
    auto& s = flood_emu::state();
    std::lock_guard<std::mutex> lk(s.m);
    *p = nullptr;
    if (flood_emu::injectedAllocFailure()) return cudaErrorMemoryAllocation;
    void* mem = std::malloc(n ? n : 1);
    if (!mem) return cudaErrorMemoryAllocation;
    s.hostAllocs[mem] = n;
    *p = mem;
    return cudaSuccess;
}
inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    auto& s = flood_emu::state();
    std::lock_guard<std::mutex> lk(s.m);
    auto it = s.hostAllocs.find(p);
    if (it == s.hostAllocs.end()) return cudaErrorInvalidValue;
    s.hostAllocs.erase(it);
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (n == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind) {
    if (width == 0 || height == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    if (width > dpitch || width > spitch) return cudaErrorInvalidPitchValue;
    for (size_t y = 0; y < height; ++y)
        std::memcpy(static_cast<char*>(dst) + y * dpitch, static_cast<const char*>(src) + y * spitch,
                    width);
    return cudaSuccess;
}

inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
    *e = new CUevent_st();
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    delete e;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e) {
    if (!e) return cudaErrorInvalidValue;
    e->t = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
    return cudaSuccess;
}
template <class T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, T, int, size_t) {
    *blocks = 0;
    return cudaSuccess;
}
