// CUDA vs CPU-reference tests.
//
// Built two ways (see CMakeLists.txt):
//   * test_gpu           : real CUDA runtime, needs an NVIDIA GPU  (CTest name: gpu_*)
//   * test_gpu_emulated  : host emulation of the CUDA runtime       (CTest name: emulated_*)
//                          validates logic only - it is NOT GPU evidence.
//
// Exit code 77 = skipped (no CUDA device); CTest maps it to "Skipped".
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "flood/cuda_compat.h"
#include "flood/cpu_pipeline.h"
#include "flood/gpu_pipeline.h"
#include "flood/image_io.h"
#include "flood/metrics.h"
#include "flood/synthetic.h"
#include "testing.h"

#ifdef FLOOD_CUDA_EMULATION
#include "cuda_emulation.h"
#endif

using namespace flood;

namespace {

Image solid(int w, int h, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
    Image img(w, h, 3);
    for (std::size_t i = 0; i < img.pixelCount(); ++i) {
        img.data[3 * i] = b; img.data[3 * i + 1] = g; img.data[3 * i + 2] = r;
    }
    return img;
}

struct Agreement {
    std::uint64_t maskMismatches;
    std::uint64_t highlightByteMismatches;
};

// Runs CPU reference and GPU on the same view and counts differences.
Agreement compareCpuGpu(const ImageView& view, const GpuOptions& opt) {
    Image cm, ch, gm, gh;
    runCpuPipeline(view, cm, ch);
    GpuPipeline pipe(view.width, view.height, opt);
    pipe.process(view, gm, gh);
    return {compareMasks(gm, cm).mismatches, countDifferingBytes(gh, ch)};
}

std::string describe(const GpuOptions& o, int w, int h) {
    return std::to_string(w) + "x" + std::to_string(h) + " block " + std::to_string(o.blockX) + "x" +
           std::to_string(o.blockY) + " morph=" + toString(o.morph) + (o.pinned ? " pinned" : "");
}

bool hasDevice() {
    GpuDeviceInfo info;
    std::string err;
    return queryGpuDevice(0, info, &err);
}

#ifdef FLOOD_CUDA_EMULATION
struct EmuGuard {  // restores emulator state after fault-injection tests
    ~EmuGuard() { flood_emu::reset(); }
};
#endif

}  // namespace

TEST(device_query_reports_properties) {
    GpuDeviceInfo info;
    std::string err;
    CHECK(queryGpuDevice(0, info, &err));
    CHECK(!info.name.empty());
    CHECK(info.totalGlobalMemBytes > 0);
    CHECK(info.maxThreadsPerBlock >= 256);
    std::printf("         device: %s (CC %d.%d, %zu MiB)%s\n", info.name.c_str(), info.computeMajor,
                info.computeMinor, info.totalGlobalMemBytes >> 20, info.emulated ? " [EMULATED]" : "");
}

TEST(gpu_matches_cpu_all_sizes_blocks_and_morph_variants) {
    const int sizes[][2] = {{1, 1}, {3, 5}, {17, 13}, {63, 65}, {64, 64}, {129, 67}};
    const int blocks[][2] = {{8, 8}, {16, 16}, {32, 8}, {7, 5}, {1, 1}, {64, 16}};
    for (auto& s : sizes) {
        Image in = makeSyntheticScene(s[0], s[1], 4242 + s[0]);
        for (auto& b : blocks) {
            for (MorphKernel mk : {MorphKernel::Global, MorphKernel::Shared}) {
                GpuOptions o; o.blockX = b[0]; o.blockY = b[1]; o.morph = mk;
                const Agreement a = compareCpuGpu(in, o);
                if (a.maskMismatches || a.highlightByteMismatches)
                    throw testing::Failure{"mismatch for " + describe(o, s[0], s[1]) + ": mask=" +
                                           std::to_string(a.maskMismatches) + " highlight bytes=" +
                                           std::to_string(a.highlightByteMismatches)};
            }
        }
    }
}

TEST(gpu_matches_cpu_larger_images_both_kernels) {
    for (int w : {257, 640}) {
        const int h = w * 3 / 4 + 1;  // odd heights
        Image in = makeSyntheticScene(w, h, 17);
        for (MorphKernel mk : {MorphKernel::Global, MorphKernel::Shared}) {
            GpuOptions o; o.morph = mk;  // 16x16
            const Agreement a = compareCpuGpu(in, o);
            CHECK_EQ(int(a.maskMismatches), 0);
            CHECK_EQ(int(a.highlightByteMismatches), 0);
        }
    }
}

TEST(gpu_pinned_staging_matches_cpu) {
    Image in = makeSyntheticScene(131, 77, 3);
    for (MorphKernel mk : {MorphKernel::Global, MorphKernel::Shared}) {
        GpuOptions o; o.pinned = true; o.morph = mk;
        const Agreement a = compareCpuGpu(in, o);
        CHECK_EQ(int(a.maskMismatches), 0);
        CHECK_EQ(int(a.highlightByteMismatches), 0);
    }
}

TEST(boundary_rules_all_water_image) {
    // Every pixel is water: only the 1-pixel border ring must be cleared (erosion rule).
    const int w = 37, h = 21;
    Image in = solid(w, h, 255, 0, 0);
    for (MorphKernel mk : {MorphKernel::Global, MorphKernel::Shared}) {
        GpuOptions o; o.morph = mk; o.blockX = 8; o.blockY = 8;
        GpuPipeline pipe(w, h, o);
        Image m, hl;
        pipe.process(in, m, hl);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const bool border = x == 0 || y == 0 || x == w - 1 || y == h - 1;
                CHECK_EQ(int(m.data[y * w + x]), border ? 0 : 255);
            }
    }
}

TEST(every_rgb_colour_classified_identically) {
    // Step 1 = all 16,777,216 colours; the emulated build uses step 2 (2,097,152) for speed.
#ifdef FLOOD_CUDA_EMULATION
    const int step = 2;
#else
    const int step = 1;
#endif
    Image lattice = makeColorLattice(step);
    GpuOptions o;
    const Agreement a = compareCpuGpu(lattice, o);
    std::printf("         lattice %dx%d (%zu colours): mask mismatches = %llu, highlight byte mismatches = %llu\n",
                lattice.width, lattice.height, lattice.pixelCount(),
                (unsigned long long)a.maskMismatches, (unsigned long long)a.highlightByteMismatches);
    CHECK_EQ(int(a.maskMismatches), 0);
    CHECK_EQ(int(a.highlightByteMismatches), 0);
}

TEST(non_contiguous_view_matches_cpu_and_packed_gpu) {
    Image parent = makeSyntheticScene(150, 100, 8);
    ImageView roi = makeRoiView(parent, 11, 9, 77, 53);
    CHECK(!roi.isContiguous());
    for (bool pinned : {false, true}) {
        GpuOptions o; o.pinned = pinned;
        const Agreement a = compareCpuGpu(roi, o);
        CHECK_EQ(int(a.maskMismatches), 0);
        CHECK_EQ(int(a.highlightByteMismatches), 0);
    }
}

TEST(pipeline_reuse_has_no_state_leak) {
    const int w = 90, h = 61;
    GpuOptions o;
    GpuPipeline pipe(w, h, o);
    Image a = makeSyntheticScene(w, h, 1), b = makeSyntheticScene(w, h, 2);
    Image ma1, ha1, mb, hb, ma2, ha2;
    pipe.process(a, ma1, ha1);
    pipe.process(b, mb, hb);  // different content in between
    pipe.process(a, ma2, ha2);
    CHECK(ma1.data == ma2.data && ha1.data == ha2.data);
    Image cmb, chb;
    runCpuPipeline(b, cmb, chb);
    CHECK(mb.data == cmb.data && hb.data == chb.data);
}

TEST(timings_are_sane) {
    const int w = 200, h = 120;
    GpuPipeline pipe(w, h, GpuOptions());
    Image in = makeSyntheticScene(w, h, 5), m, hl;
    GpuTimings t = pipe.process(in, m, hl);
    CHECK(t.h2dMs >= 0 && t.thresholdMs >= 0 && t.morphMs >= 0 && t.highlightMs >= 0 && t.d2hMs >= 0);
    CHECK(t.kernelMs >= 0 && t.totalMs > 0);
    CHECK(t.totalMs + 1e-6 >= t.kernelMs);                    // wall clock covers the kernels
    CHECK(std::abs(t.kernelMs - (t.thresholdMs + t.morphMs + t.highlightMs)) < 1e-3);
    CHECK(pipe.allocMs() >= 0);
    CHECK_EQ(int(pipe.deviceBytes()), w * h * 8);             // 3N + N + N + 3N
}

TEST(invalid_inputs_are_rejected) {
    GpuOptions o;
    Image m, h;
    CHECK_THROWS(GpuPipeline(0, 10, o), std::invalid_argument);
    CHECK_THROWS(GpuPipeline(10, -1, o), std::invalid_argument);
    GpuPipeline pipe(16, 16, o);
    CHECK_THROWS(pipe.process(ImageView(), m, h), std::invalid_argument);          // empty
    CHECK_THROWS(pipe.process(Image(), m, h), std::invalid_argument);
    Image wrong = makeSyntheticScene(17, 16, 1);
    CHECK_THROWS(pipe.process(wrong, m, h), std::invalid_argument);                // size differs
    Image gray(16, 16, 1);
    CHECK_THROWS(pipe.process(gray, m, h), std::invalid_argument);                 // 1 channel
    std::uint8_t px[16 * 16 * 3] = {};
    CHECK_THROWS(pipe.process(ImageView(px, 16, 16, 3, 16 * 3 - 1), m, h), std::invalid_argument);
    for (auto bad : {std::pair<int, int>{0, 8}, {8, 0}, {65, 1}, {1, 65}, {33, 32}, {-4, 4}}) {
        GpuOptions b; b.blockX = bad.first; b.blockY = bad.second;
        CHECK_THROWS(validateGpuOptions(b), std::invalid_argument);
        CHECK_THROWS(GpuPipeline(16, 16, b), std::invalid_argument);
    }
    GpuOptions negdev; negdev.deviceIndex = -1;
    CHECK_THROWS(validateGpuOptions(negdev), std::invalid_argument);
}

TEST(cuda_device_errors_become_gpu_errors) {
    GpuOptions o; o.deviceIndex = 9999;  // no such device
    CHECK_THROWS(GpuPipeline(8, 8, o), GpuError);
    GpuDeviceInfo info; std::string err;
    CHECK(!queryGpuDevice(9999, info, &err));
    CHECK(!err.empty());
    CHECK(!queryGpuDevice(-1, info, &err));
#ifndef FLOOD_CUDA_EMULATION
    // Real GPU: ask for ~2x the free device memory -> cudaMalloc must fail cleanly.
    const std::size_t freeBytes = gpuFreeMemoryBytes();
    const unsigned long long pixels = (2ULL * freeBytes) / 8ULL;  // 8 bytes of device memory per pixel
    if (pixels < (1ULL << 31) - 1 && pixels / 4096 > 0) {
        CHECK_THROWS(GpuPipeline(static_cast<int>(pixels / 4096), 4096, GpuOptions()), GpuError);
    }
    const std::size_t after = gpuFreeMemoryBytes();
    CHECK(after + (64u << 20) >= freeBytes);  // nothing leaked by the failed attempt

    // Diagnostic: read and clear any CUDA error left after the intentional OOM test.
    // This helps determine whether the following lifecycle test inherits a pending error.
    const cudaError_t pending = cudaGetLastError();
    std::printf("         CUDA error state after OOM test: %s\n",
                cudaGetErrorString(pending));
#endif
}

TEST(repeated_create_destroy_does_not_leak) {
    GpuOptions o;
    { GpuPipeline warm(64, 64, o); }  // absorb one-time context/driver allocations
    const std::size_t before = gpuFreeMemoryBytes();
    for (int i = 0; i < 40; ++i) {
        GpuOptions oo = o; oo.pinned = (i % 2 == 0);
        GpuPipeline p(512, 384, oo);
        Image in = makeSyntheticScene(512, 384, i), m, hl;
        p.process(in, m, hl);
    }
    const std::size_t after = gpuFreeMemoryBytes();
    std::printf("         free device memory before/after 40 create-process-destroy cycles: %zu / %zu bytes\n",
                before, after);
    CHECK(after + (64u << 20) >= before);  // tolerance 64 MiB: other processes (display, browsers) also use the GPU
#ifdef FLOOD_CUDA_EMULATION
    CHECK_EQ(int(flood_emu::liveDeviceAllocations()), 0);
    CHECK_EQ(int(flood_emu::liveHostAllocations()), 0);
#endif
}

TEST(occupancy_and_launch_overhead_queries) {
    GpuOptions o;
    OccupancyReport r = queryOccupancy(o);
#ifndef FLOOD_CUDA_EMULATION
    CHECK(r.available);
    CHECK(r.threshold > 0 && r.threshold <= 1.0);
    CHECK(r.morph > 0 && r.morph <= 1.0 && r.highlight > 0 && r.highlight <= 1.0);
#else
    CHECK(!r.available);
#endif
    const double us = measureEmptyKernelLaunchUs(50);
    CHECK(us > 0.0);
    CHECK_THROWS(measureEmptyKernelLaunchUs(0), std::invalid_argument);
}

#ifdef FLOOD_CUDA_EMULATION
// Fault injection is only possible on the emulator. These prove that every
// allocation / launch failure path throws GpuError and releases what was acquired.
TEST(emulated_allocation_failure_at_every_step_cleans_up) {
    EmuGuard guard;
    for (bool pinned : {false, true}) {
        for (int failAt = 0; failAt < 8; ++failAt) {  // 4 device + 3 pinned buffers (+ margin)
            GpuOptions o; o.pinned = pinned;
            flood_emu::failAllocationAfter(failAt);
            bool threw = false;
            try {
                GpuPipeline p(32, 32, o);
            } catch (const GpuError&) {
                threw = true;
            }
            flood_emu::reset();
            const int expectedAllocs = pinned ? 7 : 4;
            CHECK_EQ(threw, failAt < expectedAllocs);
            CHECK_EQ(int(flood_emu::liveDeviceAllocations()), 0);
            CHECK_EQ(int(flood_emu::liveHostAllocations()), 0);
            CHECK_EQ(int(flood_emu::liveDeviceBytes()), 0);
        }
    }
}
TEST(emulated_launch_failure_is_reported_and_cleans_up) {
    EmuGuard guard;
    {
        GpuPipeline p(32, 32, GpuOptions());
        Image in = makeSyntheticScene(32, 32, 1), m, h;
        flood_emu::failNextLaunch();  // the first kernel launch of the next pass fails
        CHECK_THROWS(p.process(in, m, h), GpuError);
        flood_emu::reset();
        // The pipeline object must remain usable after a reported failure.
        p.process(in, m, h);
        Image cm, ch;
        runCpuPipeline(in, cm, ch);
        CHECK(m.data == cm.data);
    }
    CHECK_EQ(int(flood_emu::liveDeviceAllocations()), 0);
    CHECK_EQ(int(flood_emu::liveHostAllocations()), 0);
}
TEST(emulated_invalid_launch_configuration_is_detected) {
    EmuGuard guard;
    // 1025 threads / block cannot reach the kernel through GpuOptions (validated), so
    // check the emulator's own configuration check that stands in for the driver's.
    flood_emu::launch(dim3(1), dim3(2000), false, [] {});
    CHECK(cudaGetLastError() == cudaErrorInvalidConfiguration);
}
#endif

int main() {
    if (!hasDevice()) {
        std::printf("SKIPPED: no CUDA-capable device available (tests need an NVIDIA GPU)\n");
        return 77;
    }
#ifdef FLOOD_CUDA_EMULATION
    return testing::runAll("test_gpu_emulated (HOST EMULATION - logic only, not GPU evidence)");
#else
    return testing::runAll("test_gpu (real CUDA device)");
#endif
}
