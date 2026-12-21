// flood_benchmark: controlled experiments for the CCP report.
//
// For every (resolution x block shape x morphology kernel x pinned/pageable)
// combination it measures, with warm-up and repeated trials:
//   CPU serial and CPU OpenMP time, H2D, per-stage kernel times, D2H,
//   host staging, GPU end-to-end; and derives speedup, throughput, efficiency,
//   occupancy and effective bandwidth. Every configuration is also verified
//   against the CPU reference (mismatch counts are written to the CSV).
//
// The U-Net model is deliberately NOT part of this benchmark.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "flood/cli.h"
#include "flood/cpu_pipeline.h"
#include "flood/image_io.h"
#include "flood/metrics.h"
#include "flood/stats.h"
#include "flood/synthetic.h"
#include "flood/system_info.h"

#ifdef FLOOD_HAVE_CUDA
#include "flood/gpu_pipeline.h"
#endif

namespace fs = std::filesystem;
using namespace flood;
using Clock = std::chrono::steady_clock;

namespace {

#ifndef FLOOD_HAVE_CUDA
enum class MorphKernel { Global, Shared };
#endif

struct Config {
    std::vector<int> widths = {256, 512, 1024, 2048, 3072, 4096, 6144};
    std::vector<std::pair<int, int>> blocks = {{8, 8}, {16, 16}, {32, 8}};
    std::vector<MorphKernel> morphs;
    std::vector<bool> pinned = {false};
    int repeats = 30, warmup = 5, cpuRepeats = 5, cpuThreads = 0 /*0 = all*/, device = 0;
    std::string image;  // optional base image; otherwise synthetic scenes
    std::string out = "results/benchmark_results.csv";
    std::string sysinfo = "results/system_info.json";
    bool quick = false;
};

void usage() {
    std::cout <<
R"(Usage: flood_benchmark [options]
  --widths a,b,c      image widths in pixels (4:3 aspect), default 256,512,1024,2048,3072,4096,6144
  --blocks 8x8,16x16  block shapes, default 8x8,16x16,32x8
  --morph global,shared   morphology kernels to test, default both
  --pinned off,on     transfer modes to test, default off
  --repeats N         timed GPU repetitions per configuration, default 30
  --warmup N          untimed warm-up passes, default 5
  --cpu-repeats N     timed CPU repetitions per resolution, default 5
  --cpu-threads N     OpenMP threads for the multi-threaded CPU baseline (default: all cores)
  --image FILE        resample this image to each width instead of synthetic scenes
  --out FILE          result CSV (default results/benchmark_results.csv)
  --sysinfo FILE      machine description JSON (default results/system_info.json)
  --device N          CUDA device
  --quick             small smoke-test sweep (3 widths, 5 repeats)
)";
}

Config parse(int argc, char** argv) {
    Config c;
    auto need = [&](int& i, const char* f) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + f);
        return argv[++i];
    };
    bool morphSet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "-h" || s == "--help") { usage(); std::exit(0); }
        else if (s == "--widths") {
            c.widths.clear();
            for (auto& t : splitList(need(i, "--widths"))) c.widths.push_back(parseInt(t, "width"));
        } else if (s == "--blocks") {
            c.blocks.clear();
            for (auto& t : splitList(need(i, "--blocks"))) { int x, y; parseBlock(t, x, y); c.blocks.push_back({x, y}); }
        } else if (s == "--morph") {
            c.morphs.clear();
            morphSet = true;
            for (auto& t : splitList(need(i, "--morph"))) {
                if (t == "global") c.morphs.push_back(MorphKernel::Global);
                else if (t == "shared") c.morphs.push_back(MorphKernel::Shared);
                else throw std::invalid_argument("--morph entries must be global or shared");
            }
        } else if (s == "--pinned") {
            c.pinned.clear();
            for (auto& t : splitList(need(i, "--pinned"))) {
                if (t == "on") c.pinned.push_back(true);
                else if (t == "off") c.pinned.push_back(false);
                else throw std::invalid_argument("--pinned entries must be on or off");
            }
        }
        else if (s == "--repeats") c.repeats = parseInt(need(i, "--repeats"), "--repeats");
        else if (s == "--warmup") c.warmup = parseInt(need(i, "--warmup"), "--warmup");
        else if (s == "--cpu-repeats") c.cpuRepeats = parseInt(need(i, "--cpu-repeats"), "--cpu-repeats");
        else if (s == "--cpu-threads") c.cpuThreads = parseInt(need(i, "--cpu-threads"), "--cpu-threads");
        else if (s == "--image") c.image = need(i, "--image");
        else if (s == "--out") c.out = need(i, "--out");
        else if (s == "--sysinfo") c.sysinfo = need(i, "--sysinfo");
        else if (s == "--device") c.device = parseInt(need(i, "--device"), "--device");
        else if (s == "--quick") c.quick = true;
        else throw std::invalid_argument("unknown option " + s);
    }
    if (c.quick) { c.widths = {256, 1024, 2048}; c.repeats = 5; c.warmup = 2; c.cpuRepeats = 2; }
    if (!morphSet) c.morphs = {MorphKernel::Global, MorphKernel::Shared};
    if (c.repeats < 3) throw std::invalid_argument("--repeats must be >= 3 for meaningful statistics");
    if (c.warmup < 0 || c.cpuRepeats < 1) throw std::invalid_argument("invalid --warmup / --cpu-repeats");
    for (int w : c.widths)
        if (w < 1) throw std::invalid_argument("widths must be positive");
    return c;
}

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

Summary timeCpu(const Image& in, const CpuOptions& o, int repeats) {
    Image m, h;
    runCpuPipeline(in, m, h, o);  // warm-up (page faults, caches, thread pool)
    std::vector<double> t;
    for (int i = 0; i < repeats; ++i) {
        const auto a = Clock::now();
        runCpuPipeline(in, m, h, o);
        t.push_back(ms(a, Clock::now()));
    }
    return summarize(t);
}

fs::path parentOrDot(const std::string& file) {
    const fs::path p = fs::path(file).parent_path();
    return p.empty() ? fs::path(".") : p;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse(argc, argv);

        Image base;
        if (!cfg.image.empty()) base = loadColorImage(cfg.image);

        const int ompThreads = cfg.cpuThreads > 0 ? cfg.cpuThreads : cpuMaxThreads();

#ifdef FLOOD_HAVE_CUDA
        GpuDeviceInfo dev;
        std::string err;
        if (!queryGpuDevice(cfg.device, dev, &err)) throw std::runtime_error("No usable CUDA device: " + err);
        if (dev.emulated)
            std::cout << "*** HOST EMULATION: not a GPU. Results are for pipeline testing only and MUST NOT be reported. ***\n";
        const double launchUs = measureEmptyKernelLaunchUs(2000);
        std::cout << "GPU: " << dev.name << "  CC " << dev.computeMajor << "." << dev.computeMinor
                  << "  empty-kernel launch: " << launchUs << " us\n";
        const int totalCores = dev.cudaCoresPerSm * dev.multiprocessorCount;
#else
        std::cout << "Built without CUDA: only the CPU baselines will be measured.\n";
#endif

        // ---- machine description ------------------------------------------------
        fs::create_directories(parentOrDot(cfg.sysinfo));
        {
            std::ofstream j(cfg.sysinfo);
            if (!j) throw std::runtime_error("cannot open " + cfg.sysinfo);
            j << "{\n";
            j << "  \"timestamp_utc\": \"" << utcTimestamp() << "\",\n";
            j << "  \"cpu_model\": \"" << jsonEscape(cpuModelName()) << "\",\n";
            j << "  \"cpu_logical_cores\": " << cpuLogicalCores() << ",\n";
            j << "  \"openmp_enabled\": " << (cpuHasOpenMP() ? "true" : "false") << ",\n";
            j << "  \"cpu_multithread_baseline_threads\": " << (cpuHasOpenMP() ? ompThreads : 1) << ",\n";
            j << "  \"os\": \"" << jsonEscape(osDescription()) << "\",\n";
            j << "  \"host_compiler\": \"" << jsonEscape(compilerDescription()) << "\",\n";
            j << "  \"build_type\": \"" << jsonEscape(buildTypeDescription()) << "\",\n";
#ifdef FLOOD_HAVE_CUDA
            j << "  \"gpu_name\": \"" << jsonEscape(dev.name) << "\",\n";
            j << "  \"gpu_compute_capability\": \"" << dev.computeMajor << "." << dev.computeMinor << "\",\n";
            j << "  \"gpu_sm_count\": " << dev.multiprocessorCount << ",\n";
            j << "  \"gpu_cuda_cores\": " << totalCores << ",\n";
            j << "  \"gpu_total_memory_mib\": " << (dev.totalGlobalMemBytes >> 20) << ",\n";
            j << "  \"cuda_runtime_version\": " << dev.runtimeVersion << ",\n";
            j << "  \"cuda_driver_version\": " << dev.driverVersion << ",\n";
            j << "  \"empty_kernel_launch_us\": " << launchUs << ",\n";
            j << "  \"gpu_is_host_emulation\": " << (dev.emulated ? "true" : "false") << ",\n";
#else
            j << "  \"gpu_name\": null,\n";
#endif
            j << "  \"input_source\": \""
              << (cfg.image.empty() ? "synthetic scenes (makeSyntheticScene, seed 12345)" : jsonEscape(cfg.image))
              << "\",\n";
            j << "  \"gpu_repeats\": " << cfg.repeats << ",\n  \"gpu_warmup\": " << cfg.warmup << ",\n";
            j << "  \"cpu_repeats\": " << cfg.cpuRepeats << "\n}\n";
        }

        fs::create_directories(parentOrDot(cfg.out));
        std::ofstream csv(cfg.out);
        if (!csv) throw std::runtime_error("cannot open " + cfg.out);
        csv << "source,width,height,megapixels,block_x,block_y,threads_per_block,grid_x,grid_y,morph,pinned,"
               "repeats,warmup,"
               "cpu1_ms_median,cpu1_ms_stddev,cpuN_threads,cpuN_ms_median,"
               "h2d_ms_median,threshold_ms_median,morph_ms_median,highlight_ms_median,kernel_ms_median,d2h_ms_median,"
               "stage_ms_median,total_ms_median,alloc_ms,"
               "kernel_ms_min,kernel_ms_max,kernel_ms_stddev,total_ms_min,total_ms_max,total_ms_stddev,total_ms_p95,"
               "speedup_kernel_vs_cpu1,speedup_e2e_vs_cpu1,speedup_e2e_vs_cpuN,"
               "cpu1_mpix_s,cpuN_mpix_s,gpu_kernel_mpix_s,gpu_e2e_mpix_s,"
               "kernel_fraction,transfer_fraction,"
               "cpu_omp_efficiency,gpu_core_normalised_efficiency,"
               "h2d_gb_s,d2h_gb_s,effective_kernel_gb_s,"
               "occupancy_threshold,occupancy_morph,occupancy_highlight,"
               "mask_mismatch_pixels,highlight_byte_mismatches,gpu_emulated\n";
        csv << std::fixed << std::setprecision(6);

        int rowCount = 0;
        bool anyMismatch = false;
        for (int width : cfg.widths) {
            const int height = std::max(1, width * 3 / 4);
            Image input = cfg.image.empty() ? makeSyntheticScene(width, height) : resizeTo(base, width, height);
            const double mpix = static_cast<double>(input.pixelCount()) / 1e6;
            const std::string source = cfg.image.empty() ? "synthetic" : fs::path(cfg.image).filename().string();

            CpuOptions serial; serial.threads = 1;
            CpuOptions multi;  multi.threads = ompThreads;
            std::cout << "\n== " << width << "x" << height << " (" << mpix << " MPix): CPU baselines ..." << std::flush;
            const Summary cpu1 = timeCpu(input, serial, cfg.cpuRepeats);
            const bool haveN = cpuHasOpenMP() && ompThreads > 1;
            const Summary cpuN = haveN ? timeCpu(input, multi, cfg.cpuRepeats) : cpu1;
            std::cout << " serial " << cpu1.median << " ms";
            if (haveN) std::cout << ", " << ompThreads << " threads " << cpuN.median << " ms";
            std::cout << "\n";

#ifdef FLOOD_HAVE_CUDA
            Image refMask, refHl;
            runCpuPipeline(input, refMask, refHl, serial);

            for (auto blk : cfg.blocks) {
                for (MorphKernel mk : cfg.morphs) {
                    for (bool pin : cfg.pinned) {
                        GpuOptions go;
                        go.blockX = blk.first; go.blockY = blk.second; go.morph = mk; go.pinned = pin;
                        go.deviceIndex = cfg.device;
                        try {
                            validateGpuOptions(go);
                        } catch (const std::exception& e) {
                            std::cout << "   skipping block " << blk.first << "x" << blk.second << ": " << e.what() << "\n";
                            continue;
                        }
                        GpuPipeline pipe(width, height, go);
                        Image gm, gh;
                        for (int i = 0; i < cfg.warmup; ++i) pipe.process(input, gm, gh);
                        std::vector<double> vh, vt, vm, vl, vk, vd, vs, vtot;
                        for (int i = 0; i < cfg.repeats; ++i) {
                            const GpuTimings t = pipe.process(input, gm, gh);
                            vh.push_back(t.h2dMs); vt.push_back(t.thresholdMs); vm.push_back(t.morphMs);
                            vl.push_back(t.highlightMs); vk.push_back(t.kernelMs); vd.push_back(t.d2hMs);
                            vs.push_back(t.stageMs); vtot.push_back(t.totalMs);
                        }
                        const Summary sh = summarize(vh), st = summarize(vt), sm = summarize(vm), sl = summarize(vl),
                                      sk = summarize(vk), sd = summarize(vd), ss = summarize(vs), stot = summarize(vtot);
                        const MaskComparison cmp = compareMasks(gm, refMask);
                        const std::uint64_t hlMis = countDifferingBytes(gh, refHl);
                        const OccupancyReport occ = queryOccupancy(go);

                        const double n = static_cast<double>(input.pixelCount());
                        const double inBytes = n * 3, maskBytes = n;
                        // Ideal DRAM traffic if the 3x3 neighbourhood is served by cache: threshold 3N+N,
                        // 4 morphology passes 2N each, highlight 3N+N+3N.
                        const double idealBytes = (3 * n + n) + 4 * (2 * n) + (3 * n + n + 3 * n);
                        const double speedKernel = cpu1.median / sk.median;
                        const double speedE2E = cpu1.median / stot.median;
                        const double cores = totalCores > 0 ? totalCores : 0;

                        csv << source << "," << width << "," << height << "," << mpix << ","
                            << blk.first << "," << blk.second << "," << blk.first * blk.second << ","
                            << (width + blk.first - 1) / blk.first << "," << (height + blk.second - 1) / blk.second << ","
                            << toString(mk) << "," << (pin ? 1 : 0) << "," << cfg.repeats << "," << cfg.warmup << ","
                            << cpu1.median << "," << cpu1.stddev << "," << (haveN ? ompThreads : 1) << "," << cpuN.median << ","
                            << sh.median << "," << st.median << "," << sm.median << "," << sl.median << "," << sk.median << ","
                            << sd.median << "," << ss.median << "," << stot.median << "," << pipe.allocMs() << ","
                            << sk.min << "," << sk.max << "," << sk.stddev << "," << stot.min << "," << stot.max << ","
                            << stot.stddev << "," << stot.p95 << ","
                            << speedKernel << "," << speedE2E << "," << cpuN.median / stot.median << ","
                            << mpix / (cpu1.median / 1000.0) << "," << mpix / (cpuN.median / 1000.0) << ","
                            << mpix / (sk.median / 1000.0) << "," << mpix / (stot.median / 1000.0) << ","
                            << sk.median / stot.median << "," << (sh.median + sd.median) / stot.median << ","
                            << (haveN ? (cpu1.median / cpuN.median) / ompThreads : 1.0) << ","
                            << (cores > 0 ? speedE2E / cores : 0.0) << ","
                            << (inBytes / 1e9) / (sh.median / 1000.0) << ","
                            << ((inBytes + maskBytes) / 1e9) / (sd.median / 1000.0) << ","
                            << (idealBytes / 1e9) / (sk.median / 1000.0) << ","
                            << (occ.available ? occ.threshold : -1.0) << "," << (occ.available ? occ.morph : -1.0) << ","
                            << (occ.available ? occ.highlight : -1.0) << ","
                            << cmp.mismatches << "," << hlMis << "," << (dev.emulated ? 1 : 0) << "\n";
                        csv.flush();
                        ++rowCount;
                        std::printf("   %4dx%-4d block %2dx%-2d %-6s %-8s kernel %8.3f ms  e2e %8.3f ms  speedup(e2e) %7.2fx  mismatches %llu/%llu\n",
                                    width, height, blk.first, blk.second, toString(mk), pin ? "pinned" : "pageable",
                                    sk.median, stot.median, speedE2E, (unsigned long long)cmp.mismatches,
                                    (unsigned long long)hlMis);
                        if (cmp.mismatches != 0 || hlMis != 0) {
                            anyMismatch = true;
                            std::cerr << "   !! GPU output differs from the CPU reference in this configuration\n";
                        }
                    }
                }
            }
#endif
        }
        std::cout << "\nWrote " << rowCount << " rows to " << cfg.out << " and machine description to " << cfg.sysinfo << "\n";
        if (anyMismatch) {
            std::cerr << "FAILED: at least one configuration did not match the CPU reference.\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
