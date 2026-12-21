// flood_highlight: demo / single-image tool.
//
//   flood_highlight <image> [target_width] [output_dir] [options]     (legacy positional form kept)
//
// Runs the CPU reference and (if built with CUDA) the GPU pipeline, compares the
// masks, writes the result images and appends a row to <output_dir>/performance.csv.
#include <algorithm>
#include <cctype>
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

#ifdef FLOOD_HAVE_CUDA
#include "flood/gpu_pipeline.h"
#endif

namespace fs = std::filesystem;
using namespace flood;
using Clock = std::chrono::steady_clock;

namespace {

void usage() {
    std::cout <<
R"(Usage: flood_highlight <image> [target_width] [output_dir] [options]
       flood_highlight --synthetic WxH [output_dir] [options]

  target_width        resize to this width keeping aspect ratio (0 = keep original)
  output_dir          default: results/run

Options:
  --width N           same as target_width
  --out DIR           same as output_dir
  --block XxY         CUDA block shape, default 16x16 (e.g. 8x8, 16x16, 32x8)
  --morph global|shared   morphology kernel variant, default global
  --pinned            stage transfers through pinned host memory
  --repeats N         timed repetitions (median reported), default 10
  --warmup N          untimed warm-up passes, default 2
  --cpu-threads N     OpenMP threads for the CPU reference (default 1 = serial baseline)
  --cpu-only          do not use the GPU
  --device N          CUDA device index, default 0
  --gt FILE           ground-truth label mask (FloodNet *_lab.png) for accuracy metrics
  --gt-class N        class id of water in the label mask, default 5 (FloodNet "Water")
  --synthetic WxH     use the built-in deterministic test scene instead of a file
  -h, --help
)";
}

struct Args {
    std::string image, outDir = "results/run", gt, morph = "global";
    int width = 0, blockX = 16, blockY = 16, repeats = 10, warmup = 2, cpuThreads = 1, device = 0, gtClass = 5;
    bool pinned = false, cpuOnly = false;
    int synthW = 0, synthH = 0;
};

Args parseArgs(int argc, char** argv) {
    Args a;
    std::vector<std::string> positional;
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "-h" || s == "--help") { usage(); std::exit(0); }
        else if (s == "--width") a.width = parseInt(need(i, "--width"), "--width");
        else if (s == "--out") a.outDir = need(i, "--out");
        else if (s == "--block") parseBlock(need(i, "--block"), a.blockX, a.blockY);
        else if (s == "--morph") a.morph = need(i, "--morph");
        else if (s == "--pinned") a.pinned = true;
        else if (s == "--repeats") a.repeats = parseInt(need(i, "--repeats"), "--repeats");
        else if (s == "--warmup") a.warmup = parseInt(need(i, "--warmup"), "--warmup");
        else if (s == "--cpu-threads") a.cpuThreads = parseInt(need(i, "--cpu-threads"), "--cpu-threads");
        else if (s == "--cpu-only") a.cpuOnly = true;
        else if (s == "--device") a.device = parseInt(need(i, "--device"), "--device");
        else if (s == "--gt") a.gt = need(i, "--gt");
        else if (s == "--gt-class") a.gtClass = parseInt(need(i, "--gt-class"), "--gt-class");
        else if (s == "--synthetic") {
            const auto v = splitList(need(i, "--synthetic"), 'x');
            if (v.size() != 2) throw std::invalid_argument("--synthetic expects WxH");
            a.synthW = parseInt(v[0], "synthetic width");
            a.synthH = parseInt(v[1], "synthetic height");
        } else if (s.rfind("--", 0) == 0) throw std::invalid_argument("unknown option " + s);
        else positional.push_back(s);
    }
    size_t k = 0;
    if (a.synthW == 0) {
        if (positional.size() <= k) throw std::invalid_argument("missing <image> argument (see --help)");
        a.image = positional[k++];
    }
    if (positional.size() > k) {
        const std::string& p = positional[k];
        if (!p.empty() && std::isdigit(static_cast<unsigned char>(p[0]))) { a.width = parseInt(p, "target_width"); ++k; }
    }
    if (positional.size() > k) a.outDir = positional[k++];
    if (positional.size() > k) throw std::invalid_argument("too many positional arguments");
    if (a.repeats < 1 || a.warmup < 0) throw std::invalid_argument("--repeats must be >= 1 and --warmup >= 0");
    if (a.width < 0) throw std::invalid_argument("target width cannot be negative");
    if (a.morph != "global" && a.morph != "shared") throw std::invalid_argument("--morph must be global or shared");
    return a;
}

double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void printMetrics(const char* title, const MaskComparison& c) {
    std::printf("%s\n", title);
    std::printf("  pixels=%llu  TP=%llu FP=%llu FN=%llu TN=%llu\n", (unsigned long long)c.total,
                (unsigned long long)c.truePositive, (unsigned long long)c.falsePositive,
                (unsigned long long)c.falseNegative, (unsigned long long)c.trueNegative);
    std::printf("  IoU=%.4f Dice=%.4f precision=%.4f recall=%.4f pixel-accuracy=%.4f%%\n", c.iou,
                c.dice, c.precision, c.recall, c.agreementPercent);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parseArgs(argc, argv);
#ifdef FLOOD_HAVE_CUDA
        if (!a.cpuOnly) {  // fail fast on unusable GPU options, before any work is done
            GpuOptions probe;
            probe.blockX = a.blockX; probe.blockY = a.blockY; probe.deviceIndex = a.device;
            validateGpuOptions(probe);
        }
#endif

        Image input;
        std::string imageName;
        if (a.synthW > 0) {
            input = makeSyntheticScene(a.synthW, a.synthH);
            imageName = "synthetic_" + std::to_string(a.synthW) + "x" + std::to_string(a.synthH);
        } else {
            input = loadColorImage(a.image);
            imageName = fs::path(a.image).filename().string();
        }
        if (a.width > 0 && input.width != a.width) input = resizeToWidth(input, a.width);

        std::cout << "\n===== CUDA FLOOD REGION HIGHLIGHTING =====\n";
        std::cout << "Image: " << imageName << "  " << input.width << " x " << input.height << "\n";
        std::cout << "Output directory: " << a.outDir << "\n";

        // ---------------- CPU reference ----------------
        CpuOptions cpuOpt;
        cpuOpt.threads = a.cpuThreads;
        if (a.cpuThreads > 1 && !cpuHasOpenMP())
            std::cout << "NOTE: built without OpenMP - CPU reference runs on 1 thread.\n";
        Image cpuMask, cpuHl;
        std::vector<double> cpuT;
        for (int i = 0; i < a.warmup; ++i) runCpuPipeline(input, cpuMask, cpuHl, cpuOpt);
        for (int i = 0; i < a.repeats; ++i) {
            const auto t0 = Clock::now();
            runCpuPipeline(input, cpuMask, cpuHl, cpuOpt);
            cpuT.push_back(ms(t0, Clock::now()));
        }
        const Summary cpuS = summarize(cpuT);
        const double mpix = static_cast<double>(input.pixelCount()) / 1e6;

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "\n----- CPU RESULTS (" << std::max(1, a.cpuThreads) << " thread(s)) -----\n";
        std::cout << "CPU time (median of " << a.repeats << "): " << cpuS.median << " ms"
                  << "  [min " << cpuS.min << ", max " << cpuS.max << ", sd " << cpuS.stddev << "]\n";
        std::cout << "CPU throughput: " << mpix / (cpuS.median / 1000.0) << " MPixels/s\n";

        // ---------------- GPU ----------------
        Image gpuMask, gpuHl;
        bool gpuRan = false;
        double h2d = 0, thr = 0, mor = 0, hl = 0, ker = 0, d2h = 0, stage = 0, tot = 0, alloc = 0;
        double agreement = 100.0;
        MaskComparison cmp;
        std::uint64_t hlMismatch = 0;
#ifdef FLOOD_HAVE_CUDA
        if (!a.cpuOnly) {
            GpuDeviceInfo dev;
            std::string err;
            if (!queryGpuDevice(a.device, dev, &err)) throw std::runtime_error("No usable CUDA device: " + err);
            std::cout << "\nGPU: " << dev.name << "  (compute capability " << dev.computeMajor << "."
                      << dev.computeMinor << ", " << (dev.totalGlobalMemBytes >> 20) << " MiB, "
                      << dev.multiprocessorCount << " SMs)\n";
            if (dev.emulated)
                std::cout << "*** HOST EMULATION: not a GPU - timings are meaningless, logic check only ***\n";

            GpuOptions go;
            go.blockX = a.blockX; go.blockY = a.blockY; go.pinned = a.pinned; go.deviceIndex = a.device;
            go.morph = a.morph == "shared" ? MorphKernel::Shared : MorphKernel::Global;
            validateGpuOptions(go);

            GpuPipeline pipe(input.width, input.height, go);
            alloc = pipe.allocMs();
            for (int i = 0; i < a.warmup; ++i) pipe.process(input, gpuMask, gpuHl);
            std::vector<double> vh, vt, vm, vl, vk, vd, vs, vtot;
            for (int i = 0; i < a.repeats; ++i) {
                const GpuTimings t = pipe.process(input, gpuMask, gpuHl);
                vh.push_back(t.h2dMs); vt.push_back(t.thresholdMs); vm.push_back(t.morphMs);
                vl.push_back(t.highlightMs); vk.push_back(t.kernelMs); vd.push_back(t.d2hMs);
                vs.push_back(t.stageMs); vtot.push_back(t.totalMs);
            }
            h2d = summarize(vh).median; thr = summarize(vt).median; mor = summarize(vm).median;
            hl = summarize(vl).median; ker = summarize(vk).median; d2h = summarize(vd).median;
            stage = summarize(vs).median; tot = summarize(vtot).median;
            gpuRan = true;

            cmp = compareMasks(gpuMask, cpuMask);
            hlMismatch = countDifferingBytes(gpuHl, cpuHl);
            agreement = cmp.agreementPercent;

            std::cout << "Launch: block " << a.blockX << "x" << a.blockY << ", grid "
                      << (input.width + a.blockX - 1) / a.blockX << "x"
                      << (input.height + a.blockY - 1) / a.blockY << ", morphology = " << a.morph
                      << (a.pinned ? ", pinned staging" : ", pageable memory") << "\n";
            std::cout << "\n----- GPU RESULTS (median of " << a.repeats << " after " << a.warmup << " warm-up) -----\n";
            std::cout << "One-time allocation:  " << alloc << " ms (not part of the per-frame times)\n";
            std::cout << "H2D transfer:         " << h2d << " ms\n";
            std::cout << "CUDA kernels:         " << ker << " ms  (threshold " << thr << ", morphology " << mor
                      << ", highlight " << hl << ")\n";
            std::cout << "D2H transfer:         " << d2h << " ms\n";
            if (a.pinned) std::cout << "Host staging memcpy:  " << stage << " ms\n";
            std::cout << "GPU end-to-end:       " << tot << " ms\n";
            std::cout << "GPU throughput (end-to-end): " << mpix / (tot / 1000.0) << " MPixels/s\n";
            std::cout << "GPU throughput (kernels):    " << mpix / (ker / 1000.0) << " MPixels/s\n";
            std::cout << "\n----- COMPARISON -----\n";
            std::cout << "Speedup (CPU / GPU end-to-end): " << cpuS.median / tot << "x\n";
            std::cout << "Speedup (CPU / GPU kernels only): " << cpuS.median / ker << "x\n";
            std::cout << "CPU/GPU mask agreement: " << agreement << " %   (mismatching pixels: " << cmp.mismatches
                      << ", highlighted-image byte mismatches: " << hlMismatch << ")\n";
            std::cout << "(agreement checks the implementation, NOT flood-detection accuracy)\n";
        }
#else
        (void)a.cpuOnly;
#endif
        if (!gpuRan)
            std::cout << "\nGPU stage skipped (" <<
#ifdef FLOOD_HAVE_CUDA
                "--cpu-only"
#else
                "binary built without CUDA"
#endif
                      << ").\n";

        // ---------------- optional ground truth ----------------
        if (!a.gt.empty()) {
            Image labels = loadGrayImage(a.gt);
            if (labels.width != input.width || labels.height != input.height) {
                if (a.width > 0 || a.synthW > 0)
                    throw std::runtime_error("ground-truth mask size differs from the (resized) image; "
                                             "run without a target width for accuracy evaluation");
                throw std::runtime_error("ground-truth mask size differs from image size");
            }
            Image gtMask(labels.width, labels.height, 1);
            for (size_t i = 0; i < labels.data.size(); ++i) gtMask.data[i] = labels.data[i] == a.gtClass ? 255 : 0;
            std::cout << "\n----- DETECTION ACCURACY vs ground truth (class " << a.gtClass << ") -----\n";
            printMetrics("CPU mask vs ground truth", compareMasks(cpuMask, gtMask));
            if (gpuRan) printMetrics("GPU mask vs ground truth", compareMasks(gpuMask, gtMask));
            std::cout << "NOTE: a colour rule is a screening aid for human review, not a validated detector.\n";
        }

        // ---------------- outputs ----------------
        fs::create_directories(a.outDir);
        const fs::path out(a.outDir);
        savePng((out / "input.png").string(), input);
        savePng((out / "cpu_mask.png").string(), cpuMask);
        savePng((out / "cpu_highlighted.png").string(), cpuHl);
        if (gpuRan) {
            savePng((out / "gpu_mask.png").string(), gpuMask);
            savePng((out / "gpu_highlighted.png").string(), gpuHl);
            Image diff(input.width, input.height, 1);
            for (size_t i = 0; i < diff.data.size(); ++i) diff.data[i] = gpuMask.data[i] != cpuMask.data[i] ? 255 : 0;
            savePng((out / "diff_mask.png").string(), diff);
        }
        savePng((out / "comparison.png").string(), hconcat(input, gpuRan ? gpuMask : cpuMask, gpuRan ? gpuHl : cpuHl));

        const fs::path csvPath = out / "performance.csv";
        const bool header = !fs::exists(csvPath) || fs::file_size(csvPath) == 0;
        std::ofstream csv(csvPath, std::ios::app);
        if (!csv) throw std::runtime_error("could not open " + csvPath.string());
        if (header)
            csv << "image,width,height,cpu_ms,h2d_ms,kernel_ms,d2h_ms,gpu_end_to_end_ms,speedup,cpu_mpix_s,"
                   "gpu_mpix_s,mask_agreement_percent,block,morph,pinned,cpu_threads,alloc_ms,threshold_ms,"
                   "morph_ms,highlight_ms,stage_ms,repeats\n";
        csv << std::fixed << std::setprecision(6) << imageName << "," << input.width << "," << input.height << ","
            << cpuS.median << "," << h2d << "," << ker << "," << d2h << "," << tot << ","
            << (gpuRan && tot > 0 ? cpuS.median / tot : 0.0) << "," << mpix / (cpuS.median / 1000.0) << ","
            << (gpuRan && tot > 0 ? mpix / (tot / 1000.0) : 0.0) << "," << agreement << ","
            << a.blockX << "x" << a.blockY << "," << a.morph << "," << (a.pinned ? 1 : 0) << ","
            << std::max(1, a.cpuThreads) << "," << alloc << "," << thr << "," << mor << "," << hl << ","
            << stage << "," << a.repeats << "\n";

        std::cout << "\n===== OUTPUT FILES (" << a.outDir << ") =====\n";
        std::cout << "input.png cpu_mask.png cpu_highlighted.png " << (gpuRan ? "gpu_mask.png gpu_highlighted.png diff_mask.png " : "")
                  << "comparison.png performance.csv\n";
        std::cout << "\nPROCESSING COMPLETED SUCCESSFULLY\n";
        // A GPU result that disagrees with the reference is a failure, not a success.
        if (gpuRan && (cmp.mismatches != 0 || hlMismatch != 0)) {
            std::cerr << "WARNING: GPU output differs from the CPU reference.\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nERROR: " << e.what() << "\n";
        return 1;
    }
}
