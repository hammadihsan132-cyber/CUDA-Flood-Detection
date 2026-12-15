
#include "processing.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());

    const size_t middle = values.size() / 2;

    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }

    return values[middle];
}

int main(int argc, char* argv[]) {

    try {

        if (argc < 2) {
            std::cout
                << "Usage: flood_highlight.exe "
                << "<image_path> [target_width] [output_dir]\n"
                << "Use target_width 0 to keep original resolution.\n";
            return 1;
        }

        const std::string imagePath = argv[1];

        // Optional target width.
        int targetWidth = 0;

        if (argc >= 3) {

            targetWidth = std::stoi(argv[2]);

            if (targetWidth < 0) {
                throw std::runtime_error(
                    "Target width cannot be negative."
                );
            }
        }

        // Optional output directory.
        const fs::path outputDir =
            (argc >= 4)
            ? fs::path(argv[3])
            : fs::path("results");

        // Load image.
        cv::Mat input = cv::imread(
            imagePath,
            cv::IMREAD_COLOR
        );

        if (input.empty()) {
            throw std::runtime_error(
                "Could not open input image: " + imagePath
            );
        }

        // Resize only when target width is greater than zero.
        if (targetWidth > 0 && input.cols != targetWidth) {

            const double scale =
                static_cast<double>(targetWidth) / input.cols;

            const int targetHeight = std::max(
                1,
                static_cast<int>(input.rows * scale)
            );

            cv::Mat resized;

            cv::resize(
                input,
                resized,
                cv::Size(targetWidth, targetHeight),
                0.0,
                0.0,
                scale < 1.0
                    ? cv::INTER_AREA
                    : cv::INTER_LINEAR
            );

            input = resized;
        }

        // Check CUDA device.
        int deviceCount = 0;

        cudaError_t deviceStatus =
            cudaGetDeviceCount(&deviceCount);

        if (deviceStatus != cudaSuccess || deviceCount == 0) {
            throw std::runtime_error(
                "No CUDA device detected."
            );
        }

        cudaDeviceProp deviceProperties{};

        cudaGetDeviceProperties(
            &deviceProperties,
            0
        );

        std::cout
            << "\n===== CUDA FLOOD REGION HIGHLIGHTING =====\n";

        std::cout << "GPU: "
                  << deviceProperties.name << "\n";

        std::cout << "Compute capability: "
                  << deviceProperties.major << "."
                  << deviceProperties.minor << "\n";

        std::cout << "Image: "
                  << input.cols << " x "
                  << input.rows << "\n";

        std::cout << "Output directory: "
                  << outputDir.string() << "\n";

        constexpr int REPEATS = 5;

        // CPU processing.
        cv::Mat cpuMask;
        cv::Mat cpuHighlighted;

        std::vector<double> cpuTimes;

        for (int i = 0; i < REPEATS; ++i) {

            const auto start =
                std::chrono::high_resolution_clock::now();

            processCpu(
                input,
                cpuMask,
                cpuHighlighted
            );

            const auto stop =
                std::chrono::high_resolution_clock::now();

            cpuTimes.push_back(
                std::chrono::duration<double, std::milli>(
                    stop - start
                ).count()
            );
        }

        const double cpuMs = median(cpuTimes);

        // GPU processing.
        cv::Mat gpuMask;
        cv::Mat gpuHighlighted;

        const GpuTimings gpu = processGpu(
            input,
            gpuMask,
            gpuHighlighted,
            REPEATS
        );

        // CPU/GPU agreement.
        cv::Mat difference;

        cv::compare(
            cpuMask,
            gpuMask,
            difference,
            cv::CMP_NE
        );

        const double pixelCount =
            static_cast<double>(input.rows) * input.cols;

        const double mismatchPercent =
            100.0 * cv::countNonZero(difference) / pixelCount;

        const double agreementPercent =
            100.0 - mismatchPercent;

        // Create output directory.
        fs::create_directories(outputDir);

        // Save results using separate output directory.
        const fs::path cpuMaskPath =
            outputDir / "cpu_mask.png";

        const fs::path gpuMaskPath =
            outputDir / "gpu_mask.png";

        const fs::path cpuHighlightPath =
            outputDir / "cpu_highlighted.png";

        const fs::path gpuHighlightPath =
            outputDir / "gpu_highlighted.png";

        if (!cv::imwrite(cpuMaskPath.string(), cpuMask) ||
            !cv::imwrite(gpuMaskPath.string(), gpuMask) ||
            !cv::imwrite(cpuHighlightPath.string(), cpuHighlighted) ||
            !cv::imwrite(gpuHighlightPath.string(), gpuHighlighted)) {

            throw std::runtime_error(
                "Failed to save one or more output images."
            );
        }

        // Performance calculations.
        const double cpuThroughput =
            pixelCount / (cpuMs * 1000.0);

        const double gpuThroughput =
            pixelCount / (gpu.total_ms * 1000.0);

        const double speedup =
            gpu.total_ms > 0.0
            ? cpuMs / gpu.total_ms
            : 0.0;

        std::cout << std::fixed << std::setprecision(4);

        std::cout << "\n----- CPU RESULTS -----\n";

        std::cout << "CPU time: "
                  << cpuMs << " ms\n";

        std::cout << "CPU throughput: "
                  << cpuThroughput << " MPixels/second\n";

        std::cout << "\n----- GPU RESULTS -----\n";

        std::cout << "H2D transfer: "
                  << gpu.h2d_ms << " ms\n";

        std::cout << "CUDA kernel: "
                  << gpu.kernel_ms << " ms\n";

        std::cout << "D2H transfer: "
                  << gpu.d2h_ms << " ms\n";

        std::cout << "GPU end-to-end: "
                  << gpu.total_ms << " ms\n";

        std::cout << "GPU throughput: "
                  << gpuThroughput << " MPixels/second\n";

        std::cout << "\n----- COMPARISON -----\n";

        std::cout << "Speedup: "
                  << speedup << "x\n";

        std::cout << "CPU/GPU agreement: "
                  << agreementPercent << "%\n";

        // Save performance CSV inside this image's directory.
        const fs::path csvPath =
            outputDir / "performance.csv";

        const bool writeHeader =
            !fs::exists(csvPath) ||
            fs::file_size(csvPath) == 0;

        std::ofstream csv(
            csvPath,
            std::ios::app
        );

        if (!csv) {
            throw std::runtime_error(
                "Could not create performance.csv"
            );
        }

        if (writeHeader) {

            csv
                << "image,width,height,cpu_ms,"
                << "h2d_ms,kernel_ms,d2h_ms,"
                << "gpu_end_to_end_ms,speedup,"
                << "cpu_mpix_s,gpu_mpix_s,"
                << "mask_agreement_percent\n";
        }

        csv << std::fixed << std::setprecision(6);

        csv
            << fs::path(imagePath).filename().string() << ","
            << input.cols << ","
            << input.rows << ","
            << cpuMs << ","
            << gpu.h2d_ms << ","
            << gpu.kernel_ms << ","
            << gpu.d2h_ms << ","
            << gpu.total_ms << ","
            << speedup << ","
            << cpuThroughput << ","
            << gpuThroughput << ","
            << agreementPercent << "\n";

        std::cout << "\n===== OUTPUT FILES =====\n";

        std::cout << cpuMaskPath.string() << "\n";
        std::cout << gpuMaskPath.string() << "\n";
        std::cout << cpuHighlightPath.string() << "\n";
        std::cout << gpuHighlightPath.string() << "\n";
        std::cout << csvPath.string() << "\n";

        std::cout << "\nPROCESSING COMPLETED SUCCESSFULLY!\n";

        return 0;

    }
    catch (const std::exception& error) {

        std::cerr << "\nERROR: "
                  << error.what() << "\n";

        return 1;
    }
}
