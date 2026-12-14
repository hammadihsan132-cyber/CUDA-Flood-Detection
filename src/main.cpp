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
                << "Usage: flood_highlight.exe <image_path> [target_width]\n"
                << "Example: flood_highlight.exe dataset/input_images/flood.jpg 1024\n";
            return 1;
        }

        const std::string imagePath = argv[1];
        cv::Mat input = cv::imread(imagePath, cv::IMREAD_COLOR);

        if (input.empty()) {
            throw std::runtime_error("Could not open input image: " + imagePath);
        }

        if (argc >= 3) {
            const int targetWidth = std::stoi(argv[2]);
            if (targetWidth <= 0) {
                throw std::runtime_error("Target width must be a positive integer.");
            }

            if (input.cols != targetWidth) {
                const double scale = static_cast<double>(targetWidth) / input.cols;
                const int targetHeight = std::max(1, static_cast<int>(input.rows * scale));
                cv::Mat resized;
                cv::resize(input, resized, cv::Size(targetWidth, targetHeight),
                           0.0, 0.0, scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);
                input = resized;
            }
        }

        int deviceCount = 0;
        cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
        if (deviceStatus != cudaSuccess || deviceCount == 0) {
            throw std::runtime_error(
                "No CUDA device was detected. Check the NVIDIA driver and CUDA installation."
            );
        }

        cudaDeviceProp deviceProperties{};
        cudaGetDeviceProperties(&deviceProperties, 0);

        std::cout << "\n===== CUDA FLOOD REGION HIGHLIGHTING =====\n";
        std::cout << "GPU: " << deviceProperties.name << "\n";
        std::cout << "Compute capability: "
                  << deviceProperties.major << "." << deviceProperties.minor << "\n";
        std::cout << "Image: " << input.cols << " x " << input.rows << "\n";

        constexpr int REPEATS = 5;
        cv::Mat cpuMask, cpuHighlighted;
        std::vector<double> cpuTimes;

        for (int i = 0; i < REPEATS; ++i) {
            const auto start = std::chrono::high_resolution_clock::now();
            processCpu(input, cpuMask, cpuHighlighted);
            const auto stop = std::chrono::high_resolution_clock::now();

            cpuTimes.push_back(
                std::chrono::duration<double, std::milli>(stop - start).count()
            );
        }

        const double cpuMs = median(cpuTimes);

        cv::Mat gpuMask, gpuHighlighted;
        const GpuTimings gpu = processGpu(input, gpuMask, gpuHighlighted, REPEATS);

        cv::Mat difference;
        cv::compare(cpuMask, gpuMask, difference, cv::CMP_NE);
        const double mismatchPercent =
            100.0 * cv::countNonZero(difference) / static_cast<double>(input.rows * input.cols);
        const double agreementPercent = 100.0 - mismatchPercent;

        fs::create_directories("results");

        cv::imwrite("results/cpu_mask.png", cpuMask);
        cv::imwrite("results/gpu_mask.png", gpuMask);
        cv::imwrite("results/cpu_highlighted.png", cpuHighlighted);
        cv::imwrite("results/gpu_highlighted.png", gpuHighlighted);

        const double pixelCount = static_cast<double>(input.rows) * input.cols;
        const double cpuThroughput = pixelCount / (cpuMs * 1000.0);
        const double gpuThroughput = pixelCount / (gpu.total_ms * 1000.0);
        const double speedup = (gpu.total_ms > 0.0) ? cpuMs / gpu.total_ms : 0.0;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "\n----- CPU RESULTS -----\n";
        std::cout << "CPU processing time (median of " << REPEATS << "): "
                  << cpuMs << " ms\n";
        std::cout << "CPU throughput: " << cpuThroughput << " MPixels/second\n";

        std::cout << "\n----- GPU RESULTS -----\n";
        std::cout << "Host-to-device transfer: " << gpu.h2d_ms << " ms\n";
        std::cout << "CUDA kernel time: " << gpu.kernel_ms << " ms\n";
        std::cout << "Device-to-host transfer: " << gpu.d2h_ms << " ms\n";
        std::cout << "GPU end-to-end time: " << gpu.total_ms << " ms\n";
        std::cout << "GPU throughput (end-to-end): "
                  << gpuThroughput << " MPixels/second\n";

        std::cout << "\n----- COMPARISON -----\n";
        std::cout << "End-to-end speedup: " << speedup << "x\n";
        std::cout << "CPU/GPU mask agreement: " << agreementPercent << "%\n";

        const std::string csvPath = "results/performance.csv";
        const bool writeHeader = !fs::exists(csvPath);
        std::ofstream csv(csvPath, std::ios::app);

        if (!csv) {
            throw std::runtime_error("Could not write results/performance.csv");
        }

        if (writeHeader) {
            csv << "image,width,height,cpu_ms,h2d_ms,kernel_ms,d2h_ms,"
                   "gpu_end_to_end_ms,speedup,cpu_mpix_s,gpu_mpix_s,mask_agreement_percent\n";
        }

        csv << fs::path(imagePath).filename().string() << ","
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

        std::cout << "\nSaved output files in the results folder:\n";
        std::cout << "  cpu_mask.png\n";
        std::cout << "  gpu_mask.png\n";
        std::cout << "  cpu_highlighted.png\n";
        std::cout << "  gpu_highlighted.png\n";
        std::cout << "  performance.csv\n";

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "\nERROR: " << error.what() << "\n";
        return 1;
    }
}
