#include "processing.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr float HUE_MIN_DEG = 170.0f;
constexpr float HUE_MAX_DEG = 260.0f;
constexpr float SATURATION_MIN = 0.12f;
constexpr float VALUE_MIN = 25.0f;
constexpr float ORIGINAL_WEIGHT = 0.55f;
constexpr float HIGHLIGHT_WEIGHT = 0.45f;

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t error__ = (call);                                        \
        if (error__ != cudaSuccess) {                                        \
            throw std::runtime_error(                                         \
                std::string("CUDA error: ") + cudaGetErrorString(error__) +  \
                " at " + __FILE__ + ":" + std::to_string(__LINE__)           \
            );                                                               \
        }                                                                    \
    } while (0)

__device__ bool isCandidateWaterDevice(unsigned char b8,
                                       unsigned char g8,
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
        if (hue < 0.0f) {
            hue += 360.0f;
        }
    }

    const float saturation = (maximum <= 1.0e-6f) ? 0.0f : delta / maximum;
    const float value = maximum * 255.0f;

    return hue >= HUE_MIN_DEG &&
           hue <= HUE_MAX_DEG &&
           saturation >= SATURATION_MIN &&
           value >= VALUE_MIN;
}

__global__ void thresholdKernel(const unsigned char* bgr,
                                unsigned char* mask,
                                int width,
                                int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int pixelIndex = y * width + x;
    const int byteIndex = pixelIndex * 3;

    const unsigned char b = bgr[byteIndex + 0];
    const unsigned char g = bgr[byteIndex + 1];
    const unsigned char r = bgr[byteIndex + 2];

    mask[pixelIndex] = isCandidateWaterDevice(b, g, r) ? 255 : 0;
}

__global__ void morphologyKernel(const unsigned char* source,
                                 unsigned char* destination,
                                 int width,
                                 int height,
                                 bool erode) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    unsigned char result = erode ? 255 : 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                if (erode) {
                    result = 0;
                }
                continue;
            }

            const unsigned char value = source[ny * width + nx];
            if (erode) {
                result = (value < result) ? value : result;
            } else {
                result = (value > result) ? value : result;
            }
        }
    }

    destination[y * width + x] = result;
}

__global__ void highlightKernel(const unsigned char* input,
                                const unsigned char* mask,
                                unsigned char* output,
                                int width,
                                int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int pixelIndex = y * width + x;
    const int byteIndex = pixelIndex * 3;

    const unsigned char b = input[byteIndex + 0];
    const unsigned char g = input[byteIndex + 1];
    const unsigned char r = input[byteIndex + 2];

    if (mask[pixelIndex] != 0) {
        // Red overlay in BGR order.
        output[byteIndex + 0] =
            static_cast<unsigned char>(b * ORIGINAL_WEIGHT + 0.5f);
        output[byteIndex + 1] =
            static_cast<unsigned char>(g * ORIGINAL_WEIGHT + 0.5f);
        output[byteIndex + 2] =
            static_cast<unsigned char>(
                r * ORIGINAL_WEIGHT + 255.0f * HIGHLIGHT_WEIGHT + 0.5f
            );
    } else {
        output[byteIndex + 0] = b;
        output[byteIndex + 1] = g;
        output[byteIndex + 2] = r;
    }
}

void launchPipeline(const unsigned char* d_input,
                    unsigned char* d_mask0,
                    unsigned char* d_temp1,
                    unsigned char* d_temp2,
                    unsigned char* d_temp3,
                    unsigned char* d_finalMask,
                    unsigned char* d_output,
                    int width,
                    int height,
                    dim3 grid,
                    dim3 block) {
    const int pixelCount = width * height;

    thresholdKernel<<<grid, block>>>(d_input, d_mask0, width, height);
    CUDA_CHECK(cudaGetLastError());

    // Opening: erosion followed by dilation.
    morphologyKernel<<<grid, block>>>(d_mask0, d_temp1, width, height, true);
    CUDA_CHECK(cudaGetLastError());

    morphologyKernel<<<grid, block>>>(d_temp1, d_temp2, width, height, false);
    CUDA_CHECK(cudaGetLastError());

    // Closing: dilation followed by erosion.
    morphologyKernel<<<grid, block>>>(d_temp2, d_temp3, width, height, false);
    CUDA_CHECK(cudaGetLastError());

    morphologyKernel<<<grid, block>>>(d_temp3, d_finalMask, width, height, true);
    CUDA_CHECK(cudaGetLastError());

    highlightKernel<<<grid, block>>>(d_input, d_finalMask, d_output, width, height);
    CUDA_CHECK(cudaGetLastError());

    (void)pixelCount;
}

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}
} // namespace

GpuTimings processGpu(const cv::Mat& input,
                      cv::Mat& mask,
                      cv::Mat& highlighted,
                      int repeats) {
    if (input.empty() || input.type() != CV_8UC3) {
        throw std::invalid_argument("GPU processing expects a non-empty CV_8UC3 BGR image.");
    }

    if (repeats < 1) {
        repeats = 1;
    }

    cv::Mat continuousInput = input.isContinuous() ? input : input.clone();

    const int width = continuousInput.cols;
    const int height = continuousInput.rows;
    const size_t pixelCount = static_cast<size_t>(width) * height;
    const size_t imageBytes = pixelCount * 3;
    const size_t maskBytes = pixelCount;

    mask.create(height, width, CV_8UC1);
    highlighted.create(height, width, CV_8UC3);

    unsigned char *d_input = nullptr;
    unsigned char *d_mask0 = nullptr;
    unsigned char *d_temp1 = nullptr;
    unsigned char *d_temp2 = nullptr;
    unsigned char *d_temp3 = nullptr;
    unsigned char *d_finalMask = nullptr;
    unsigned char *d_output = nullptr;

    cudaEvent_t kernelStart{}, kernelStop{};

    try {
        CUDA_CHECK(cudaMalloc(&d_input, imageBytes));
        CUDA_CHECK(cudaMalloc(&d_mask0, maskBytes));
        CUDA_CHECK(cudaMalloc(&d_temp1, maskBytes));
        CUDA_CHECK(cudaMalloc(&d_temp2, maskBytes));
        CUDA_CHECK(cudaMalloc(&d_temp3, maskBytes));
        CUDA_CHECK(cudaMalloc(&d_finalMask, maskBytes));
        CUDA_CHECK(cudaMalloc(&d_output, imageBytes));

        CUDA_CHECK(cudaEventCreate(&kernelStart));
        CUDA_CHECK(cudaEventCreate(&kernelStop));

        const dim3 block(16, 16);
        const dim3 grid((width + block.x - 1) / block.x,
                        (height + block.y - 1) / block.y);

        // One untimed warm-up pass to avoid including first-use overhead.
        CUDA_CHECK(cudaMemcpy(d_input, continuousInput.data, imageBytes, cudaMemcpyHostToDevice));
        launchPipeline(d_input, d_mask0, d_temp1, d_temp2, d_temp3,
                       d_finalMask, d_output, width, height, grid, block);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> h2dTimes, kernelTimes, d2hTimes, totalTimes;

        for (int iteration = 0; iteration < repeats; ++iteration) {
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto totalStart = std::chrono::high_resolution_clock::now();

            const auto h2dStart = std::chrono::high_resolution_clock::now();
            CUDA_CHECK(cudaMemcpy(d_input, continuousInput.data, imageBytes, cudaMemcpyHostToDevice));
            const auto h2dStop = std::chrono::high_resolution_clock::now();

            CUDA_CHECK(cudaEventRecord(kernelStart));
            launchPipeline(d_input, d_mask0, d_temp1, d_temp2, d_temp3,
                           d_finalMask, d_output, width, height, grid, block);
            CUDA_CHECK(cudaEventRecord(kernelStop));
            CUDA_CHECK(cudaEventSynchronize(kernelStop));

            float kernelMs = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&kernelMs, kernelStart, kernelStop));

            const auto d2hStart = std::chrono::high_resolution_clock::now();
            CUDA_CHECK(cudaMemcpy(mask.data, d_finalMask, maskBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(highlighted.data, d_output, imageBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto d2hStop = std::chrono::high_resolution_clock::now();

            const auto totalStop = std::chrono::high_resolution_clock::now();

            const double h2dMs =
                std::chrono::duration<double, std::milli>(h2dStop - h2dStart).count();
            const double d2hMs =
                std::chrono::duration<double, std::milli>(d2hStop - d2hStart).count();
            const double totalMs =
                std::chrono::duration<double, std::milli>(totalStop - totalStart).count();

            h2dTimes.push_back(h2dMs);
            kernelTimes.push_back(static_cast<double>(kernelMs));
            d2hTimes.push_back(d2hMs);
            totalTimes.push_back(totalMs);
        }

        CUDA_CHECK(cudaEventDestroy(kernelStart));
        CUDA_CHECK(cudaEventDestroy(kernelStop));
        kernelStart = nullptr;
        kernelStop = nullptr;

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_mask0));
        CUDA_CHECK(cudaFree(d_temp1));
        CUDA_CHECK(cudaFree(d_temp2));
        CUDA_CHECK(cudaFree(d_temp3));
        CUDA_CHECK(cudaFree(d_finalMask));
        CUDA_CHECK(cudaFree(d_output));

        GpuTimings timings;
        timings.h2d_ms = median(h2dTimes);
        timings.kernel_ms = median(kernelTimes);
        timings.d2h_ms = median(d2hTimes);
        timings.total_ms = median(totalTimes);
        return timings;
    } catch (...) {
        if (kernelStart) cudaEventDestroy(kernelStart);
        if (kernelStop) cudaEventDestroy(kernelStop);
        if (d_input) cudaFree(d_input);
        if (d_mask0) cudaFree(d_mask0);
        if (d_temp1) cudaFree(d_temp1);
        if (d_temp2) cudaFree(d_temp2);
        if (d_temp3) cudaFree(d_temp3);
        if (d_finalMask) cudaFree(d_finalMask);
        if (d_output) cudaFree(d_output);
        throw;
    }
}
