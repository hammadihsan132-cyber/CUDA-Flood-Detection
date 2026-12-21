#include "flood/cpu_pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "flood/params.h"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace flood {

bool cpuHasOpenMP() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

int cpuMaxThreads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

bool cpuIsCandidateWater(std::uint8_t b8, std::uint8_t g8, std::uint8_t r8) {
    const float b = b8 / 255.0f;
    const float g = g8 / 255.0f;
    const float r = r8 / 255.0f;

    const float maximum = std::max(r, std::max(g, b));
    const float minimum = std::min(r, std::min(g, b));
    const float delta = maximum - minimum;

    float hue = 0.0f;
    if (delta > 1.0e-6f) {
        if (maximum == r) {
            hue = 60.0f * std::fmod((g - b) / delta, 6.0f);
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

namespace {

inline int clampThreads(const CpuOptions& o) { return o.threads < 1 ? 1 : o.threads; }

inline std::uint8_t blendToByte(float v) {
    // Same expression as the CUDA kernel: truncate(v + 0.5), clamped to 255.
    const float r = v + 0.5f;
    return r >= 255.0f ? static_cast<std::uint8_t>(255) : static_cast<std::uint8_t>(r);
}

}  // namespace

void cpuThreshold(const ImageView& input, std::vector<std::uint8_t>& mask,
                  const CpuOptions& options) {
    validateColorView(input, "cpuThreshold");
    const int w = input.width, h = input.height;
    mask.assign(static_cast<std::size_t>(w) * h, 0);
    const int threads = clampThreads(options);
    (void)threads;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const std::uint8_t* row = input.data + static_cast<std::size_t>(y) * input.stride;
        std::uint8_t* out = mask.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            out[x] = cpuIsCandidateWater(row[3 * x + 0], row[3 * x + 1], row[3 * x + 2]) ? 255 : 0;
        }
    }
}

void cpuMorphology3x3(const std::vector<std::uint8_t>& src, std::vector<std::uint8_t>& dst,
                      int w, int h, bool erode, const CpuOptions& options) {
    if (w <= 0 || h <= 0 || src.size() != static_cast<std::size_t>(w) * h) {
        throw std::invalid_argument("cpuMorphology3x3: buffer size does not match dimensions");
    }
    dst.assign(src.size(), 0);
    const int threads = clampThreads(options);
    (void)threads;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            std::uint8_t result = erode ? 255 : 0;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        if (erode) result = 0;  // erosion: outside counts as background
                        continue;               // dilation: outside is ignored
                    }
                    const std::uint8_t v = src[static_cast<std::size_t>(ny) * w + nx];
                    result = erode ? std::min(result, v) : std::max(result, v);
                }
            }
            dst[static_cast<std::size_t>(y) * w + x] = result;
        }
    }
}

void cpuHighlight(const ImageView& input, const std::vector<std::uint8_t>& mask, Image& output,
                  const CpuOptions& options) {
    validateColorView(input, "cpuHighlight");
    if (mask.size() != static_cast<std::size_t>(input.width) * input.height) {
        throw std::invalid_argument("cpuHighlight: mask size does not match image");
    }
    output.allocate(input.width, input.height, 3);
    const int w = input.width, h = input.height;
    const int threads = clampThreads(options);
    (void)threads;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
    for (int y = 0; y < h; ++y) {
        const std::uint8_t* in = input.data + static_cast<std::size_t>(y) * input.stride;
        std::uint8_t* out = output.row(y);
        const std::uint8_t* m = mask.data() + static_cast<std::size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const std::uint8_t b = in[3 * x + 0], g = in[3 * x + 1], r = in[3 * x + 2];
            if (m[x] != 0) {
                out[3 * x + 0] = blendToByte(b * kOriginalWeight);
                out[3 * x + 1] = blendToByte(g * kOriginalWeight);
                out[3 * x + 2] = blendToByte(r * kOriginalWeight + kRedBoost);
            } else {
                out[3 * x + 0] = b;
                out[3 * x + 1] = g;
                out[3 * x + 2] = r;
            }
        }
    }
}

void runCpuPipeline(const ImageView& input, Image& mask, Image& highlighted,
                    const CpuOptions& options) {
    validateColorView(input, "runCpuPipeline");
    const int w = input.width, h = input.height;

    std::vector<std::uint8_t> t0, t1, t2, t3, t4;
    cpuThreshold(input, t0, options);
    cpuMorphology3x3(t0, t1, w, h, /*erode=*/true, options);   // opening: erode
    cpuMorphology3x3(t1, t2, w, h, /*erode=*/false, options);  //          dilate
    cpuMorphology3x3(t2, t3, w, h, /*erode=*/false, options);  // closing: dilate
    cpuMorphology3x3(t3, t4, w, h, /*erode=*/true, options);   //          erode

    mask.allocate(w, h, 1);
    std::copy(t4.begin(), t4.end(), mask.data.begin());
    cpuHighlight(input, t4, highlighted, options);
}

}  // namespace flood
