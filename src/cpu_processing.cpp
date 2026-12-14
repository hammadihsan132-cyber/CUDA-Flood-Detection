#include "processing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
constexpr float HUE_MIN_DEG = 170.0f;
constexpr float HUE_MAX_DEG = 260.0f;
constexpr float SATURATION_MIN = 0.12f;
constexpr float VALUE_MIN = 25.0f;
constexpr float ORIGINAL_WEIGHT = 0.55f;
constexpr float HIGHLIGHT_WEIGHT = 0.45f;

bool isCandidateWater(const cv::Vec3b& pixel) {
    // OpenCV images are stored in BGR order.
    const float b = pixel[0] / 255.0f;
    const float g = pixel[1] / 255.0f;
    const float r = pixel[2] / 255.0f;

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

void morphology3x3(const cv::Mat& source, cv::Mat& destination, bool erode) {
    destination.create(source.size(), CV_8UC1);

    const int rows = source.rows;
    const int cols = source.cols;

    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            unsigned char result = erode ? 255 : 0;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const int ny = y + dy;
                    const int nx = x + dx;

                    // For erosion, out-of-image pixels are treated as zero.
                    // For dilation, out-of-image pixels are ignored.
                    if (ny < 0 || ny >= rows || nx < 0 || nx >= cols) {
                        if (erode) {
                            result = 0;
                        }
                        continue;
                    }

                    const unsigned char value = source.at<unsigned char>(ny, nx);
                    if (erode) {
                        result = std::min(result, value);
                    } else {
                        result = std::max(result, value);
                    }
                }
            }
            destination.at<unsigned char>(y, x) = result;
        }
    }
}

void highlightMask(const cv::Mat& input, const cv::Mat& mask, cv::Mat& output) {
    output.create(input.size(), CV_8UC3);

    for (int y = 0; y < input.rows; ++y) {
        for (int x = 0; x < input.cols; ++x) {
            const cv::Vec3b original = input.at<cv::Vec3b>(y, x);

            if (mask.at<unsigned char>(y, x) != 0) {
                // Red highlight in BGR order.
                cv::Vec3b result;
                result[0] = cv::saturate_cast<unsigned char>(original[0] * ORIGINAL_WEIGHT);
                result[1] = cv::saturate_cast<unsigned char>(original[1] * ORIGINAL_WEIGHT);
                result[2] = cv::saturate_cast<unsigned char>(
                    original[2] * ORIGINAL_WEIGHT + 255.0f * HIGHLIGHT_WEIGHT
                );
                output.at<cv::Vec3b>(y, x) = result;
            } else {
                output.at<cv::Vec3b>(y, x) = original;
            }
        }
    }
}
} // namespace

void processCpu(const cv::Mat& input, cv::Mat& mask, cv::Mat& highlighted) {
    if (input.empty() || input.type() != CV_8UC3) {
        throw std::invalid_argument("CPU processing expects a non-empty CV_8UC3 BGR image.");
    }

    cv::Mat thresholdMask(input.size(), CV_8UC1);

    // Stage 1: HSV-based candidate water thresholding.
    for (int y = 0; y < input.rows; ++y) {
        for (int x = 0; x < input.cols; ++x) {
            thresholdMask.at<unsigned char>(y, x) =
                isCandidateWater(input.at<cv::Vec3b>(y, x)) ? 255 : 0;
        }
    }

    // Stage 2: Opening = erosion followed by dilation (remove small noise).
    cv::Mat eroded, opened;

    // Stage 3: Closing = dilation followed by erosion (fill small gaps).
    cv::Mat dilated, closed;

    morphology3x3(thresholdMask, eroded, true);
    morphology3x3(eroded, opened, false);
    morphology3x3(opened, dilated, false);
    morphology3x3(dilated, closed, true);

    mask = closed;
    highlightMask(input, mask, highlighted);
}
