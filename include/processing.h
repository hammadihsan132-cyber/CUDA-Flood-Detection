#pragma once

#include <opencv2/core.hpp>

struct GpuTimings {
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double total_ms = 0.0;
};

void processCpu(const cv::Mat& input, cv::Mat& mask, cv::Mat& highlighted);

GpuTimings processGpu(
    const cv::Mat& input,
    cv::Mat& mask,
    cv::Mat& highlighted,
    int repeats = 5
);
