// Mask comparison metrics.
//
// IMPORTANT distinction used throughout the project and the report:
//   * CPU-vs-GPU agreement  -> compareMasks(cpuMask, gpuMask): measures whether the
//     parallel implementation reproduces the reference. It says NOTHING about
//     whether the highlighted pixels are really flood water.
//   * Detection accuracy     -> compareMasks(prediction, groundTruth): measures
//     how well the colour-rule matches annotated water pixels (IoU, precision ...).
#pragma once

#include <cstdint>

#include "flood/image.h"

namespace flood {

struct MaskComparison {
    std::uint64_t total = 0;
    std::uint64_t truePositive = 0;   // both foreground
    std::uint64_t falsePositive = 0;  // candidate foreground, reference background
    std::uint64_t falseNegative = 0;  // candidate background, reference foreground
    std::uint64_t trueNegative = 0;   // both background
    std::uint64_t mismatches = 0;     // falsePositive + falseNegative

    double mismatchPercent = 0;
    double agreementPercent = 100;  // pixel accuracy
    double iou = 0;                 // TP / (TP+FP+FN); 1 if both masks are empty
    double dice = 0;                // 2TP / (2TP+FP+FN); 1 if both masks are empty
    double precision = 0;           // TP / (TP+FP); 1 if nothing predicted & nothing to find
    double recall = 0;              // TP / (TP+FN)
};

// A pixel is foreground when its value is != 0. `candidate` and `reference`
// must be 1-channel images of identical size, otherwise std::invalid_argument.
MaskComparison compareMasks(const Image& candidate, const Image& reference);

// Number of bytes that differ between two same-sized images (any channel count).
std::uint64_t countDifferingBytes(const Image& a, const Image& b);

// Largest absolute per-byte difference between two same-sized images.
int maxAbsByteDifference(const Image& a, const Image& b);

}  // namespace flood
