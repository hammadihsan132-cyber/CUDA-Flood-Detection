#include "flood/metrics.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace flood {

namespace {
double ratioOrOne(std::uint64_t num, std::uint64_t den) {
    return den == 0 ? 1.0 : static_cast<double>(num) / static_cast<double>(den);
}
}  // namespace

MaskComparison compareMasks(const Image& candidate, const Image& reference) {
    if (candidate.empty() || reference.empty())
        throw std::invalid_argument("compareMasks: empty mask");
    if (candidate.channels != 1 || reference.channels != 1)
        throw std::invalid_argument("compareMasks: masks must be 1-channel");
    if (candidate.width != reference.width || candidate.height != reference.height)
        throw std::invalid_argument("compareMasks: mask sizes differ");

    MaskComparison r;
    r.total = candidate.pixelCount();
    for (std::size_t i = 0; i < candidate.data.size(); ++i) {
        const bool c = candidate.data[i] != 0;
        const bool g = reference.data[i] != 0;
        if (c && g) ++r.truePositive;
        else if (c && !g) ++r.falsePositive;
        else if (!c && g) ++r.falseNegative;
        else ++r.trueNegative;
    }
    r.mismatches = r.falsePositive + r.falseNegative;
    r.mismatchPercent = 100.0 * static_cast<double>(r.mismatches) / static_cast<double>(r.total);
    r.agreementPercent = 100.0 - r.mismatchPercent;
    r.iou = ratioOrOne(r.truePositive, r.truePositive + r.falsePositive + r.falseNegative);
    r.dice = ratioOrOne(2 * r.truePositive, 2 * r.truePositive + r.falsePositive + r.falseNegative);
    r.precision = ratioOrOne(r.truePositive, r.truePositive + r.falsePositive);
    r.recall = ratioOrOne(r.truePositive, r.truePositive + r.falseNegative);
    return r;
}

std::uint64_t countDifferingBytes(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels)
        throw std::invalid_argument("countDifferingBytes: image shapes differ");
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < a.data.size(); ++i) n += a.data[i] != b.data[i];
    return n;
}

int maxAbsByteDifference(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height || a.channels != b.channels)
        throw std::invalid_argument("maxAbsByteDifference: image shapes differ");
    int m = 0;
    for (std::size_t i = 0; i < a.data.size(); ++i)
        m = std::max(m, std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i])));
    return m;
}

}  // namespace flood
