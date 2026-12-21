// Small statistics helpers for benchmark timing samples.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace flood {

struct Summary {
    double median = 0, mean = 0, min = 0, max = 0, stddev = 0, p95 = 0;
    std::size_t n = 0;
};

// Linear-interpolated percentile of a sorted sample, q in [0,1].
inline double percentileSorted(const std::vector<double>& s, double q) {
    if (s.empty()) throw std::invalid_argument("percentile of empty sample");
    const double pos = q * (s.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(s.size() - 1, lo + 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

inline Summary summarize(std::vector<double> v) {
    if (v.empty()) throw std::invalid_argument("summarize: empty sample");
    std::sort(v.begin(), v.end());
    Summary r;
    r.n = v.size();
    r.min = v.front();
    r.max = v.back();
    r.median = percentileSorted(v, 0.5);
    r.p95 = percentileSorted(v, 0.95);
    double sum = 0;
    for (double x : v) sum += x;
    r.mean = sum / v.size();
    double acc = 0;
    for (double x : v) acc += (x - r.mean) * (x - r.mean);
    r.stddev = v.size() > 1 ? std::sqrt(acc / (v.size() - 1)) : 0.0;
    return r;
}

}  // namespace flood
