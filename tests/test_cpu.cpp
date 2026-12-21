// CPU reference + utilities tests. Pure C++17: no CUDA, no GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "flood/cpu_pipeline.h"
#include "flood/image_io.h"
#include "flood/metrics.h"
#include "flood/params.h"
#include "flood/synthetic.h"
#include "testing.h"

using namespace flood;

namespace {
Image solid(int w, int h, std::uint8_t b, std::uint8_t g, std::uint8_t r) {
    Image img(w, h, 3);
    for (std::size_t i = 0; i < img.pixelCount(); ++i) {
        img.data[3 * i] = b; img.data[3 * i + 1] = g; img.data[3 * i + 2] = r;
    }
    return img;
}
Image maskFrom(int w, int h, const std::vector<std::uint8_t>& v) {
    Image m(w, h, 1);
    m.data = v;
    return m;
}
std::filesystem::path tempDir() {
    auto p = std::filesystem::temp_directory_path() / "flood_ccp_test_cpu";
    std::filesystem::create_directories(p);
    return p;
}
}  // namespace

// ---------------------------------------------------------------- pixel rule
TEST(threshold_known_colours) {
    CHECK(cpuIsCandidateWater(255, 0, 0));      // pure blue  (H=240)
    CHECK(cpuIsCandidateWater(255, 255, 0));    // cyan       (H=180)
    CHECK(!cpuIsCandidateWater(0, 0, 255));     // pure red
    CHECK(!cpuIsCandidateWater(0, 255, 0));     // pure green (H=120)
    CHECK(!cpuIsCandidateWater(0, 0, 0));       // black (V < 25)
    CHECK(!cpuIsCandidateWater(200, 200, 200)); // grey (S = 0)
    CHECK(!cpuIsCandidateWater(255, 255, 255)); // white
    CHECK(!cpuIsCandidateWater(20, 0, 0));      // dark blue: V=20 < 25
    CHECK(cpuIsCandidateWater(25, 0, 0));       // V == 25 -> included (>=)
    CHECK(!cpuIsCandidateWater(255, 0, 255));   // magenta H=300 > 260
}

// Independent double-precision HSV reference: quantifies the numeric difference
// between the single-precision rule and "exact" arithmetic over ALL 2^24 colours.
static bool referenceWaterDouble(int b8, int g8, int r8) {
    const double b = b8 / 255.0, g = g8 / 255.0, r = r8 / 255.0;
    const double mx = std::max({r, g, b}), mn = std::min({r, g, b}), d = mx - mn;
    double h = 0;
    if (d > 1e-12) {
        if (mx == r) h = 60.0 * std::fmod((g - b) / d, 6.0);
        else if (mx == g) h = 60.0 * ((b - r) / d + 2.0);
        else h = 60.0 * ((r - g) / d + 4.0);
        if (h < 0) h += 360.0;
    }
    const double s = mx <= 1e-12 ? 0.0 : d / mx;
    const double v = mx * 255.0;
    return h >= kHueMinDeg && h <= kHueMaxDeg && s >= kSaturationMin && v >= kValueMin;
}

TEST(threshold_float_vs_double_reference_all_colours) {
    long long disagreements = 0, water = 0;
    for (int b = 0; b < 256; ++b)
        for (int g = 0; g < 256; ++g)
            for (int r = 0; r < 256; ++r) {
                const bool f = cpuIsCandidateWater(b, g, r);
                const bool d = referenceWaterDouble(b, g, r);
                water += f;
                disagreements += (f != d);
            }
    std::printf("         all 16,777,216 colours: %lld classified water; float-vs-double "
                "disagreements = %lld (%.6f %%)\n",
                water, disagreements, 100.0 * disagreements / 16777216.0);
    // Colours lying exactly on a threshold may flip between float and double.
    // Measured value on the reference run: 3201 colours (0.019 %). The bound below
    // is a regression guard (0.05 %), not a claim of exactness.
    CHECK(disagreements * 2000 < 16777216LL);
}

// ---------------------------------------------------------------- morphology
TEST(erosion_border_rule_all_foreground) {
    const int w = 5, h = 4;
    std::vector<std::uint8_t> src(w * h, 255), dst;
    cpuMorphology3x3(src, dst, w, h, true);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const bool border = x == 0 || y == 0 || x == w - 1 || y == h - 1;
            CHECK_EQ(int(dst[y * w + x]), border ? 0 : 255);
        }
}
TEST(dilation_ignores_outside_pixels) {
    const int w = 5, h = 5;
    std::vector<std::uint8_t> src(w * h, 0), dst;
    src[0] = 255;  // top-left corner pixel
    cpuMorphology3x3(src, dst, w, h, false);
    int count = 0;
    for (int i = 0; i < w * h; ++i) count += dst[i] == 255;
    CHECK_EQ(count, 4);  // 2x2 block clipped at the corner
    CHECK(dst[0] == 255 && dst[1] == 255 && dst[w] == 255 && dst[w + 1] == 255);
}
TEST(opening_removes_isolated_pixel_closing_fills_hole) {
    const int w = 9, h = 9;
    // isolated foreground pixel -> removed by opening
    Image in = solid(w, h, 0, 0, 255);  // red: never water
    in.data[3 * (4 * w + 4) + 0] = 255; in.data[3 * (4 * w + 4) + 1] = 0; in.data[3 * (4 * w + 4) + 2] = 0;
    Image mask, hl;
    runCpuPipeline(in, mask, hl);
    CHECK_EQ(int(std::count(mask.data.begin(), mask.data.end(), std::uint8_t(255))), 0);
    // 7x7 water square with a 1-pixel hole in the middle -> hole is filled
    Image sq = solid(w, h, 0, 0, 255);
    for (int y = 1; y <= 7; ++y)
        for (int x = 1; x <= 7; ++x) { auto* p = &sq.data[3 * (y * w + x)]; p[0] = 255; p[1] = 0; p[2] = 0; }
    auto* hole = &sq.data[3 * (4 * w + 4)];
    hole[0] = 0; hole[1] = 0; hole[2] = 255;
    runCpuPipeline(sq, mask, hl);
    CHECK_EQ(int(mask.data[4 * w + 4]), 255);
}

// ---------------------------------------------------------------- highlight
TEST(highlight_blend_values) {
    Image in = solid(2, 1, 255, 0, 0);  // two water pixels (blue)
    Image mask, hl;
    runCpuPipeline(in, mask, hl);  // 2x1: erosion kills everything (border) -> no highlight
    CHECK_EQ(int(mask.data[0]), 0);
    CHECK(hl.data == in.data);
    // direct stage call with an explicit mask
    std::vector<std::uint8_t> m = {255, 0};
    Image out;
    cpuHighlight(in, m, out);
    // masked pixel: B=255*0.55+0.5=140.75->140, G=0->0, R=0*0.55+114.75+0.5=115.25->115
    CHECK_EQ(int(out.data[0]), 140);
    CHECK_EQ(int(out.data[1]), 0);
    CHECK_EQ(int(out.data[2]), 115);
    // unmasked pixel unchanged
    CHECK_EQ(int(out.data[3]), 255); CHECK_EQ(int(out.data[4]), 0); CHECK_EQ(int(out.data[5]), 0);
}

// ---------------------------------------------------------------- shapes
TEST(odd_and_degenerate_sizes) {
    const int sizes[][2] = {{1, 1}, {1, 9}, {9, 1}, {2, 2}, {3, 3}, {5, 7}, {17, 13}, {64, 65}, {129, 31}};
    for (auto& s : sizes) {
        Image in = makeSyntheticScene(s[0], s[1], 7);
        Image mask, hl;
        runCpuPipeline(in, mask, hl);
        CHECK_EQ(mask.width, s[0]); CHECK_EQ(mask.height, s[1]); CHECK_EQ(mask.channels, 1);
        CHECK_EQ(hl.width, s[0]); CHECK_EQ(hl.height, s[1]); CHECK_EQ(hl.channels, 3);
    }
}
TEST(all_water_image_keeps_interior_clears_border_ring) {
    const int w = 6, h = 5;
    Image in = solid(w, h, 255, 0, 0);
    Image mask, hl;
    runCpuPipeline(in, mask, hl);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const bool border = x == 0 || y == 0 || x == w - 1 || y == h - 1;
            CHECK_EQ(int(mask.data[y * w + x]), border ? 0 : 255);
        }
}
TEST(deterministic_and_thread_count_invariant) {
    Image in = makeSyntheticScene(200, 150, 99);
    Image m1, h1, m2, h2, m3, h3;
    runCpuPipeline(in, m1, h1);
    runCpuPipeline(in, m2, h2);
    CHECK(m1.data == m2.data && h1.data == h2.data);
    CpuOptions many; many.threads = 4;  // identical results even when OpenMP is available
    runCpuPipeline(in, m3, h3, many);
    CHECK(m1.data == m3.data && h1.data == h3.data);
}

// ---------------------------------------------------------------- non-contiguous
TEST(non_contiguous_roi_equals_packed_copy) {
    Image parent = makeSyntheticScene(120, 90, 5);
    const int rx = 13, ry = 7, rw = 61, rh = 43;
    ImageView roi = makeRoiView(parent, rx, ry, rw, rh);
    CHECK(!roi.isContiguous());
    Image packed(rw, rh, 3);
    for (int y = 0; y < rh; ++y)
        std::copy(roi.data + y * roi.stride, roi.data + y * roi.stride + rw * 3, packed.row(y));
    Image ma, ha, mb, hb;
    runCpuPipeline(roi, ma, ha);
    runCpuPipeline(packed, mb, hb);
    CHECK(ma.data == mb.data && ha.data == hb.data);
}

// ---------------------------------------------------------------- invalid input
TEST(invalid_views_are_rejected) {
    Image mask, hl;
    CHECK_THROWS(runCpuPipeline(ImageView(), mask, hl), std::invalid_argument);          // empty
    std::uint8_t px[12] = {};
    CHECK_THROWS(runCpuPipeline(ImageView(px, 0, 2, 3, 6), mask, hl), std::invalid_argument);
    CHECK_THROWS(runCpuPipeline(ImageView(px, 2, -1, 3, 6), mask, hl), std::invalid_argument);
    CHECK_THROWS(runCpuPipeline(ImageView(px, 2, 2, 1, 2), mask, hl), std::invalid_argument);  // 1 channel
    CHECK_THROWS(runCpuPipeline(ImageView(px, 2, 2, 3, 5), mask, hl), std::invalid_argument);  // stride < w*3
    CHECK_THROWS(runCpuPipeline(Image(), mask, hl), std::invalid_argument);
    CHECK_THROWS(Image(0, 5, 3), std::invalid_argument);
    std::vector<std::uint8_t> a(4), b;
    CHECK_THROWS(cpuMorphology3x3(a, b, 3, 3, true), std::invalid_argument);  // size mismatch
}
TEST(invalid_image_paths) {
    CHECK_THROWS(loadColorImage(""), std::runtime_error);
    CHECK_THROWS(loadColorImage("/definitely/not/here.png"), std::runtime_error);
    CHECK_THROWS(loadColorImage(tempDir().string()), std::runtime_error);  // a directory
    const auto junk = tempDir() / "junk.jpg";
    { std::ofstream f(junk, std::ios::binary); f << "this is not an image"; }
    CHECK_THROWS(loadColorImage(junk.string()), std::runtime_error);
    const auto empty = tempDir() / "empty.png";
    { std::ofstream f(empty, std::ios::binary); }
    CHECK_THROWS(loadColorImage(empty.string()), std::runtime_error);
    CHECK_THROWS(loadGrayImage("/definitely/not/here.png"), std::runtime_error);
    CHECK_THROWS(savePng((tempDir() / "x.png").string(), Image()), std::runtime_error);
}

// ---------------------------------------------------------------- io + utils
TEST(png_round_trip_preserves_pixels) {
    Image in = makeSyntheticScene(37, 29, 3);
    const auto path = (tempDir() / "roundtrip.png").string();
    savePng(path, in);
    Image back = loadColorImage(path);
    CHECK(back.width == in.width && back.height == in.height && back.data == in.data);
    Image mask(8, 8, 1);
    for (std::size_t i = 0; i < mask.data.size(); ++i) mask.data[i] = (i % 3) ? 0 : 255;
    const auto mpath = (tempDir() / "mask.png").string();
    savePng(mpath, mask);
    CHECK(loadGrayImage(mpath).data == mask.data);
}
TEST(resize_properties) {
    Image flat = solid(64, 48, 10, 200, 30);
    Image down = resizeToWidth(flat, 16), up = resizeToWidth(flat, 200);
    CHECK_EQ(down.width, 16); CHECK_EQ(down.height, 12);
    CHECK_EQ(up.width, 200); CHECK_EQ(up.height, 150);
    for (std::size_t i = 0; i < down.pixelCount(); ++i)
        CHECK(down.data[3 * i] == 10 && down.data[3 * i + 1] == 200 && down.data[3 * i + 2] == 30);
    for (std::size_t i = 0; i < up.pixelCount(); ++i)
        CHECK(up.data[3 * i] == 10 && up.data[3 * i + 1] == 200 && up.data[3 * i + 2] == 30);
    CHECK_THROWS(resizeToWidth(Image(), 10), std::invalid_argument);
    CHECK_THROWS(resizeToWidth(flat, 0), std::invalid_argument);
    CHECK_EQ(resizeToWidth(flat, 64).width, 64);
    CHECK_EQ(resizeToWidth(Image(100, 1, 3), 10).height, 1);  // height never below 1
}
TEST(synthetic_scene_is_deterministic) {
    CHECK(makeSyntheticScene(50, 40, 1).data == makeSyntheticScene(50, 40, 1).data);
    CHECK(makeSyntheticScene(50, 40, 1).data != makeSyntheticScene(50, 40, 2).data);
    CHECK_THROWS(makeSyntheticScene(0, 4), std::invalid_argument);
}

// ---------------------------------------------------------------- metrics
TEST(mask_metrics_known_values) {
    //  cand: 1 1 0 0     ref: 1 0 1 0   -> TP=1 FP=1 FN=1 TN=1
    Image a = maskFrom(4, 1, {255, 255, 0, 0}), b = maskFrom(4, 1, {255, 0, 255, 0});
    MaskComparison c = compareMasks(a, b);
    CHECK_EQ(int(c.truePositive), 1); CHECK_EQ(int(c.falsePositive), 1);
    CHECK_EQ(int(c.falseNegative), 1); CHECK_EQ(int(c.trueNegative), 1);
    CHECK_EQ(int(c.mismatches), 2);
    CHECK(std::fabs(c.mismatchPercent - 50.0) < 1e-12);
    CHECK(std::fabs(c.iou - 1.0 / 3.0) < 1e-12);
    CHECK(std::fabs(c.dice - 0.5) < 1e-12);
    CHECK(std::fabs(c.precision - 0.5) < 1e-12 && std::fabs(c.recall - 0.5) < 1e-12);
}
TEST(mask_metrics_edge_cases) {
    Image z = maskFrom(3, 1, {0, 0, 0});
    MaskComparison both_empty = compareMasks(z, z);
    CHECK(both_empty.iou == 1.0 && both_empty.mismatches == 0 && both_empty.agreementPercent == 100.0);
    CHECK_THROWS(compareMasks(z, maskFrom(2, 1, {0, 0})), std::invalid_argument);
    CHECK_THROWS(compareMasks(Image(), z), std::invalid_argument);
    CHECK_THROWS(compareMasks(Image(2, 2, 3), Image(2, 2, 3)), std::invalid_argument);
    Image i1 = solid(2, 2, 1, 2, 3), i2 = solid(2, 2, 1, 2, 9);
    CHECK_EQ(int(countDifferingBytes(i1, i2)), 4);
    CHECK_EQ(maxAbsByteDifference(i1, i2), 6);
}

int main() { return testing::runAll("test_cpu (C++17 CPU reference, no GPU)"); }
