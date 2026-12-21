#include "flood/synthetic.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flood {

namespace {
// Small, portable PRNG (xorshift32): identical sequence on every platform.
struct Rng {
    std::uint32_t s;
    explicit Rng(std::uint32_t seed) : s(seed ? seed : 1u) {}
    std::uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    int noise(int amp) { return static_cast<int>(next() % (2 * amp + 1)) - amp; }
};
std::uint8_t clamp8(int v) { return static_cast<std::uint8_t>(std::min(255, std::max(0, v))); }
}  // namespace

Image makeSyntheticScene(int width, int height, std::uint32_t seed) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("makeSyntheticScene: bad size");
    Image img(width, height, 3);
    Rng rng(seed);
    const double fw = width, fh = height;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double u = x / fw, v = y / fh;
            // Meandering "flood" band + a pond (blue-ish water, muddy edges).
            const double river = std::fabs(v - (0.5 + 0.18 * std::sin(u * 9.0)));
            const double pond = std::hypot(u - 0.2, v - 0.75);
            int b, g, r;
            if (river < 0.06 || pond < 0.10) {          // water: blue/cyan
                b = 170 + rng.noise(18); g = 130 + rng.noise(18); r = 60 + rng.noise(18);
            } else if (river < 0.075 || pond < 0.115) {  // muddy shoreline (brown)
                b = 70 + rng.noise(12); g = 100 + rng.noise(12); r = 130 + rng.noise(12);
            } else if (((x / std::max(1, width / 16)) + (y / std::max(1, height / 12))) % 5 == 0) {
                b = 190 + rng.noise(10); g = 190 + rng.noise(10); r = 195 + rng.noise(10);  // roofs
            } else if (u > 0.55 && v < 0.35) {             // a blue roof (water false positive)
                b = 200 + rng.noise(10); g = 120 + rng.noise(10); r = 40 + rng.noise(10);
            } else {                                       // vegetation
                b = 50 + rng.noise(15); g = 120 + rng.noise(25); r = 60 + rng.noise(15);
            }
            // salt noise so that opening/closing have isolated pixels to remove/fill
            if ((rng.next() & 1023u) == 0) { b = 200; g = 120; r = 40; }
            const std::size_t i = (static_cast<std::size_t>(y) * width + x) * 3;
            img.data[i + 0] = clamp8(b);
            img.data[i + 1] = clamp8(g);
            img.data[i + 2] = clamp8(r);
        }
    }
    return img;
}

Image makeColorLattice(int step) {
    if (step < 1 || step > 128) throw std::invalid_argument("makeColorLattice: step must be in [1,128]");
    const int levels = (255 / step) + 1;           // 0, step, 2*step, ... <= 255
    const long long total = 1LL * levels * levels * levels;
    // Lay the colours out row-major in an image `levels*levels` wide, `levels` tall.
    const int w = levels * levels, h = levels;
    Image img(w, h, 3);
    long long idx = 0;
    for (int bi = 0; bi < levels; ++bi)
        for (int gi = 0; gi < levels; ++gi)
            for (int ri = 0; ri < levels; ++ri, ++idx) {
                img.data[3 * idx + 0] = static_cast<std::uint8_t>(bi * step);
                img.data[3 * idx + 1] = static_cast<std::uint8_t>(gi * step);
                img.data[3 * idx + 2] = static_cast<std::uint8_t>(ri * step);
            }
    (void)total;
    return img;
}

}  // namespace flood
