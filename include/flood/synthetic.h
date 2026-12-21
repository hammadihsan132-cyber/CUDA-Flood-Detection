// Deterministic procedural "aerial scene" generator used when no dataset image
// is supplied (tests, CI, resolution sweeps). NOT a substitute for real imagery:
// it only provides reproducible input of arbitrary size with water-like blue
// regions, vegetation, roofs and noise, so that every branch of the pipeline
// is exercised.
#pragma once

#include <cstdint>

#include "flood/image.h"

namespace flood {

Image makeSyntheticScene(int width, int height, std::uint32_t seed = 12345);

// Image containing EVERY 24-bit BGR colour exactly once when width*height == 2^24
// (4096 x 4096), or every `step`-th level per channel for step > 1
// (levels = ceil(256/step); width = levels^2 ... see implementation).
Image makeColorLattice(int step);

}  // namespace flood
