// Image file I/O (stb_image / stb_image_write, public domain) and the few image
// utilities needed for data preparation. Everything here is OUTSIDE the timed
// regions of the benchmarks.
#pragma once

#include <string>

#include "flood/image.h"

namespace flood {

// Loads JPEG/PNG/BMP/... as 3-channel BGR. Throws std::runtime_error with a
// descriptive message if the path is empty, missing, a directory or not a
// decodable image.
Image loadColorImage(const std::string& path);

// Loads as single channel (used for ground-truth label masks, e.g. FloodNet *_lab.png).
Image loadGrayImage(const std::string& path);

// Writes PNG (BGR input is converted to RGB). Throws std::runtime_error on failure.
void savePng(const std::string& path, const Image& image);

// Resizes to `targetWidth` keeping the aspect ratio (height rounded, >= 1).
// Downscale: area average (box filter). Upscale: bilinear. Deterministic.
Image resizeToWidth(const Image& src, int targetWidth);

// Resizes to exactly (w, h).
Image resizeTo(const Image& src, int w, int h);

// Copy of a sub-rectangle (used to build a non-contiguous ImageView in tests: the
// returned view of the *parent* has stride > width*3).
// Returns a view into `parent` - the caller keeps `parent` alive.
ImageView makeRoiView(const Image& parent, int x, int y, int w, int h);

// Side-by-side montage of equal-height images (BGR, 3 channels). Masks (1 channel)
// are expanded to grey. Used by the demo for comparison.png.
Image hconcat(const Image& a, const Image& b, const Image& c);

}  // namespace flood
