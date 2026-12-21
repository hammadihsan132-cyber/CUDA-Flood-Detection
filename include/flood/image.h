// Minimal image containers used by both the CPU reference and the CUDA code.
// Deliberately free of OpenCV / CUDA types so that the CPU reference and the
// unit tests build on any C++17 compiler.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace flood {

// Owning, tightly packed, row-major image (stride == width * channels).
// Colour images are stored BGR (same channel order as the original OpenCV
// based implementation) so that results are comparable with legacy outputs.
struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> data;

    Image() = default;
    Image(int w, int h, int c) { allocate(w, h, c); }

    void allocate(int w, int h, int c) {
        if (w <= 0 || h <= 0 || c <= 0) {
            throw std::invalid_argument("Image::allocate: dimensions must be positive");
        }
        width = w;
        height = h;
        channels = c;
        data.assign(static_cast<std::size_t>(w) * h * c, 0);
    }
    bool empty() const { return data.empty(); }
    std::size_t stride() const { return static_cast<std::size_t>(width) * channels; }
    std::size_t pixelCount() const { return static_cast<std::size_t>(width) * height; }
    std::uint8_t* row(int y) { return data.data() + static_cast<std::size_t>(y) * stride(); }
    const std::uint8_t* row(int y) const { return data.data() + static_cast<std::size_t>(y) * stride(); }
};

// Non-owning view that may be NON-CONTIGUOUS: `stride` is the distance in
// bytes between the starts of consecutive rows and may exceed width*channels
// (padded rows, or a region-of-interest cut out of a larger image).
struct ImageView {
    const std::uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int channels = 0;
    std::size_t stride = 0;

    ImageView() = default;
    ImageView(const std::uint8_t* d, int w, int h, int c, std::size_t s)
        : data(d), width(w), height(h), channels(c), stride(s) {}
    // Implicit conversion from a packed Image.
    ImageView(const Image& img)  // NOLINT(google-explicit-constructor)
        : data(img.data.data()), width(img.width), height(img.height),
          channels(img.channels), stride(img.stride()) {}

    bool isContiguous() const {
        return stride == static_cast<std::size_t>(width) * channels;
    }
};

// Throws std::invalid_argument with a descriptive message if the view cannot be
// processed as a 3-channel BGR image.
inline void validateColorView(const ImageView& v, const char* who) {
    const std::string prefix = std::string(who) + ": ";
    if (v.data == nullptr) throw std::invalid_argument(prefix + "null image data (empty input)");
    if (v.width <= 0 || v.height <= 0)
        throw std::invalid_argument(prefix + "image dimensions must be positive");
    if (v.channels != 3)
        throw std::invalid_argument(prefix + "expected a 3-channel BGR image");
    if (v.stride < static_cast<std::size_t>(v.width) * 3)
        throw std::invalid_argument(prefix + "row stride smaller than width*3");
    // Kernels index pixels with 32-bit-safe arithmetic on size_t, but we cap the
    // size so that byte counts stay far from overflow and device allocations
    // are sane (a 65535x65535 image is already 12.9 GB per colour plane).
    if (static_cast<unsigned long long>(v.width) * static_cast<unsigned long long>(v.height) >
        (1ULL << 31)) {
        throw std::invalid_argument(prefix + "image has more than 2^31 pixels");
    }
}

}  // namespace flood
