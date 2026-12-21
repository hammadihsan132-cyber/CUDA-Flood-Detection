#include "flood/image_io.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "stb_image.h"
#include "stb_image_write.h"

namespace flood {

namespace fs = std::filesystem;

namespace {
void requireReadableFile(const std::string& path) {
    if (path.empty()) throw std::runtime_error("image path is empty");
    std::error_code ec;
    if (!fs::exists(path, ec)) throw std::runtime_error("image file does not exist: " + path);
    if (fs::is_directory(path, ec)) throw std::runtime_error("image path is a directory: " + path);
}
}  // namespace

Image loadColorImage(const std::string& path) {
    requireReadableFile(path);
    int w = 0, h = 0, n = 0;
    unsigned char* px = stbi_load(path.c_str(), &w, &h, &n, 3);  // force RGB
    if (!px) throw std::runtime_error("could not decode image '" + path + "': " + stbi_failure_reason());
    Image img(w, h, 3);
    // RGB -> BGR
    for (std::size_t i = 0, n3 = static_cast<std::size_t>(w) * h; i < n3; ++i) {
        img.data[3 * i + 0] = px[3 * i + 2];
        img.data[3 * i + 1] = px[3 * i + 1];
        img.data[3 * i + 2] = px[3 * i + 0];
    }
    stbi_image_free(px);
    return img;
}

Image loadGrayImage(const std::string& path) {
    requireReadableFile(path);
    int w = 0, h = 0, n = 0;
    unsigned char* px = stbi_load(path.c_str(), &w, &h, &n, 1);
    if (!px) throw std::runtime_error("could not decode image '" + path + "': " + stbi_failure_reason());
    Image img(w, h, 1);
    std::copy(px, px + img.data.size(), img.data.begin());
    stbi_image_free(px);
    return img;
}

void savePng(const std::string& path, const Image& image) {
    if (image.empty()) throw std::runtime_error("refusing to write an empty image: " + path);
    std::error_code ec;
    const fs::path parent = fs::path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    int ok = 0;
    if (image.channels == 3) {
        std::vector<unsigned char> rgb(image.data.size());
        for (std::size_t i = 0, n = image.pixelCount(); i < n; ++i) {
            rgb[3 * i + 0] = image.data[3 * i + 2];
            rgb[3 * i + 1] = image.data[3 * i + 1];
            rgb[3 * i + 2] = image.data[3 * i + 0];
        }
        ok = stbi_write_png(path.c_str(), image.width, image.height, 3, rgb.data(),
                            static_cast<int>(image.stride()));
    } else if (image.channels == 1) {
        ok = stbi_write_png(path.c_str(), image.width, image.height, 1, image.data.data(),
                            static_cast<int>(image.stride()));
    } else {
        throw std::runtime_error("savePng: unsupported channel count");
    }
    if (!ok) throw std::runtime_error("failed to write PNG: " + path);
}

Image resizeTo(const Image& src, int w, int h) {
    if (src.empty()) throw std::invalid_argument("resizeTo: empty image");
    if (w <= 0 || h <= 0) throw std::invalid_argument("resizeTo: target size must be positive");
    Image dst(w, h, src.channels);
    const int c = src.channels;
    const double sx = static_cast<double>(src.width) / w;
    const double sy = static_cast<double>(src.height) / h;
    const bool down = sx > 1.0 || sy > 1.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int ch = 0; ch < c; ++ch) {
                double v;
                if (down) {  // box filter over the source footprint of this pixel
                    const double x0 = x * sx, x1 = (x + 1) * sx, y0 = y * sy, y1 = (y + 1) * sy;
                    const int ix0 = static_cast<int>(std::floor(x0));
                    const int ix1 = std::min(src.width, static_cast<int>(std::ceil(x1)));
                    const int iy0 = static_cast<int>(std::floor(y0));
                    const int iy1 = std::min(src.height, static_cast<int>(std::ceil(y1)));
                    double acc = 0, wsum = 0;
                    for (int yy = iy0; yy < iy1; ++yy) {
                        const double wy = std::min<double>(yy + 1, y1) - std::max<double>(yy, y0);
                        for (int xx = ix0; xx < ix1; ++xx) {
                            const double wx = std::min<double>(xx + 1, x1) - std::max<double>(xx, x0);
                            const double wgt = wx * wy;
                            acc += wgt * src.data[(static_cast<std::size_t>(yy) * src.width + xx) * c + ch];
                            wsum += wgt;
                        }
                    }
                    v = wsum > 0 ? acc / wsum : 0.0;
                } else {  // bilinear
                    const double fx = std::max(0.0, (x + 0.5) * sx - 0.5);
                    const double fy = std::max(0.0, (y + 0.5) * sy - 0.5);
                    const int x0 = std::min(src.width - 1, static_cast<int>(fx));
                    const int y0 = std::min(src.height - 1, static_cast<int>(fy));
                    const int x1 = std::min(src.width - 1, x0 + 1);
                    const int y1 = std::min(src.height - 1, y0 + 1);
                    const double ax = fx - x0, ay = fy - y0;
                    auto at = [&](int xx, int yy) {
                        return static_cast<double>(
                            src.data[(static_cast<std::size_t>(yy) * src.width + xx) * c + ch]);
                    };
                    v = (1 - ay) * ((1 - ax) * at(x0, y0) + ax * at(x1, y0)) +
                        ay * ((1 - ax) * at(x0, y1) + ax * at(x1, y1));
                }
                dst.data[(static_cast<std::size_t>(y) * w + x) * c + ch] =
                    static_cast<std::uint8_t>(std::min(255.0, std::max(0.0, v + 0.5)));
            }
        }
    }
    return dst;
}

Image resizeToWidth(const Image& src, int targetWidth) {
    if (src.empty()) throw std::invalid_argument("resizeToWidth: empty image");
    if (targetWidth <= 0) throw std::invalid_argument("resizeToWidth: width must be positive");
    if (targetWidth == src.width) return src;
    const int h = std::max(1, static_cast<int>(static_cast<double>(src.height) * targetWidth / src.width));
    return resizeTo(src, targetWidth, h);
}

ImageView makeRoiView(const Image& parent, int x, int y, int w, int h) {
    if (parent.empty() || x < 0 || y < 0 || w <= 0 || h <= 0 || x + w > parent.width ||
        y + h > parent.height)
        throw std::invalid_argument("makeRoiView: ROI outside parent image");
    const int c = parent.channels;
    return ImageView(parent.data.data() + static_cast<std::size_t>(y) * parent.stride() +
                         static_cast<std::size_t>(x) * c,
                     w, h, c, parent.stride());
}

Image hconcat(const Image& a, const Image& b, const Image& c) {
    const Image* in[3] = {&a, &b, &c};
    const int h = a.height;
    int totalW = 0;
    for (auto* p : in) {
        if (p->empty() || p->height != h) throw std::invalid_argument("hconcat: heights differ");
        totalW += p->width;
    }
    Image out(totalW, h, 3);
    int xoff = 0;
    for (auto* p : in) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < p->width; ++x)
                for (int ch = 0; ch < 3; ++ch) {
                    const std::uint8_t v = p->channels == 3
                                               ? p->data[(static_cast<std::size_t>(y) * p->width + x) * 3 + ch]
                                               : p->data[static_cast<std::size_t>(y) * p->width + x];
                    out.data[(static_cast<std::size_t>(y) * totalW + xoff + x) * 3 + ch] = v;
                }
        xoff += p->width;
    }
    return out;
}

}  // namespace flood
