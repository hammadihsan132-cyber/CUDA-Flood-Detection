// Tiny helpers shared by the command-line tools.
#pragma once

#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flood {

inline std::vector<std::string> splitList(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep))
        if (!item.empty()) out.push_back(item);
    return out;
}

inline int parseInt(const std::string& s, const char* what) {
    try {
        std::size_t pos = 0;
        const int v = std::stoi(s, &pos);
        if (pos != s.size()) throw std::invalid_argument("trailing characters");
        return v;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string("invalid integer for ") + what + ": '" + s + "'");
    }
}

// "16x16" -> (16,16)
inline void parseBlock(const std::string& s, int& bx, int& by) {
    const auto pos = s.find_first_of("xX");
    if (pos == std::string::npos || pos == 0 || pos + 1 >= s.size())
        throw std::invalid_argument("block must look like 16x16, got '" + s + "'");
    bx = parseInt(s.substr(0, pos), "block width");
    by = parseInt(s.substr(pos + 1), "block height");
}

}  // namespace flood
