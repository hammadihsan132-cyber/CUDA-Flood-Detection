#include "flood/system_info.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/utsname.h>
#elif defined(__linux__)
#include <sys/utsname.h>
#endif

#ifndef FLOOD_BUILD_TYPE
#define FLOOD_BUILD_TYPE "unknown"
#endif

namespace flood {

std::string cpuModelName() {
#if defined(__APPLE__)
    char buf[256];
    size_t len = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) return buf;
#elif defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) return line.substr(pos + 2);
        }
    }
#elif defined(_WIN32)
    if (const char* e = std::getenv("PROCESSOR_IDENTIFIER")) return e;
#endif
    return "unknown";
}

unsigned cpuLogicalCores() { return std::thread::hardware_concurrency(); }

std::string osDescription() {
#if defined(__APPLE__) || defined(__linux__)
    utsname u;
    if (uname(&u) == 0) return std::string(u.sysname) + " " + u.release + " " + u.machine;
#elif defined(_WIN32)
    if (const char* e = std::getenv("OS")) return std::string(e) + " (Windows)";
#endif
    return "unknown";
}

std::string compilerDescription() {
#if defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#elif defined(_MSC_VER)
    return "MSVC " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

std::string buildTypeDescription() { return FLOOD_BUILD_TYPE; }

std::string utcTimestamp() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) o += ' ';
                else o += c;
        }
    }
    return o;
}

}  // namespace flood
