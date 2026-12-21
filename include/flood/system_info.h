// Best-effort description of the machine, recorded next to every benchmark so
// that experiments are reproducible. Values that cannot be determined are
// reported as "unknown" - never guessed.
#pragma once

#include <string>

namespace flood {

std::string cpuModelName();
unsigned cpuLogicalCores();
std::string osDescription();
std::string compilerDescription();
std::string buildTypeDescription();
// Current time, ISO-8601 UTC.
std::string utcTimestamp();
// Minimal JSON string escaping.
std::string jsonEscape(const std::string& s);

}  // namespace flood
