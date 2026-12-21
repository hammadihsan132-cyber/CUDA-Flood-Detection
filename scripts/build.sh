#!/usr/bin/env bash
# Configure + build. Usage: scripts/build.sh [preset]   (default: linux-cuda)
# Presets: linux-cuda | linux-cuda-native | cpu-only   (see CMakePresets.json)
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET="${1:-linux-cuda}"
cmake --preset "$PRESET"
cmake --build --preset "$PRESET" -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu)"
echo "Built in build/$PRESET"
