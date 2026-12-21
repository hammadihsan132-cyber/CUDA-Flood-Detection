#!/usr/bin/env bash
# Parses src/gpu_pipeline.cu with clang's CUDA front end (host side and device side, sm_86) using a tiny stub of
# the CUDA runtime header. This catches syntax / type / <<<>>> launch errors on machines without the CUDA Toolkit.
# It is NOT a substitute for compiling with nvcc.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$HERE/../.."
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/cuda/nvvm/libdevice"; echo "CUDA Version 12.6.0" > "$TMP/cuda/version.txt"; touch "$TMP/cuda/nvvm/libdevice/libdevice.10.bc"
mkdir -p "$TMP/inc"; cp "$HERE/cuda_runtime_stub.h" "$TMP/inc/cuda_runtime.h"
COMMON=(-x cuda --cuda-path="$TMP/cuda" -nocudainc -nocudalib -fsyntax-only -std=c++17 -Wall -Wextra -include "$TMP/inc/cuda_runtime.h" -I"$TMP/inc" -I"$ROOT/include")
echo "host side";   clang++ "${COMMON[@]}" --cuda-host-only "$ROOT/src/gpu_pipeline.cu"
echo "device side"; clang++ "${COMMON[@]}" --cuda-device-only --cuda-gpu-arch=sm_86 "$ROOT/src/gpu_pipeline.cu"
echo "OK: no diagnostics"
