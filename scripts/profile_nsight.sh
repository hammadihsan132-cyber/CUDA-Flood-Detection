#!/usr/bin/env bash
# Profile one run with Nsight Systems (timeline) and Nsight Compute (per-kernel counters).
# Usage: scripts/profile_nsight.sh [preset] [image]   - skips (with a message) tools that are not installed.
set -uo pipefail
cd "$(dirname "$0")/.."
PRESET="${1:-linux-cuda}"; IMG="${2:-dataset/samples/synthetic_1600x1200.png}"
EXE="build/$PRESET/flood_highlight"; mkdir -p results/profiling
ARGS=("$IMG" --repeats 3 --warmup 1 --out results/profiling/run)
if command -v nsys >/dev/null; then
  nsys profile --stats=true --force-overwrite=true -o results/profiling/flood_nsys "$EXE" "${ARGS[@]}" > results/profiling/nsys_stats.txt 2>&1
  echo "Nsight Systems report: results/profiling/flood_nsys.nsys-rep  (stats: nsys_stats.txt)"
else echo "nsys (Nsight Systems) not installed - skipped"; fi
if command -v ncu >/dev/null; then
  for MORPH in global shared; do
    ncu --set full --launch-count 8 -o "results/profiling/flood_ncu_$MORPH" "$EXE" "$IMG" --repeats 1 --warmup 0 --morph $MORPH --out results/profiling/run_$MORPH > "results/profiling/ncu_$MORPH.txt" 2>&1
    ncu --import "results/profiling/flood_ncu_$MORPH.ncu-rep" --page details --csv > "results/profiling/ncu_details_$MORPH.csv" 2>/dev/null
  done
  echo "Nsight Compute reports in results/profiling/ (open the .ncu-rep files in ncu-ui)"
else echo "ncu (Nsight Compute) not installed - skipped"; fi
