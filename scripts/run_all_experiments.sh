#!/usr/bin/env bash
# One command that produces ALL measured evidence on a CUDA machine:
#   tests -> benchmark sweep -> demo runs -> charts -> verification -> report + slides
# Usage: scripts/run_all_experiments.sh [preset] [--quick]
# Close other GPU/CPU-heavy programs first; on a laptop use "plugged in / high performance".
set -euo pipefail
cd "$(dirname "$0")/.."
PRESET="${1:-linux-cuda}"; QUICK="${2:-}"
BIN="build/$PRESET"
[ -x "$BIN/flood_benchmark" ] || { echo "Build first: scripts/build.sh $PRESET"; exit 1; }
mkdir -p results results/test_logs results/profiling

echo "== 1/6 tests";            scripts/run_tests.sh "$PRESET" || { echo "TESTS FAILED - not benchmarking"; exit 1; }
echo "== 2/6 hardware info";    { nvidia-smi -q > results/profiling/nvidia_smi_full.txt 2>&1 || true; nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv > results/gpu_info.csv 2>&1 || true; }
echo "== 3/6 benchmark sweep"
"$BIN/flood_benchmark" --pinned off,on ${QUICK:+--quick} --out results/benchmark_results.csv --sysinfo results/system_info.json 2>&1 | tee results/benchmark_log.txt
echo "== 4/6 demo runs on the bundled sample images"
for img in dataset/samples/*.png; do
  n=$(basename "${img%.*}")
  "$BIN/flood_highlight" "$img" --out "results/demo_runs/$n" --repeats 10 --cpu-threads 1 2>&1 | tee "results/demo_runs_$n.log"
done
echo "== 5/6 charts + verification"
python3 tools/make_figures.py && python3 tools/verify_results.py
echo "== 6/6 report + slides"
python3 tools/build_report.py && python3 tools/build_presentation.py
echo "Done. Take screenshots of the demo (docs/demo/DEMO_GUIDE.md) and re-run tools/build_report.py to embed them."
