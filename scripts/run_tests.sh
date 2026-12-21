#!/usr/bin/env bash
# Run the whole test-suite and keep the log as evidence.  Usage: scripts/run_tests.sh [preset]
set -uo pipefail
cd "$(dirname "$0")/.."
PRESET="${1:-linux-cuda}"
mkdir -p results/test_logs
LOG="results/test_logs/ctest_${PRESET}_$(date +%Y%m%d_%H%M%S).txt"
{ echo "# $(date -u +%FT%TZ)  preset=$PRESET  host=$(uname -srm)"; nvidia-smi -L 2>/dev/null || echo "nvidia-smi: not available"; } | tee "$LOG"
ctest --preset "$PRESET" --output-on-failure -V 2>&1 | tee -a "$LOG"
RC="${PIPESTATUS[0]}"
# keep the evidence log free of machine-specific absolute paths
sed -i.bak "s#$PWD#<project>#g" "$LOG" && rm -f "$LOG.bak"
exit "$RC"
