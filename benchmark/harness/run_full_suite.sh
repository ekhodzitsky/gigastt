#!/bin/bash
# Run the full cross-ASR benchmark across all committed 1000-sample datasets.
# This is intentionally sequential: engines must not compete for CPU.
set -euo pipefail

BENCHMARK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
HARNESS="$BENCHMARK_DIR/harness/benchmark.py"
PYTHON="$BENCHMARK_DIR/.venv/bin/python"

DATASETS=(golos_crowd_1k golos_farfield openstt_calls openstt_youtube)
RUNNERS=(gigastt whisper_cpp faster_whisper vosk)
RESULTS_DIR="${BENCHMARK_RESULTS_DIR:-$(pwd)/results_local}"
LOG_DIR="${BENCHMARK_LOG_DIR:-$RESULTS_DIR/logs}"

mkdir -p "$RESULTS_DIR" "$LOG_DIR"

for dataset in "${DATASETS[@]}"; do
  for runner in "${RUNNERS[@]}"; do
    out="$RESULTS_DIR/${dataset}_${runner}.json"
    log="$LOG_DIR/${dataset}_${runner}.log"
    echo "[$(date -Iseconds)] Starting $dataset / $runner"
    "$PYTHON" "$HARNESS" \
      --dataset "$dataset" \
      --runners "$runner" \
      --max-samples 0 \
      --output "$out" \
      > "$log" 2>&1
    echo "[$(date -Iseconds)] Finished $dataset / $runner -> $out"
  done
done

echo "[$(date -Iseconds)] All runs complete. Results in $RESULTS_DIR"
