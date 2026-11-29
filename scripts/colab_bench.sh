#!/usr/bin/env bash
# One command (from WSL) for the full Colab benchmark.
# Usage: N=50 CHUNK=2 BATCH=15 GPU=T4 ./scripts/colab_bench.sh [session-name]
# Small exec batches keep each `colab exec` below the free-tier websocket timeout.
set -euo pipefail
N="${N:-50}"
CHUNK="${CHUNK:-2}"
BATCH="${BATCH:-15}"
NCONFIGS="${NCONFIGS:-32}"
SESSION="${1:-specdec-bench}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/_common.sh"
cd "$HOME/specdec"

colab new -s "$SESSION" --gpu "${GPU:-T4}"
colab install -s "$SESSION" -r "$HOME/specdec/bench/requirements.txt"
pack_and_upload "$SESSION"

# Pilot: 3 examples per configuration, timed.
colab exec -s "$SESSION" -f "$HOME/specdec/bench/colab_driver.py" \
  --env BENCH_ARGS=--mode=pilot --timeout 1800
download_results "$SESSION"

# Full runs in small resumable chunks.
for ((offset = 0; offset < NCONFIGS; offset += CHUNK)); do
  for ((start = 2; start < N + 2; start += BATCH)); do
    count=$((N + 2 - start))
    if ((count > BATCH)); then count=$((BATCH)); fi
    colab exec -s "$SESSION" -f "$HOME/specdec/bench/colab_driver.py" \
      --env "BENCH_ARGS=--mode=full,--N=${N},--config-offset=${offset},--config-count=${CHUNK},--example-offset=${start},--example-count=${count}" \
      --timeout 900
    download_results "$SESSION"
  done
done

colab exec -s "$SESSION" -f "$HOME/specdec/bench/results_driver.py" --timeout 300
download_results "$SESSION"
mkdir -p "$HOME/specdec/results/logs"
colab log -s "$SESSION" -o "$HOME/specdec/results/logs/${SESSION}.md"
colab stop -s "$SESSION"
colab sessions
