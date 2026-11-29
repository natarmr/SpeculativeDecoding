#!/usr/bin/env bash
# Run one chunk of configs over the full 50 examples in short sub-batches.
# Usage: ./scripts/run_chunk.sh CONFIG_OFFSET [CONFIG_COUNT]
set -euo pipefail
OFFSET="${1:?config offset required}"
COUNT="${2:-2}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/_common.sh"
SESSION="${SESSION:-specdec-bench}"
cd "$HOME/specdec"
for start in 2 17 32 47; do
  c=$((52 - start))
  if ((c > 15)); then c=15; fi
  colab exec -s "$SESSION" -f "$HOME/specdec/bench/colab_driver.py" \
    --env "BENCH_ARGS=--mode=full,--N=50,--config-offset=${OFFSET},--config-count=${COUNT},--example-offset=${start},--example-count=${c}" \
    --timeout 900 > /tmp/specdec_chunk.log 2>&1 || {
      tail -25 /tmp/specdec_chunk.log
      exit 1
    }
  echo "configs ${OFFSET}..$((OFFSET + COUNT - 1)) batch start=${start} done"
  download_results "$SESSION" > /dev/null 2>&1
done
