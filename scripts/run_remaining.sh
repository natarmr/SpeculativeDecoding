#!/usr/bin/env bash
# Fill a config's 50 examples (2..51) with short exec batches, skipping existing IDs.
set -euo pipefail
OFFSET="${1:?config offset}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/_common.sh"
SESSION="${SESSION:-specdec-bench}"
cd "$HOME/specdec"
for start in 2 17 32 47; do
  c=$((52 - start))
  if ((c > 15)); then c=15; fi
  colab exec -s "$SESSION" -f "$HOME/specdec/bench/colab_driver.py" \
    --env "BENCH_ARGS=--mode=full,--N=50,--config-offset=${OFFSET},--config-count=1,--example-offset=${start},--example-count=${c}" \
    --timeout 900 > /tmp/specdec_one.log 2>&1 || { tail -20 /tmp/specdec_one.log; exit 1; }
  echo "config ${OFFSET} batch start=${start} done"
  download_results "$SESSION" > /dev/null 2>&1
done
