#!/usr/bin/env bash
# Run the Phase 4 experiments on one Colab GPU session, downloading after each.
set -euo pipefail
SESSION="${1:-specdec-phase4}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/_common.sh"
cd "$HOME/specdec"

colab new -s "$SESSION" --gpu T4
colab install -s "$SESSION" -r "$HOME/specdec/bench/requirements.txt"
pack_and_upload "$SESSION"

for script in precision_check alpha_ngram adaptive_gamma; do
  colab exec -s "$SESSION" -f "$HOME/specdec/bench/${script}.py" --timeout 900
  download_results "$SESSION" > /dev/null 2>&1
done

# Decoder-only suite: 8 configs x 20 examples in short batches.
for offset in 0 2 4 6; do
  for start in 2 12; do
    c=$((22 - start))
    if ((c > 10)); then c=10; fi
    colab exec -s "$SESSION" -f "$HOME/specdec/bench/colab_driver.py" \
      --env "BENCH_ARGS=--suite=lm,--mode=full,--N=20,--config-offset=${offset},--config-count=2,--example-offset=${start},--example-count=${c}" \
      --timeout 900
    download_results "$SESSION" > /dev/null 2>&1
  done
done

colab exec -s "$SESSION" -f "$HOME/specdec/bench/results_driver.py" --timeout 300
download_results "$SESSION" > /dev/null 2>&1
colab log -s "$SESSION" -o "$HOME/specdec/results/logs/${SESSION}.md"
colab stop -s "$SESSION"
colab sessions
