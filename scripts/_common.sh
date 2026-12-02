#!/usr/bin/env bash
# Shared Colab helpers. Source this file, do not run directly.

pack_and_upload() {
  local session="$1"
  tar -czf /tmp/specdec_repo.tar.gz \
    --exclude='.git' \
    --exclude='results/logs/*' \
    --exclude='results/raw/*' \
    --exclude='results/plots/*' \
    -C "$HOME" specdec
  colab upload -s "$session" /tmp/specdec_repo.tar.gz /content/specdec_repo.tar.gz
  colab upload -s "$session" "$HOME/specdec/scripts/unpack_driver.py" /content/unpack_driver.py
  colab exec -s "$session" -f "$HOME/specdec/scripts/unpack_driver.py" --timeout 120
}

download_results() {
  local session="$1"
  mkdir -p "$HOME/specdec/results/raw" "$HOME/specdec/results/logs" "$HOME/specdec/results/plots"
  for f in pilot.json run_summary.json pilot_lm.json run_summary_lm.json precision.json alpha_ngram.json adaptive_gamma.json table2.csv table4.csv table2_lm.csv summary.md; do
    colab download -s "$session" "/content/specdec/results/$f" "$HOME/specdec/results/$f" 2>/dev/null || true
  done
  for task in ende cnn_dm; do
    for d in t5-small t5-base; do
      for t in 0 1; do
        for g in 1 3 5 7; do
          local name="${task}_${d}_t${t}_g${g}.jsonl"
          colab download -s "$session" "/content/specdec/results/raw/$name" \
            "$HOME/specdec/results/raw/$name" 2>/dev/null || true
        done
      done
    done
  done
  for g in 1 3 5 7; do
    for t in 0 1; do
      local lmname="lm_distilgpt2_t${t}_g${g}.jsonl"
      colab download -s "$session" "/content/specdec/results/raw/$lmname" \
        "$HOME/specdec/results/raw/$lmname" 2>/dev/null || true
    done
  done
  for name in alpha_vs_gamma.png speedup_vs_gamma.png; do
    colab download -s "$session" "/content/specdec/results/plots/$name" \
      "$HOME/specdec/results/plots/$name" 2>/dev/null || true
  done
}
