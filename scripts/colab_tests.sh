#!/usr/bin/env bash
# One command (from WSL) to run all Phase 2 tests on a real Colab VM.
# Usage: ./scripts/colab_tests.sh [session-name]   (GPU=${GPU:-T4})
set -euo pipefail
SESSION="${1:-specdec-tests}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/_common.sh"
cd "$HOME/specdec"

colab new -s "$SESSION" --gpu "${GPU:-T4}"
colab install -s "$SESSION" -r "$HOME/specdec/bench/requirements.txt"
pack_and_upload "$SESSION"
colab exec -s "$SESSION" -f "$HOME/specdec/tests/colab_driver.py" \
  --env PYTEST_ARGS="-q tests" --timeout 1200
mkdir -p "$HOME/specdec/results/logs"
colab log -s "$SESSION" -o "$HOME/specdec/results/logs/${SESSION}.md"
colab stop -s "$SESSION"
colab sessions
