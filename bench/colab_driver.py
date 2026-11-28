"""Benchmark entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

from bench.benchmark import main  # noqa: E402

# `--env` values with spaces are split by the CLI, so use commas and `=`.
raw = os.environ.get("BENCH_ARGS", "--mode=pilot")
main(raw.replace(",", " ").split())

