"""Benchmark entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

# The kernel persists across `colab exec` calls; drop cached project modules
# so an updated upload is always used.
for _key in list(sys.modules):
    if _key == "bench" or _key.startswith("bench.") or _key == "specdec" or _key.startswith("specdec."):
        del sys.modules[_key]

from bench.benchmark import main  # noqa: E402

# `--env` values with spaces are split by the CLI, so use commas and `=`.
raw = os.environ.get("BENCH_ARGS", "--mode=pilot")
main(raw.replace(",", " ").split())

