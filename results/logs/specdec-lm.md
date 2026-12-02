# Colab Session: specdec-lm

## Session Created: 2026-12-02 12:49:41
- Endpoint: `gpu-t4-s-usw1b1-3qizgqovyjz74`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 12:50:16)
```python
"""Unpack the uploaded repo on the Colab VM (executed with `colab exec -f`)."""
import os
import tarfile

archive = "/content/specdec_repo.tar.gz"
target = "/content"
os.makedirs("/content/specdec", exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    tf.extractall(target, filter="data")
print("UNPACK_OK", sorted(os.listdir("/content/specdec"))[:8])

```

**Output**:
```
UNPACK_OK ['.gitignore', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts', 'specdec']
```

### Execution (2026-12-02 12:51:22)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=0,--config-count=2,--example-offset=2,--example-count=10'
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


```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
  warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")
```

**Output**:
```
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 12:54:56)
```python
"""Unpack the uploaded repo on the Colab VM (executed with `colab exec -f`)."""
import os
import tarfile

archive = "/content/specdec_repo.tar.gz"
target = "/content"
os.makedirs("/content/specdec", exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    tf.extractall(target, filter="data")
print("UNPACK_OK", sorted(os.listdir("/content/specdec"))[:8])

```

**Output**:
```
UNPACK_OK ['.gitignore', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts', 'specdec']
```

### Execution (2026-12-02 12:55:08)
```python
"""Remove stale __pycache__ on the VM before running tests."""
import glob
import os
import shutil

for d in glob.glob("/content/specdec/**/__pycache__", recursive=True):
    shutil.rmtree(d, ignore_errors=True)
print("CACHE_CLEARED")

```

**Output**:
```
CACHE_CLEARED
```

### Execution (2026-12-02 12:56:58)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=0,--config-count=2,--example-offset=2,--example-count=10'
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


```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
  warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")
```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 1) 10/10 elapsed=43s
```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 3) 10/10 elapsed=41s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      1
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 42.52208606099998,
    "sec_per_example": 4.252208606099998,
    "c": 0.3077270413879799
  },
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      3
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 41.34516276399995,
    "sec_per_example": 4.134516276399995,
    "c": 0.30537027499053293
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

### Execution (2026-12-02 13:01:07)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=0,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 1) 20/10 elapsed=42s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      1
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 41.859864743,
    "sec_per_example": 4.1859864743,
    "c": 0.29165160056161904
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

### Execution (2026-12-02 13:04:15)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=1,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 3) 20/10 elapsed=41s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      3
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 41.441499805000035,
    "sec_per_example": 4.1441499805000035,
    "c": 0.3084409982713658
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

### Execution (2026-12-02 13:07:25)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=2,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 5) 20/10 elapsed=44s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      5
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 43.67744162600002,
    "sec_per_example": 4.367744162600002,
    "c": 0.3412348858534543
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

### Execution (2026-12-02 13:10:44)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=2,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 5) 10/10 elapsed=43s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      5
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 43.191324630000054,
    "sec_per_example": 4.319132463000005,
    "c": 0.2973275839516875
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

### Execution (2026-12-02 13:13:47)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=3,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 7) 20/10 elapsed=48s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      7
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 47.61407658500002,
    "sec_per_example": 4.761407658500002,
    "c": 0.2955005962475506
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:16:56)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=3,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 0.0, 7) 10/10 elapsed=48s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      0.0,
      7
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 47.60849655600009,
    "sec_per_example": 4.760849655600009,
    "c": 0.2889244563996575
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:20:05)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=4,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 1) 20/10 elapsed=42s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      1
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 42.27340526000012,
    "sec_per_example": 4.227340526000011,
    "c": 0.30037514975821455
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:22:56)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=4,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 1) 10/10 elapsed=41s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      1
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 41.263105680999615,
    "sec_per_example": 4.126310568099962,
    "c": 0.30236870472636485
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:25:51)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=5,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 3) 20/10 elapsed=41s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      3
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 41.231085091000296,
    "sec_per_example": 4.12310850910003,
    "c": 0.30382526796155174
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:28:38)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=5,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 3) 10/10 elapsed=41s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      3
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 41.008933092999996,
    "sec_per_example": 4.1008933093,
    "c": 0.30301870948860765
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:31:58)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=6,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 5) 20/10 elapsed=42s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      5
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 41.89886632100024,
    "sec_per_example": 4.189886632100024,
    "c": 0.2928802447924871
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:35:02)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=6,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 5) 10/10 elapsed=44s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      5
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 43.927908390000084,
    "sec_per_example": 4.392790839000009,
    "c": 0.30609053243412143
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

### Execution (2026-12-02 13:38:08)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=7,--config-count=1,--example-offset=12,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 7) 20/10 elapsed=45s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      7
    ],
    "n": 10,
    "example_offset": 12,
    "elapsed_sec": 44.866433084000164,
    "sec_per_example": 4.486643308400017,
    "c": 0.29936583668989264
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g7.jsonl`

### Execution (2026-12-02 13:43:44)
```python
import os
os.environ['BENCH_ARGS'] = '--suite=lm,--mode=full,--N=20,--config-offset=7,--config-count=1,--example-offset=2,--example-count=10'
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


```

**Output**:
```
[progress] ('lm', 'distilgpt2', 1.0, 7) 10/10 elapsed=47s
```

**Output**:
```
[
  {
    "config": [
      "lm",
      "distilgpt2",
      1.0,
      7
    ],
    "n": 10,
    "example_offset": 2,
    "elapsed_sec": 47.15482794199988,
    "sec_per_example": 4.715482794199988,
    "c": 0.29071005440612413
  }
]
```

*File Operation*: `download` on `/content/specdec/results/pilot.json`

*File Operation*: `download` on `/content/specdec/results/run_summary.json`

*File Operation*: `download` on `/content/specdec/results/run_summary_lm.json`

*File Operation*: `download` on `/content/specdec/results/precision.json`

*File Operation*: `download` on `/content/specdec/results/alpha_ngram.json`

*File Operation*: `download` on `/content/specdec/results/adaptive_gamma.json`

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g1.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g3.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g5.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t0_g7.jsonl`

*File Operation*: `download` on `/content/specdec/results/raw/lm_distilgpt2_t1_g7.jsonl`

