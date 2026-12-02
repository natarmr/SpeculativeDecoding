# Colab Session: specdec-results

## Session Created: 2026-11-29 05:45:13
- Endpoint: `m-s-usc1c5-2jiv0xk197otg`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-11-29 05:45:33)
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

### Execution (2026-11-29 05:45:40)
```python
"""Build tables and plots from downloaded results on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

from bench.make_plots import main as plots  # noqa: E402
from bench.make_tables import main as tables  # noqa: E402

tables()
plots()

```

**Output**:
```
wrote /content/specdec/results/table2.csv
wrote /content/specdec/results/table4.csv
wrote /content/specdec/results/summary.md
```

**Output**:
```
wrote /content/specdec/results/plots/alpha_vs_gamma.png
```

**Output**:
```
wrote /content/specdec/results/plots/speedup_vs_gamma.png
```

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/plots/alpha_vs_gamma.png`

*File Operation*: `download` on `/content/specdec/results/plots/speedup_vs_gamma.png`

## Session Created: 2026-12-02 03:30:52
- Endpoint: `m-s-usw3b1-6ph7h3jx0r4v`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 03:31:14)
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

### Execution (2026-12-02 03:31:21)
```python
"""Build tables and plots from downloaded results on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

from bench.make_plots import main as plots  # noqa: E402
from bench.make_tables import main as tables  # noqa: E402

tables()
plots()

```

**Output**:
```
wrote /content/specdec/results/table2.csv
wrote /content/specdec/results/table4.csv
wrote /content/specdec/results/summary.md
```

**Output**:
```
wrote /content/specdec/results/plots/alpha_vs_gamma.png
```

**Output**:
```
wrote /content/specdec/results/plots/speedup_vs_gamma.png
```

*File Operation*: `download` on `/content/specdec/results/table2.csv`

*File Operation*: `download` on `/content/specdec/results/table4.csv`

*File Operation*: `download` on `/content/specdec/results/summary.md`

*File Operation*: `download` on `/content/specdec/results/plots/alpha_vs_gamma.png`

*File Operation*: `download` on `/content/specdec/results/plots/speedup_vs_gamma.png`

