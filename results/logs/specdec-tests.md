# Colab Session: specdec-tests

## Session Created: 2026-11-28 23:11:06
- Endpoint: `gpu-t4-s-use1c0-1h20d1sc5khgd`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

### Execution (2026-11-28 23:11:18)
```python
%bash
mkdir -p /content/specdec
tar -xzf /content/specdec_repo.tar.gz -C /content
echo UNPACK_OK

```

### Execution (2026-11-28 23:11:22)
```python
import os
os.environ['PYTEST_ARGS'] = '-q tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raise SystemExit(pytest.main(os.environ.get("PYTEST_ARGS", "-q tests").split()))

```

