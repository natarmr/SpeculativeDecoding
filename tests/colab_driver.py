"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raise SystemExit(pytest.main(os.environ.get("PYTEST_ARGS", "-q tests").split()))
