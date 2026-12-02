"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

# Kernel persists across `colab exec`; drop cached project modules so an
# updated upload is always used.
for _key in list(sys.modules):
    if _key == "specdec" or _key.startswith("specdec.") or _key == "tests" or _key.startswith("tests."):
        del sys.modules[_key]

import pytest  # noqa: E402

raw = os.environ.get("PYTEST_ARGS", "-q,tests")
code = pytest.main(raw.replace(",", " ").split())
print("PYTEST_EXIT", code)
if code:
    raise RuntimeError(f"pytest failed with exit code {code}")

