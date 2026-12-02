# Colab Session: specdec-tests-cpu

## Session Created: 2026-12-02 00:57:59
- Endpoint: `m-s-usw1c2-1b630a8gidcvh`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 00:58:10)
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

### Execution (2026-12-02 00:59:59)
```python
import os
os.environ['PYTEST_ARGS'] = '-q,tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raw = os.environ.get("PYTEST_ARGS", "-q,tests")
code = pytest.main(raw.replace(",", " ").split())
print("PYTEST_EXIT", code)
if code:
    raise RuntimeError(f"pytest failed with exit code {code}")


```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
F```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                         [100%]```

**Output**:
```

=================================== FAILURES ===================================
_______________________ test_prompt_copy_draft_is_exact ________________________

    def test_prompt_copy_draft_is_exact():
        """Even a pathological q gives exactly p (Appendix A.1)."""
        vocab = 12
        target = ToyTarget(vocab)
        draft = PromptCopyDraft(vocab_size=vocab, fallback=torch.ones(vocab) / vocab)
        src = list(range(3, 11))
        rng = torch.Generator().manual_seed(1234)
        counts = torch.zeros(vocab)
        n = 3000
        for _ in range(n):
>           seq, stats = speculative_decode(target, draft, None, src, [1], 3, 4, rng)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_drafts.py:57: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:270: in speculative_decode
    dcache = truncate_cache(dcache, L + n)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

cache = {'history': [1, 2]}, length = 3

    def truncate_cache(cache, length: int):
        """Crop a cache in place when possible; return the (possibly new) cache."""
        if cache is None:
            return None
        if hasattr(cache, "crop"):
            current = cache_length(cache)
            if length > current:
                raise ValueError(f"Cannot grow cache from {current} to {length}")
            if length < current:
                # transformers >= 4.5x: a negative argument removes that many
                # tokens from the end (a positive argument is the legacy form and
                # is rejected by current versions).
                cache.crop(length - current)
            return cache
        if isinstance(cache, (tuple, list)) and len(cache) > 0:
            return tuple(
                (k[..., :length, :], v[..., :length, :]) for k, v in cache
            )
>       raise TypeError(f"Unsupported cache type: {type(cache)}")
E       TypeError: Unsupported cache type: <class 'dict'>

specdec/decode.py:52: TypeError
=============================== warnings summary ===============================
tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5]
  /usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
  Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
    warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED tests/test_drafts.py::test_prompt_copy_draft_is_exact - TypeError: Uns...
1 failed, 31 passed, 1 warning in 102.63s (0:01:42)
```

**Output**:
```
PYTEST_EXIT 1
```

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 01:00:27)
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
UNPACK_OK ['.gitignore', '.pytest_cache', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts']
```

### Execution (2026-12-02 01:01:32)
```python
import os
os.environ['PYTEST_ARGS'] = '-q,tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raw = os.environ.get("PYTEST_ARGS", "-q,tests")
code = pytest.main(raw.replace(",", " ").split())
print("PYTEST_EXIT", code)
if code:
    raise RuntimeError(f"pytest failed with exit code {code}")


```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
F```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                         [100%]```

**Output**:
```

=================================== FAILURES ===================================
_______________________ test_prompt_copy_draft_is_exact ________________________

    def test_prompt_copy_draft_is_exact():
        """Even a pathological q gives exactly p (Appendix A.1)."""
        vocab = 12
        target = ToyTarget(vocab)
        draft = PromptCopyDraft(vocab_size=vocab, fallback=torch.ones(vocab) / vocab)
        src = list(range(3, 11))
        rng = torch.Generator().manual_seed(1234)
        counts = torch.zeros(vocab)
        n = 3000
        for _ in range(n):
>           seq, stats = speculative_decode(target, draft, None, src, [1], 3, 4, rng)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_drafts.py:57: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:270: in speculative_decode
    correction = sample(residual_distribution(ps[n], qs[n]), rng)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

cache = {'history': [1, 2]}, length = 3

        raise TypeError(f"Unsupported cache type: {type(cache)}")
    
    
    def truncate_cache(cache, length: int):
        """Crop a cache to `length` tokens; return the (possibly new) cache."""
        if cache is None:
            return None
        if hasattr(cache, "crop"):
            current = cache_length(cache)
            if length > current:
                raise ValueError(f"Cannot grow cache from {current} to {length}")
            if length < current:
                # transformers >= 4.5x: a negative argument removes that many
                # tokens from the end (a positive argument is the legacy form and
                # is rejected by current versions).
                cache.crop(length - current)
            return cache
        if isinstance(cache, dict) and "history" in cache:
>           out = dict(cache)
E           TypeError: Unsupported cache type: <class 'dict'>

specdec/decode.py:52: TypeError
=========================== short test summary info ============================
FAILED tests/test_drafts.py::test_prompt_copy_draft_is_exact - TypeError: Uns...
1 failed, 31 passed in 63.65s (0:01:03)
```

**Output**:
```
PYTEST_EXIT 1
```

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 01:02:00)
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
UNPACK_OK ['.gitignore', '.pytest_cache', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts']
```

### Execution (2026-12-02 01:03:11)
```python
import os
os.environ['PYTEST_ARGS'] = '-q,tests'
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


```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
F```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                         [100%]```

**Output**:
```

=================================== FAILURES ===================================
_______________________ test_prompt_copy_draft_is_exact ________________________

    def test_prompt_copy_draft_is_exact():
        """Even a pathological q gives exactly p (Appendix A.1)."""
        vocab = 12
        target = ToyTarget(vocab)
        draft = PromptCopyDraft(vocab_size=vocab, fallback=torch.ones(vocab) / vocab)
        src = list(range(3, 11))
        rng = torch.Generator().manual_seed(1234)
        counts = torch.zeros(vocab)
        n = 3000
        for _ in range(n):
>           seq, stats = speculative_decode(target, draft, None, src, [1], 3, 4, rng)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_drafts.py:57: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:270: in speculative_decode
    correction = sample(residual_distribution(ps[n], qs[n]), rng)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

cache = {'history': [1, 2]}, length = 3

        raise TypeError(f"Unsupported cache type: {type(cache)}")
    
    
    def truncate_cache(cache, length: int):
        """Crop a cache to `length` tokens; return the (possibly new) cache."""
        if cache is None:
            return None
        if hasattr(cache, "crop"):
            current = cache_length(cache)
            if length > current:
                raise ValueError(f"Cannot grow cache from {current} to {length}")
            if length < current:
                # transformers >= 4.5x: a negative argument removes that many
                # tokens from the end (a positive argument is the legacy form and
                # is rejected by current versions).
                cache.crop(length - current)
            return cache
        if isinstance(cache, dict) and "history" in cache:
>           out = dict(cache)
E           TypeError: Unsupported cache type: <class 'dict'>

specdec/decode.py:52: TypeError
=========================== short test summary info ============================
FAILED tests/test_drafts.py::test_prompt_copy_draft_is_exact - TypeError: Uns...
1 failed, 31 passed in 65.84s (0:01:05)
```

**Output**:
```
PYTEST_EXIT 1
```

*File Operation*: `upload` on `/content/probe.py`

### Execution (2026-12-02 01:03:26)
```python
import sys, inspect
sys.path.insert(0, "/content/specdec")
import specdec.decode as d
print("decode.py path:", d.__file__)
print("truncate_cache source:")
print(inspect.getsource(d.truncate_cache))

```

**Output**:
```
decode.py path: /content/specdec/specdec/decode.py
truncate_cache source:
def truncate_cache(cache, length: int):
    """Crop a cache to `length` tokens; return the (possibly new) cache."""
    if cache is None:
        return None
    if hasattr(cache, "crop"):
        current = cache_length(cache)
        if length > current:
            raise ValueError(f"Cannot grow cache from {current} to {length}")
        if length < current:
            # transformers >= 4.5x: a negative argument removes that many
            # tokens from the end (a positive argument is the legacy form and
            # is rejected by current versions).
            cache.crop(length - current)
        return cache
    if isinstance(cache, dict) and "history" in cache:
        out = dict(cache)
        out["history"] = list(cache["history"])[:length]
        return out
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        return tuple(
            (k[..., :length, :], v[..., :length, :]) for k, v in cache
        )
    raise TypeError(f"Unsupported cache type: {type(cache)}")

```

### Execution (2026-12-02 01:03:51)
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

### Execution (2026-12-02 01:05:02)
```python
import os
os.environ['PYTEST_ARGS'] = '-q,tests'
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


```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
F```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                         [100%]```

**Output**:
```

=================================== FAILURES ===================================
_______________________ test_prompt_copy_draft_is_exact ________________________

    def test_prompt_copy_draft_is_exact():
        """Even a pathological q gives exactly p (Appendix A.1)."""
        vocab = 12
        target = ToyTarget(vocab)
        draft = PromptCopyDraft(vocab_size=vocab, fallback=torch.ones(vocab) / vocab)
        src = list(range(3, 11))
        rng = torch.Generator().manual_seed(1234)
        counts = torch.zeros(vocab)
        n = 3000
        for _ in range(n):
>           seq, stats = speculative_decode(target, draft, None, src, [1], 3, 4, rng)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_drafts.py:57: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:270: in speculative_decode
    correction = sample(residual_distribution(ps[n], qs[n]), rng)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

cache = {'history': [1, 2]}, length = 3

        raise TypeError(f"Unsupported cache type: {type(cache)}")
    
    
    def truncate_cache(cache, length: int):
        """Crop a cache to `length` tokens; return the (possibly new) cache."""
        if cache is None:
            return None
        if hasattr(cache, "crop"):
            current = cache_length(cache)
            if length > current:
                raise ValueError(f"Cannot grow cache from {current} to {length}")
            if length < current:
                # transformers >= 4.5x: a negative argument removes that many
                # tokens from the end (a positive argument is the legacy form and
                # is rejected by current versions).
                cache.crop(length - current)
            return cache
        if isinstance(cache, dict) and "history" in cache:
>           out = dict(cache)
E           TypeError: Unsupported cache type: <class 'dict'>

specdec/decode.py:52: TypeError
=========================== short test summary info ============================
FAILED tests/test_drafts.py::test_prompt_copy_draft_is_exact - TypeError: Uns...
1 failed, 31 passed in 64.96s (0:01:04)
```

**Output**:
```
PYTEST_EXIT 1
```

## Session Created: 2026-12-02 01:05:20
- Endpoint: `m-s-euw4b9-3gdsc1884yd37`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-12-02 01:05:32)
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

### Execution (2026-12-02 01:05:37)
```python
import sys, inspect
sys.path.insert(0, "/content/specdec")
import specdec.decode as d
print("decode.py path:", d.__file__)
print("truncate_cache source:")
print(inspect.getsource(d.truncate_cache))

```

**Output**:
```
decode.py path: /content/specdec/specdec/decode.py
truncate_cache source:
def truncate_cache(cache, length: int):
    """Crop a cache to `length` tokens; return the (possibly new) cache."""
    if cache is None:
        return None
    if hasattr(cache, "crop"):
        current = cache_length(cache)
        if length > current:
            raise ValueError(f"Cannot grow cache from {current} to {length}")
        if length < current:
            # transformers >= 4.5x: a negative argument removes that many
            # tokens from the end (a positive argument is the legacy form and
            # is rejected by current versions).
            cache.crop(length - current)
        return cache
    if isinstance(cache, dict) and "history" in cache:
        out = dict(cache)
        out["history"] = list(cache["history"])[:length]
        return out
    if isinstance(cache, (tuple, list)) and len(cache) > 0:
        return tuple(
            (k[..., :length, :], v[..., :length, :]) for k, v in cache
        )
    raise TypeError(f"Unsupported cache type: {type(cache)}")

```

### Execution (2026-12-02 01:07:21)
```python
import os
os.environ['PYTEST_ARGS'] = '-q,tests'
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


```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                         [100%]```

**Output**:
```

=============================== warnings summary ===============================
tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5]
  /usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
  Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
    warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
32 passed, 1 warning in 96.83s (0:01:36)
```

**Output**:
```
PYTEST_EXIT 0
```

