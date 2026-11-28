# Colab Session: specdec-smoke

## Session Created: 2026-11-28 23:03:50
- Endpoint: `m-s-usw3b6-3r87dvo0mfe6h`

### Execution (2026-11-28 23:04:11)
```python
import sys
print("Hello from Colab:")
print("python", sys.version)
try:
    import torch
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
except Exception as e:
    print("torch unavailable:", repr(e))

```

**Output**:
```
Hello from Colab:
python 3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]
```

**Output**:
```
torch 2.14.1+cpu cuda_available False
```

