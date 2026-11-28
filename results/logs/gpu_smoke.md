# Colab Session: specdec-gpu

## Session Created: 2026-11-28 23:04:40
- Endpoint: `gpu-t4-s-ass1c0-i2uwh7m9zn9r`

### Execution (2026-11-28 23:04:55)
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
python 3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]
```

**Output**:
```
torch 2.14.1+cu130 cuda_available True
```

### Execution (2026-11-28 23:05:19)
```python
import json, platform, subprocess, sys, os
import torch

def sh(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as e:
        return repr(e)

info = {
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "cuda_version": torch.version.cuda,
    "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    "cpu_count": os.cpu_count(),
}
mods = {}
for m in ["transformers", "datasets", "numpy", "scipy", "matplotlib", "pytest", "accelerate", "sentencepiece"]:
    try:
        mod = __import__(m)
        mods[m] = getattr(mod, "__version__", "unknown")
    except Exception as e:
        mods[m] = "NOT INSTALLED"
info["packages"] = mods
out = "/content/env_probe.json"
with open(out, "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info, indent=2))

```

**Output**:
```
{
  "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]",
  "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
  "torch": "2.14.1+cu130",
  "cuda_available": true,
  "gpu_count": 1,
  "gpu_name": "Tesla T4",
  "cuda_version": "13.0",
  "nvidia_smi": "Tesla T4, 15360 MiB, 580.82.07",
  "cpu_count": 2,
  "packages": {
    "transformers": "5.22.1",
    "datasets": "4.8.5",
    "numpy": "2.4.6",
    "scipy": "1.16.3",
    "matplotlib": "3.10.0",
    "pytest": "8.4.2",
    "accelerate": "1.15.0",
    "sentencepiece": "0.2.2"
  }
}
```

*File Operation*: `download` on `/content/env_probe.json`

