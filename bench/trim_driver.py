"""Keep only example IDs 2..51 (50 examples) in every raw JSONL on the VM."""
import glob
import json
import os

for p in sorted(glob.glob("/content/specdec/results/raw/*.jsonl")):
    keep = []
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if 2 <= r["example_id"] <= 51:
            keep.append(line)
    with open(p, "w") as f:
        f.writelines(keep[:50])
    print(os.path.basename(p), len(keep[:50]))
