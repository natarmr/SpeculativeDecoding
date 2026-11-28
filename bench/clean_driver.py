"""Clear pilot-era raw files on the VM before the resumable full run."""
import glob
import os

for p in glob.glob("/content/specdec/results/raw/*.jsonl"):
    os.remove(p)
for p in ("/content/specdec/results/pilot.json", "/content/specdec/results/run_summary.json"):
    if os.path.exists(p):
        os.remove(p)
print("CLEAN_OK")
