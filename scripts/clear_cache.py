"""Remove stale __pycache__ on the VM before running tests."""
import glob
import os
import shutil

for d in glob.glob("/content/specdec/**/__pycache__", recursive=True):
    shutil.rmtree(d, ignore_errors=True)
print("CACHE_CLEARED")
