"""Build tables and plots from downloaded results on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

from bench.make_plots import main as plots  # noqa: E402
from bench.make_tables import main as tables  # noqa: E402

tables()
plots()
