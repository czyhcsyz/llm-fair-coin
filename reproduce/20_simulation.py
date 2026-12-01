"""The simulation run before the second run (frozen/validate_add.py): error rates and coverage under faithful
sampling, boundary inputs, and power against truncated sampling (Section 6 quotes the power at top-p 0.95).
Usage: python3 reproduce/20_simulation.py [replicates, default 2000]. Prints to standard output."""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN  # noqa: E402  (also puts frozen/ on the import path)

sys.argv = [os.path.join(FROZEN, "validate_add.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
