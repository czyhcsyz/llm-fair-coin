"""Locations inside the repository. Every script in reproduce/ starts by importing this module, which also puts
the frozen code (frozen/) on the import path. Results are written to outputs/reproduced/."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN = os.path.join(ROOT, "frozen")
RUN1 = os.path.join(ROOT, "data", "run1")
RUN2 = os.path.join(ROOT, "data", "run2")
AUDIT1 = os.path.join(ROOT, "data", "audit", "run1")
AUDIT2 = os.path.join(ROOT, "data", "audit", "run2")
OUT = os.path.join(ROOT, "outputs", "reproduced")

if FROZEN not in sys.path:
    sys.path.insert(0, FROZEN)
os.makedirs(OUT, exist_ok=True)
