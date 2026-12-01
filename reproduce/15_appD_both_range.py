"""Appendix D (added after the runs): count of answers naming both sides, per model, prompt and run, with the sensitivity range."""
import sys, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
from analysis_final import is_trial_copy
sets = {"11/16": [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)],
        "11/22": [r for ph in ("addA", "addB", "addL") for r in M.read_records([RUN2], ph, [])]}
for run, recs in sets.items():
    G = collections.defaultdict(collections.Counter)
    for x in M.main_rows(recs):
        G[(x["unit"], x["cond"], x["arm"])][x["status"] if x["y"] is None else ("H" if x["y"] else "T")] += 1
    for k, c in sorted(G.items()):
        H, T, B = c["H"], c["T"], c["both"]
        if H + T + B:
            print(run, k, dict(c), f"range [{H/(H+T+B):.3f}, {(H+B)/(H+T+B):.3f}]" if B else "")
