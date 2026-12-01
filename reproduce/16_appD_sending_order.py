"""Appendix D (added after the runs): first run, API models, drift and lag-1 with calls ordered by sending time instead of completion time.
Uses the frozen drift_test and lag1_test unchanged."""
import sys
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
from analysis_final import is_trial_copy
recs = [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)]
rows = M.main_rows(recs)
assert len(rows) == len(recs)
for x, r in zip(rows, recs):
    assert x["cell"] == r["cell"]
    x["ts_start"] = r.get("ts_start") or ""
for u in ("openai", "anthropic", "google"):
    series = []
    cells = dict.fromkeys(x["cell"] for x in rows if x["unit"] == u)
    for c in cells:
        for b in ("A", "B"):
            xs = sorted((x for x in rows if x["unit"] == u and x["cell"] == c and x["batch"] == b and x["status"] == "result"),
                        key=lambda x: x["ts_start"])
            series.append(np.array([x["y"] for x in xs], float))
    d, l1 = M.drift_test(series), M.lag1_test(series, M.PERMS, 0)
    print(f"{M.LABEL[u]:7s} sending order: drift z {d['z']:+.2f} p {d['p']:.3f} | lag-1 {l1['stat']:+.3f} sd {l1['se']:.3f} p {l1['p']:.3f}")
