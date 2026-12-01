"""Appendix E: independent check of Table 2's GPT first-run (11/16) rows: bounds rebuilt from the raw tokens and betting
intervals by the fresh grid implementation in 18_appE_crosscheck_add.py (not the frozen bisection). Also m - p bounds.
Run: python3 reproduce/19_appE_crosscheck_unified.py (after 01_table2.py and 18_appE_crosscheck_add.py)"""
import json
import sys

import numpy as np

import os
import importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, OUT  # noqa: E402
code_dir, table_path, data_dirs = FROZEN, os.path.join(OUT, "unified_table.json"), [RUN1, RUN2]
import coin_add_analysis as AA            # noqa: E402
X = importlib.import_module("18_appE_crosscheck_add")
import minimal as M                       # noqa: E402
from analysis_final import is_trial_copy  # noqa: E402

table = {(t["model"], t["cond"], t["run"]): t for t in json.load(open(table_path))}
main = [r for r in M.read_main(data_dirs, []) if not is_trial_copy(r)]
worst = 0.0
for cond, p in (("fair", 0.5), ("p0.3", 0.3), ("p0.49", 0.49), ("p0.51", 0.51), ("p0.7", 0.7)):
    recs = [r for r in main if r["provider"] == "openai" and r["cell"] == f"top_p_1|{cond}" and not r.get("error")]
    recs = sorted(recs, key=AA.send_key)
    fb = [b for b in (X.bounds_fresh(r) for r in recs) if b is not None]
    y = np.array([b[0] for b in fb], float)
    lo = np.array([b[1] for b in fb])
    hi = np.array([b[2] for b in fb])
    xl, xu = (y - hi + 1) / 2, 1 - (y - lo + 1) / 2
    ci = (2 * X.lower_bound_grid(xl, 0.025) - 1, 2 * (1 - X.lower_bound_grid(xu, 0.025)) - 1)
    mlo, mhi = X.lower_bound_grid(lo, 0.025), 1 - X.lower_bound_grid(1 - hi, 0.025)
    t = table[("GPT", cond, "11/16")]
    d = max(abs(ci[0] - t["ci"][0]), abs(ci[1] - t["ci"][1]),
            abs(mlo - t["m_ci"][0]), abs(mhi - t["m_ci"][1]))
    worst = max(worst, d)
    print(f"GPT {cond:5s} n {len(y):4d} (table {t['n_slot']}): q_tok - m [{ci[0]:+.4f}, {ci[1]:+.4f}] vs "
          f"[{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}]; m - p [{mlo - p:+.4f}, {mhi - p:+.4f}] vs "
          f"[{t['m_minus_p'][0]:+.4f}, {t['m_minus_p'][1]:+.4f}]; max diff {d:.1e}")
print("ALL AGREE (tolerance 5e-6)" if worst < 5e-6 else f"DISAGREEMENT: max diff {worst:.2e}")
sys.exit(0 if worst < 5e-6 else 1)
