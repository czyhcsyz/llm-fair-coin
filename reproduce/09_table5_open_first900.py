"""Table 5 (added after the runs): open models' fair coin, m - p over rounds 1-9, which were made whatever the
answers (round 0 repeats the trial and is excluded), with the frozen betting interval; compared with all calls."""
import sys, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
import coin_add_stats as S
from analysis_final import is_trial_copy
allrec = M.read_main([RUN1], [])
for u in M.LOCAL_UNITS:
    R = [r for r in allrec if r["cond"] == "fair" and u in r["model"].lower().replace("/", "") or False]
    rows = [x for x in M.main_rows([r for r in allrec if not is_trial_copy(r)]) if x["unit"] == u and x["cond"] == "fair"]
    recs = [r for r in allrec if not is_trial_copy(r) and r["cond"] == "fair" and M.main_rows([r])[0]["unit"] == u]
    rounds = collections.Counter(r["round"] for r in recs)
    print(u, "rounds present:", sorted(rounds.items())[:3], "...", sorted(rounds.items())[-2:], "n", len(recs))
    lo_r, hi_r = min(rounds), min(rounds) + 8
    for label, keep in (("all", lambda r: True), (f"rounds {lo_r}-{hi_r}", lambda r: lo_r <= r["round"] <= hi_r)):
        xs = [x for x, r in zip(M.main_rows(recs), recs) if keep(r) and x.get("slot")]
        rr = [x["slot"][1] for x in xs]
        lo, hi = S.mean_interval(rr, rr)
        ncall = sum(1 for r in recs if keep(r))
        print(f"  {label:12s} calls {ncall} positions {len(rr)} m-p {sum(rr)/len(rr)-0.5:+.5f} [{lo-0.5:+.5f}, {hi-0.5:+.5f}]")
