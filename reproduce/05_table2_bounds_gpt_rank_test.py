"""Table 2 caption and Appendix D (added after the runs): mean and largest h - l per row of Table 2; the rank test of
GPT's first run with the second run's frozen method; largest excess of a returned list's total over
one (docs/details.md, Rank test)."""
import sys, math, collections
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
import coin_add_analysis as CA
import coin_add_stats as S

first = [r for r in M.read_main([RUN1], [])
         if r["provider"] == "openai" and not r.get("error")]
print("first-run GPT records", len(first), collections.Counter(r["cond"] for r in first))
pos = [p for r in first for p in CA.positions(r)]
rk = S.rank_test(pos, 5)
print("GPT first run, all prompts:", {k: rk[k] for k in ("positions", "T", "df", "p", "categories")})
print("   observed", [round(x) for x in rk["observed"]], "expected", [float(round(x, 1)) for x in rk["expected"]])

second = [r for ph in ("addA", "addB") for r in M.read_records([RUN2], ph, [])
          if not r.get("error")]
groups = [("GPT", c, "1", [r for r in first if r["cond"] == c]) for c in ("fair", "p0.3", "p0.49", "p0.51", "p0.7")]
groups += [("GPT", c, "2", [r for r in second if r["provider"] == "openai" and r["cond"] == c]) for c in ("fair", "p0.5")]
groups += [("DeepSeek", "fair", "2", [r for r in second if r["provider"] == "deepseek" and r["cond"] == "fair"])]
mx_u, mx_hl, excess = 0, 0, 0.0
for name, c, run, rs in groups:
    sl = [CA.slot_bounds(r) for r in rs]
    sl = [s for s in sl if s]
    u = np.array([s["hi"] - s["lo"] for s in sl])   # h - l
    print(f"{name} {c} run {run}: positions {len(sl)}, mean h-l {u.mean():.4f}, max h-l {u.max():.4f}")
    mx_hl = max(mx_hl, u.mean())
for r in first + [r for r in second if r["provider"] in ("openai", "deepseek")]:
    for tok, lp, alts in r.get("tokens") or []:
        if alts:
            lst = CA._listed(alts)
            excess = max(excess, sum(p for _, p in lst) - 1)
print(f"largest mean h-l over rows {mx_hl:.4f}; largest excess of a returned list over one {excess:.2e}")
