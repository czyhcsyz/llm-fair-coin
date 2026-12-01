"""Section 6: share of GPT's and DeepSeek's answer positions whose reported conditional probability of heads r~ is
near zero or one (below 0.02 or above 0.98), per row of Table 2 and pooled."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUN1, RUN2  # noqa: E402  (also puts frozen/ on the import path)
import minimal as M  # noqa: E402
import coin_add  # noqa: E402,F401
import coin_add_analysis as CA  # noqa: E402
from analysis_final import is_trial_copy  # noqa: E402
r1 = [r for r in M.read_main([RUN1], []) if not is_trial_copy(r) and not r.get("error")]
r2 = [r for ph in ("addA", "addB") for r in M.read_records([RUN2], ph, []) if not r.get("error")]
rows = [("GPT", c, "1", [r for r in r1 if r["provider"] == "openai" and r["cond"] == c]) for c in ("fair", "p0.3", "p0.49", "p0.51", "p0.7")]
rows += [("GPT", c, "2", [r for r in r2 if r["provider"] == "openai" and r["cond"] == c]) for c in ("fair", "p0.5")]
rows += [("DeepSeek", "fair", "2", [r for r in r2 if r["provider"] == "deepseek" and r["cond"] == "fair"])]
tot_near = tot = 0
for name, c, run, R in rows:
    rr = [s["r"] for s in (CA.slot_bounds(r) for r in R) if s and s["r"] is not None]
    near = sum(v < 0.02 or v > 0.98 for v in rr)
    tot_near += near; tot += len(rr)
    print(f"{name} {c} run {run}: r~ near zero or one {near}/{len(rr)} = {near / len(rr):.2f}")
print(f"pooled: {tot_near}/{tot} = {tot_near / tot:.2f}")
