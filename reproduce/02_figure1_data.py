"""Figure 1 data: share of heads among answers naming one side (q_ans), with 95% Clopper-Pearson intervals, for every
model, prompt and run. Counts use the frozen parsing rule (coin_add_analysis.count); intervals use minimal.cp_int.
Run: python3 reproduce/02_figure1_data.py"""
import csv
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, OUT  # noqa: E402
code_dir, out_dir, data_dirs = FROZEN, OUT, [RUN1, RUN2]
sys.path.insert(0, code_dir)
import minimal as M                       # noqa: E402
import coin_add as A                      # noqa: E402
import coin_add_analysis as CA            # noqa: E402
from analysis_final import is_trial_copy  # noqa: E402

main = [r for r in M.read_main(data_dirs, []) if not is_trial_copy(r)]
add, _ = A.read_add(data_dirs)
P = {"fair": 0.5, "p0.3": 0.3, "p0.49": 0.49, "p0.5": 0.5, "p0.51": 0.51, "p0.7": 0.7}
rows = []


def put(model, cond, run, arm, recs):
    calls = len(recs)
    k, n = CA.count(recs)
    lo, hi = M.cp_int(k, n) if n else (float("nan"), float("nan"))
    rows.append(dict(model=model, cond=cond, run=run, arm=arm, target=P[cond], calls=calls, answers=n, heads=k,
                     q_ans=k / n if n else float("nan"), lo=lo, hi=hi,
                     answer_rate=n / calls if calls else float("nan")))


units = {"openai": "GPT", "anthropic": "Claude", "google": "Gemini", "deepseek": "DeepSeek",
         "llama3.1-8b-instruct": "Llama", "qwen2.5-7b-instruct": "Qwen"}
arms = {}
for r in main + add:
    arms.setdefault(r["provider"], set()).add(r["cell"].split("|")[0])
for u, name in units.items():
    for arm in sorted(arms.get(u, ())):
        for cond in P:
            rs = [r for r in main if r["provider"] == u and r["cell"] == f"{arm}|{cond}"]
            if rs:
                put(name, cond, "11/16", arm, rs)
            rs = [r for r in add if r["provider"] == u and r["cell"] == f"{arm}|{cond}"]
            if rs:
                put(name, cond, "11/22", arm, rs)

with open(f"{out_dir}/fig1_data.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for x in rows:
    print(f"{x['model']:9s}{x['arm']:9s}{x['cond']:7s}{x['run']:7s} calls {x['calls']:5d} answers {x['answers']:5d} "
          f"q {x['q_ans']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] rate {x['answer_rate']:.3f}")
