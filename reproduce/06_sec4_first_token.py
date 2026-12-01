"""Section 4.2 (added after the runs): GPT and DeepSeek, share of heads (q) and mean r~ at answer positions written
as the first token, against those after other text, by prompt and run."""
import collections, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
import coin_add  # noqa: F401
import coin_add_analysis as CA
from analysis_final import is_trial_copy
r1 = [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)]
r2 = [r for ph in ("addA", "addB") for r in M.read_records([RUN2], ph, [])]
for run, recs in (("1", r1), ("2", r2)):
    G = collections.defaultdict(list)
    for r in recs:
        if r.get("provider") in ("openai", "deepseek") and r.get("tokens"):
            G[(r["provider"], r["cond"])].append(r)
    for (prov, cond), R in sorted(G.items()):
        parts = {True: [], False: []}
        for r in R:
            s = M.openai_slot(r["tokens"], "answer"); b = CA.slot_bounds(r)
            if s is not None and b is not None and b["r"] is not None:
                parts[s["k"] == 0].append((b["y"], b["r"]))
        def fmt(v):
            return f"n {len(v):4d} q {st.mean(y for y,_ in v):.3f} m~ {st.mean(x for _,x in v):.3f}" if v else "n    0"
        print(f"run {run} {prov:8s} {cond:5s} | answer first: {fmt(parts[True])} | after text: {fmt(parts[False])}")
