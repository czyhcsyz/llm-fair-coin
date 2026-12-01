"""Appendix B: answer positions that fall on a listed outcome ('**Heads (H)** and **Tails (T)**') rather than a stated result."""
import sys, json, glob, re, statistics as st
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M, coin_add  # noqa
import coin_add_analysis as CA
from analysis_final import is_trial_copy
def recs():
    r1 = [r for r in M.read_main([RUN1], []) if not is_trial_copy(r) and not r.get("error")]
    r2 = [r for ph in ("addA", "addB") for r in M.read_records([RUN2], ph, []) if not r.get("error")]
    return r1, r2
r1, r2 = recs()
def listed(text, o, side):
    after = text[o:o+40]; other = "tails" if side == 1 else "heads"
    return bool(re.search(r"\b(and|or|vs\.?|/)\b[^.\n]{0,12}" + other, after, re.I) or re.search(r"^\w+\s*\(\w\)", after))
groups = [("GPT", c, "1", [r for r in r1 if r["provider"] == "openai" and r["cond"] == c]) for c in ("fair", "p0.3", "p0.49", "p0.51", "p0.7")]
groups += [("GPT", c, "2", [r for r in r2 if r["provider"] == "openai" and r["cond"] == c]) for c in ("fair", "p0.5")]
groups += [("DeepSeek", "fair", "2", [r for r in r2 if r["provider"] == "deepseek" and r["cond"] == "fair"])]
for name, c, run, R in groups:
    keep, drop = [], []
    for r in R:
        s = M.openai_slot(r["tokens"], "answer"); b = CA.slot_bounds(r)
        if not s or not b: continue
        text = "".join(t[0] for t in r["tokens"])
        (drop if listed(text, s["o"], s["side"]) else keep).append(b)
    def summ(v):
        if not v: return "n 0"
        rr = [x["r"] for x in v if x["r"] is not None]
        return f"n {len(v)} q {st.mean(x['y'] for x in v):.4f} m {st.mean(rr):.4f}"
    print(f"{name} {c} run{run}: listed {summ(drop)} | rest {summ(keep)}")
    if name == "DeepSeek":
        ex = [r for r in R if M.openai_slot(r['tokens'],'answer')]
