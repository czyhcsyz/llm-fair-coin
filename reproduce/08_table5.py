"""Table 5 (Appendix D): per model, prompt and run, the answers naming one side, both or neither, the share of heads,
and (where an answer position exists) how often the position and the parsed answer disagree; for the open models also
m - p with the frozen betting interval, for the fair coin over the first 900 calls after the excluded round (rounds
1-9), which were made whatever the answers. Writes LaTeX rows to outputs/reproduced/table5_rows.tex."""
import sys, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN, RUN1, RUN2, AUDIT1, AUDIT2, OUT  # noqa: E402,F401  (also puts frozen/ on the import path)
import minimal as M
import coin_add  # noqa: F401
import coin_add_stats as S
from analysis_final import is_trial_copy
sets = {"1": [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)],
        "2": [r for ph in ("addA", "addB", "addL") for r in M.read_records([RUN2], ph, [])]}
ORDER = ["openai", "deepseek", "anthropic", "google", "llama3.1-8b-instruct", "qwen2.5-7b-instruct"]
LAB = dict(M.LABEL, deepseek="DeepSeek")
CO = {"fair": 0, "p0.3": 1, "p0.49": 2, "p0.5": 3, "p0.51": 4, "p0.7": 5}
f3 = lambda v: f"{v:.3f}"
th = lambda n: f"{n:,}".replace(",", "{,}")
sg = lambda v: f"{v:+.2f}".replace("-", "$-$")
out = []
cells = []
for run, recs in sets.items():
    rows = M.main_rows(recs)
    for x, r in zip(rows, recs):
        x["round"] = r.get("round")
    G = collections.defaultdict(list)
    for x in rows:
        G[(x["unit"], x["cond"], x["arm"])].append(x)
    for (u, c, arm), T in G.items():
        cells.append((ORDER.index(u), run, CO[c], arm != M.PRIMARY.get(u, arm), u, c, arm, T))
for oi, run, co, alt, u, c, arm, T in sorted(cells, key=lambda t: (t[0], t[1], t[3], t[2])):
    H = sum(x["y"] == 1 for x in T); Tl = sum(x["y"] == 0 for x in T)
    B = sum(x["status"] == "both" for x in T); N = len(T) - H - Tl - B
    share = H / (H + Tl)
    slot = [x for x in T if x.get("slot")]
    both = [x for x in slot if x["y"] in (0, 1)]
    dis = f"{sum(x['slot'][0] != x['y'] for x in both)}/{th(len(both))}" if slot else "---"
    mp = ""
    if u in M.LOCAL_UNITS and len(slot) >= 30:
        p = 0.5 if c == "fair" else float(c[1:])
        r = [x["slot"][1] for x in slot if c != "fair" or 1 <= (x["round"] or 0) <= 9]
        lo, hi = S.mean_interval(r, r)
        mp = f"{sg(sum(r) / len(r) - p)} [{sg(lo - p)}, {sg(hi - p)}]"
    pr = ("fair" if c == "fair" else c[1:]) + (" (top-$p$ 0.95)" if alt else "")
    out.append(f"{LAB[u]} & {pr} & {run} & {th(H + Tl)} & {B} & {N} & {f3(share)} & {dis} & {mp} \\\\")
open(os.path.join(OUT, "table5_rows.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
