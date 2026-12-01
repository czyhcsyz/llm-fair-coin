"""Table 2 (added after the runs): apply the frozen second-run function q3_block (coin_add_analysis.py) to GPT's
first-run (11/16) calls, so that every row of Table 2 uses the same betting (WSR) intervals. The second-run (11/22)
rows are recomputed with the same call as a check against the stored second-run results.

The frozen files' fingerprints are checked before import.
Run: python3 reproduce/01_table2.py
"""
import hashlib
import json
import pickle
import sys

FROZEN = {
    "minimal.py": "c3a7079d31fdfc81aa3f29f9e78ad229caae4cc6c53e17745f8222635c1775bf",
    "coin_add.py": "deb74f3ece71d84adbd940c3f7670c7f956713c6ca1d9d42ee6d0be44fb95bfc",
    "coin_add_stats.py": "b4d5cf6225674f95b71f1baf825594b3f00a0b13949c0fbc525f18f8c468ce17",
    "coin_add_analysis.py": "bc4b206eb88d966520c2d7fbe9554bb4d2208e31117fc13796d1d8751fe7088b",
    "analysis_final.py": "3a0190aef7ca00c89c8c87a5779f76937c05982975757490b98875ee65490ada",
}

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import FROZEN as FROZEN_DIR, RUN1, RUN2, OUT  # noqa: E402
code_dir, out_dir, data_dirs = FROZEN_DIR, OUT, [RUN1, RUN2]
for f, h in FROZEN.items():
    got = hashlib.sha256(open(f"{code_dir}/{f}").read().strip().encode()).hexdigest()
    assert got == h, f"fingerprint mismatch: {f}"
sys.path.insert(0, code_dir)

import minimal as M                      # noqa: E402
import coin_add as A                     # noqa: E402
import coin_add_analysis as CA           # noqa: E402
from analysis_final import is_trial_copy  # noqa: E402

API = ("openai", "anthropic", "google", "deepseek")
notes = []
main = [r for r in M.read_main(data_dirs, notes) if not is_trial_copy(r) and r["provider"] in API]
notes = [n for n in notes if n.split(":")[0] in API]
add = [r for r in A.read_add(data_dirs)[0] if r["provider"] in API]


def cell(recs, unit, cond, phases):      # same selection as coin_add_analysis.analyze
    arm = M.PRIMARY.get(unit, "pure")
    return [r for r in recs if r["provider"] == unit and r["cell"] == f"{arm}|{cond}" and r["phase"] in phases]


rows = []
for cond, p in (("fair", 0.5), ("p0.3", 0.3), ("p0.49", 0.49), ("p0.51", 0.51), ("p0.7", 0.7)):
    recs = cell(main, "openai", cond, ("mainA", "mainB", "main"))
    _, res = CA.q3_block(recs, p, CA.TOPK["openai"], f"GPT {cond} 11/16")
    rows.append(("GPT", cond, "11/16", p, res))
for cond in ("p0.5", "fair"):
    _, res = CA.q3_block(cell(add, "openai", cond, ("addA",)), 0.5, CA.TOPK["openai"], f"GPT {cond} 11/22")
    rows.append(("GPT", cond, "11/22", 0.5, res))
_, res = CA.q3_block(cell(add, "deepseek", "fair", A.API_PHASES), 0.5, CA.TOPK["deepseek"], "DeepSeek fair 11/22")
rows.append(("DeepSeek", "fair", "11/22", 0.5, res))

keep = ("n_calls", "n_slot", "n_sub", "q_tok", "m", "resid", "ci", "approx", "m_ci", "m_minus_p", "both",
        "only_ans", "only_tok", "discordant")
table = [dict(model=mdl, cond=c, run=run, p=p, **{k: res[k] for k in keep}, test_p=res["test"]["p"])
         for mdl, c, run, p, res in rows]
json.dump(table, open(f"{out_dir}/unified_table.json", "w"), indent=1)
pickle.dump(table, open(f"{out_dir}/unified_table.pkl", "wb"))

L = ["UNIFIED CORE TABLE (post hoc): frozen q3_block on every row; calls in sending order; alpha 0.025 per side",
     f"records: {len(main)} 11/16 calls, {len(add)} addendum jobs"] + notes
L.append(f"{'model':9s}{'cond':7s}{'run':7s}{'slots':>6s}{'with r':>7s}{'q_tok':>7s}{'m':>7s}{'q-m':>8s}"
         f"  {'q_tok - m (WSR)':20s}{'normal (aux)':20s}{'m - p point [WSR]':26s}{'exact p':>8s}  agree")
for t in table:
    lo, hi = t["ci"]
    a0, a1 = t["approx"]
    b0, b1 = t["m_minus_p"]
    L.append(f"{t['model']:9s}{t['cond']:7s}{t['run']:7s}{t['n_slot']:6d}{t['n_sub']:7d}{t['q_tok']:7.3f}"
             f"{t['m']:7.3f}{t['resid']:+8.3f}  [{lo:+.3f}, {hi:+.3f}]    [{a0:+.3f}, {a1:+.3f}]    "
             f"{t['m'] - t['p']:+.3f} [{b0:+.3f}, {b1:+.3f}]   {t['test_p']:8.3f}  "
             f"{t['both']}/{t['discordant']}/{t['only_ans']}/{t['only_tok']}")
L.append("agree = both defined / discordant / answer only / token only")
open(f"{out_dir}/unified_table.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
