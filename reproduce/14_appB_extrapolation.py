"""Appendix B (added after the runs): extrapolate the audits' rate of sides missed among answers the rule read as
naming none. The rates come from the audit files (as in 13_appB_audit.py), the counts per prompt from the call
records (as in Table 5, 08_table5.py)."""
import csv, collections
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUN1, RUN2, AUDIT1, AUDIT2  # noqa: E402  (also puts frozen/ on the import path)
from scipy.stats import beta  # noqa: E402
import minimal as M  # noqa: E402
import coin_add  # noqa: E402,F401
from analysis_final import is_trial_copy  # noqa: E402


def cp_hi(k, n):
    return 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)


def group(model, cell):
    if model.startswith("llama"):
        return "Llama"
    if model.startswith("qwen"):
        return "Qwen fair" if cell.endswith("|fair") else "Qwen stated"
    return "DeepSeek" if model == "deepseek" else None


# audited answers the rule read as naming none, and how many of them the blind labels give a side
rates = collections.defaultdict(lambda: [0, 0])
for d in (AUDIT1, AUDIT2):
    key = {r["id"]: r for r in csv.DictReader(open(os.path.join(d, "audit_key.csv"), newline=""))}
    for b in csv.DictReader(open(os.path.join(d, "blind_labels.csv"), newline="")):
        k = key[b["id"]]
        g = group(k["model"], k["cell"])
        if g and k["rule"].strip().lower() == "none":
            rates[g][1] += 1
            rates[g][0] += b["label"].strip().lower() in ("heads", "tails")
order = ["Llama", "Qwen fair", "Qwen stated", "DeepSeek"]
for g in order:
    k, n = rates[g]
    print(f"{g:12s} {k}/{n} rate {k/n:.3f} upper {cp_hi(k, n):.3f}")

# answers naming one side, heads among them, answers naming neither, per prompt (primary decoding setting)
runs = {"1": [r for r in M.read_main([RUN1], []) if not is_trial_copy(r)],
        "2": [r for ph in ("addA", "addB", "addL") for r in M.read_records([RUN2], ph, [])]}
cells = {}
for run, recs in runs.items():
    for x in M.main_rows(recs):
        if x["arm"] != M.PRIMARY.get(x["unit"], x["arm"]):
            continue
        c = cells.setdefault((x["unit"], x["cond"], run), collections.Counter())
        c["one"] += x["y"] in (0, 1); c["heads"] += x["y"] == 1
        c["neither"] += x["y"] not in (0, 1) and x["status"] != "both"
show = [("llama3.1-8b-instruct", c, run) for c, run in
        (("p0.3", "1"), ("p0.49", "1"), ("p0.51", "1"), ("p0.7", "1"), ("p0.5", "2"), ("fair", "1"))]
show += [("qwen2.5-7b-instruct", "fair", "1"), ("deepseek", "fair", "2")]
for unit, cond, run in show:
    c = cells[(unit, cond, run)]
    g = group(unit, "|" + cond)
    k, n = rates[g]
    r, rh = k / n, cp_hi(k, n)
    one, h, nn = c["one"], c["heads"], c["neither"]
    s0, s1, s2 = h / one, h / (one + nn * r), h / (one + nn * rh)
    p = "fair" if cond == "fair" else cond[1:]
    print(f"{g:10s} {p:5s} share {s0:.3f} -> {s1:.3f} (change {s1 - s0:+.3f}); at upper rate {s2:.3f}")
