"""The check: for each model, setting and prompt, compare the answers with the target and, where token probabilities
were returned, split the gap into sampling (sampled vs reported) and probabilities (reported vs target)."""
import math
import textwrap
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import beta

from . import _parse as P
from . import _stats as S
from .records import read, setting_key


def answer(rec):
    """1 / 0 if the reply names heads / tails as its result; None if it names both, neither, or the call failed."""
    if rec["error"]:
        return None
    a = P.parse_answer(rec["text"])[0]
    return a if a in (0, 1) else None


def position(rec):
    """The answer position of a call: y (1 if the drawn token begins heads), the reported conditional probability of
    heads r (None if neither side is listed) and its bounds [lo, hi]; None if the call has no answer position."""
    if rec["error"]:
        return None
    found = P.answer_token(rec["tokens"])
    if found is None:
        return None
    k, y = found
    tok, _, alts = rec["tokens"][k]
    lead = P.PIECE.match(tok).group(1)
    listed = {}
    for t, lp in alts:                                   # each listed token once, at its first listing
        listed.setdefault(t, lp)
    a = b = tot = 0.0
    for t, lp in listed.items():
        pr = math.exp(lp)
        tot += pr
        mm = P.PIECE.match(t)
        if mm and mm.group(1) == lead:
            side = P.piece_side(mm.group(2))
            a += pr if side == 1 else 0.0
            b += pr if side == 0 else 0.0
    u = max(0.0, 1.0 - tot)
    den = a + b + u
    return dict(y=y, r=(a / (a + b)) if a + b > 0 else None,
                lo=a / den if den > 0 else 0.0, hi=(a + u) / den if den > 0 else 1.0)


def _cp(k, n, level=0.95):
    """Clopper-Pearson interval."""
    if n == 0:
        return (math.nan, math.nan)
    a = (1 - level) / 2
    return (0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k)))


def _row(recs):
    recs = sorted([r for r in recs if not r["error"]], key=lambda r: (r["ts_start"], r["job"]))
    first, p = recs[0], recs[0]["p"]
    ans = [answer(r) for r in recs]
    heads, tails = sum(a == 1 for a in ans), sum(a == 0 for a in ans)
    n_ans = heads + tails
    share_ci = _cp(heads, n_ans)
    row = dict(model=first["model"], setting=first["label"], target="fair" if first["cond"] == "fair" else f"{p:g}",
               p=p, prompt=first["prompt"], calls=len(recs), answers=n_ans,
               heads=heads / n_ans if n_ans else math.nan, heads_lo=share_ci[0], heads_hi=share_ci[1])
    pos = [s for s in (position(r) for r in recs) if s]
    if not any(s["r"] is not None for s in pos):         # heads and tails never listed: answers only
        pos = []
    row["positions"] = len(pos)
    keys = ("sampled", "reported", "reported_lo", "reported_hi", "sampling_gap", "sampling_gap_lo",
            "sampling_gap_hi", "count_p", "probability_gap", "probability_gap_lo", "probability_gap_hi")
    row.update(dict.fromkeys(keys, math.nan))
    if pos:
        y = np.array([s["y"] for s in pos])
        lo = np.array([s["lo"] for s in pos])
        hi = np.array([s["hi"] for s in pos])
        listed = [s for s in pos if s["r"] is not None]
        m = float(np.mean([s["r"] for s in listed]))
        gap = S.sampling_gap_interval(y, lo, hi)
        mi = S.reported_interval(lo, hi)
        row.update(sampled=float(y.mean()), reported=m, reported_lo=mi[0], reported_hi=mi[1],
                   sampling_gap=float(np.mean([s["y"] for s in listed])) - m, sampling_gap_lo=gap[0],
                   sampling_gap_hi=gap[1], count_p=S.count_test(y, lo, hi),
                   probability_gap=m - p, probability_gap_lo=mi[0] - p, probability_gap_hi=mi[1] - p)
    return row


def _who(r):
    target = "fair coin" if r["target"] == "fair" else f"p = {r['p']:g}"
    return f"{r['model']}" + (f" ({r['setting']})" if r["setting"] else "") + f", {target}"


def _sentence(r):
    s = f"{_who(r)}: {r['answers']:,} of {r['calls']:,} replies name heads or tails"
    s += (f", {r['heads']:.1%} of them heads (target {100 * r['p']:g}%)." if r["answers"] else ".")
    if not r["positions"]:
        return s + " No probabilities of heads and tails at the answer, so only the answers are checked."
    lo, hi = r["sampling_gap_lo"], r["sampling_gap_hi"]
    departs = r["count_p"] < 0.05 or lo > 0 or hi < 0
    s += (f" Sampling {'departs from' if departs else 'is consistent with'} the reported probabilities (sampled "
          f"minus reported in [{lo:+.3f}, {hi:+.3f}], count test p = {r['count_p']:.3f}).")
    lo, hi = r["probability_gap_lo"], r["probability_gap_hi"]
    if lo > 0 or hi < 0:
        side = "above" if lo > 0 else "below"
        s += (f" The reported probability of heads, {r['reported']:.3f}, is {abs(r['probability_gap']):.3f} {side} "
              f"the target ([{lo:+.3f}, {hi:+.3f}]).")
    else:
        s += f" The reported probability of heads, {r['reported']:.3f}, is consistent with the target."
    return s


def _fmt(v, f=".3f"):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, f)


def _iv(lo, hi):
    return "" if math.isnan(lo) else f"[{lo:+.3f}, {hi:+.3f}]"


@dataclass
class Report:
    """table: one row per model, setting and prompt (pandas DataFrame); summary: one sentence per row."""
    table: pd.DataFrame
    summary: str

    def text_table(self):
        t = self.table
        if t.empty:
            return ""
        cols = {"model": t["model"], "setting": t["setting"], "target": t["target"],
                "answers": t["answers"].map(lambda v: f"{v:,}"),
                "heads": t["heads"].map(_fmt),
                "positions": t["positions"].map(lambda v: f"{v:,}"),
                "sampled": t["sampled"].map(_fmt),
                "reported": t["reported"].map(_fmt),
                "sampled - reported": list(map(_iv, t["sampling_gap_lo"], t["sampling_gap_hi"])),
                "count p": t["count_p"].map(_fmt),
                "reported - target": list(map(_iv, t["probability_gap_lo"], t["probability_gap_hi"]))}
        out = pd.DataFrame(cols)
        if out["setting"].nunique() == 1:
            out = out.drop(columns="setting")
        return out.to_string(index=False)

    def __str__(self):
        table = self.text_table()
        return self.summary + ("\n\n" + table if table else "")


COLUMNS = ["model", "setting", "target", "p", "prompt", "calls", "answers", "heads", "heads_lo", "heads_hi",
           "positions", "sampled", "reported", "reported_lo", "reported_hi", "sampling_gap", "sampling_gap_lo",
           "sampling_gap_hi", "count_p", "probability_gap", "probability_gap_lo", "probability_gap_hi"]


def check(records):
    """Check call records: JSONL paths, directories or glob patterns, or a list of record dicts."""
    if not (isinstance(records, list) and records and isinstance(records[0], dict)):
        records = read(records)
    groups = {}
    for r in records:
        groups.setdefault((setting_key(r), r["prompt"]), []).append(r)
    rows = [_row(g) for g in groups.values() if any(not r["error"] for r in g)]
    rows.sort(key=lambda r: (r["model"], r["setting"], -1 if r["target"] == "fair" else r["p"]))
    failed = sum(bool(r["error"]) for r in records)
    head = f"llm-toss-coin: {len(rows)} row{'s' if len(rows) != 1 else ''} from {sum(r['calls'] for r in rows):,} calls"
    if failed:
        head += f" ({failed:,} failed call{'s' if failed != 1 else ''} left out)"
    head += "; intervals at least 95%."
    lines = [textwrap.fill(_sentence(r), width=115, break_on_hyphens=False) for r in rows]
    return Report(table=pd.DataFrame(rows, columns=COLUMNS), summary="\n".join([head, ""] + lines))
