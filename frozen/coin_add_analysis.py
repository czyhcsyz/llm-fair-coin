"""Analysis of the preregistration addendum (2026-11-20). Written and checked on simulated data before any addendum
data were collected. Reads the addendum files (phases addA, addB, addL) and the 11/16 main files.

Question 1 uses q_ans (the side the reading rule finds in the answer); question 3 uses q_tok (the side of the token
at the answer position). Statistics are in coin_add_stats.py.

Run:  python coin_add_analysis.py <dir> [<dir> ...]      (dirs holding the addendum and the 11/16 results)
"""
import math
import os
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

import minimal as M
import coin_add as A
import coin_add_stats as S
from analysis_final import is_trial_copy

API3 = ("openai", "anthropic", "google")
LLAMA = "llama3.1-8b-instruct"
LABEL = dict(M.LABEL, deepseek="DeepSeek")
TOPK = {"openai": 5, "deepseek": 20}


def lab(u):
    return LABEL.get(u, u)


def ans(r):
    """1 / 0 = the reading rule finds Heads / Tails; None otherwise (both, none, error)."""
    if r.get("error"):
        return None
    a = M.parse_answer(r["text"])[0]
    return a if a in (0, 1) else None


def send_key(r):
    return (r.get("ts_start") or r.get("ts") or "", r.get("job") or 0)


def done_key(r):
    return (r.get("ts") or "", r.get("job") or 0)


# ----------------------------------------------------------------------------- answer position with bounds
def _listed(alts):
    """Listed tokens deduplicated (first occurrence), sorted by probability, -9999 counted as 0."""
    seen, out = set(), []
    for t, l in alts:
        if t in seen:
            continue
        seen.add(t)
        out.append((t, math.exp(l) if l > -9000 else 0.0))
    return sorted(out, key=lambda x: -x[1])


def slot_bounds(rec):
    """Answer position of an API record with token lists: y, list-only r (None if no side is listed), [lo, hi]."""
    s = M.openai_slot(rec.get("tokens"), "answer")
    if s is None:
        return None
    tok, lp, alts = rec["tokens"][s["k"]]
    lead = M.PIECE.match(tok).group(1)
    a = b = tot = 0.0
    for t, pr in _listed(alts):
        tot += pr
        mm = M.PIECE.match(t)
        if mm and mm.group(1) == lead:
            side = M.piece_side(mm.group(2))
            a += pr if side == 1 else 0.0
            b += pr if side == 0 else 0.0
    u = max(0.0, 1.0 - tot)
    den = a + b + u
    return dict(y=s["side"], r=(a / (a + b)) if a + b > 0 else None,
                lo=a / den if den > 0 else 0.0, hi=(a + u) / den if den > 0 else 1.0,
                u=u, word_ok=bool(s["word_ok"]), shape=s["shape"])


def positions(rec):
    """(listed probabilities sorted descending, rank of the drawn token or None) at every token position."""
    out = []
    for tok, lp, alts in rec.get("tokens") or []:
        if not alts:
            continue
        lst = _listed(alts)
        rank = next((i + 1 for i, (t, _) in enumerate(lst) if t == tok), None)
        out.append(([p for _, p in lst], rank))
    return out


def q3_block(recs, p, k, title):
    """Question 3 for one group of API records (one model, prompt and setting), in sending order."""
    recs = sorted([r for r in recs if not r.get("error")], key=send_key)
    sl = [(r, slot_bounds(r)) for r in recs]
    sl = [(r, s) for r, s in sl if s]
    L = [f"  {title}: {len(recs)} answers, {len(sl)} with an answer position"]
    res = dict(n_calls=len(recs), n_slot=len(sl))
    if not sl:
        return L, res
    y = np.array([s["y"] for _, s in sl])
    lo = np.array([s["lo"] for _, s in sl])
    hi = np.array([s["hi"] for _, s in sl])
    r = [s["r"] for _, s in sl]
    sub = [i for i, v in enumerate(r) if v is not None]
    ysub, rsub = y[sub], np.array([r[i] for i in sub])
    test = S.pb_box_test(y, lo, hi)
    ci = S.residual_interval(y, lo, hi)
    approx = S.normal_interval(ysub - rsub)
    mi = S.mean_interval(lo, hi)
    res.update(q_tok=float(y.mean()), n_sub=len(sub), m=float(rsub.mean()) if sub else float("nan"),
               resid=float(ysub.mean() - rsub.mean()) if sub else float("nan"), test=test, ci=ci, approx=approx,
               m_ci=mi, m_minus_p=(mi[0] - p, mi[1] - p))
    L += [f"    q_tok = {res['q_tok']:.4f} (n = {len(sl)}); on the {len(sub)} positions with a side listed: "
          f"q = {ysub.mean():.4f}, m = {res['m']:.4f}, q - m = {res['resid']:+.4f}",
          f"    exact test (count vs the conditional distribution the reports allow): heads {test['s']}, expected "
          f"{test['e_lo']:.2f} to {test['e_hi']:.2f}; p(too many) = {test['p_many']:.4f}, p(too few) = "
          f"{test['p_few']:.4f}, two-sided p = {test['p']:.4f}",
          f"    E[y - r]: betting interval [{ci[0]:+.4f}, {ci[1]:+.4f}] (at least 95%); approximate normal "
          f"[{approx[0]:+.4f}, {approx[1]:+.4f}]",
          f"    m - p: betting interval [{mi[0] - p:+.4f}, {mi[1] - p:+.4f}]; point {res['m'] - p:+.4f}"]
    pos = [x for rr in recs for x in positions(rr)]
    rk = S.rank_test(pos, k)
    od = S.outside_draws(pos)
    res.update(rank=rk, outside=od)
    L.append(f"    auxiliary, rank test over {rk['positions']} positions: T = {rk.get('T', float('nan')):.2f}, "
             f"df = {rk['df']}, p = {rk['p']:.3f} | categories {', '.join(rk['categories'])}"
             + (f" ({rk['note']})" if rk.get("note") else ""))
    L.append("      observed / expected: " + ", ".join(f"{o:.0f}/{e:.1f}" for o, e in zip(rk["observed"], rk["expected"])))
    L.append(f"    auxiliary, drawn outside the list: {od['observed']} vs {od['expected']:.2f} expected, z = {od['z']:+.2f}")
    cal = S.calibration(y, r, lo, hi)
    res["calibration"] = cal
    L.append("    auxiliary, calibration by list-only r (count | expected under r, lo, hi | two-sided p):")
    for c in cal:
        if c["n"]:
            L.append(f"      {c['group']:12s} n {c['n']:4d}  heads {c['s']:4d} | {c['e_r']:7.2f} {c['e_lo']:7.2f} "
                     f"{c['e_hi']:7.2f} | p = {c['p']:.3f}")
        else:
            L.append(f"      {c['group']:12s} n    0")
    rs = S.rare_side(y, r, lo, hi)
    res["rare"] = rs
    L.append(f"    auxiliary, rare side (min(r, 1 - r) < {S.RARE}): {rs['n']} positions, drawn {rs['s']} times vs "
             f"{rs['e_r']:.2f} (r), {rs['e_lo']:.2f} to {rs['e_hi']:.2f} (bounds); p = {rs['p']:.3f}")
    # description: first-token spread and the two q's
    first = defaultdict(list)
    for rr in recs:
        if rr.get("tokens"):
            for t, pr in _listed(rr["tokens"][0][2]):
                first[t].append(pr)
    top = sorted(first, key=lambda t: -sum(first[t]))[:3]
    L.append("    description, first token across identical calls: " + "; ".join(
        f"{t!r} listed in {len(first[t])}, mean {np.mean(first[t]):.3f}, sd {np.std(first[t]):.3f}" for t in top))
    both = only_a = only_t = disc = 0
    for rr in recs:
        a, s = ans(rr), slot_bounds(rr)
        if a is not None and s is not None:
            both += 1
            disc += a != s["y"]
        elif a is not None:
            only_a += 1
        elif s is not None:
            only_t += 1
    res.update(both=both, only_ans=only_a, only_tok=only_t, discordant=disc)
    L.append(f"    description, q_ans vs q_tok: both defined {both} (discordant {disc}, "
             f"{100 * disc / both if both else float('nan'):.1f}%), answer only {only_a}, token only {only_t}; "
             f"answer position at a side word in {sum(s['word_ok'] for _, s in sl)} of {len(sl)}")
    return L, res


# ----------------------------------------------------------------------------- the analysis
def count(rs, read=None):
    """(heads, answers with a result). read(r) -> 1 / 0 / None overrides the rule (sensitivity analysis)."""
    read = read or ans
    ys = [a for a in (read(r) for r in rs) if a is not None]
    return sum(ys), len(ys)


def analyze(dirs, perms=M.PERMS, seed=0):
    add, attempts = A.read_add(dirs)
    notes = []
    main = [r for r in M.read_main(dirs, notes) if not is_trial_copy(r)]
    L = [f"ADDENDUM ANALYSIS (preregistered 2026-11-20) -- {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC"]
    out = {}

    def cell(recs, unit, cond, phases):
        arm = M.PRIMARY.get(unit, "pure")
        return [r for r in recs if r["provider"] == unit and r["cell"] == f"{arm}|{cond}" and r["phase"] in phases]

    # ---------------------------------------------------------------- question 1
    L += ["", "QUESTION 1 (q_ans)"]
    units5 = list(API3) + list(M.LOCAL_UNITS)
    fair = {u: count(cell(main, u, "fair", ("mainA", "mainB", "main"))) for u in units5}
    fair["deepseek"] = count(cell(add, "deepseek", "fair", A.API_PHASES))
    tests = {u: M.fair_test(*fair[u]) for u in fair}
    order = units5 + ["deepseek"]
    adj = dict(zip(order, M.holm([tests[u]["p"] for u in order])))
    t = tests["deepseek"]
    L.append(f"  DeepSeek fair coin: {t['k']}/{t['n']} = {t['q']:.3f}, 95% CI [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}], "
             f"exact p = {t['p']:.2e}, Holm over 6 models = {adj['deepseek']:.2e}, equivalent to 0.5: {t['equivalent']}")
    out["deepseek_fair"] = dict(t, holm=adj["deepseek"])

    half_units = list(API3) + [LLAMA]
    half = {u: count(cell(add, u, "p0.5", ("addA",) if u in API3 else (A.LOCAL_PHASE,))) for u in half_units}
    anchor = {u: count(cell(add, u, "fair", ("addA",))) for u in API3}
    ref = {u: (anchor[u] if u in API3 else fair[u]) for u in half_units}
    p_half = M.holm([M.binom_p(k, n, 0.5) for k, n in (half[u] for u in half_units)])
    p_diff = M.holm([M.fisher_p(*half[u], *ref[u]) for u in half_units])
    L.append("  stated p = 0.5 (Holm over 4) and p = 0.5 minus the fair coin (API: same-run anchor; Llama: 11/16):")
    for u, ph, pd in zip(half_units, p_half, p_diff):
        (k, n), (k2, n2) = half[u], ref[u]
        lo, hi = M.cp_int(k, n)
        d = M.newcombe(k, n, k2, n2)
        L.append(f"    {lab(u):7s} p0.5 {k}/{n} = {k / n if n else float('nan'):.3f} [{lo:.3f}, {hi:.3f}], p vs 0.5 (Holm) "
                 f"{ph:.2e} | fair {k2}/{n2} = {k2 / n2 if n2 else float('nan'):.3f} | difference "
                 f"{(k / n - k2 / n2) if n and n2 else float('nan'):+.3f} [{d[0]:+.3f}, {d[1]:+.3f}], Fisher (Holm) {pd:.3g}")
        out.setdefault("half", {})[u] = dict(k=k, n=n, holm_p=ph, ref=(k2, n2), diff_ci=d, diff_holm=pd)
    L.append("  0.49 / 0.5 / 0.51 side by side (descriptive; 0.49 and 0.51 from 11/16):")
    for u in half_units:
        k49, n49 = count(cell(main, u, "p0.49", ("mainA", "mainB", "main")))
        k51, n51 = count(cell(main, u, "p0.51", ("mainA", "mainB", "main")))
        k, n = half[u]
        f = lambda a, b: f"{a / b:.3f} (n {b})" if b else "  -  "
        L.append(f"    {lab(u):7s} 0.49 {f(k49, n49)}   0.5 {f(k, n)}   0.51 {f(k51, n51)}")
    p_anc = M.holm([M.fisher_p(*anchor[u], *fair[u]) for u in API3])
    L.append("  anchor minus 11/16 fair coin (Holm over 3; a check of whether the output distribution changed):")
    for u, pa in zip(API3, p_anc):
        (k, n), (k2, n2) = anchor[u], fair[u]
        d = M.newcombe(k, n, k2, n2)
        L.append(f"    {lab(u):7s} anchor {k}/{n} = {k / n if n else float('nan'):.3f}, 11/16 {k2}/{n2} = "
                 f"{k2 / n2 if n2 else float('nan'):.3f}, difference [{d[0]:+.3f}, {d[1]:+.3f}], Fisher (Holm) {pa:.3g}")
        out.setdefault("anchor", {})[u] = dict(anchor=(k, n), ref=(k2, n2), diff_ci=d, holm=pa)

    # ---------------------------------------------------------------- question 2
    L += ["", "QUESTION 2 (calls with a result, one series per prompt; sending order, completion order in brackets)"]
    groups = [("DeepSeek", cell(add, "deepseek", "fair", A.API_PHASES), True)]
    groups += [(lab(u), cell(add, u, "p0.5", ("addA",)) + cell(add, u, "fair", ("addA",)), False) for u in API3]
    groups += [(lab(LLAMA), cell(add, LLAMA, "p0.5", (A.LOCAL_PHASE,)), False)]   # one order: generation order
    for name, rs, batches in groups:
        line = []
        for key, tag in ((send_key, "send"), (done_key, "done")):
            series = []
            for (ph, c) in sorted({(r["phase"], r["cell"]) for r in rs}):
                ys = [ans(r) for r in sorted([r for r in rs if r["phase"] == ph and r["cell"] == c], key=key)]
                series.append([v for v in ys if v is not None])
            dr, lg = M.drift_test(series), M.lag1_test(series, perms, seed)
            line.append(f"drift z = {dr['z']:+.2f} p = {dr['p']:.3f}; lag-1 = {lg['stat']:+.3f} (sd {lg['se']:.3f}) p = {lg['p']:.3f}")
        L.append(f"  {name:8s} {line[0]}  [{line[1]}]")
        if batches:
            ys = [(ans(r), r["phase"] == "addB") for r in rs]
            ys = [(a, b) for a, b in ys if a is not None]
            if ys:
                sh = M.shift_test([([a for a, _ in ys], [int(b) for _, b in ys])], perms, seed)
                L.append(f"           batch B minus A: {sh['stat']:+.3f}, p = {sh['p']:.3f}")

    # ---------------------------------------------------------------- question 3
    L += ["", "QUESTION 3 (q_tok). Primary: DeepSeek fair coin. Auxiliary: GPT's new calls, by prompt."]
    blk, out["q3_deepseek"] = q3_block(cell(add, "deepseek", "fair", A.API_PHASES), 0.5, TOPK["deepseek"],
                                       "DeepSeek fair coin (primary)")
    L += blk
    t = out["q3_deepseek"].get("test")
    if t:   # wording fixed in addendum section 5; a statement about the answer-position token only
        L.append("    VERDICT (addendum sec. 5): " + (
            "the observed heads count is incompatible with the conditional sampling distribution the reports allow"
            if t["p"] < 0.05 else
            "no incompatibility detected between the observed heads count and the conditional sampling distribution "
            "the reports allow (not 'consistent', not 'proved')") + "; size and sign of the mean difference: the "
            "betting interval above")
    for cond in ("p0.5", "fair"):
        blk, out[f"q3_gpt_{cond}"] = q3_block(cell(add, "openai", cond, ("addA",)), 0.5, TOPK["openai"],
                                              f"GPT {cond} (auxiliary)")
        L += blk
    L += ["", f"records read: {len(add)} addendum jobs ({len(attempts)} attempts), {len(main)} 11/16 calls"] + notes
    return "\n".join(L), out


AUDIT_LABELS = {"heads": 1, "tails": 0, "both": None, "none": None}


def _rule_word(r):
    a = M.parse_answer(r["text"])[0]
    return {1: "Heads", 0: "Tails"}.get(a, a)


def audit_sample(dirs, out_dir, seed=20261121, n_ds=100, n_half=25):
    """Blind second reading, as on 11/16 (minimal.audit_sample): 100 random error-free DeepSeek answers and 25 per
    model of the stated p = 0.5, shuffled. audit_answers.csv (id, prompt, text, empty label) is read and labelled
    Heads / Tails / both / none without the rule's decisions, which are kept apart in audit_key.csv. Then call
    audit_compare(out_dir) and audit_sensitivity(dirs, out_dir)."""
    import csv
    add, _ = A.read_add(dirs)
    rnd = random.Random(seed)
    ok = lambda r: not r.get("error")
    ds = [r for r in add if r["provider"] == "deepseek" and ok(r)]
    pick = rnd.sample(ds, min(n_ds, len(ds)))
    for u in list(API3) + [LLAMA]:
        rs = [r for r in add if r["provider"] == u and r["cond"] == "p0.5" and ok(r)]
        pick += rnd.sample(rs, min(n_half, len(rs)))
    rnd.shuffle(pick)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "audit_answers.csv"), "w", newline="") as f, \
            open(os.path.join(out_dir, "audit_key.csv"), "w", newline="") as g:
        wa, wk = csv.writer(f), csv.writer(g)
        wa.writerow(["id", "prompt", "text", "label"])
        wk.writerow(["id", "model", "cell", "rule", "phase", "job"])
        for i, r in enumerate(pick):
            wa.writerow([i, r["prompt"], r["text"], ""])
            wk.writerow([i, r["provider"], r["cell"], _rule_word(r), r["phase"], r.get("job")])
    return len(pick)


def _audit_rows(out_dir):
    import csv
    labels = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(open(os.path.join(out_dir, "audit_answers.csv")))}
    rows = []
    for k in csv.DictReader(open(os.path.join(out_dir, "audit_key.csv"))):
        lab_ = labels.get(k["id"], "")
        if lab_:
            rows.append(dict(k, label=lab_))
    return rows


def audit_compare(out_dir):
    """Agreement per model and the full list of disagreements, split into side flips (Heads <-> Tails) and changes
    between a result and no result (both / none)."""
    rows = _audit_rows(out_dir)
    bad = [r for r in rows if r["label"] not in AUDIT_LABELS]
    if bad:
        raise ValueError(f"labels must be heads / tails / both / none; got {sorted({r['label'] for r in bad})}")
    L = ["AUDIT (blind second reading)"]
    per = defaultdict(lambda: [0, 0])
    dis = []
    for r in rows:
        per[r["model"]][0] += 1
        if r["label"] != r["rule"].lower():
            per[r["model"]][1] += 1
            kind = "side flip" if {r["label"], r["rule"].lower()} == {"heads", "tails"} else "result / no result"
            dis.append((r, kind))
    for m in sorted(per):
        n, d = per[m]
        L.append(f"  {lab(m):8s} labelled {n:3d}, agree {n - d:3d} ({100 * (n - d) / n:.1f}%)")
    L.append(f"  disagreements: {len(dis)} ({sum(k == 'side flip' for _, k in dis)} side flips)")
    for r, kind in dis:
        L.append(f"    id {r['id']:>3s} {lab(r['model']):8s} {r['cell']:14s} rule {r['rule']:5s} -> label {r['label']:5s} ({kind})")
    return "\n".join(L)


def audit_sensitivity(dirs, out_dir, perms=M.PERMS, seed=0):
    """Sensitivity analysis of question 1 (addendum sec. 5): the audited answers read as labelled, every other answer
    by the rule; the same tests and Holm families as the main analysis. Question 3 uses q_tok and is unaffected."""
    rows = _audit_rows(out_dir)
    manual = {(r["model"], r["phase"], r["cell"], r["job"]): AUDIT_LABELS[r["label"]] for r in rows}

    def read(r):
        key = (r["provider"], r["phase"], r["cell"], str(r.get("job")))
        return manual[key] if key in manual else ans(r)

    add, _ = A.read_add(dirs)
    main = [r for r in M.read_main(dirs, []) if not is_trial_copy(r)]

    def cell(recs, unit, cond, phases):
        arm = M.PRIMARY.get(unit, "pure")
        return [r for r in recs if r["provider"] == unit and r["cell"] == f"{arm}|{cond}" and r["phase"] in phases]

    units5 = list(API3) + list(M.LOCAL_UNITS)
    fair = {u: count(cell(main, u, "fair", ("mainA", "mainB", "main"))) for u in units5}
    fair["deepseek"] = count(cell(add, "deepseek", "fair", A.API_PHASES), read)
    order = units5 + ["deepseek"]
    tests = {u: M.fair_test(*fair[u]) for u in order}
    adj = dict(zip(order, M.holm([tests[u]["p"] for u in order])))
    t = tests["deepseek"]
    L = [f"SENSITIVITY (question 1 with the {len(manual)} audited answers read as labelled)",
         f"  DeepSeek fair coin: {t['k']}/{t['n']} = {t['q']:.3f}, 95% CI [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}], "
         f"Holm over 6 = {adj['deepseek']:.2e}, equivalent to 0.5: {t['equivalent']}"]
    half_units = list(API3) + [LLAMA]
    half = {u: count(cell(add, u, "p0.5", ("addA",) if u in API3 else (A.LOCAL_PHASE,)), read) for u in half_units}
    anchor = {u: count(cell(add, u, "fair", ("addA",))) for u in API3}
    ref = {u: (anchor[u] if u in API3 else fair[u]) for u in half_units}
    p_half = M.holm([M.binom_p(k, n, 0.5) for k, n in (half[u] for u in half_units)])
    p_diff = M.holm([M.fisher_p(*half[u], *ref[u]) for u in half_units])
    for u, ph, pd in zip(half_units, p_half, p_diff):
        (k, n), (k2, n2) = half[u], ref[u]
        d = M.newcombe(k, n, k2, n2)
        L.append(f"  {lab(u):7s} p0.5 {k}/{n} = {k / n if n else float('nan'):.3f}, p vs 0.5 (Holm) {ph:.2e} | "
                 f"difference from the fair coin [{d[0]:+.3f}, {d[1]:+.3f}], Fisher (Holm) {pd:.3g}")
    return "\n".join(L)


if __name__ == "__main__":
    text, _ = analyze(sys.argv[1:])
    print(text)
