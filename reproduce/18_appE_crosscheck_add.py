"""Appendix E: cross-check of the second run's core numbers with implementations independent of the frozen analysis code.

What is re-implemented here, and against what:
  Q1      counts re-read from the raw JSONL files (the frozen parsing rule defines the answer, so it is reused);
          exact binomial and Fisher p-values by exact integer arithmetic; Clopper-Pearson and Newcombe intervals
          and Holm by statsmodels.
  Q3      the bounds [lo, hi] at the answer position from the raw tokens (the frozen rule fixes which position);
          the Poisson-binomial tails by the characteristic-function method (Hong 2013) and by Monte Carlo;
          the betting bounds by a fresh grid implementation and by the authors' reference code (confseq, with the
          same bets plugged in), plus confseq's default predictable-mixture sequence for context;
          the every-token rank statistic.
  Coverage at the observed data: draws simulated from the reported probabilities at the 863 DeepSeek answer
          positions, checking the error rate of the primary test and the coverage of the betting interval.
Run: python3 reproduce/18_appE_crosscheck_add.py (after 00_preregistered_analyses.py). The comparison with the
authors' reference code needs the confseq package; set CONFSEQ_PATH to its source directory if it is not installed."""
import glob
import json
import math
import os
import pickle
import re
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RUN1, RUN2, OUT as OUT_DIR  # noqa: E402  (also puts frozen/ on the import path)
import coin_add as A                      # noqa: E402  (record selection: latest file per phase, first success per job)
import coin_add_analysis as AA            # noqa: E402
import coin_add_stats as S                # noqa: E402
import minimal as M                       # noqa: E402
from analysis_final import is_trial_copy  # noqa: E402

DIRS = [RUN2,
        RUN1]
OUT = pickle.load(open(os.path.join(OUT_DIR, "analysis_add_out.pkl"), "rb"))
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def agree(name, mine, frozen, tol):
    d = max(abs(a - b) for a, b in zip(np.atleast_1d(mine), np.atleast_1d(frozen)))
    say(f"  {name:58s} independent {np.round(np.atleast_1d(mine), 6).tolist()}  frozen "
        f"{np.round(np.atleast_1d(frozen), 6).tolist()}  |diff| {d:.1e}  {'OK' if d <= tol else 'MISMATCH'}")
    return d <= tol


# ----------------------------------------------------------------------------- exact tests by integer arithmetic
def binom_two_sided(k, n, p):
    """Exact two-sided binomial p-value, 'minimum likelihood' convention (as R and scipy), in exact rationals."""
    p = Fraction(p).limit_denominator(10 ** 6)
    pmf = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    cut = pmf[k] * (1 + Fraction(1, 10 ** 7))
    return float(sum(x for x in pmf if x <= cut))


def fisher_two_sided(k1, n1, k2, n2):
    """Exact two-sided Fisher p-value (sum of tables no more likely than the observed one), integer arithmetic."""
    K, N = k1 + k2, n1 + n2
    lo, hi = max(0, K - n2), min(K, n1)
    w = {x: math.comb(n1, x) * math.comb(n2, K - x) for x in range(lo, hi + 1)}
    tot = sum(w.values())
    cut = Fraction(w[k1]) * (1 + Fraction(1, 10 ** 7))
    return float(Fraction(sum(v for v in w.values() if v <= cut), tot))


# ----------------------------------------------------------------------------- Q1
def q1():
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint
    say("Q1: counts from the raw files; tests by independent implementations")
    add, _ = A.read_add(DIRS)
    main = [r for r in M.read_main(DIRS, []) if not is_trial_copy(r)]
    read = lambda r: M.parse_answer(r["text"])[0]

    def count(recs):
        ys = [read(r) for r in recs if not r.get("error")]
        return sum(1 for y in ys if y == 1), sum(1 for y in ys if y in (0, 1))
    cell = lambda recs, u, cond, phases: [r for r in recs if r["provider"] == u and r["phase"] in phases
                                          and r["cell"] == f"{M.PRIMARY.get(u, 'pure')}|{cond}"]
    units5 = ["openai", "anthropic", "google", "llama3.1-8b-instruct", "qwen2.5-7b-instruct"]
    fair = {u: count(cell(main, u, "fair", ("mainA", "mainB", "main"))) for u in units5}
    fair["deepseek"] = count(cell(add, "deepseek", "fair", ("addA", "addB")))
    ok = True
    k, n = fair["deepseek"]
    d = OUT["deepseek_fair"]
    ok &= agree("DeepSeek fair: heads, answers", [k, n], [d["k"], d["n"]], 0)
    ok &= agree("DeepSeek fair: 95% Clopper-Pearson", proportion_confint(k, n, 0.05, "beta"), d["ci95"], 1e-9)
    ps = {u: binom_two_sided(*fair[u], 0.5) for u in fair}
    ok &= agree("DeepSeek fair: exact p (log10)", math.log10(ps["deepseek"]), math.log10(d["p"]), 1e-6)
    order = units5 + ["deepseek"]
    holm = dict(zip(order, multipletests([ps[u] for u in order], method="holm")[1]))
    ok &= agree("DeepSeek fair: Holm over 6 (log10)", math.log10(holm["deepseek"]), math.log10(d["holm"]), 1e-6)
    half_units = ["openai", "anthropic", "google", "llama3.1-8b-instruct"]
    half = {u: count(cell(add, u, "p0.5", ("addA",) if u != "llama3.1-8b-instruct" else ("addL",))) for u in half_units}
    anchor = {u: count(cell(add, u, "fair", ("addA",))) for u in half_units[:3]}
    ref = {u: anchor.get(u, fair[u]) for u in half_units}
    hp = multipletests([binom_two_sided(*half[u], 0.5) for u in half_units], method="holm")[1]
    hd = multipletests([fisher_two_sided(*half[u], *ref[u]) for u in half_units], method="holm")[1]
    for u, a, b in zip(half_units, hp, hd):
        f = OUT["half"][u]
        ok &= agree(f"{u} p0.5: heads, answers; reference heads, answers", [*half[u], *ref[u]], [f["k"], f["n"], *f["ref"]], 0)
        ok &= agree(f"{u} p0.5: Holm p vs 0.5 (log10)", math.log10(a), math.log10(f["holm_p"]), 1e-6)
        nc = confint_proportions_2indep(half[u][0], half[u][1], ref[u][0], ref[u][1], method="newcomb", compare="diff")
        ok &= agree(f"{u} p0.5: Newcombe interval for the difference", nc, f["diff_ci"], 1e-9)
        ok &= agree(f"{u} p0.5: Fisher Holm (log10)", math.log10(b), math.log10(f["diff_holm"]), 1e-6)
    return ok


# ----------------------------------------------------------------------------- Q3: bounds from the raw tokens
PIECE = re.compile(r"([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)")


def side_of(letters):
    w = letters.lower()
    return 1 if "heads".startswith(w) else 0 if "tails".startswith(w) else None


def bounds_fresh(rec):
    s = M.openai_slot(rec.get("tokens"), "answer")   # the frozen rule decides which position is the answer
    if s is None:
        return None
    tok, _, alts = rec["tokens"][s["k"]]
    lead = PIECE.fullmatch(tok).group(1)
    seen, a, b, tot = set(), 0.0, 0.0, 0.0
    for t, lp in alts:
        if t in seen:
            continue
        seen.add(t)
        pr = math.exp(lp) if lp > -9000 else 0.0
        tot += pr
        m = PIECE.fullmatch(t)
        if m and m.group(1) == lead:
            sd = side_of(m.group(2))
            a += pr * (sd == 1)
            b += pr * (sd == 0)
    u = max(0.0, 1.0 - tot)
    y = side_of(PIECE.fullmatch(tok).group(2))
    return y, a / (a + b + u), (a + u) / (a + b + u), (a / (a + b) if a + b > 0 else None)


def pb_tails_cf(p, s):
    """P(S >= s) and P(S <= s) for a Poisson-binomial S, by the discrete Fourier transform of its
    characteristic function (Hong 2013): pmf_k = (1/(n+1)) sum_l exp(-i w l k) prod_j (1 - p_j + p_j exp(i w l))."""
    p = np.asarray(p, float)
    n = len(p)
    w = 2 * np.pi / (n + 1)
    ls = np.arange(n + 1)
    z = np.exp(1j * w * ls)
    logcf = np.sum(np.log((1 - p)[None, :] + p[None, :] * z[:, None]), axis=1)
    pmf = np.real(np.fft.fft(np.exp(logcf))) / (n + 1)
    pmf = np.clip(pmf, 0, None)
    pmf /= pmf.sum()
    return pmf[s:].sum(), pmf[:s + 1].sum()


def pb_tails_mc(p, s, reps=2_000_000, seed=1):
    rng = np.random.default_rng(seed)
    p = np.asarray(p, float)
    ge = le = 0
    for _ in range(reps // 100_000):
        sums = (rng.random((100_000, len(p))) < p).sum(axis=1)
        ge += (sums >= s).sum()
        le += (sums <= s).sum()
    return ge / reps, le / reps


# ----------------------------------------------------------------------------- Q3: betting bounds, fresh grid version
def lambdas_fresh(x, alpha):
    """Predictable plug-in bets of Waudby-Smith & Ramdas (2024) for a fixed-n interval, truncated at 0.75."""
    n = len(x)
    out, s, ss, mus = np.empty(n), 0.0, 0.25, []
    for t in range(n):                        # sigma^2_{t-1} uses x_1..x_{t-1} only
        sig2 = ss / (t + 1)
        out[t] = min(math.sqrt(2 * math.log(1 / alpha) / (n * sig2)), 0.75)
        s += x[t]
        mu_t = (0.5 + s) / (t + 2)            # mean estimate including x_t, for the next variance term
        ss += (x[t] - mu_t) ** 2
    return out


def lower_bound_grid(x, alpha, step=1e-6):
    """Smallest m on a grid with log K_n(m) < log(1/alpha), K_n(m) = prod(1 + lambda_t (x_t - m))."""
    lam = lambdas_fresh(x, alpha)
    thr = math.log(1 / alpha)
    logk = lambda m: np.sum(np.log1p(lam[None, :] * (x[None, :] - m[:, None])), axis=1)
    grid = np.arange(0, 1 + step, 1e-3)
    inside = np.nonzero(logk(grid) < thr)[0]
    if not len(inside):
        return 1.0
    hi = grid[inside[0]]
    fine = np.arange(max(0, hi - 1e-3), hi + step, step)
    return fine[np.nonzero(logk(fine) < thr)[0][0]]


def confseq_bounds(x, alpha):
    """The authors' reference code with the same bets plugged in (grid of 1/20000, their conservative padding)."""
    try:
        if os.environ.get("CONFSEQ_PATH"):
            sys.path.insert(0, os.environ["CONFSEQ_PATH"])
        from confseq.betting import betting_lower_cs
    except ImportError:
        return None
    lam = lambdas_fresh(x, alpha)
    same = betting_lower_cs(x, lambdas_fns=[lambda xx, m: lam], alpha=alpha, breaks=20000,
                            trunc_scale=0.75, m_trunc=False)[-1]
    default = betting_lower_cs(x, alpha=alpha, breaks=20000)[-1]   # their default: predictable-mixture sequence
    return same, default


def q3(name, recs, frozen):
    say(f"\nQ3 {name}: bounds from raw tokens; tails and betting bounds by independent methods")
    recs = sorted([r for r in recs if not r.get("error")], key=AA.send_key)
    fr = [AA.slot_bounds(r) for r in recs]
    fb = [bounds_fresh(r) for r in recs]
    keep = [(a, b) for a, b in zip(fr, fb) if a is not None]
    assert all(b is not None for _, b in keep) and sum(b is not None for b in fb) == len(keep)
    y = np.array([b[0] for _, b in keep], float)
    lo = np.array([b[1] for _, b in keep])
    hi = np.array([b[2] for _, b in keep])
    ok = agree("answer positions, heads", [len(y), y.sum()], [frozen["test"]["n"], frozen["test"]["s"]], 0)
    ok &= agree("max |lo - frozen lo|, |hi - frozen hi|, y mismatches",
                [np.max(np.abs(lo - [a["lo"] for a, _ in keep])), np.max(np.abs(hi - [a["hi"] for a, _ in keep])),
                 np.sum(y != [a["y"] for a, _ in keep])], [0, 0, 0], 1e-12)
    s = int(y.sum())
    many_cf, few_cf = pb_tails_cf(hi, s)[0], pb_tails_cf(lo, s)[1]
    ok &= agree("exact test tails, characteristic function", [many_cf, few_cf],
                [frozen["test"]["p_many"], frozen["test"]["p_few"]], 1e-9)
    many_mc, few_mc = pb_tails_mc(hi, s)[0], pb_tails_mc(lo, s)[1]
    ok &= agree("exact test tails, Monte Carlo 2e6 (tolerance 0.002)", [many_mc, few_mc],
                [frozen["test"]["p_many"], frozen["test"]["p_few"]], 0.002)
    xl, xu = (y - hi + 1) / 2, 1 - (y - lo + 1) / 2
    lo_g, up_g = 2 * lower_bound_grid(xl, 0.025) - 1, 2 * (1 - lower_bound_grid(xu, 0.025)) - 1
    ok &= agree("betting interval, fresh grid (step 1e-6)", [lo_g, up_g], frozen["ci"], 5e-6)
    cs_l, cs_u = confseq_bounds(xl, 0.025), confseq_bounds(xu, 0.025)
    if cs_l is None or cs_u is None:
        say("  betting interval, confseq: package not available, comparison skipped")
    else:
        (cl, cdl), (cu, cdu) = cs_l, cs_u
        ok &= agree("betting interval, confseq with the same bets (grid 1e-4)", [2 * cl - 1, 2 * (1 - cu) - 1],
                    frozen["ci"], 2.5e-4)
        say(f"  {'context: confseq default predictable-mixture sequence':58s} "
            f"[{2 * cdl - 1:+.4f}, {2 * (1 - cdu) - 1:+.4f}] (another valid choice of bets; not the preregistered one)")
    return ok, y, lo, hi, keep


def rank_fresh(recs, frozen):
    say("\nQ3 DeepSeek: every-token rank statistic, fresh")
    edges = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 20)]
    Ssum, V = np.zeros(6), np.zeros((6, 6))
    obs, exp_ = np.zeros(6), np.zeros(6)
    for r in recs:
        if r.get("error"):
            continue
        for tok, _, alts in r.get("tokens") or []:
            seen, lst = set(), []
            for t, lp in alts:
                if t not in seen:
                    seen.add(t)
                    lst.append((t, math.exp(lp) if lp > -9000 else 0.0))
            probs = sorted((p for _, p in lst), reverse=True)
            tot = sum(probs)
            if tot > 1:
                probs = [p / tot for p in probs]
            order = sorted(lst, key=lambda z: -z[1])
            rank = next((i + 1 for i, (t, _) in enumerate(order) if t == tok), None)
            pi = np.array([sum(probs[a - 1:b]) for a, b in edges] + [max(0.0, 1 - sum(probs))])
            e = np.zeros(6)
            e[next((j for j, (a, b) in enumerate(edges) if rank and a <= rank <= b), 5)] = 1
            Ssum += e - pi
            V += np.diag(pi) - np.outer(pi, pi)
            obs += e
            exp_ += pi
    T = float(Ssum @ np.linalg.pinv(V, rcond=1e-9) @ Ssum)
    ok = agree("observed by category", obs, frozen["observed"], 0)
    ok &= agree("expected by category", exp_, frozen["expected"], 1e-6)
    ok &= agree("T", T, frozen["T"], 1e-6)
    return ok


def coverage(y, lo, hi, keep, reps=2000, seed=11):
    """Draws simulated at the 863 observed DeepSeek answer positions: true heads probability = list-only r
    (inside [lo, hi]); and the two extremes, true = lo and true = hi."""
    say("\nCoverage at the observed DeepSeek positions (fresh outcomes each replicate)")
    r = np.array([b[3] for _, b in keep])
    rng = np.random.default_rng(seed)
    for label, truth in (("truth = list-only r", r), ("truth = lower bound lo", lo), ("truth = upper bound hi", hi)):
        rej = cov = 0
        for _ in range(reps):
            yy = (rng.random(len(truth)) < truth).astype(float)
            rej += S.pb_box_test(yy, lo, hi)["p"] < 0.05
            ci = S.residual_interval(yy, lo, hi)
            cov += ci[0] <= 0 <= ci[1]
        from statsmodels.stats.proportion import proportion_confint
        rl, rh = proportion_confint(rej, reps, 0.05, "beta")
        cl, ch = proportion_confint(cov, reps, 0.05, "beta")
        say(f"  {label:26s} primary test rejects {rej}/{reps} = {rej / reps:.3f} (Monte Carlo 95% CI [{rl:.3f}, {rh:.3f}]); "
            f"betting interval covers 0 in {cov}/{reps} (Monte Carlo 95% CI [{cl:.3f}, {ch:.3f}])")
    say("  These replicates generate outcomes under the null at the observed probability configuration. They show how the "
        "test and interval behave there (conservatively); they do not show whether the real data contain a small "
        "difference, nor how much of the interval's width is due to conservativeness.")


if __name__ == "__main__":
    allok = q1()
    add, _ = A.read_add(DIRS)
    ds = [r for r in add if r["provider"] == "deepseek" and r["cell"] == "top_p_1|fair"]
    ok, y, lo, hi, keep = q3("DeepSeek fair coin (primary)", ds, OUT["q3_deepseek"])
    allok &= ok
    for cond, key in (("p0.5", "q3_gpt_p0.5"), ("fair", "q3_gpt_fair")):
        g = [r for r in add if r["provider"] == "openai" and r["cell"] == f"top_p_1|{cond}"]
        allok &= q3(f"GPT {cond} (auxiliary)", g, OUT[key])[0]
    allok &= rank_fresh(ds, OUT["q3_deepseek"]["rank"])
    coverage(y, lo, hi, keep)
    say(f"\nALL CROSS-CHECKS {'AGREE' if allok else 'DO NOT ALL AGREE'}")
    open(os.path.join(OUT_DIR, "crosscheck_add_output.txt"), "w").write("\n".join(L) + "\n")
    sys.exit(0 if allok else 1)
