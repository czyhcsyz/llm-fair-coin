"""Simulation checks of the addendum statistics (coin_add_stats.py), run before any addendum data were collected.

Three kinds of check:
  1. Error rates and coverage: every replicate draws new outcomes from the true probabilities and reruns the whole
     question-3 pipeline. Reported with Clopper-Pearson 95% Monte Carlo intervals. A conservative procedure may sit
     well below 5% false positives and above 95% coverage; the check is for excess false positives or
     undercoverage.
  2. Boundary inputs: fixed, constructed data sets (zero events, all heads, n = 0 or 1, no side listed, sparse rank
     categories), checked for finite, sensible output.
  3. Power: samplers that truncate the reported distribution, with stated strength, sample size and missing mass.

Run:  python validate_add.py [replicates]
"""
import math
import sys

import numpy as np
from scipy import stats

import coin_add_stats as S

N = 760                     # about the number of DeepSeek fair-coin answer positions expected (1,000 x 0.76)


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


def fmt(k, n):
    lo, hi = cp(k, n)
    return f"{k / n:6.3f} [{lo:.3f}, {hi:.3f}]"


# ----------------------------------------------------------------------------- scenarios (true r, lo, hi, list r)
def complete(r):
    return r, r.copy(), r.copy(), list(r)


def sc_complete(rng):
    """Faithful sampling, complete report; r mostly high, as GPT's fair coin."""
    r = np.where(rng.random(N) < 0.85, rng.beta(60, 1.5, N), rng.beta(2, 2, N))
    return complete(r)


def sc_concentrated(rng):
    """Faithful, complete, r = 0.001 everywhere: zero events in about 47% of replicates (not forced)."""
    return complete(np.full(N, 0.001))


def sc_concentrated_high(rng):
    """Faithful, complete, r = 0.999 everywhere."""
    return complete(np.full(N, 0.999))


def sc_empty_bins(rng):
    """Faithful, complete, r only 0.9 or 0.99: four of the six calibration bins are empty."""
    return complete(np.where(rng.random(N) < 0.5, 0.9, 0.99))


def sc_minority_outside(rng):
    """Heads (the minority, true 0.004) is not in the list: a = 0, b = 0.95, u = 0.05; list-only r = 0."""
    a, b, u = np.zeros(N), np.full(N, 0.95), np.full(N, 0.05)
    true = np.full(N, 0.004)
    return true, a / (a + b + u), (a + u) / (a + b + u), [0.0] * N


def sc_inside(rng):
    """Incomplete list, u = 0.2, half of u on each side: the true r lies strictly inside [lo, hi]."""
    t = rng.beta(8, 2, N)
    a, b, u = 0.8 * t, 0.8 * (1 - t), np.full(N, 0.2)
    true = (a + 0.1) / (a + b + u)
    return true, a / (a + b + u), (a + u) / (a + b + u), list(a / (a + b))


def sc_mixed_spread(rng):
    """Null configuration: half the positions at 0.01, half at 0.99, sampled faithfully."""
    return complete(np.where(np.arange(N) % 2 == 0, 0.01, 0.99))


NULLS = [("complete, r mostly high", sc_complete), ("r = 0.001 (zero events not forced)", sc_concentrated),
         ("r = 0.999", sc_concentrated_high), ("empty calibration bins", sc_empty_bins),
         ("minority side outside the list", sc_minority_outside), ("true r strictly inside the bounds", sc_inside),
         ("half 0.01, half 0.99", sc_mixed_spread)]


def error_rates(reps, seed=1):
    print("1. ERROR RATES AND COVERAGE (faithful sampling; each replicate draws new outcomes)")
    print(f"   n = {N} answer positions, {reps} replicates; Monte Carlo 95% intervals in brackets")
    print(f"   {'scenario':38s} {'primary test p<.05':>24s} {'interval covers 0':>24s} {'normal covers 0':>24s} "
          f"{'any calibration bin':>24s} {'rare side p<.05':>24s}")
    rng = np.random.default_rng(seed)
    for name, f in NULLS:
        rej = cov = ncov = calrej = rarerej = rare_n = 0
        for _ in range(reps):
            true, lo, hi, rl = f(rng)
            y = (rng.random(N) < true).astype(int)
            rej += S.pb_box_test(y, lo, hi)["p"] < 0.05
            L, U = S.residual_interval(y, lo, hi)
            cov += L <= 0 <= U                       # the true mean residual E[y - r_true] is 0
            rsub = np.array([v for v in rl])
            nl, nu = S.normal_interval(y - rsub)
            ncov += (nl <= 0 <= nu) if nl == nl else 0
            cal = [c for c in S.calibration(y, rl, lo, hi) if c["n"]]
            calrej += any(c["p"] < 0.05 for c in cal)
            rs = S.rare_side(y, rl, lo, hi)
            if rs["n"]:
                rare_n += 1
                rarerej += rs["p"] < 0.05
        print(f"   {name:38s} {fmt(rej, reps):>24s} {fmt(cov, reps):>24s} {fmt(ncov, reps):>24s} "
              f"{fmt(calrej, reps):>24s} {fmt(rarerej, rare_n) if rare_n else '-':>24s}")
    print("   note: 'normal covers 0' uses the list-only r; it is the auxiliary approximate interval.")
    print("   note: 'any calibration bin' is the chance that at least one bin has p < .05 (bins are diagnostics).")


def rank_null(reps, seed=2, calls=100, length=40):
    print("\n   rank test and outside-list count under faithful sampling (calls x positions, peaked lists):")
    rng = np.random.default_rng(seed)
    for k in (5, 20):
        rej = orej = done = 0
        for _ in range(reps):
            m = calls * length
            w = rng.dirichlet(np.full(k + 1, 0.15), size=m)          # k listed tokens + outside mass
            listed = -np.sort(-w[:, :k], axis=1)
            full = np.concatenate([listed, w[:, k:]], axis=1)
            j = (rng.random(m)[:, None] > np.cumsum(full, axis=1)).sum(1)
            j = np.minimum(j, k)
            pos = [(list(full[i, :k]), int(j[i]) + 1 if j[i] < k else None) for i in range(m)]
            rt = S.rank_test(pos, k)
            if rt["p"] == rt["p"]:
                done += 1
                rej += rt["p"] < 0.05
            orej += S.outside_draws(pos)["p"] < 0.05
        print(f"   top {k:2d}: rank test p<.05 {fmt(rej, done) if done else '-'} over {done} tested; "
              f"outside-list z p<.05 {fmt(orej, reps)}")


# ----------------------------------------------------------------------------- boundary inputs
def boundary():
    print("\n2. BOUNDARY INPUTS (constructed data sets)")

    def show(name, y, lo, hi, rl):
        t = S.pb_box_test(y, lo, hi)
        ci = S.residual_interval(y, lo, hi)
        mi = S.mean_interval(lo, hi)
        cal = S.calibration(y, rl, lo, hi)
        rs = S.rare_side(y, rl, lo, hi)
        ok = all(np.isfinite([t["p"], ci[0], ci[1], mi[0], mi[1]])) if len(y) else True
        print(f"   {name:44s} n {len(y):4d} heads {int(np.sum(y)):4d} | test p {t['p']:.3f} | interval "
              f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | mean [{mi[0]:.4f}, {mi[1]:.4f}] | bins "
              f"{sum(c['n'] > 0 for c in cal)} | rare n {rs['n']} p {rs['p']:.3f} | finite {ok}")

    z = np.zeros(N, int)
    show("r = 0.001, all tails (zero events)", z, np.full(N, 0.001), np.full(N, 0.001), [0.001] * N)
    show("r = 1, all heads", np.ones(N, int), np.ones(N), np.ones(N), [1.0] * N)
    show("r = 0, all tails", z, np.zeros(N), np.zeros(N), [0.0] * N)
    show("no side listed anywhere (lo 0, hi 1)", (np.arange(N) % 3 == 0).astype(int), np.zeros(N), np.ones(N),
         [None] * N)
    show("n = 1", np.array([1]), np.array([0.9]), np.array([0.9]), [0.9])
    show("n = 0", np.array([], int), np.array([]), np.array([]), [])
    show("r = 0.001, 3 heads where 0.76 are expected", np.r_[np.ones(3, int), np.zeros(N - 3, int)],
         np.full(N, 0.001), np.full(N, 0.001), [0.001] * N)
    pos = [([0.999, 0.0005, 0.0003, 0.0001, 0.0001], 1)] * 200
    rt = S.rank_test(pos, 5)
    print(f"   rank test, almost all mass on rank 1: categories {rt['categories']}, T {rt['T']:.3f}, df {rt['df']}, "
          f"p {rt['p']}, {rt.get('note', '')}")
    print(f"   rank test, no positions: {S.rank_test([], 20)}")


# ----------------------------------------------------------------------------- power
def truncate(r, top_p):
    """Sampler that keeps the most likely tokens until their mass reaches top_p (renormalised); reports r."""
    keep_minor = np.maximum(r, 1 - r) < top_p
    return np.where(keep_minor, r, (r >= 0.5).astype(float))


def power(reps, seed=3):
    print("\n3. POWER: the sampler truncates; the API reports the untruncated probabilities")
    rng = np.random.default_rng(seed)
    cases = [
        ("strong control: r = 0.9, top-p 0.85, complete list", lambda: np.full(N, 0.9), 0.85, 0.0),
        ("r uniform on [0.9, 0.99], top-p 0.95, complete", lambda: rng.uniform(0.9, 0.99, N), 0.95, 0.0),
        ("r mostly high (as GPT), top-p 0.95, complete", lambda: sc_complete(rng)[0], 0.95, 0.0),
        ("r uniform on [0.9, 0.99], top-p 0.95, u = 0.05 missing", lambda: rng.uniform(0.9, 0.99, N), 0.95, 0.05),
        ("r = 0.99, top-p 0.995 (missing mass 0.01 covers it)", lambda: np.full(N, 0.99), 0.995, 0.01),
    ]
    print(f"   n = {N}, {reps} replicates")
    for name, gen, top_p, u in cases:
        det = idet = 0
        for _ in range(reps):
            r = gen()
            draw = truncate(r, top_p)
            y = (rng.random(N) < draw).astype(int)
            if u:
                a, b = r * (1 - u), (1 - r) * (1 - u)          # the list misses u, split in proportion
                lo, hi = a / (a + b + u), (a + u) / (a + b + u)
            else:
                lo = hi = r
            det += S.pb_box_test(y, lo, hi)["p"] < 0.05
            L, U = S.residual_interval(y, lo, hi)
            idet += not (L <= 0 <= U)
        print(f"   {name:56s} test detects {fmt(det, reps)}; interval excludes 0 {fmt(idet, reps)}")


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    error_rates(reps)
    rank_null(max(200, reps // 4))
    boundary()
    power(max(500, reps // 4))
