"""Statistics of the preregistration addendum (question 3), written and checked on simulated data before any
addendum data were collected.

Working assumption for every function here: within one model, prompt and setting, calls are independent and
identically distributed (checked, not proved, by the dependence and drift checks of question 2), and each call has
at most one answer position.

At an answer position the API returns a list of tokens. a, b = listed probability of tokens that begin heads /
tails (same lead as the drawn token); u = probability outside the list. The probability that the drawn token
begins heads, given that it begins either side, lies in [lo, hi] = [a / (a+b+u), (a+u) / (a+b+u)]; the list-only
value r = a / (a+b) lies inside. y = 1 if the drawn token begins heads.

Primary test (pb_box_test). Null: given each call's reported list, the drawn side has a heads probability inside
that call's [lo, hi], independently across calls. Statistic S = sum y. P(S >= s) is largest when every
probability is at hi and P(S <= s) when every probability is at lo (S is stochastically increasing in each
probability), so the two exact Poisson-binomial tails at the bounds are conservative one-sided p-values;
p = min(1, 2 min(p_many, p_few)). Verdict wording: p < 0.05 means "the observed heads count is incompatible with
the conditional sampling distribution the reports allow". The null is the whole conditional sampling model
(independent draws, each with a heads probability in its [lo, hi]), not only a zero mean residual, so dependence
between calls can also lead to a rejection. The size and sign of the mean residual come from the primary interval.

Primary interval (wsr_*). One-sided finite-sample bounds for a mean of i.i.d. variables in [0, 1]: the betting
("hedged capital", one-sided) construction of Waudby-Smith & Ramdas (2024, JRSS-B), predictable plug-in bets
lambda_t = min(sqrt(2 log(1/alpha) / (n sigma2_{t-1})), C) with C = 0.75, sigma2_t = (1/4 + sum_{i<=t}
(x_i - mu_i)^2) / (t + 1), mu_i = (1/2 + sum_{j<=i} x_j) / (i + 1). Wealth K_n(m) = prod(1 + lambda_t (x_t - m)) is
a nonnegative martingale at the true mean, so P(K_n(mu) >= 1/alpha) <= alpha (Markov); the bound is the m where
log K_n(m) = log(1/alpha), found by bisection (K_n is decreasing in m because the bets do not depend on m).
Lower bound of E[y - hi] and upper bound of E[y - lo] at alpha = 0.025 each, data in sending order: by the union
bound the pair covers the whole identified range of E[y - r_true] with probability at least 0.95.
"""
import math

import numpy as np

C_BET = 0.75
BINS = [(0.0, 0.02), (0.02, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.98), (0.98, 1.0000001)]
RARE = 0.02


# ----------------------------------------------------------------------------- Poisson-binomial
def pb_pmf(p):
    """Exact pmf of a sum of independent Bernoulli(p_i), by sequential convolution (float64)."""
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for i, q in enumerate(p):
        prev = pmf[:i + 1].copy()
        pmf[:i + 2] = 0.0
        pmf[:i + 1] += prev * (1.0 - q)
        pmf[1:i + 2] += prev * q
    return pmf


def pb_box_test(y, lo, hi):
    """Directional exact test of the count S = sum(y) against probabilities known only to lie in [lo, hi]."""
    y = np.asarray(y, int)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if len(y) == 0:
        return dict(n=0, s=0, p=float("nan"), p_many=float("nan"), p_few=float("nan"), e_lo=0.0, e_hi=0.0)
    s = int(y.sum())
    p_many = float(min(1.0, pb_pmf(hi)[s:].sum()))
    p_few = float(min(1.0, pb_pmf(lo)[:s + 1].sum()))
    return dict(n=len(y), s=s, e_lo=float(lo.sum()), e_hi=float(hi.sum()), p_many=p_many, p_few=p_few,
                p=float(min(1.0, 2 * min(p_many, p_few))))


# ----------------------------------------------------------------------------- betting bounds
def _wsr_bets(x, alpha):
    n = len(x)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(x)) / (t + 1)
    sig2 = (0.25 + np.cumsum((x - mu) ** 2)) / (t + 1)
    prev = np.concatenate([[0.25], sig2[:-1]])
    return np.minimum(np.sqrt(2 * math.log(1 / alpha) / (n * prev)), C_BET)


def wsr_lower(x, alpha=0.025, tol=1e-9):
    """One-sided lower (1 - alpha) bound for the mean of i.i.d. x in [0, 1], in the given order."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    if len(x) == 0:
        return 0.0
    lam = _wsr_bets(x, alpha)
    thr = math.log(1 / alpha)

    def logk(m):
        return float(np.sum(np.log1p(lam * (x - m))))

    if logk(0.0) < thr:
        return 0.0
    a, b = 0.0, 1.0                      # logk(a) >= thr > logk(b) (logk(1) <= 0 since x <= 1)
    while b - a > tol:
        m = 0.5 * (a + b)
        if logk(m) >= thr:
            a = m
        else:
            b = m
    return b


def wsr_upper(x, alpha=0.025, tol=1e-9):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return 1.0 - wsr_lower(1.0 - x, alpha, tol)


def residual_interval(y, lo, hi, alpha_each=0.025):
    """Primary interval for E[y - r_true]: lower bound of E[y - hi], upper bound of E[y - lo] (each in [-1, 1],
    mapped to [0, 1]), alpha_each per side."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    if len(y) == 0:
        return (float("nan"), float("nan"))
    low = 2 * wsr_lower((y - hi + 1) / 2, alpha_each) - 1
    up = 2 * wsr_upper((y - lo + 1) / 2, alpha_each) - 1
    return (low, up)


def mean_interval(lo, hi, alpha_each=0.025):
    """Primary interval for E[r_true] (for m - p): lower bound of E[lo], upper bound of E[hi]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if len(lo) == 0:
        return (float("nan"), float("nan"))
    return (wsr_lower(lo, alpha_each), wsr_upper(hi, alpha_each))


def normal_interval(v, z=1.959963984540054):
    """Auxiliary approximate 95% interval: mean +- z sd / sqrt(n)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    m, h = v.mean(), z * v.std(ddof=1) / math.sqrt(len(v))
    return (m - h, m + h)


# ----------------------------------------------------------------------------- auxiliary diagnostics
def calibration(y, r, lo, hi):
    """Per-bin directional test. Bins by the list-only r (fixed once); positions with r undefined form their own
    group. Empty groups get no p-value."""
    y, lo, hi = np.asarray(y, int), np.asarray(lo, float), np.asarray(hi, float)
    r = np.array([np.nan if v is None else v for v in r], float)
    out = []
    groups = [(f"[{a:g}, {min(b, 1):g}{')' if b < 1 else ']'}", (r >= a) & (r < b)) for a, b in BINS]
    groups.append(("r undefined", np.isnan(r)))
    for name, sel in groups:
        n = int(sel.sum())
        if n == 0:
            out.append(dict(group=name, n=0))
            continue
        t = pb_box_test(y[sel], lo[sel], hi[sel])
        t.update(group=name, e_r=float(np.nansum(r[sel])))
        out.append(t)
    return out


def rare_side(y, r, lo, hi, thr=RARE):
    """Positions where the list-only r puts the less likely side below thr (min(r, 1 - r) < thr). The side to
    check is fixed by r, not by the draw. Count of draws of that side, directional test with its probability
    bounds (heads: [lo, hi]; tails: [1 - hi, 1 - lo])."""
    y, lo, hi = np.asarray(y, int), np.asarray(lo, float), np.asarray(hi, float)
    r = np.array([np.nan if v is None else v for v in r], float)
    sel = ~np.isnan(r) & (np.minimum(r, 1 - r) < thr)
    heads_minor = r[sel] < 0.5
    hit = np.where(heads_minor, y[sel] == 1, y[sel] == 0).astype(int)
    blo = np.where(heads_minor, lo[sel], 1 - hi[sel])
    bhi = np.where(heads_minor, hi[sel], 1 - lo[sel])
    t = pb_box_test(hit, blo, bhi)
    t["e_r"] = float(np.where(heads_minor, r[sel], 1 - r[sel]).sum()) if sel.any() else 0.0
    return t


def rank_categories(model_k):
    """Rank categories before merging: GPT (top 5) ranks 1..5 + outside; DeepSeek (top 20) 1, 2, 3, 4-5, 6-20,
    outside. Each item = (label, first rank, last rank); outside = (label, None, None)."""
    if model_k <= 5:
        return [(f"rank {i}", i, i) for i in range(1, 6)] + [("outside", None, None)]
    return [("rank 1", 1, 1), ("rank 2", 2, 2), ("rank 3", 3, 3), ("rank 4-5", 4, 5), (f"rank 6-{model_k}", 6, model_k),
            ("outside", None, None)]


def rank_test(positions, model_k, min_expected=5.0):
    """Every-token rank test (approximate diagnostic). positions: list of (probs of the listed tokens sorted
    descending and deduplicated, rank of the drawn token 1..k or None if outside). Martingale form
    S = sum(e_K - pi), V = sum(diag(pi) - pi pi^T), T = S' V^+ S, df = rank(V), chi-square. Categories with
    expected count below min_expected are merged into the previous one, from the last (outside) forward; with
    two categories left and still sparse, counts are reported without a test."""
    from scipy import stats
    cats = rank_categories(model_k)
    K = len(cats)
    S, V, E, O = np.zeros(K), np.zeros((K, K)), np.zeros(K), np.zeros(K)
    for probs, rank in positions:
        pi = np.zeros(K)
        for j, (_, a, b) in enumerate(cats):
            if a is not None:
                pi[j] = sum(probs[a - 1:b])
        listed = pi[:-1].sum()
        if listed > 1.0:                       # rounding in the reported logprobs: rescale, nothing outside
            pi[:-1] /= listed
        pi[-1] = max(0.0, 1.0 - pi[:-1].sum())
        e = np.zeros(K)
        if rank is None:
            e[-1] = 1
        else:
            e[next(j for j, (_, a, b) in enumerate(cats) if a is not None and a <= rank <= b)] = 1
        S += e - pi
        V += np.diag(pi) - np.outer(pi, pi)
        E += pi
        O += e
    groups = [[j] for j in range(K)]
    exp = [E[j] for j in range(K)]
    while len(groups) > 2 and min(exp[1:]) < min_expected:
        i = max(j for j in range(1, len(groups)) if exp[j] < min_expected)
        groups[i - 1] += groups.pop(i)
        exp[i - 1] += exp.pop(i)
    A = np.zeros((len(groups), K))
    for g, js in enumerate(groups):
        A[g, js] = 1
    Sg, Vg = A @ S, A @ V @ A.T
    labels = [" + ".join(cats[j][0] for j in js) for js in groups]
    out = dict(positions=len(positions), categories=labels, expected=list(A @ E), observed=list(A @ O))
    if min(exp) < min_expected:
        out.update(T=float("nan"), df=0, p=float("nan"), note="still sparse after merging: no test")
        return out
    sv = np.linalg.svd(Vg, compute_uv=False)
    rel = 1e-9                                  # categories sum to one, so V is singular up to rounding
    rank_v = int((sv > rel * sv.max()).sum()) if sv.size and sv.max() > 0 else 0
    T = float(Sg @ np.linalg.pinv(Vg, rcond=rel) @ Sg)
    out.update(T=T, df=rank_v, p=float(stats.chi2.sf(T, rank_v)) if rank_v else float("nan"))
    return out


def outside_draws(positions):
    """Draws of a token outside the returned list: count vs the summed outside probability; martingale z
    (approximate; positions within a call are dependent)."""
    obs = exp = var = 0.0
    for probs, rank in positions:
        u = max(0.0, 1.0 - sum(probs))
        obs += rank is None
        exp += u
        var += u * (1 - u)
    z = (obs - exp) / math.sqrt(var) if var > 0 else float("nan")
    from scipy import stats
    return dict(observed=int(obs), expected=exp, z=z, p=float(2 * stats.norm.sf(abs(z))) if var > 0 else float("nan"))
