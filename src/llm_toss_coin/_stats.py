"""The paper's count test and betting confidence intervals (Waudby-Smith and Ramdas, 2024).

Each answer position gives y (1 if heads was drawn) and bounds [lo, hi] on the reported probability of heads r.
Every bound is one-sided at level 0.025, so each interval is at least 95%."""
import math

import numpy as np

ALPHA = 0.025
MAX_BET = 0.75


def poisson_binomial_pmf(p):
    """Exact distribution of the number of successes in independent trials with success probabilities p."""
    pmf = np.zeros(len(p) + 1)
    pmf[0] = 1.0
    for i, q in enumerate(np.clip(np.asarray(p, float), 0.0, 1.0)):
        prev = pmf[:i + 1].copy()
        pmf[:i + 2] = 0.0
        pmf[:i + 1] += prev * (1.0 - q)
        pmf[1:i + 2] += prev * q
    return pmf


def count_test(y, lo, hi):
    """Exact two-sided test of the number of heads s: twice the smaller of P(S >= s) with probabilities hi and
    P(S <= s) with probabilities lo."""
    s = int(np.sum(y))
    many = poisson_binomial_pmf(hi)[s:].sum()
    few = poisson_binomial_pmf(lo)[:s + 1].sum()
    return float(min(1.0, 2 * min(many, few)))


def _bets(x):
    n = len(x)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.cumsum(x)) / (t + 1)
    var = (0.25 + np.cumsum((x - mu) ** 2)) / (t + 1)
    prev = np.concatenate([[0.25], var[:-1]])
    return np.minimum(np.sqrt(2 * math.log(1 / ALPHA) / (n * prev)), MAX_BET)


def _lower(x, tol=1e-9):
    """Lower confidence bound for the mean of x in [0, 1], taken in the order given."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    bets, threshold = _bets(x), math.log(1 / ALPHA)

    def log_wealth(m):
        return float(np.sum(np.log1p(bets * (x - m))))

    if log_wealth(0.0) < threshold:
        return 0.0
    a, b = 0.0, 1.0                      # log_wealth(a) >= threshold > log_wealth(b)
    while b - a > tol:
        m = 0.5 * (a + b)
        if log_wealth(m) >= threshold:
            a = m
        else:
            b = m
    return b


def _upper(x):
    return 1.0 - _lower(1.0 - np.asarray(x, float))


def sampling_gap_interval(y, lo, hi):
    """Interval for E[y - r]: a lower bound of E[y - hi] and an upper bound of E[y - lo], each mapped from [-1, 1]
    to [0, 1]."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return 2 * _lower((y - hi + 1) / 2) - 1, 2 * _upper((y - lo + 1) / 2) - 1


def reported_interval(lo, hi):
    """Interval for E[r]: a lower bound of E[lo] and an upper bound of E[hi]."""
    return _lower(lo), _upper(hi)
