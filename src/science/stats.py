"""Small-sample statistics for a paired AB/BA crossover with binary participant-level outcomes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import expit
from scipy import stats as st


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_paired_diff(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Paired risk difference p1 - p2 = (b - c)/n with Newcombe (1998, method 10) 95% CI.

    a = both, b = condition-1 only, c = condition-2 only, d = neither.
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    if den == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        num = max(num - n / 2, 0.0) if num > 0 else num
        phi = num / math.sqrt(den)
    diff = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, max(-1.0, diff - dl), min(1.0, diff + du)


def conditional_or(b: int, c: int) -> tuple[float, float, float]:
    """Discordant-pair odds ratio b/c with exact (Clopper-Pearson) 95% CI."""
    m = b + c
    if m == 0:
        return (float("nan"),) * 3
    lo = st.beta.ppf(0.025, b, c + 1) if b > 0 else 0.0
    hi = st.beta.ppf(0.975, b + 1, c) if c > 0 else 1.0
    to_or = lambda p: p / (1 - p) if p < 1 else float("inf")
    est = b / c if c > 0 else float("inf")
    return est, to_or(lo), to_or(hi)


def mcnemar_exact(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    return float(st.binomtest(b, m, 0.5).pvalue)


def mainland_gart(seq: np.ndarray, y1: np.ndarray, y2: np.ndarray) -> dict[str, Any]:
    """Mainland-Gart test of the treatment effect in a 2x2 crossover with binary outcome.

    seq: 1 = Sync first (AB), 0 = Async first (BA); y1/y2 = outcome in period 1 / period 2.
    Uses only discordant participants; Fisher exact test on sequence x (which period was positive).
    Period effects cancel by construction.
    """
    disc = y1 != y2
    p1_only = disc & (y1 == 1)
    t = np.array([[np.sum(p1_only & (seq == 1)), np.sum(~p1_only & disc & (seq == 1))],
                  [np.sum(p1_only & (seq == 0)), np.sum(~p1_only & disc & (seq == 0))]])
    if t.sum() == 0 or (t.sum(axis=1) == 0).any() or (t.sum(axis=0) == 0).any():
        p = 1.0
    else:
        p = float(st.fisher_exact(t).pvalue)
    return {"table": t.tolist(), "p": p, "n_discordant": int(disc.sum())}


def crossover_continuous(seq: np.ndarray, y1: np.ndarray, y2: np.ndarray, n_perm: int = 20000,
                         rng: np.random.Generator | None = None) -> dict[str, Any]:
    """Jones-Kenward treatment effect (Sync - Async) adjusted for period, permutation p and bootstrap CI.

    tau = (mean(d | Sync-first) - mean(d | Async-first)) / 2 with d = period1 - period2.
    period effect pi = (mean(d | SF) + mean(d | AF)) / 2.
    Carry-over/sequence: two-sample comparison of sums (reported descriptively; low power).
    """
    rng = rng or np.random.default_rng(0)
    d = y1 - y2
    s = y1 + y2
    sf, af = seq == 1, seq == 0

    def tau_of(lbl):
        return (d[lbl].mean() - d[~lbl].mean()) / 2

    tau = tau_of(sf)
    period = (d[sf].mean() + d[af].mean()) / 2
    perm = np.array([tau_of(rng.permutation(sf)) for _ in range(n_perm)])
    p_tau = (np.sum(np.abs(perm) >= abs(tau) - 1e-12) + 1) / (n_perm + 1)
    boots = []
    idx_sf, idx_af = np.where(sf)[0], np.where(af)[0]
    for _ in range(4000):
        bs, ba = rng.choice(idx_sf, len(idx_sf)), rng.choice(idx_af, len(idx_af))
        boots.append((d[bs].mean() - d[ba].mean()) / 2)
    sync_minus_async = np.where(sf, d, -d)
    corrected = sync_minus_async - np.where(sf, period, -period)
    sd = corrected.std(ddof=1)
    carry_p = float(st.mannwhitneyu(s[sf], s[af]).pvalue) if sf.any() and af.any() else float("nan")
    return {"tau": float(tau), "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "p_perm": float(p_tau), "dz_period_adjusted": float(tau / sd) if sd > 0 else 0.0,
            "period_effect": float(period), "carryover_p_descriptive": carry_p}


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def bh(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        running = min(running, p[i] * m / (rank + 1))
        adj[i] = min(running, 1.0)
    return adj.tolist()


def curveball(M: np.ndarray, rng: np.random.Generator, n_swaps: int | None = None) -> np.ndarray:
    """Uniform-ish random binary matrix with the same row and column sums (Strona et al. 2014)."""
    rows = [set(np.flatnonzero(r)) for r in M]
    n = len(rows)
    for _ in range(n_swaps or 5 * n):
        i, j = rng.choice(n, 2, replace=False)
        a, b = rows[i], rows[j]
        only_a, only_b = list(a - b), list(b - a)
        if not only_a or not only_b:
            continue
        pool = only_a + only_b
        rng.shuffle(pool)
        k = len(only_a)
        shared = a & b
        rows[i] = shared | set(pool[:k])
        rows[j] = shared | set(pool[k:])
    out = np.zeros_like(M)
    for i, r in enumerate(rows):
        out[i, list(r)] = 1
    return out


def log_or(x: np.ndarray, y: np.ndarray) -> float:
    a = np.sum((x == 1) & (y == 1)) + 0.5
    b = np.sum((x == 1) & (y == 0)) + 0.5
    c = np.sum((x == 0) & (y == 1)) + 0.5
    d = np.sum((x == 0) & (y == 0)) + 0.5
    return float(np.log(a * d / (b * c)))


def bernoulli_lca(X: np.ndarray, k: int, rng: np.random.Generator, n_starts: int = 30,
                  max_iter: int = 500, eps: float = 0.5) -> dict[str, Any]:
    """Bernoulli mixture (latent class analysis) by EM with Beta(eps, eps) smoothing."""
    n, p = X.shape
    best = None
    for _ in range(n_starts):
        pi = np.full(k, 1.0 / k)
        theta = rng.uniform(0.2, 0.8, size=(k, p))
        ll_old = -np.inf
        for _ in range(max_iter):
            log_r = (X @ np.log(theta).T + (1 - X) @ np.log(1 - theta).T) + np.log(pi)
            mx = log_r.max(axis=1, keepdims=True)
            r = np.exp(log_r - mx)
            ll = float(np.sum(mx.ravel() + np.log(r.sum(axis=1))))
            r /= r.sum(axis=1, keepdims=True)
            nk = r.sum(axis=0)
            pi = (nk + 1e-9) / (n + k * 1e-9)
            theta = (r.T @ X + eps) / (nk[:, None] + 2 * eps)
            if ll - ll_old < 1e-7:
                break
            ll_old = ll
        if best is None or ll > best["loglik"]:
            best = {"loglik": ll, "pi": pi, "theta": theta, "resp": r}
    n_par = k * p + (k - 1)
    best["bic"] = -2 * best["loglik"] + n_par * math.log(n)
    best["labels"] = best["resp"].argmax(axis=1)
    best["k"] = k
    if k > 1:
        r = np.clip(best["resp"], 1e-12, 1)
        best["entropy_r2"] = float(1 - np.sum(-r * np.log(r)) / (n * math.log(k)))
    else:
        best["entropy_r2"] = 1.0
    return best


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def firth_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-8) -> dict[str, Any]:
    """Firth (1993) bias-reduced logistic regression; finite estimates under separation.

    Returns coefficients, Wald SEs from the Fisher information, and penalized-likelihood-ratio
    p-values per coefficient (Heinze & Schemper 2002), which are preferred to Wald p at small n.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or not X.size:
        raise ValueError("Firth regression requires a nonempty design and one outcome per row")
    if not np.isfinite(X).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("Firth regression requires finite predictors and binary outcomes")
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Firth regression requires a full-rank design")

    def state(b):
        eta = X @ b
        pr = expit(eta)
        # expit(-eta) avoids losing small but nonzero weights when pr rounds to 1.
        weighted = X * np.sqrt(pr * expit(-eta))[:, None]
        q, r = np.linalg.qr(weighted, mode="reduced")
        diagonal = np.abs(np.diag(r))
        if np.any(diagonal == 0):
            return -np.inf, None, None
        pll = -np.logaddexp(0, (1 - 2 * y) * eta).sum() + np.log(diagonal).sum()
        leverage = np.sum(q ** 2, axis=1)
        residual = np.where(y == 1, expit(-eta), -pr)
        score = X.T @ (residual + leverage * (0.5 - pr))
        return pll, r.T @ r, score

    def fit(fixed_zero=None):
        b = np.zeros(X.shape[1])
        free = np.ones(X.shape[1], dtype=bool)
        if fixed_zero is not None:
            free[fixed_zero] = False
        restricted = np.ix_(free, free)
        pll, info, score = state(b)
        if not free.any():
            return b, info, pll

        for _ in range(max_iter):
            # Only the scoring step is restricted. The leverage and Jeffreys
            # penalty above always use the complete weighted design.
            step = np.linalg.solve(info[restricted], score[free])
            if np.max(np.abs(step)) <= tol:
                return b, info, pll
            for _ in range(30):
                candidate = b.copy()
                candidate[free] += step
                next_pll, next_info, next_score = state(candidate)
                if next_pll >= pll - 8 * np.finfo(float).eps * max(1, abs(pll)):
                    b, pll, info, score = candidate, next_pll, next_info, next_score
                    break
                step *= 0.5
            else:
                raise RuntimeError("Firth regression could not find an improving step")
        raise RuntimeError("Firth regression did not converge")

    b, info, pll = fit()
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    pvals = []
    for j in range(X.shape[1]):
        _, _, pll0 = fit(fixed_zero=j)
        pvals.append(float(st.chi2.sf(max(0.0, 2 * (pll - pll0)), 1)))
    return {"coef": b, "se": se, "p": np.array(pvals)}


def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"
