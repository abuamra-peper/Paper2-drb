"""Statistics: paired tests, effect sizes and cluster (group) bootstrap confidence intervals."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps


def wilson_ci(k: int, n: int, conf: float = 0.95) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    z = sps.norm.ppf(0.5 + conf / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - hw), min(1.0, c + hw)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test for paired binary outcomes a (policy A) vs b (policy B)."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n = n10 + n01
    p = 1.0 if n == 0 else float(sps.binomtest(n10, n, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p": p}


def wilcoxon_paired(x: np.ndarray, y: np.ndarray, alternative: str = "two-sided") -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(sps.wilcoxon(d, zero_method="wilcox", alternative=alternative).pvalue)


def hodges_lehmann_paired(x: np.ndarray, y: np.ndarray, max_n: int = 6000, seed: int = 0) -> float:
    """Median of Walsh averages of paired differences (subsampled above max_n for memory)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan")
    if len(d) > max_n:
        d = np.random.default_rng(seed).choice(d, max_n, replace=False)
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2.0))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) - P(X < Y) via sorting (O(n log n))."""
    x = np.sort(np.asarray(x, float)[np.isfinite(x)])
    y = np.sort(np.asarray(y, float)[np.isfinite(y)])
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    lt = np.searchsorted(y, x, side="left").sum()      # count y < x
    le = np.searchsorted(y, x, side="right").sum()     # count y <= x
    gt = len(x) * len(y) - le                          # count y > x
    return float((lt - gt) / (len(x) * len(y)))


def _group_sums(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    sums = np.bincount(inv, weights=values, minlength=G)
    cnt = np.bincount(inv, minlength=G).astype(float)
    return sums, cnt


def cluster_bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 10000,
                                seed: int = 2026, conf: float = 0.95) -> dict:
    """Mean of (a - b) over VMs with a percentile CI from resampling groups with replacement."""
    d = np.asarray(a, float) - np.asarray(b, float)
    ok = np.isfinite(d)
    d, g = d[ok], np.asarray(groups)[ok]
    S, N = _group_sums(d, g)
    est = S.sum() / N.sum()
    boots = _boot(S, N, n_boot, seed)
    lo, hi = np.percentile(boots, [50 * (1 - conf), 100 - 50 * (1 - conf)])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n": int(ok.sum()),
            "n_groups": int(len(S))}


def cluster_bootstrap_ratio(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 10000,
                            seed: int = 2026, conf: float = 0.95) -> dict:
    """Ratio of means sum(a)/sum(b) with a group-bootstrap percentile CI."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    g = np.asarray(groups)[ok]
    Sa, _ = _group_sums(a[ok], g)
    Sb, _ = _group_sums(b[ok], g)
    est = Sa.sum() / Sb.sum() if Sb.sum() else float("nan")
    rng = np.random.default_rng(seed)
    G = len(Sa)
    out = np.empty(n_boot)
    for start in range(0, n_boot, 500):
        k = min(500, n_boot - start)
        w = rng.multinomial(G, np.full(G, 1.0 / G), size=k).astype(float)
        num = w @ Sa
        den = w @ Sb
        out[start:start + k] = np.where(den != 0, num / np.where(den == 0, 1, den), np.nan)
    lo, hi = np.nanpercentile(out, [50 * (1 - conf), 100 - 50 * (1 - conf)])
    return {"estimate": float(est), "ci_low": float(lo), "ci_high": float(hi), "n": int(ok.sum()), "n_groups": G}


def _boot(S: np.ndarray, N: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    G = len(S)
    out = np.empty(n_boot)
    for start in range(0, n_boot, 500):
        k = min(500, n_boot - start)
        w = rng.multinomial(G, np.full(G, 1.0 / G), size=k).astype(float)
        out[start:start + k] = (w @ S) / np.maximum(w @ N, 1e-12)
    return out


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()
