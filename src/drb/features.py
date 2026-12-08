"""Past-window features and future quantile labels (no look-ahead).

All functions take utilisation fractions u[n, T] (fraction of the original allocation) and an origin t:
features use u[:, t-W:t] only (strictly before t); labels use u[:, t:t+H].
"""
from __future__ import annotations

import numpy as np

QS = (0.5, 0.9, 0.95, 0.99, 1.0)
WINDOWS_DAYS = (1, 3, 7)


def fast_nanquantile(x: np.ndarray, qs: tuple[float, ...] | list[float]) -> np.ndarray:
    """Row-wise quantiles ignoring NaN (linear interpolation, same as numpy 'linear').

    Returns [len(qs), n]; rows with no valid value give NaN.
    """
    x = np.asarray(x, dtype=np.float32)
    s = np.sort(x, axis=1)                      # NaN sorted to the end
    k = np.sum(~np.isnan(x), axis=1)
    out = np.full((len(qs), x.shape[0]), np.nan, dtype=np.float64)
    has = k > 0
    if not has.any():
        return out
    rows = np.flatnonzero(has)
    kk = k[rows].astype(np.float64)
    for i, q in enumerate(qs):
        pos = q * (kk - 1.0)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, k[rows] - 1)
        frac = pos - lo
        vlo = s[rows, lo]
        vhi = s[rows, hi]
        out[i, rows] = vlo + (vhi - vlo) * frac
    return out


def feature_names() -> list[str]:
    names = []
    for w in WINDOWS_DAYS:
        for q in QS:
            names.append(f"q{int(round(q * 100))}_{w}d")
    names += ["slope_p95_3d", "cv_7d", "frac_above_half_7d", "persist_q", "log_vcpu", "log_mem_gb"]
    return names


def compute_features(u: np.ndarray, t: int, steps_per_day: int, alpha: float, horizon_steps: int,
                     log_vcpu: np.ndarray, log_mem: np.ndarray) -> np.ndarray:
    """Feature matrix [n, F] at origin t using u[:, :t] only."""
    n = u.shape[0]
    cols = []
    for w in WINDOWS_DAYS:
        lo = max(0, t - w * steps_per_day)
        win = u[:, lo:t]
        if win.shape[1] == 0:
            cols.extend([np.full(n, np.nan)] * len(QS))
            continue
        qv = fast_nanquantile(win, QS)
        cols.extend(list(qv))
    # slope of daily p95 over the last three days (least-squares slope of 3 equally spaced points)
    d = steps_per_day
    if t >= 3 * d:
        p_first = fast_nanquantile(u[:, t - 3 * d:t - 2 * d], (0.95,))[0]
        p_last = fast_nanquantile(u[:, t - d:t], (0.95,))[0]
        cols.append((p_last - p_first) / 2.0)
    else:
        cols.append(np.full(n, np.nan))
    win7 = u[:, max(0, t - 7 * d):t]
    with np.errstate(invalid="ignore", divide="ignore"):
        cnt = np.sum(~np.isnan(win7), axis=1)
        s1 = np.nansum(win7, axis=1, dtype=np.float64)
        mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), np.nan)
        s2 = np.nansum(np.square(win7, dtype=np.float64), axis=1)
        var = np.where(cnt > 1, s2 / np.maximum(cnt, 1) - mean ** 2, np.nan)
        std = np.sqrt(np.clip(var, 0, None))
        cols.append(np.where(mean > 0, std / mean, np.nan))
        above = np.sum(win7 > 0.5, axis=1)
        cols.append(np.where(cnt > 0, above / np.maximum(cnt, 1), np.nan))
    cols.append(persistence_quantile(u, t, horizon_steps, alpha))
    cols.append(np.asarray(log_vcpu, dtype=np.float64))
    cols.append(np.asarray(log_mem, dtype=np.float64))
    return np.column_stack(cols).astype(np.float32)


def persistence_quantile(u: np.ndarray, t: int, horizon_steps: int, alpha: float) -> np.ndarray:
    """(1-alpha)-quantile of the last `horizon_steps` before t."""
    lo = max(0, t - horizon_steps)
    if t - lo <= 0:
        return np.full(u.shape[0], np.nan)
    return fast_nanquantile(u[:, lo:t], (1.0 - alpha,))[0]


def future_label(u: np.ndarray, t: int, horizon_steps: int, alpha: float, min_valid_frac: float = 0.5) -> np.ndarray:
    """(1-alpha)-quantile of u[:, t:t+H]; NaN if fewer than min_valid_frac valid samples."""
    win = u[:, t:t + horizon_steps]
    lab = fast_nanquantile(win, (1.0 - alpha,))[0]
    valid = np.sum(~np.isnan(win), axis=1) / max(horizon_steps, 1)
    lab[valid < min_valid_frac] = np.nan
    return lab


P95_7D = feature_names().index("q95_7d")
PERSIST = feature_names().index("persist_q")
