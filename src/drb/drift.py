"""Drift detection wrappers (River ADWIN) and the policy-independent peak-level stream.

Design note (decision 2026-11-29, before registration): the policy-independent stream is the HOURLY P95
utilisation normalised by the median hourly P95 of the reference week. A daily-P99 stream (as first
drafted) gives only ~30 points on 30-day traces; in a check on synthetic streams River's ADWIN did not
fire on a 2x level shift with 14 + 16 daily points, whereas on hourly streams it detected 1.25x-2x shifts
with median delays of 12-65 h and no false alarms on stationary seasonal series.
"""
from __future__ import annotations

import numpy as np
from river import drift as rdrift

from .features import fast_nanquantile


class Adwin:
    def __init__(self, delta: float, grace: int, clock: int = 1, min_window_length: int = 5):
        self.d = rdrift.ADWIN(delta=delta, clock=clock, grace_period=grace, min_window_length=min_window_length)

    def update(self, x: float) -> bool:
        self.d.update(float(x))
        return bool(self.d.drift_detected)


def hourly_p95(u: np.ndarray, steps_per_hour: int) -> np.ndarray:
    """Hourly P95 utilisation [n, n_hours] (NaN if an hour has < 50% valid samples)."""
    n, T = u.shape
    nh = T // steps_per_hour
    x = np.asarray(u[:, : nh * steps_per_hour], dtype=np.float32).reshape(n * nh, steps_per_hour)
    q = fast_nanquantile(x, (0.95,))[0].reshape(n, nh)
    ok = (np.sum(~np.isnan(x), axis=1) >= 0.5 * steps_per_hour).reshape(n, nh)
    q[~ok] = np.nan
    return q


def level_detections(level: np.ndarray, eval_start: int, ref: tuple[int, int], delta: float, grace: int,
                     clock: int = 1, min_window_length: int = 5) -> np.ndarray:
    """ADWIN on a level series normalised by the median of level[:, ref[0]:ref[1]].

    The detector is warmed up on points before eval_start (detections there are ignored).
    Returns bool [n, n_points - eval_start]: detection at the END of each evaluation point.
    """
    n, npts = level.shape
    r = np.nanmedian(level[:, ref[0]:ref[1]], axis=1)
    r = np.where((r > 0) & np.isfinite(r), r, np.nan)
    out = np.zeros((n, npts - eval_start), dtype=bool)
    for i in range(n):
        if not np.isfinite(r[i]):
            continue
        det = Adwin(delta, grace, clock, min_window_length)
        row = level[i] / r[i]
        for k in range(npts):
            x = row[k]
            if not np.isfinite(x):
                continue
            if det.update(x) and k >= eval_start:
                out[i, k - eval_start] = True
    return out
