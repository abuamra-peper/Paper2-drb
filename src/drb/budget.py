"""Online risk-budget tracking (adapted from adaptive conformal inference, Gibbs & Candes 2021).

The per-VM log-margin ell is updated every hour:  ell <- max(ell_min, ell + gamma * (err - alpha)),
where err is the fraction of samples in the hour whose demand exceeds the requested capacity
exp(ell) * max(qhat, q_min).

Long-run bound (methodology Section 5.3): for any demand sequence bounded by D_max and qhat >= q_min,
    mean(err) <= alpha + (ell_max - ell_1) / (gamma * T),   ell_max = max(ell_1, L_hi + gamma*(1-alpha)),
    L_hi = max_r log(D_max_r / q_min_r).
"""
from __future__ import annotations

import math


def step(ell: float, err: float, alpha: float, gamma: float, ell_min: float) -> float:
    return max(ell_min, ell + gamma * (err - alpha))


def l_hi(dmax: dict[str, float], qmin: dict[str, float]) -> float:
    return max(math.log(dmax[r] / qmin[r]) for r in dmax)


def long_run_bound(alpha: float, gamma: float, T: int, ell1: float, L_hi: float) -> float:
    if T <= 0:
        return float("nan")
    ell_max = max(ell1, L_hi + gamma * (1.0 - alpha))
    return alpha + (ell_max - ell1) / (gamma * T)
