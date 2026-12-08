"""Hindsight oracles (use future demand; bounds on attainable cost).

O2 (DP oracle): minimum of sum_h price[s_h] + lam * price[s_{h-1}] * 1[s_h != s_{h-1}] over hourly size
sequences, subject to total exceedance samples <= floor(alpha * total valid samples) over the window.
Any policy whose window exceedance rate is <= alpha (same lam) cannot be cheaper than O2.

O1 (static oracle): per review interval, the cheapest single size with interval exceedance <= alpha;
no resize cost. Reported for reference only.
"""
from __future__ import annotations

import math

import numpy as np


def oracle_dp(exc_cnt: np.ndarray, valid_cnt: np.ndarray, price: np.ndarray, start: int, alpha: float,
              lam: float) -> dict:
    H, S = exc_cnt.shape
    B = int(math.floor(alpha * float(valid_cnt.sum()) + 1e-9))
    INF = np.inf
    V = np.full((S, B + 1), INF)
    V[start, 0] = 0.0
    NR = np.zeros((S, B + 1))                  # resizes along the best path
    switch_cost = lam * price                  # cost of leaving size s
    cols = np.arange(B + 1)
    for h in range(H):
        A = V + switch_cost[:, None]
        i1 = np.argmin(A, axis=0)
        m1 = A[i1, cols]
        A2 = A.copy()
        A2[i1, cols] = INF
        i2 = np.argmin(A2, axis=0)
        m2 = A2[i2, cols]
        newV = np.full_like(V, INF)
        newR = np.zeros_like(NR)
        for t in range(S):
            sw = np.where(i1 == t, m2, m1)
            swr = np.where(i1 == t, NR[i2, cols], NR[i1, cols]) + 1.0
            stay = V[t]
            use_stay = stay <= sw
            best = np.where(use_stay, stay, sw)
            bestr = np.where(use_stay, NR[t], swr)
            e = int(exc_cnt[h, t])
            if e > B:
                continue
            newV[t, e:] = best[:B + 1 - e] + price[t]
            newR[t, e:] = bestr[:B + 1 - e]
        V, NR = newV, newR
    idx = np.unravel_index(np.argmin(V), V.shape)
    best = float(V[idx])
    if not np.isfinite(best):
        return {"o2_cost": float("nan"), "o2_resizes": float("nan"), "o2_feasible": False}
    return {"o2_cost": best + 0.0, "o2_resizes": float(NR[idx]), "o2_feasible": True, "o2_budget": B}


def oracle_static(exc_cnt: np.ndarray, valid_cnt: np.ndarray, price: np.ndarray, alpha: float,
                  interval_hours: int) -> dict:
    H, S = exc_cnt.shape
    cost = 0.0
    feasible = True
    for a in range(0, H, interval_hours):
        b = min(H, a + interval_hours)
        e = exc_cnt[a:b].sum(axis=0)
        v = valid_cnt[a:b].sum()
        ok = e <= math.floor(alpha * v + 1e-9)
        if not ok.any():
            feasible = False
            k = int(np.argmax(price))
        else:
            k = int(np.argmax(ok))           # sorted by price
        cost += price[k] * (b - a)
    return {"o1_cost": cost, "o1_feasible": feasible}
