"""Drift-Injection Protocol (DIP): seeded, documented drift injections with known onset.

Injections act on utilisation fractions (fraction of the original allocation) of test-group copies.
The same injection is applied to every modelled resource of a VM. Values are capped at `cap_frac`
(theta x largest catalogue capacity / allocation) so demand stays bounded and a feasible size exists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_manifest(vm_ids: list[str], specs: list[dict], eval_start_t: int, onset_offset_days: tuple[int, int],
                  steps_per_day: int, steps_per_hour: int, seed: int) -> pd.DataFrame:
    """Balanced assignment of injection specs to VMs (seeded permutation), onset uniform at an hour boundary."""
    rng = np.random.default_rng(seed)
    n = len(vm_ids)
    order = rng.permutation(n)
    spec_idx = np.empty(n, dtype=int)
    spec_idx[order] = np.arange(n) % len(specs)
    lo_h = onset_offset_days[0] * 24
    hi_h = onset_offset_days[1] * 24
    onset_h = rng.integers(lo_h, hi_h + 1, size=n)
    inj_seed = rng.integers(0, 2**31 - 1, size=n)
    return pd.DataFrame({
        "vm_id": vm_ids,
        "type": [specs[i]["type"] for i in spec_idx],
        "severity": [float(specs[i]["severity"]) for i in spec_idx],
        "onset_hour": onset_h,                                   # hours after evaluation start
        "onset_t": eval_start_t + onset_h * steps_per_hour,      # absolute step index
        "inj_seed": inj_seed,
    })


def apply_injection(u: np.ndarray, spec: dict, steps_per_day: int, cap_frac: float, ref_slice: slice,
                    trend_days: float = 5.0, burst_rate_per_day: float = 2.0,
                    burst_minutes: tuple[int, int] = (30, 90), step_seconds: int = 300) -> np.ndarray:
    """Return an injected copy of a 1-D utilisation series."""
    x = np.array(u, dtype=np.float64, copy=True)
    T = len(x)
    o = int(spec["onset_t"])
    if o >= T:
        return x.astype(np.float32)
    typ = spec["type"]
    sev = float(spec["severity"])
    rng = np.random.default_rng(int(spec["inj_seed"]))
    tail = slice(o, T)
    if typ == "level":
        x[tail] = x[tail] * (1.0 + sev)
    elif typ == "trend":
        ramp = np.minimum(1.0, (np.arange(T - o) + 1) / (trend_days * steps_per_day))
        x[tail] = x[tail] * (1.0 + sev * ramp)
    elif typ == "season_phase":
        shift = steps_per_day // 2
        src = np.array(u, dtype=np.float64)
        idx = np.arange(o, T) - shift
        x[tail] = src[idx]
    elif typ == "season_amp":
        m = np.nanmean(np.asarray(u, dtype=np.float64)[ref_slice])
        if np.isfinite(m):
            x[tail] = m + 2.0 * (x[tail] - m)
    elif typ == "burst":
        ref = np.asarray(u, dtype=np.float64)[ref_slice]
        add = np.nanpercentile(ref, 99) - np.nanpercentile(ref, 50) if np.isfinite(ref).any() else 0.0
        days = (T - o) / steps_per_day
        k = rng.poisson(burst_rate_per_day * days)
        steps_per_min = 60 / step_seconds
        for _ in range(k):
            start = o + int(rng.integers(0, T - o))
            dur = int(round(rng.uniform(*burst_minutes) * steps_per_min))
            x[start:min(T, start + max(1, dur))] += add
    else:
        raise ValueError(typ)
    x = np.clip(x, 0.0, cap_frac)
    return x.astype(np.float32)
