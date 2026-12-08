"""Hour-by-hour offline simulation of rightsizing policies for one VM.

Assumption (stated in the paper): demand is exogenous to the chosen size (no throttling feedback).
Capacity exceedance at a 5-min sample: demand_r > theta_r x capacity_r for any modelled resource r.
It is a capacity metric, not an application SLA violation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .budget import l_hi, long_run_bound
from .catalogue import Catalogue
from .drift import Adwin


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    source: str = "ml"                 # none | ml | p95_7d | persistence
    schedule: str = "periodic+drift"   # none | daily | periodic | periodic+drift | periodic+placebo
    tracking: bool = True
    log_margin: float = 0.0            # fixed log-margin when tracking is False
    ell_init: float = 0.0
    gamma: float = 0.05
    gate: bool = True
    reactive: bool = True
    adwin_delta: float = 0.002

    def with_(self, **kw) -> "PolicyConfig":
        return replace(self, **kw)


@dataclass
class SimContext:
    cat: Catalogue
    resources: list[str]               # modelled resources, e.g. ["cpu", "mem"] or ["cpu"]
    alpha: float
    theta: dict[str, float]
    period_hours: int
    dwell_hours: int
    lam: float
    ell_min: float
    qmin_frac: float
    min_valid_frac: float
    trig_gap_hours: int
    steps_per_hour: int
    step_minutes: float
    adwin_grace: int = 24
    adwin_clock: int = 1
    adwin_min_window: int = 5
    post_onset_hours: int = 72


@dataclass
class VMInput:
    vm_id: str
    group: str
    dem: dict[str, np.ndarray]          # r -> [H, sph] absolute demand (NaN = missing)
    alloc: dict[str, float]             # original allocation for cpu and mem
    start: int                          # starting catalogue index (as-provisioned)
    qhat: dict[str, dict[str, np.ndarray]]   # source -> r -> [H] absolute (available at start of hour h)
    level_drift: dict[float, np.ndarray] = field(default_factory=dict)   # delta -> bool [H], detection at end of hour
    onset_hour: int | None = None


@dataclass
class Prepared:
    vm: VMInput
    H: int
    valid_cnt: np.ndarray               # [H]
    exc_cnt: np.ndarray                 # [H, S] exceedance samples of each size
    slack_sum: dict[str, np.ndarray]    # r -> [H, S]
    over_sum: np.ndarray                # [H, S]
    dem_cmp: dict[str, np.ndarray]      # r -> [H, sph] with missing set to -inf
    fixed_req: dict[str, float]
    qmin: dict[str, float]
    dmax: dict[str, float]


def prepare(vm: VMInput, ctx: SimContext) -> Prepared:
    cat = ctx.cat
    res = ctx.resources
    H, sph = vm.dem[res[0]].shape
    valid = np.ones((H, sph), dtype=bool)
    for r in res:
        valid &= ~np.isnan(vm.dem[r])
    exc = np.zeros((H, sph, cat.S), dtype=bool)
    over = np.zeros((H, sph, cat.S))
    slack = {}
    dem_cmp = {}
    for r in res:
        d = np.where(valid, vm.dem[r], np.nan)
        lim = ctx.theta[r] * cat.cap(r)                     # [S]
        diff = d[:, :, None] - lim[None, None, :]
        e = diff > 0
        exc |= e
        over = np.maximum(over, np.where(e, diff / cat.cap(r)[None, None, :], 0.0))
        sl = np.where(valid[:, :, None], np.clip(-diff, 0, None) / cat.cap(r)[None, None, :], 0.0)
        slack[r] = sl.sum(axis=1)
        dem_cmp[r] = np.where(valid, vm.dem[r], -np.inf)
    fixed = {r: vm.alloc[r] for r in ("cpu", "mem") if r not in res}
    exc &= valid[:, :, None]
    qmin = {r: ctx.qmin_frac * vm.alloc[r] for r in res}
    dmax = {}
    for r in res:
        m = np.nanmax(vm.dem[r]) if np.isfinite(vm.dem[r]).any() else 0.0
        dmax[r] = float(max(vm.alloc[r], m, qmin[r]))
    exc_cnt = exc.sum(axis=1)
    # Sizes that cannot hold a fixed (unmodelled) requirement, e.g. memory on CPU-only traces, are forbidden.
    # Policies never choose them (they cover the fixed requirement); oracles only see exceedance counts, so the
    # count is set above any possible budget, which makes those sizes infeasible in every hour. Fixed 29 Nov 2026
    # (before the fix, oracles on CPU-only data could choose sizes with too little memory).
    for r, req in fixed.items():
        too_small = cat.cap(r) < req - 1e-9
        if too_small.any():
            exc_cnt[:, too_small] = H * sph + 1
    return Prepared(vm, H, valid.sum(axis=1), exc_cnt, slack,
                    np.where(exc, over, 0.0).sum(axis=1), dem_cmp, fixed, qmin, dmax)


def placebo_hours(n: int, H: int, period_hours: int, seed: int) -> set[int]:
    """n review times (hour boundaries 'end'), at most one per day, avoiding periodic review times."""
    if n <= 0:
        return set()
    rng = np.random.default_rng(seed)
    n_days = H // 24
    days = rng.permutation(np.arange(n_days))
    out = set()
    for d in days:
        if len(out) >= n:
            break
        cands = [e for e in range(d * 24 + 1, min(H, (d + 1) * 24 + 1)) if e < H and e % period_hours != 0]
        if cands:
            out.add(int(rng.choice(cands)))
    return out


def simulate(prep: Prepared, pol: PolicyConfig, ctx: SimContext, placebo: set[int] | None = None) -> dict:
    vm = prep.vm
    cat = ctx.cat
    res = ctx.resources
    H = prep.H
    sph = ctx.steps_per_hour
    price = cat.price
    cap_c = cat.vcpu
    cap_m = cat.mem_gb
    alpha = ctx.alpha
    gamma = pol.gamma
    exc_cnt = prep.exc_cnt
    valid_cnt = prep.valid_cnt
    min_valid = ctx.min_valid_frac * sph
    has_mem = "mem" in res
    theta_c = ctx.theta["cpu"]
    theta_m = ctx.theta.get("mem", 1.0)
    qmin_c = prep.qmin["cpu"]
    qmin_m = prep.qmin.get("mem", 0.0)
    fixed_m = prep.fixed_req.get("mem")
    dc = prep.dem_cmp["cpu"]
    dm = prep.dem_cmp["mem"] if has_mem else None

    src = pol.source
    qh = vm.qhat.get(src) if src != "none" else None
    sched = pol.schedule
    use_drift = sched == "periodic+drift"
    use_placebo = sched == "periodic+placebo"
    periodic = sched.startswith("periodic")
    level_det = vm.level_drift.get(pol.adwin_delta) if use_drift else None
    placebo = placebo or set()

    s = vm.start
    st = {"cost": 0.0, "resize_cost": 0.0, "resizes": 0, "ups": 0, "downs": 0, "last_resize": -10**9,
          "infeasible": 0}

    def requested(qc, qm, ell):
        f = math.exp(ell)
        rc = f * max(qc, qmin_c) / theta_c
        rm = (f * max(qm, qmin_m) / theta_m) if has_mem else fixed_m
        return rc, rm

    def covers(sz, rc, rm):
        return cap_c[sz] >= rc and cap_m[sz] >= rm

    def cheapest(rc, rm):
        k = cat.cover(rc, rm)
        if k < 0:
            st["infeasible"] += 1
            return cat.largest
        return k

    def do_resize(cur, new, h):
        if new == cur:
            return cur
        st["resize_cost"] += ctx.lam * price[cur]
        st["resizes"] += 1
        if price[new] > price[cur]:
            st["ups"] += 1
        else:
            st["downs"] += 1
        st["last_resize"] = h
        return new

    def review(cur, rc, rm, h):
        if not covers(cur, rc, rm):
            return do_resize(cur, cheapest(rc, rm), h)
        cand = cheapest(rc, rm)
        if price[cand] < price[cur]:
            if not pol.gate:
                return do_resize(cur, cand, h)
            saving = (price[cur] - price[cand]) * ctx.period_hours
            if saving > ctx.lam * price[cur] and (h - st["last_resize"]) >= ctx.dwell_hours:
                return do_resize(cur, cand, h)
        return cur

    ell = pol.ell_init if pol.tracking else pol.log_margin
    ell1 = ell
    qc = qm = None
    n_reviews = 0
    n_trig = 0
    last_trig = -10**9
    det_hours: list[int] = []
    det = Adwin(pol.adwin_delta, ctx.adwin_grace, ctx.adwin_clock, ctx.adwin_min_window) if use_drift else None
    drift_flag = False

    if sched != "none":
        qc = float(qh["cpu"][0])
        qm = float(qh["mem"][0]) if has_mem else 0.0
        rc, rm = requested(qc, qm, ell)
        s = review(s, rc, rm, 0)
        n_reviews += 1

    exc_total = 0
    valid_total = 0
    over_total = 0.0
    slack_tot = {r: 0.0 for r in res}
    err_sum = 0.0
    err_T = 0
    exc_by_hour = np.zeros(H, dtype=np.int64)

    for h in range(H):
        if qc is not None:
            rc, rm = requested(qc, qm, ell)
            if pol.reactive and not covers(s, rc, rm):
                s = do_resize(s, cheapest(rc, rm), h)
        v = int(valid_cnt[h])
        st["cost"] += price[s]
        if v > 0:
            e_s = int(exc_cnt[h, s])
            exc_total += e_s
            exc_by_hour[h] = e_s
            valid_total += v
            over_total += float(prep.over_sum[h, s])
            for r in res:
                slack_tot[r] += float(prep.slack_sum[r][h, s])
        if qc is not None and v >= min_valid:
            f = math.exp(ell)
            xc = f * max(qc, qmin_c)
            ex = dc[h] > xc
            if has_mem:
                ex = ex | (dm[h] > f * max(qm, qmin_m))
            ecount = int(ex.sum())
            err = ecount / v
            err_sum += err
            err_T += 1
            if pol.tracking:
                ell = max(ctx.ell_min, ell + gamma * (err - alpha))
            if det is not None and det.update(1.0 if ecount > 0 else 0.0):
                drift_flag = True
                det_hours.append(h + 1)
        end = h + 1
        if end >= H or sched == "none":
            continue
        rev = False
        trig = False
        if sched == "daily" and end % 24 == 0:
            rev = True
        if periodic and end % ctx.period_hours == 0:
            rev = True
        if use_drift and level_det is not None and level_det[h]:
            drift_flag = True
            det_hours.append(end)
        if use_drift and drift_flag:
            if not rev and end - last_trig >= ctx.trig_gap_hours:
                rev = True
                trig = True
                last_trig = end
            drift_flag = False
        if use_placebo and end in placebo and not rev:
            rev = True
            trig = True
        if rev:
            n_reviews += 1
            n_trig += int(trig)
            qc = float(qh["cpu"][end])
            qm = float(qh["mem"][end]) if has_mem else 0.0
            rc, rm = requested(qc, qm, ell)
            s = review(s, rc, rm, end)

    b0 = price[vm.start] * H
    exc_rate = exc_total / valid_total if valid_total else float("nan")
    out = {
        "vm_id": vm.vm_id, "group": vm.group, "policy": pol.name,
        "cost_compute": st["cost"], "cost_resize": st["resize_cost"], "cost_total": st["cost"] + st["resize_cost"],
        "cost_b0": b0, "cost_pct": 100.0 * (st["cost"] + st["resize_cost"]) / b0,
        "exc_samples": exc_total, "valid_samples": valid_total, "exc_rate": exc_rate,
        "bv": bool(exc_rate > alpha) if valid_total else False,
        "overflow_mean": over_total / exc_total if exc_total else 0.0,
        "resizes": st["resizes"], "ups": st["ups"], "downs": st["downs"],
        "resizes_per_vm_month": st["resizes"] * (30 * 24) / H,
        "n_reviews": n_reviews, "n_triggers": n_trig, "infeasible_events": st["infeasible"],
        "final_size": cat.skus[s], "start_size": cat.skus[vm.start], "ell_final": ell,
        "err_req_rate": err_sum / err_T if err_T else float("nan"), "err_hours": err_T,
        "detections": len(det_hours),
    }
    for r in res:
        out[f"slack_{r}"] = slack_tot[r] / valid_total if valid_total else float("nan")
    if pol.tracking and qc is not None and err_T > 0:
        b = long_run_bound(alpha, gamma, err_T, ell1, l_hi(prep.dmax, prep.qmin))
        out["bound"] = b
        out["bound_ok"] = bool(out["err_req_rate"] <= b + 1e-9)
    if vm.onset_hour is not None:
        o = int(vm.onset_hour)
        w = exc_by_hour[o:o + ctx.post_onset_hours].sum()
        out["post_onset_exc_min"] = float(w * ctx.step_minutes)
        after = [d for d in det_hours if d >= o]
        out["detect_delay_h"] = float(after[0] - o) if after else float("nan")
        out["false_alarms_pre_onset"] = sum(1 for d in det_hours if d < o)
    return out
