"""Shared pipeline logic: layout, forecast caches, VM inputs, policy sets and the parallel runner."""
from __future__ import annotations

import json
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import dip as dipmod
from .catalogue import Catalogue
from .config import DERIVED, PANELS
from .drift import hourly_p95, level_detections
from .features import P95_7D, PERSIST, compute_features
from .forecaster import fit_models, model_for_time
from .oracle import oracle_dp, oracle_static
from .panel import Panel
from .simulator import PolicyConfig, SimContext, VMInput, placebo_hours, prepare, simulate

SCHEDULES = ["daily", "periodic", "periodic+drift", "periodic+placebo"]


# ----------------------------------------------------------------------------------------------- layout
def layout(T: int, dcfg: dict) -> dict:
    sph = dcfg["steps_per_hour"]
    spd = 24 * sph
    n_days = T // spd
    hist = int(dcfg["history_days"])
    P = int(dcfg.get("review_period_days", 4))
    eval_days = n_days - hist
    if eval_days <= P:
        raise ValueError(f"evaluation window ({eval_days} d) too short for review period {P} d")
    eval_start = hist * spd
    H = eval_days * 24
    retrain = [eval_start + k * P * spd for k in range(int(np.ceil(eval_days / P)))]
    return {"sph": sph, "spd": spd, "n_days": n_days, "history_days": hist, "P_days": P, "P_hours": P * 24,
            "eval_start": eval_start, "eval_days": eval_days, "H": H, "retrain_times": retrain,
            "horizon_steps": P * spd}


def sim_context(cat: Catalogue, dcfg: dict, L: dict, alpha: float | None = None) -> SimContext:
    a = dcfg["adwin"]
    return SimContext(
        cat=cat, resources=list(dcfg["resources"]), alpha=float(alpha if alpha is not None else dcfg["alpha"]),
        theta=dict(dcfg["theta"]), period_hours=L["P_hours"], dwell_hours=int(dcfg["min_dwell_days"]) * 24,
        lam=float(dcfg["resize_cost_hours"]), ell_min=float(dcfg["ell_min"]), qmin_frac=float(dcfg["qmin_frac"]),
        min_valid_frac=float(dcfg["missing"]["min_valid_frac_hour"]),
        trig_gap_hours=int(dcfg["triggered_review_min_gap_hours"]), steps_per_hour=L["sph"],
        step_minutes=dcfg["step_seconds"] / 60.0, adwin_grace=int(a["grace_hourly"]), adwin_clock=int(a["clock"]),
        adwin_min_window=int(a["min_window_length"]), post_onset_hours=int(dcfg["dip"]["post_onset_hours"]))


# ----------------------------------------------------------------------------------------------- data
def panel_dir(ds: str) -> Path:
    return PANELS / ds


def derived_dir(ds: str) -> Path:
    d = DERIVED / ds
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_splits(ds: str) -> pd.DataFrame:
    return pd.read_csv(derived_dir(ds) / "splits.csv")


def rows_for(panel: Panel, vm_ids) -> np.ndarray:
    pos = pd.Index(panel.meta["vm_id"]).get_indexer(list(vm_ids))
    if (pos < 0).any():
        raise KeyError("some VM ids are not in the panel")
    return pos


def utilisation(panel: Panel, rows: np.ndarray, resources: list[str], use_cpu_max: bool = False) -> dict:
    out = {}
    for r in resources:
        key = "cpu_max" if (r == "cpu" and use_cpu_max) else r
        out[r] = np.asarray(panel.arrays[key][rows], dtype=np.float32)
    return out


def inject(u: dict, alloc: dict, manifest: pd.DataFrame, cat: Catalogue, dcfg: dict, L: dict) -> dict:
    """Apply DIP injections row by row (manifest rows aligned with u rows)."""
    d = dcfg["dip"]
    ref = slice(0, 7 * L["spd"])
    out = {}
    for r, arr in u.items():
        cap_max = cat.cap(r).max()
        new = np.empty_like(arr)
        for i in range(arr.shape[0]):
            spec = manifest.iloc[i].to_dict()
            cap_frac = dcfg["theta"][r] * cap_max / alloc[r][i]
            new[i] = dipmod.apply_injection(arr[i], spec, L["spd"], cap_frac, ref, d["trend_days"],
                                            d["burst_rate_per_day"], tuple(d["burst_minutes"]), dcfg["step_seconds"])
        out[r] = new
    return out


# ----------------------------------------------------------------------------------------------- forecasts
def train_forecasters(u_train: dict, alloc_train: dict, L: dict, dcfg: dict, alpha: float) -> dict:
    f = dcfg["forecaster"]
    kind = f["kind"]
    lv = np.log(alloc_train["cpu"])
    lm = np.log(alloc_train["mem"])
    models = {}
    for r, u in u_train.items():
        models[r] = fit_models(u, lv, lm, L["retrain_times"], L["horizon_steps"], f["origin_stride_hours"] * L["sph"],
                               f["history_min_days"] * L["spd"], L["spd"], alpha, kind, f[kind], dcfg["seed"])
    return models


def hourly_forecasts(u: dict, alloc: dict, models: dict, L: dict, alpha: float) -> dict:
    """qhat[source][r] -> [n, H] absolute demand available at the start of each evaluation hour."""
    lv = np.log(alloc["cpu"])
    lm = np.log(alloc["mem"])
    H, sph = L["H"], L["sph"]
    out = {"ml": {}, "p95_7d": {}, "persistence": {}}
    for r, ur in u.items():
        n = ur.shape[0]
        ml = np.empty((n, H), np.float32)
        p95 = np.empty((n, H), np.float32)
        per = np.empty((n, H), np.float32)
        hours_t = [L["eval_start"] + h * sph for h in range(H)]
        segs = {}
        for h, t in enumerate(hours_t):
            segs.setdefault(id(model_for_time(models[r], t)), []).append(h)
        for _, hs in segs.items():
            feats = [compute_features(ur, hours_t[h], L["spd"], alpha, L["horizon_steps"], lv, lm) for h in hs]
            X = np.vstack(feats)
            m = model_for_time(models[r], hours_t[hs[0]])
            pred = np.clip(m.predict(X), 0, None).reshape(len(hs), n).T
            ml[:, hs] = pred
            stack = np.stack(feats, axis=1)               # [n, len(hs), F]
            p95[:, hs] = stack[:, :, P95_7D]
            per[:, hs] = stack[:, :, PERSIST]
        a = alloc[r][:, None]
        for name, arr in (("ml", ml), ("p95_7d", p95), ("persistence", per)):
            # fall back to the original allocation when no history exists (NaN feature)
            arr = np.where(np.isfinite(arr), arr, 1.0)
            out[name][r] = (arr * a).astype(np.float32)
    return out


def drift_streams(u: dict, L: dict, dcfg: dict, deltas: list[float]) -> dict:
    """Policy-independent ADWIN detections on hourly P95 level (any resource) -> {delta: bool [n, H]}."""
    a = dcfg["adwin"]
    hist_h = L["history_days"] * 24
    ref = (max(0, hist_h - 7 * 24), hist_h)
    out = {}
    lv = {r: hourly_p95(ur, L["sph"]) for r, ur in u.items()}
    for dlt in deltas:
        acc = None
        for r in u:
            det = level_detections(lv[r], hist_h, ref, dlt, int(a["grace_hourly"]), int(a["clock"]), int(a["min_window_length"]))
            det = det[:, :L["H"]]
            acc = det if acc is None else (acc | det)
        out[float(dlt)] = acc
    return out


def save_cache(path: Path, vm_ids, groups, u_eval: dict, qhat: dict, level: dict, onset_hours, meta: dict) -> None:
    arrs = {"vm_ids": np.asarray(vm_ids, dtype=object).astype(str), "groups": np.asarray(groups, dtype=object).astype(str),
            "onset_hours": np.asarray(onset_hours if onset_hours is not None else [], dtype=np.int64)}
    for r, v in u_eval.items():
        arrs[f"u_{r}"] = v
    for src, d in qhat.items():
        for r, v in d.items():
            arrs[f"q_{src}_{r}"] = v
    for dlt, v in level.items():
        arrs[f"level_{dlt}"] = v
    np.savez_compressed(path, **arrs)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


class _Arrays(dict):
    @property
    def files(self):
        return list(self.keys())


def load_cache(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return {"z": z, "meta": meta}


def vm_inputs(cache: dict, panel: Panel, cat: Catalogue, dcfg: dict, L: dict) -> list[VMInput]:
    # NpzFile decompresses an array on every key access, so materialise each array once.
    z = cache["z"]
    z = _Arrays({k: z[k] for k in z.files})
    res = list(dcfg["resources"])
    vm_ids = z["vm_ids"].tolist()
    groups = z["groups"].tolist()
    rows = rows_for(panel, vm_ids)
    alloc = {r: panel.alloc(r)[rows] for r in ("cpu", "mem")}
    start = cat.cover_many(alloc["cpu"], alloc["mem"])
    onset = z["onset_hours"]
    deltas = [k for k in z.files if k.startswith("level_")]
    H, sph = L["H"], L["sph"]
    out = []
    for i, vm in enumerate(vm_ids):
        dem = {r: (z[f"u_{r}"][i].reshape(H, sph).astype(np.float64) * alloc[r][i]) for r in res}
        q = {}
        for src in ("ml", "p95_7d", "persistence"):
            q[src] = {r: z[f"q_{src}_{r}"][i].astype(np.float64) for r in res}
        level = {float(k.split("_", 1)[1]): z[k][i] for k in deltas}
        out.append(VMInput(vm, groups[i], dem, {r: float(alloc[r][i]) for r in ("cpu", "mem")}, int(start[i]), q, level,
                           int(onset[i]) if len(onset) else None))
    return out


# ----------------------------------------------------------------------------------------------- policies
def baseline_policies() -> list[PolicyConfig]:
    return [
        PolicyConfig("B0_as_provisioned", source="none", schedule="none", tracking=False, gate=False, reactive=False),
        PolicyConfig("B1_percentile", source="p95_7d", schedule="periodic", tracking=False, gate=False, reactive=False),
        PolicyConfig("B2_persistence", source="persistence", schedule="periodic", tracking=False, gate=False, reactive=False),
    ]


def factorial_policies(params: dict) -> list[PolicyConfig]:
    out = []
    for sch in SCHEDULES:
        for trk in (True, False):
            for gate in (True, False):
                out.append(PolicyConfig(cell_name(sch, trk, gate), source="ml", schedule=sch, tracking=trk,
                                        log_margin=params["fixed_log_margin"], ell_init=params["ell_init"],
                                        gamma=params["gamma"], gate=gate, reactive=True,
                                        adwin_delta=params["adwin_delta"]))
    return out


def cell_name(schedule: str, tracking: bool, gate: bool) -> str:
    return f"F[{schedule}|trk={'on' if tracking else 'off'}|gate={'on' if gate else 'off'}]"


ALIASES = {
    "DRB": cell_name("periodic+drift", True, True),
    "B3_fixed_margin": cell_name("periodic", False, False),
    "B4_always_adapt": cell_name("daily", True, False),
    "B5_placebo": cell_name("periodic+placebo", True, True),
    "H1_tracking_off": cell_name("periodic+drift", False, True),
    # H3b (added 2026-11-29, option B): drift alarms trigger reviews but every proposed resize is executed
    "H3b_alarm_no_gate": cell_name("periodic+drift", True, False),
}


def _seed_for(vm_id: str, arm: str, base: int) -> int:
    return (zlib.crc32(f"{vm_id}|{arm}".encode()) + base) % (2**31 - 1)


def run_vm(vm: VMInput, ctx: SimContext, policies: list[PolicyConfig], arm: str, seed: int,
           with_oracles: bool = True) -> list[dict]:
    prep = prepare(vm, ctx)
    rows = []
    trig = {}
    non_placebo = [p for p in policies if p.schedule != "periodic+placebo"]
    placebo = [p for p in policies if p.schedule == "periodic+placebo"]
    for p in non_placebo:
        r = simulate(prep, p, ctx)
        if p.schedule == "periodic+drift":
            trig[(p.tracking, p.gate)] = r["n_triggers"]
        rows.append(r)
    for p in placebo:
        n = trig.get((p.tracking, p.gate), 0)
        ph = placebo_hours(n, prep.H, ctx.period_hours, _seed_for(vm.vm_id, arm, seed))
        rows.append(simulate(prep, p, ctx, placebo=ph))
    if with_oracles:
        o = oracle_dp(prep.exc_cnt, prep.valid_cnt, ctx.cat.price, vm.start, ctx.alpha, ctx.lam)
        o.update(oracle_static(prep.exc_cnt, prep.valid_cnt, ctx.cat.price, ctx.alpha, ctx.period_hours))
        for r in rows:
            r.update(o)
    for r in rows:
        r["arm"] = arm
    return rows


def run_many(vms: list[VMInput], ctx: SimContext, policies: list[PolicyConfig], arm: str, seed: int,
             n_jobs: int = 1, with_oracles: bool = True, chunk: int = 25) -> pd.DataFrame:
    if n_jobs == 1:
        rows = [r for vm in vms for r in run_vm(vm, ctx, policies, arm, seed, with_oracles)]
    else:
        from joblib import Parallel, delayed

        def work(batch):
            return [r for vm in batch for r in run_vm(vm, ctx, policies, arm, seed, with_oracles)]
        batches = [vms[i:i + chunk] for i in range(0, len(vms), chunk)]
        res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(work)(b) for b in batches)
        rows = [r for part in res for r in part]
    return pd.DataFrame(rows)


def policy_table(policies: list[PolicyConfig]) -> pd.DataFrame:
    return pd.DataFrame([asdict(p) for p in policies])
