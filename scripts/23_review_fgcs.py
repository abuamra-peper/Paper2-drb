"""Post-registration EXPLORATORY analyses for the 7-point review before submission to FGCS (18 Dec 2026).

Approved by the author on 2026-12-18 02:37 (Asia/Riyadh), option A. Spec written before any run:
Spec_Review_Analyses_v20261218.md. src/, configs/, tests/ and scripts 01-22 are used unchanged.

Steps (each writes results/<ds>/<tag>/ and a manifest):
  repro    Re-run DRB and B1 on the test group and assert per-VM equality with results/<ds>/primary (gate for all else).
  windows  R2: static-oracle size in 7-day windows every 24 h over the evaluation window; changes vs alarms.
  gate     R3: DRB and DRB with gate off for several restart costs lambda; instrumented count of blocked downsizes.
  pct      R4: percentile rules q x w, selection on validation (risk-matched to DRB), evaluation on test.
  timing   R6: wall-clock and memory per component.
  analyse  Builds reports/review_fgcs.md / .json.

  python scripts/23_review_fgcs.py repro azure_dz
  python scripts/23_review_fgcs.py windows azure_dz
  python scripts/23_review_fgcs.py gate azure_dz --n-jobs 4
  python scripts/23_review_fgcs.py pct azure_dz --n-jobs 4
  python scripts/23_review_fgcs.py timing azure_dz
  python scripts/23_review_fgcs.py analyse x
"""
import argparse
import dataclasses
import importlib.util
import inspect
import json
import platform
import textwrap
import time
import tracemalloc
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

import drb.simulator as simmod
from drb.catalogue import load_catalogue
from drb.config import CONFIGS, REPORTS, RESULTS, RunManifest, dataset_cfg
from drb.features import fast_nanquantile
from drb.panel import load_panel
from drb.pipeline import (baseline_policies, derived_dir, inject, layout, load_cache, panel_dir, rows_for, run_many,
                          sim_context, utilisation, vm_inputs)
from drb.simulator import PolicyConfig, prepare, simulate
from drb.stats import mcnemar_exact, wilson_ci

HERE = Path(__file__).resolve().parent
SEED = 2026
DRB = "F[periodic+drift|trk=on|gate=on]"
DRB_NOGATE = "F[periodic+drift|trk=on|gate=off]"
B1 = "B1_percentile"
LAMBDAS = [2.0, 12.0, 24.0, 48.0, 72.0, 96.0]
QS = [0.90, 0.95, 0.99, 1.00]
WS = [1, 3, 7]


def _load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").replace("-", "_"), HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s14 = _load("14_exploratory_runs.py")
s16 = _load("16_revision_analyses.py")


def params():
    return json.loads((CONFIGS / "selected_params_azure_dz_a0.05.json").read_text(encoding="utf-8"))


def setup(ds, alpha=None):
    dcfg = dataset_cfg(ds)
    cat = load_catalogue(None, "nearest")
    panel = s14.meta_only_panel(ds)
    L = layout(panel.T, dcfg)
    ctx = sim_context(cat, dcfg, L, alpha if alpha is not None else dcfg["alpha"])
    return dcfg, cat, panel, L, ctx


def drb_nogate(p):
    return s14.drb(p).with_(name=DRB_NOGATE, gate=False)


def b1():
    return [x for x in baseline_policies() if x.name == B1][0]


def tag_for(alpha):
    return f"a{alpha:g}"


def load_vms(ds, split, arm, alpha=0.05):
    dcfg, cat, panel, L, ctx = setup(ds, alpha)
    cache = load_cache(derived_dir(ds) / f"cache_{split}_{arm}_{tag_for(alpha)}.npz")
    return vm_inputs(cache, panel, cat, dcfg, L), cache


KEYS = ["cost_pct", "bv", "exc_rate", "resizes", "n_reviews", "n_triggers"]


# ------------------------------------------------------------------------------------------------ repro
def cmd_repro(a):
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    out = {}
    for arm in ("natural", "injected"):
        vms, _ = load_vms(a.dataset, "test", arm)
        df = run_many(vms, ctx, [s14.drb(p), b1()], arm, dcfg["seed"], n_jobs=a.n_jobs, with_oracles=False)
        ref = pd.read_parquet(RESULTS / a.dataset / "primary" / f"runs_{arm}.parquet")
        m = df.merge(ref, on=["vm_id", "policy"], suffixes=("", "_ref"))
        assert len(m) == 2 * len(vms), (len(m), len(vms))
        bad = {k: int((~np.isclose(m[k].astype(float), m[k + "_ref"].astype(float), rtol=0, atol=1e-12, equal_nan=True)).sum())
               for k in KEYS}
        out[arm] = {"rows": len(m), "mismatches": bad}
        print(arm, out[arm], flush=True)
        assert sum(bad.values()) == 0, "reproduction gate FAILED"
    d = RESULTS / a.dataset / "rv_repro"
    d.mkdir(parents=True, exist_ok=True)
    (d / "repro.json").write_text(json.dumps(out, indent=2))
    print("reproduction gate PASSED")


# ------------------------------------------------------------------------------------------------ R2 windows
def cmd_windows(a):
    s06 = _load("06_drift_rq1.py")
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    cache = load_cache(derived_dir(a.dataset) / f"cache_test_natural_{tag_for(dcfg['alpha'])}.npz")
    z = cache["z"]
    vm_ids = z["vm_ids"].tolist()
    rows = rows_for(panel, vm_ids)
    alloc_c = panel.alloc("cpu")[rows]
    alloc_m = panel.alloc("mem")[rows]
    u = z["u_cpu"].astype(np.float64)                             # [n, H*sph] fraction of allocation
    sph = L["sph"]
    spd = 24 * sph
    dem = u * alloc_c[:, None]
    valid = np.isfinite(dem)
    nwin = L["eval_days"] - 7 + 1
    sizes = []
    for k in range(nwin):
        sl = slice(k * spd, (k + 7) * spd)
        sizes.append(s06.weekly_optimal({"cpu": dem[:, sl]}, valid[:, sl], cat, dcfg["theta"], dcfg["alpha"],
                                        {"mem": alloc_m}))
    S = np.stack(sizes, axis=1)                                   # [n, nwin]
    ok = (S >= 0).all(axis=1)
    ch = (S[:, 1:] != S[:, :-1]) & ok[:, None]
    n_ch = ch.sum(axis=1)
    any_ch = n_ch > 0
    first_ch_day = np.where(any_ch, np.argmax(ch, axis=1) + 1, -1)     # window index k of first new size = start day
    first_last = ok & (S[:, 0] != S[:, -1])
    pr = cat.price
    up = np.zeros(len(S), bool)
    dn = np.zeros(len(S), bool)
    for i in np.flatnonzero(any_ch):
        dif = np.sign(pr[S[i, 1:]] - pr[S[i, :-1]])
        up[i] = (dif > 0).any()
        dn[i] = (dif < 0).any()
    lev = z[f"level_{float(params()['adwin_delta'])}"] if f"level_{float(params()['adwin_delta'])}" in z.files else z["level_0.01"]
    alarm = lev.any(axis=1)
    first_alarm_h = np.where(alarm, np.argmax(lev, axis=1), -1)
    n = int(ok.sum())

    def w(k, m):
        p_, lo, hi = wilson_ci(int(k), int(m))
        return {"k": int(k), "n": int(m), "share": p_, "ci": [lo, hi]}
    both = ok & any_ch & alarm
    lag_days = (first_ch_day[both] * 24 - first_alarm_h[both]) / 24.0
    res = {
        "dataset": a.dataset, "n_windows": int(nwin), "window_days": 7, "step_hours": 24,
        "first_vs_last_window": w(first_last.sum(), n),
        "any_change_sliding": w(any_ch.sum(), n),
        "changes_per_vm_mean": float(n_ch[ok].mean()),
        "changes_dist": {str(k): int((n_ch[ok] == k).sum()) for k in range(0, int(n_ch.max()) + 1)},
        "any_up": w(up.sum(), n), "any_down": w(dn.sum(), n),
        "transient_change_first_eq_last": w((any_ch & ~first_last & ok).sum(), n),
        "first_change_day_median": float(np.median(first_ch_day[any_ch & ok])) if (any_ch & ok).any() else None,
        "alarm_share": w((alarm & ok).sum(), n),
        "change_given_alarm": w((any_ch & alarm & ok).sum(), (alarm & ok).sum()),
        "change_given_no_alarm": w((any_ch & ~alarm & ok).sum(), (~alarm & ok).sum()),
        "alarm_given_change": w((any_ch & alarm & ok).sum(), (any_ch & ok).sum()),
        "first_change_minus_first_alarm_days_median": float(np.median(lag_days)) if len(lag_days) else None,
        "first_change_minus_first_alarm_days_iqr": [float(x) for x in np.percentile(lag_days, [25, 75])] if len(lag_days) else None,
        "change_before_first_alarm": int((lag_days < 0).sum()), "n_alarm_and_change": int(both.sum()),
        "infeasible": int((~ok).sum()),
    }
    d = RESULTS / a.dataset / "rv_windows"
    d.mkdir(parents=True, exist_ok=True)
    (d / "windows.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(S, index=vm_ids).to_parquet(d / "window_sizes.parquet")
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ R3 gate
def instrumented_gate():
    src = textwrap.dedent(inspect.getsource(simmod.simulate))
    rep = [
        ("def simulate(", "def simulate_gate("),
        ("    st = {\"cost\": 0.0,", "    st = {\"_prop\": 0, \"_blk_pay\": 0, \"_blk_dwell\": 0, \"cost\": 0.0,"),
        ("        if price[cand] < price[cur]:\n            if not pol.gate:\n",
         "        if price[cand] < price[cur]:\n            st[\"_prop\"] += 1\n            if not pol.gate:\n"),
        ("            if saving > ctx.lam * price[cur] and (h - st[\"last_resize\"]) >= ctx.dwell_hours:\n                return do_resize(cur, cand, h)\n",
         "            if saving > ctx.lam * price[cur] and (h - st[\"last_resize\"]) >= ctx.dwell_hours:\n                return do_resize(cur, cand, h)\n"
         "            if not saving > ctx.lam * price[cur]:\n                st[\"_blk_pay\"] += 1\n            else:\n                st[\"_blk_dwell\"] += 1\n"),
        ("    return out\n", "    out[\"proposed_downs\"] = st[\"_prop\"]\n    out[\"blocked_payback\"] = st[\"_blk_pay\"]\n"
                           "    out[\"blocked_dwell\"] = st[\"_blk_dwell\"]\n    return out\n"),
    ]
    for old, new in rep:
        assert src.count(old) == 1, f"anchor not unique: {old[:60]!r}"
        src = src.replace(old, new)
    ns = dict(vars(simmod))
    exec(compile(src, "<simulate_gate>", "exec"), ns)
    return ns["simulate_gate"]


def _gate_batch(vms, ctx, pols, lams, arm):
    simg = instrumented_gate()
    rows = []
    for vm in vms:
        prep = prepare(vm, ctx)
        for lam in lams:
            c = dataclasses.replace(ctx, lam=lam)
            for p in pols:
                r = simg(prep, p, c)
                if lam == lams[0] and vm is vms[0]:
                    ref = simulate(prep, p, c)
                    assert all(r[k] == ref[k] or (r[k] != r[k] and ref[k] != ref[k]) for k in ref), "instrumented != simulate"
                r["lam"] = lam
                r["arm"] = arm
                rows.append(r)
    return rows


def cmd_gate(a):
    from joblib import Parallel, delayed
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    pols = [s14.drb(p), drb_nogate(p)]
    d = RESULTS / a.dataset / "rv_gate"
    d.mkdir(parents=True, exist_ok=True)
    man = RunManifest("23_review_fgcs", vars(a))
    # equality check of the instrumented copy on 50 VMs, every field
    vms, _ = load_vms(a.dataset, "test", "natural")
    simg = instrumented_gate()
    for vm in vms[:50]:
        prep = prepare(vm, ctx)
        for pol in pols:
            r, ref = simg(prep, pol, ctx), simulate(prep, pol, ctx)
            for k, v in ref.items():
                assert (v == r[k]) or (isinstance(v, float) and np.isnan(v) and np.isnan(r[k])), k
    for arm in ("natural", "injected"):
        vms, _ = load_vms(a.dataset, "test", arm)
        batches = [vms[i:i + 25] for i in range(0, len(vms), 25)]
        parts = Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(_gate_batch)(b, ctx, pols, LAMBDAS, arm) for b in batches)
        df = pd.DataFrame([r for part in parts for r in part])
        df.to_parquet(d / f"runs_{arm}.parquet", index=False)
        man.output(f"runs_{arm}", d / f"runs_{arm}.parquet")
        # primary lambda must reproduce the released DRB rows
        ref = pd.read_parquet(RESULTS / a.dataset / "primary" / f"runs_{arm}.parquet")
        m = df[(df.lam == 2.0) & (df.policy.isin([DRB, DRB_NOGATE]))].merge(ref, on=["vm_id", "policy"], suffixes=("", "_ref"))
        for k in ("cost_pct", "bv", "resizes"):
            assert np.allclose(m[k].astype(float), m[k + "_ref"].astype(float), rtol=0, atol=1e-12), k
        print(arm, df.groupby(["lam", "policy"]).agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"),
              prop=("proposed_downs", "sum"), blk=("blocked_payback", "sum"), dw=("blocked_dwell", "sum")).round(4).to_string(), flush=True)
    print("manifest:", man.save())


# ------------------------------------------------------------------------------------------------ R4 percentile
def pct_name(q, w):
    return f"PCT[q{q:.2f}|{w}d]"


def percentile_sources(ds, split, arm, vm_ids, alpha):
    """Absolute-demand percentile forecasts [n, H] for every (q, w) at each evaluation hour, computed exactly as the
    registered p95_7d source (features.compute_features -> fast_nanquantile on u[:, t-w*spd:t], NaN -> allocation)."""
    dcfg = dataset_cfg(ds)
    cat = load_catalogue(None, "nearest")
    panel = load_panel(panel_dir(ds))
    L = layout(panel.T, dcfg)
    rows = rows_for(panel, vm_ids)
    res = list(dcfg["resources"])
    u = utilisation(panel, rows, res, False)
    alloc = {r: panel.alloc(r)[rows] for r in ("cpu", "mem")}
    if arm == "injected":
        man_df = pd.read_csv(derived_dir(ds) / "dip_manifest.csv").set_index("vm_id").loc[list(vm_ids)].reset_index()
        u = inject(u, alloc, man_df, cat, dcfg, L)
    uc = u["cpu"]
    H, sph, spd = L["H"], L["sph"], L["spd"]
    out = {pct_name(q, w): np.empty((len(rows), H), np.float32) for q in QS for w in WS}
    for h in range(H):
        t = L["eval_start"] + h * sph
        for w in WS:
            qv = fast_nanquantile(uc[:, max(0, t - w * spd):t], tuple(QS))
            for j, q in enumerate(QS):
                out[pct_name(q, w)][:, h] = qv[j]
    a = alloc["cpu"][:, None]
    for k in out:
        out[k] = (np.where(np.isfinite(out[k]), out[k], 1.0) * a).astype(np.float32)
    return out


def add_sources(vms, src):
    for i, vm in enumerate(vms):
        for k, arr in src.items():
            vm.qhat[k] = {"cpu": arr[i].astype(np.float64)}


def pct_policy(q, w):
    return PolicyConfig(pct_name(q, w), source=pct_name(q, w), schedule="periodic", tracking=False, gate=False,
                        reactive=False)


def stack_policy(q, w, p):
    return PolicyConfig(f"STACK[{pct_name(q, w)}|trk|daily]", source=pct_name(q, w), schedule="daily", tracking=True,
                        ell_init=p["ell_init"], gamma=p["gamma"], gate=True, reactive=True, adwin_delta=p["adwin_delta"])


def _run(vms, ctx, pols, arm, seed, n_jobs):
    return run_many(vms, ctx, pols, arm, seed, n_jobs=n_jobs, with_oracles=False)


def cmd_pct(a):
    p = params()
    d = RESULTS / a.dataset / "rv_pct"
    d.mkdir(parents=True, exist_ok=True)
    man = RunManifest("23_review_fgcs", vars(a))
    selected = {}
    alphas = [0.05, 0.01] if a.dataset == "azure_dz" else [0.05]
    for alpha in alphas:
        dcfg, cat, panel, L, ctx = setup(a.dataset, alpha)
        if a.dataset == "azure_dz":
            vms, cache = load_vms(a.dataset, "val", "natural", alpha)
            src = percentile_sources(a.dataset, "val", "natural", cache["z"]["vm_ids"].tolist(), alpha)
            add_sources(vms, src)
            # exactness check: q0.95/7d equals the registered p95_7d source
            for vm in vms[:200]:
                assert np.array_equal(vm.qhat[pct_name(0.95, 7)]["cpu"], vm.qhat["p95_7d"]["cpu"]), vm.vm_id
            pols = [s14.drb(p)] + [pct_policy(q, w) for q in QS for w in WS]
            df = _run(vms, ctx, pols, "natural", dcfg["seed"], a.n_jobs)
            df.to_parquet(d / f"val_{tag_for(alpha)}.parquet", index=False)
            g = df.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"))
            target = g.loc[DRB, "bvr"]
            cand = g.drop(index=DRB)
            cand = cand[cand.bvr <= target + 1e-12]
            if len(cand):
                cand = cand.assign(w=[int(i.split("|")[1][:-2]) for i in cand.index]).sort_values(["cost", "w"])
                sel = cand.index[0]
            else:
                sel = g.drop(index=DRB).sort_values(["bvr", "cost"]).index[0]
            selected[str(alpha)] = {"rule": sel, "val_target_bvr": float(target), "val": g.round(6).to_dict("index"),
                                    "met_target": bool(len(cand))}
            print(f"alpha={alpha}: DRB val BVR {target:.4f}; selected {sel}", flush=True)
        else:
            sel_v2 = json.loads((RESULTS / "azure_dz" / "rv_pct" / "selected.json").read_text())
            sel = sel_v2[str(alpha)]["rule"]
            selected[str(alpha)] = {"rule": sel, "from": "azure_dz validation"}
        q = float(sel.split("q")[1].split("|")[0])
        w = int(sel.split("|")[1][:-2])
        arms = ["natural", "injected"] if alpha == 0.05 else ["natural"]
        for arm in arms:
            vms, cache = load_vms(a.dataset, "test", arm, alpha)
            src = percentile_sources(a.dataset, "test", arm, cache["z"]["vm_ids"].tolist(), alpha)
            add_sources(vms, {k: v for k, v in src.items() if k in (pct_name(q, w), pct_name(0.95, 7))})
            pols = [s14.drb(p), b1(), pct_policy(q, w), stack_policy(q, w, p), stack_policy(0.95, 7, p)]
            pols = list({x.name: x for x in pols}.values())
            df = _run(vms, ctx, pols, arm, dcfg["seed"], a.n_jobs)
            df.to_parquet(d / f"test_{tag_for(alpha)}_{arm}.parquet", index=False)
            man.output(f"test_{alpha}_{arm}", d / f"test_{tag_for(alpha)}_{arm}.parquet")
            print(alpha, arm, df.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean")).round(4).to_string(), flush=True)
    (d / "selected.json").write_text(json.dumps(selected, indent=2))
    print("manifest:", man.save())


# ------------------------------------------------------------------------------------------------ R6 timing
def _median_time(fn, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def cmd_timing(a):
    from drb.forecaster import fit_models
    from drb.pipeline import compute_features, train_forecasters  # noqa: F401
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    vms, _ = load_vms(a.dataset, "test", "natural")
    vms = vms[:300]
    preps = [prepare(v, ctx) for v in vms]
    H = L["H"]
    pols = {
        "B1 percentile (periodic review)": b1(),
        "Constant margin, periodic review": s16.fixed(-0.2119140625, "periodic", p),
        "Tracking, periodic review": s16.tracked("periodic", p),
        "Tracking, daily review": s16.tracked("daily", p),
        "Tracking + drift reviews (ADWIN), gate off": drb_nogate(p),
        "DRB (tracking + ADWIN + gate)": s14.drb(p),
    }
    out = {"host": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version()},
           "n_vms": len(vms), "hours_per_vm": H, "sim": {}}
    for name, pol in pols.items():
        t = _median_time(lambda: [simulate(pr, pol, ctx) for pr in preps])
        out["sim"][name] = {"sec_total": t, "us_per_vm_hour": 1e6 * t / (len(preps) * H)}
    t = _median_time(lambda: [prepare(v, ctx) for v in vms])
    out["prepare_us_per_vm_hour"] = 1e6 * t / (len(vms) * H)
    # ADWIN cost isolated: detector updates on a 0/1 stream of length H per VM
    from drb.drift import Adwin
    rng = np.random.default_rng(SEED)
    streams = (rng.random((len(vms), H)) < 0.05).astype(float)

    def adw():
        for s in streams:
            det = Adwin(p["adwin_delta"], ctx.adwin_grace, ctx.adwin_clock, ctx.adwin_min_window)
            for x in s:
                det.update(x)
    t = _median_time(adw, reps=3)
    out["adwin_us_per_update"] = 1e6 * t / streams.size
    # forecaster: training for one retraining time on the training group, inference per VM-hour
    full = load_panel(panel_dir(a.dataset))
    sp = pd.read_csv(derived_dir(a.dataset) / "splits.csv")
    tr = rows_for(full, sp.loc[sp.split == "train", "vm_id"])
    u_tr = utilisation(full, tr, ["cpu"], False)["cpu"]
    lv = np.log(full.alloc("cpu")[tr])
    lm = np.log(full.alloc("mem")[tr])
    f = dcfg["forecaster"]
    kind = f["kind"]
    tracemalloc.start()
    t0 = time.perf_counter()
    models = fit_models(u_tr, lv, lm, L["retrain_times"][:1], L["horizon_steps"], f["origin_stride_hours"] * L["sph"],
                        f["history_min_days"] * L["spd"], L["spd"], dcfg["alpha"], kind, f[kind], dcfg["seed"])
    out["train_one_retrain_sec"] = time.perf_counter() - t0
    out["train_peak_mem_mb"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    out["train_rows"] = int(models[0][2])
    out["n_train_vms"] = int(len(tr))
    m = models[0][1]
    te = rows_for(full, [v.vm_id for v in vms])
    u_te = utilisation(full, te, ["cpu"], False)["cpu"]
    lvt = np.log(full.alloc("cpu")[te])
    lmt = np.log(full.alloc("mem")[te])
    t_feat = _median_time(lambda: [compute_features(u_te, L["eval_start"] + h * L["sph"], L["spd"], dcfg["alpha"],
                                                    L["horizon_steps"], lvt, lmt) for h in range(0, H, 24)], reps=3)
    X = compute_features(u_te, L["eval_start"], L["spd"], dcfg["alpha"], L["horizon_steps"], lvt, lmt)
    t_pred = _median_time(lambda: m.predict(X), reps=5)
    nfh = len(range(0, H, 24)) * len(vms)
    out["features_us_per_vm_review"] = 1e6 * t_feat / nfh
    out["predict_us_per_vm_review"] = 1e6 * t_pred / len(vms)
    model_dir = derived_dir(a.dataset) / f"models_{tag_for(dcfg['alpha'])}"
    out["model_file_mb"] = [round(x.stat().st_size / 2 ** 20, 2) for x in sorted(model_dir.glob("cpu_*.txt"))] if model_dir.exists() else None
    # memory of one VM simulation (peak, DRB)
    tracemalloc.start()
    simulate(preps[0], s14.drb(p), ctx)
    out["sim_peak_mem_kb_one_vm"] = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    d = RESULTS / a.dataset / "rv_timing"
    d.mkdir(parents=True, exist_ok=True)
    (d / "timing.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ R7/R8 round 2
def make_catalogue(kind, base):
    from drb.catalogue import Catalogue
    if kind == "C0":
        return base
    lin = load_catalogue(None, "linear")
    X = np.c_[lin.vcpu, lin.mem_gb]
    coef = np.linalg.lstsq(X, lin.price, rcond=None)[0]           # registered linear price model
    if kind == "C1":
        v = np.array([c for c in range(1, 65) for _ in (2, 4, 8)], float)
        m = np.array([c * r for c in range(1, 65) for r in (2, 4, 8)], float)
        pr = coef[0] * v + coef[1] * m
    elif kind in ("C2", "C3"):
        v = np.array([1, 2, 4, 8, 16, 20, 32, 48, 64] if kind == "C2" else list(range(1, 65)), float)
        m = np.full(len(v), 1e9)
        pr = coef[0] * v
    o = np.lexsort((m, v, pr))
    return Catalogue([f"{kind}_{i}" for i in range(len(v))], v[o], m[o], pr[o], "linear", kind)


def cluster_ci(x, g, rng, nb=10000):
    x = np.asarray(x, float)
    df = pd.DataFrame({"x": x, "g": g}).groupby("g")["x"].agg(["sum", "count"])
    S, N = df["sum"].to_numpy(), df["count"].to_numpy()
    idx = rng.integers(0, len(S), (nb, len(S)))
    bs = S[idx].sum(1) / N[idx].sum(1)
    return {"share": float(S.sum() / N.sum()), "k": int(S.sum()), "n": int(N.sum()), "clusters": int(len(S)),
            "ci95_cluster": [float(v) for v in np.percentile(bs, [2.5, 97.5])],
            "ci95_wilson": list(wilson_ci(int(S.sum()), int(N.sum()))[1:])}


def _sizes(dem, valid, cat, theta, alpha, mem, s06, windows, spd):
    return np.stack([s06.weekly_optimal({"cpu": dem[:, a * spd:b * spd]}, valid[:, a * spd:b * spd], cat, theta, alpha,
                                        {"mem": mem}) for a, b in windows], axis=1)


def cmd_round2(a):
    from drb.drift import hourly_p95, level_detections
    s06 = _load("06_drift_rq1.py")
    rng = np.random.default_rng(SEED)
    dcfg, base, panel, L, ctx = setup(a.dataset)
    spd = 24 * L["sph"]
    out = {"catalogues": {}, "table4": {}}
    # test group, evaluation window, both arms
    tv = {}
    for arm in ("natural", "injected"):
        cache = load_cache(derived_dir(a.dataset) / f"cache_test_{arm}_{tag_for(dcfg['alpha'])}.npz")
        z = cache["z"]
        rows = rows_for(panel, z["vm_ids"].tolist())
        ac, am = panel.alloc("cpu")[rows], panel.alloc("mem")[rows]
        dem = z["u_cpu"].astype(np.float64) * ac[:, None]
        tv[arm] = (dem, np.isfinite(dem), am, z["groups"], z["level_0.01"].any(axis=1))
    ed = L["eval_days"]
    fl = [(0, 7), (ed - 7, ed)]
    sl = [(k, k + 7) for k in range(ed - 6)]
    # whole trace, all eligible VMs (first vs last trace week)
    full = load_panel(panel_dir(a.dataset))
    el = pd.read_parquet(derived_dir(a.dataset) / "eligibility.parquet")
    er = rows_for(full, el.loc[el.eligible, "vm_id"])
    eg = full.meta["group"].to_numpy()[er]
    nd = L["n_days"]
    for kind in ("C0", "C1", "C2", "C3"):
        cat = make_catalogue(kind, base)
        dem, val, am, g, _ = tv["natural"]
        S = _sizes(dem, val, cat, dcfg["theta"], dcfg["alpha"], am, s06, fl, spd)
        W = _sizes(dem, val, cat, dcfg["theta"], dcfg["alpha"], am, s06, sl, spd)
        floor = cat.cover_many(np.zeros(len(am)), am)
        ok = (S >= 0).all(1)
        res = {"n_sizes": cat.S,
               "test_first_last": cluster_ci((S[:, 0] != S[:, 1]) & ok, g, rng),
               "test_sliding_any": cluster_ci(((W[:, 1:] != W[:, :-1]).any(1)) & ok, g, rng),
               "test_at_floor_both": cluster_ci((S[:, 0] == floor) & (S[:, 1] == floor), g, rng)}
        parts = []
        for c0 in range(0, len(er), 1000):
            rr = er[c0:c0 + 1000]
            d = np.asarray(full.arrays["cpu"][rr], float) * full.alloc("cpu")[rr][:, None]
            parts.append(_sizes(d, np.isfinite(d), cat, dcfg["theta"], dcfg["alpha"], full.alloc("mem")[rr], s06,
                                [(0, 7), (nd - 7, nd)], spd))
        E = np.vstack(parts)
        eok = (E >= 0).all(1)
        res["eligible_first_last"] = cluster_ci(((E[:, 0] != E[:, 1]) & eok)[eok], eg[eok], rng)
        out["catalogues"][kind] = res
        print(kind, cat.S, {k: (round(100 * v["share"], 2), [round(100 * x, 1) for x in v["ci95_cluster"]])
                            for k, v in res.items() if isinstance(v, dict)}, flush=True)
    # R8 table-4 cluster intervals (registered catalogue)
    t4 = {}
    for arm in ("natural", "injected"):
        dem, val, am, g, alarm = tv[arm]
        S = _sizes(dem, val, base, dcfg["theta"], dcfg["alpha"], am, s06, fl, spd)
        ch = (S[:, 0] != S[:, 1]) & (S >= 0).all(1)
        t4[arm] = {"alarm_b_0.01": cluster_ci(alarm, g, rng), "change_first_last": cluster_ci(ch, g, rng),
                   "alarm_no_change": cluster_ci(alarm & ~ch, g, rng),
                   "change_given_alarm": cluster_ci(ch[alarm], np.asarray(g)[alarm], rng),
                   "no_change_given_alarm": cluster_ci(~ch[alarm], np.asarray(g)[alarm], rng)}
    # whole-trace alarm, eligible VMs, delta 0.01 (same call as scripts/06)
    parts = []
    for c0 in range(0, len(er), 2000):
        lv = hourly_p95(np.asarray(full.arrays["cpu"][er[c0:c0 + 2000]]), L["sph"])
        parts.append(level_detections(lv, 7 * 24, (0, 7 * 24), 0.01, dcfg["adwin"]["grace_hourly"]).any(1))
    t4["eligible_alarm_0.01"] = cluster_ci(np.concatenate(parts), eg, rng)
    out["table4"] = t4
    d = RESULTS / a.dataset / "rv_round2"
    d.mkdir(parents=True, exist_ok=True)
    (d / "round2.json").write_text(json.dumps(out, indent=1))
    for k, v in t4.items():
        if "share" in v:
            print(k, round(100 * v["share"], 2), [round(100 * x, 1) for x in v["ci95_cluster"]])
        else:
            for kk, vv in v.items():
                print(k, kk, round(100 * vv["share"], 2), [round(100 * x, 1) for x in vv["ci95_cluster"]], [round(100 * x, 1) for x in vv["ci95_wilson"]])


def cmd_analyse(a):
    rng = np.random.default_rng(SEED)
    rep = {"exploratory": True}
    for ds in ("azure_dz", "azure_v1_dz"):
        r = {}
        f = RESULTS / ds / "rv_windows" / "windows.json"
        if f.exists():
            r["windows"] = json.loads(f.read_text())
        g = {}
        for arm in ("natural", "injected"):
            f = RESULTS / ds / "rv_gate" / f"runs_{arm}.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            g[arm] = {}
            for lam, dl in df.groupby("lam"):
                on = dl[dl.policy == DRB]
                c = s16.compare(dl, DRB, DRB_NOGATE, rng)
                g[arm][str(lam)] = {"cost_on": float(on.cost_pct.mean()), "bvr_on": float(on.bv.mean()),
                                    "cost_off": float(dl[dl.policy == DRB_NOGATE].cost_pct.mean()),
                                    "bvr_off": float(dl[dl.policy == DRB_NOGATE].bv.mean()),
                                    "proposed": int(on.proposed_downs.sum()), "blocked_payback": int(on.blocked_payback.sum()),
                                    "blocked_dwell": int(on.blocked_dwell.sum()),
                                    "vms_with_block": int((on.blocked_payback > 0).sum()),
                                    "dcost": c["cost"], "dbvr": c["bvr"]}
        r["gate"] = g
        sel = RESULTS / ("azure_dz") / "rv_pct" / "selected.json"
        pc = {}
        if sel.exists():
            S = json.loads(sel.read_text())
            for alpha, info in S.items():
                rule = info["rule"]
                for arm in ("natural", "injected"):
                    f = RESULTS / ds / "rv_pct" / f"test_a{float(alpha):g}_{arm}.parquet"
                    if not f.exists():
                        continue
                    df = pd.read_parquet(f)
                    lv = df.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"),
                                                  resizes=("resizes_per_vm_month", "mean"), reviews=("n_reviews", "mean"))
                    st = [x for x in df.policy.unique() if x.startswith("STACK[PCT[q0.95")][0]
                    sts = f"STACK[{rule}|trk|daily]"
                    pc[f"{alpha}_{arm}"] = {"rule": rule, "levels": lv.round(6).to_dict("index"),
                                            "DRB_minus_rule": s16.compare(df, DRB, rule, rng),
                                            "stack95_minus_DRB": s16.compare(df, st, DRB, rng),
                                            "stackSel_minus_rule": s16.compare(df, sts, rule, rng) if sts in set(df.policy) else None,
                                            "DRB_minus_B1": s16.compare(df, DRB, B1, rng)}
        r["pct"] = pc
        f = RESULTS / ds / "rv_timing" / "timing.json"
        if f.exists():
            r["timing"] = json.loads(f.read_text())
        rep[ds] = r
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "review_fgcs.json").write_text(json.dumps(rep, indent=1, default=float))
    print("written", REPORTS / "review_fgcs.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["repro", "windows", "gate", "pct", "timing", "round2", "analyse"])
    ap.add_argument("dataset")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    {"repro": cmd_repro, "windows": cmd_windows, "gate": cmd_gate, "pct": cmd_pct, "timing": cmd_timing, "round2": cmd_round2, "analyse": cmd_analyse}[a.step](a)


if __name__ == "__main__":
    main()
