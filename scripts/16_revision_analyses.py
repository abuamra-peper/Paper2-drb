"""Post-registration EXPLORATORY analyses for the 9-point review of manuscript v0.3 (7 Dec 2026).

Approved by the author on 2026-12-07 22:01 (Asia/Riyadh); plan and pre-stated decision rules in
P2_23_Revision_Plan_v0_5.md. Nothing here changes a registered verdict. src/, configs/, tests/ and scripts 01-15
are used unchanged; this file only adds new runs and new summaries.

Run steps (each writes results/<ds>/<tag>/ and a manifest):
  grid      Constant-margin grid next to the tracking policy with the SAME review schedule.
            --schedule periodic+drift reproduces the H1 comparator cell (A1, A3); periodic / daily give a review
            calendar that does not depend on the margin (A4). --split val runs the validation group (A2).
  placebo   DRB and matched-rate placebo B5 with several base seeds for the placebo hours (A5).
  trace     DRB re-simulated with an instrumented copy of drb.simulator.simulate that also returns the hourly
            exceedance of the chosen size and the hourly err_j; outputs are asserted identical to the registered
            simulate() (A7: transfer check per hour, hour- vs sample-weighting per VM, first decision for A6).
Analysis step:
  analyse   Builds reports/revision_v05.md / .json from all of the above and the existing result files.

Examples
  python scripts/16_revision_analyses.py grid azure_dz --split test --schedule periodic+drift --out-tag r_grid_pd
  python scripts/16_revision_analyses.py grid azure_dz --split val  --schedule periodic+drift --fine --out-tag r_grid_val
  python scripts/16_revision_analyses.py placebo azure_dz --seeds 20 --out-tag r_placebo
  python scripts/16_revision_analyses.py trace azure_dz --out-tag r_trace
  python scripts/16_revision_analyses.py analyse
"""
import argparse
import importlib.util
import inspect
import json
import math
import textwrap
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy.stats import norm

import drb.simulator as simmod
from drb.catalogue import load_catalogue
from drb.config import CONFIGS, REPORTS, RESULTS, RunManifest, dataset_cfg
from drb.pipeline import derived_dir, layout, load_cache, prepare, run_many, sim_context, vm_inputs
from drb.simulator import PolicyConfig, simulate
from drb.stats import mcnemar_exact

HERE = Path(__file__).resolve().parent
SEED = 2026
NB = 10000
COARSE = [-0.3, -0.2119140625, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]          # same grid as script 14
FINE = [round(-0.30 + 0.02 * k, 2) for k in range(41)]                       # -0.30 ... +0.50, step 0.02
DRB = "F[periodic+drift|trk=on|gate=on]"
OFF = "F[periodic+drift|trk=off|gate=on]"
B1 = "B1_percentile"
B5 = "F[periodic+placebo|trk=on|gate=on]"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), HERE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s14 = _load_script("14_exploratory_runs.py")    # meta_only_panel, drb(params) - reused unchanged


def params():
    return json.loads((CONFIGS / "selected_params_azure_dz_a0.05.json").read_text(encoding="utf-8"))


def setup(ds):
    dcfg = dataset_cfg(ds)
    cat = load_catalogue(None, "nearest")
    panel = s14.meta_only_panel(ds)
    L = layout(panel.T, dcfg)
    ctx = sim_context(cat, dcfg, L, dcfg["alpha"])
    return dcfg, cat, panel, L, ctx


def tracked(sched, p):
    return PolicyConfig(f"TRK[{sched}|gate=on]" if sched != "periodic+drift" else DRB, source="ml", schedule=sched,
                        tracking=True, ell_init=p["ell_init"], gamma=p["gamma"], gate=True, reactive=True,
                        adwin_delta=p["adwin_delta"])


def fixed(m, sched, p):
    return PolicyConfig(f"FIX[{m:+.4f}]|{sched}|gate=on", source="ml", schedule=sched, tracking=False,
                        log_margin=float(m), gate=True, reactive=True, adwin_delta=p["adwin_delta"])


# ------------------------------------------------------------------------------------------------ run steps
def cmd_grid(a):
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    margins = FINE if a.fine else (COARSE if not a.margins else [float(x) for x in a.margins.split(",")])
    pols = [tracked(a.schedule, p)] + [fixed(m, a.schedule, p) for m in margins]
    out = RESULTS / a.dataset / a.out_tag
    out.mkdir(parents=True, exist_ok=True)
    man = RunManifest("16_revision_analyses", vars(a))
    arms = ["natural"] if a.split == "val" else a.arms.split(",")
    (out / "settings.json").write_text(json.dumps({"step": "grid", "split": a.split, "schedule": a.schedule,
                                                   "margins": margins, "params": p, "exploratory": True}, indent=2))
    for arm in arms:
        cache = load_cache(derived_dir(a.dataset) / f"cache_{a.split}_{arm}_a0.05.npz")
        vms = vm_inputs(cache, panel, cat, dcfg, L)
        df = run_many(vms, ctx, pols, arm, dcfg["seed"], n_jobs=a.n_jobs, with_oracles=False)
        df.to_parquet(out / f"runs_{arm}.parquet", index=False)
        man.output(f"runs_{arm}", out / f"runs_{arm}.parquet")
        print(df.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean")).round(4).to_string(), flush=True)
    print("manifest:", man.save())


def cmd_placebo(a):
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    drb_p = tracked("periodic+drift", p)
    b5 = PolicyConfig(B5, source="ml", schedule="periodic+placebo", tracking=True, ell_init=p["ell_init"],
                      gamma=p["gamma"], gate=True, reactive=True, adwin_delta=p["adwin_delta"])
    out = RESULTS / a.dataset / a.out_tag
    out.mkdir(parents=True, exist_ok=True)
    man = RunManifest("16_revision_analyses", vars(a))
    seeds = [dcfg["seed"] + k for k in range(a.seeds)]          # k = 0 reproduces the registered placebo
    (out / "settings.json").write_text(json.dumps({"step": "placebo", "base_seeds": seeds, "exploratory": True}, indent=2))
    for arm in a.arms.split(","):
        cache = load_cache(derived_dir(a.dataset) / f"cache_test_{arm}_a0.05.npz")
        vms = vm_inputs(cache, panel, cat, dcfg, L)
        parts = []
        for sd in seeds:
            df = run_many(vms, ctx, [drb_p, b5], arm, sd, n_jobs=a.n_jobs, with_oracles=False)
            df["base_seed"] = sd
            parts.append(df if sd == seeds[0] else df[df.policy == B5])
            print(f"  {arm} seed {sd}: B5 BVR {df[df.policy == B5].bv.mean():.4f}", flush=True)
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(out / f"runs_{arm}.parquet", index=False)
        man.output(f"runs_{arm}", out / f"runs_{arm}.parquet")
    print("manifest:", man.save())


def instrumented_simulate():
    """Copy of drb.simulator.simulate that also returns hourly exceedance, err_j, size path and tracked hours.

    Built from the registered source text with four insertions; the caller asserts that every registered output
    field is identical to simulate()."""
    src = textwrap.dedent(inspect.getsource(simmod.simulate))
    rep = [
        ("def simulate(", "def simulate_traced("),
        ("    exc_by_hour = np.zeros(H, dtype=np.int64)\n",
         "    exc_by_hour = np.zeros(H, dtype=np.int64)\n    _err = np.full(H, np.nan)\n    _size = np.zeros(H, dtype=np.int64)\n"),
        ("        st[\"cost\"] += price[s]\n", "        st[\"cost\"] += price[s]\n        _size[h] = s\n"),
        ("            err_sum += err\n", "            err_sum += err\n            _err[h] = err\n"),
        ("    return out\n", "    out[\"_exc_by_hour\"] = exc_by_hour\n    out[\"_err\"] = _err\n    out[\"_size\"] = _size\n    return out\n"),
    ]
    for old, new in rep:
        assert src.count(old) == 1, f"instrumentation anchor not unique: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(simmod))
    exec(compile(src, "<simulate_traced>", "exec"), ns)
    return ns["simulate_traced"]


def cmd_trace(a):
    dcfg, cat, panel, L, ctx = setup(a.dataset)
    p = params()
    st = instrumented_simulate()
    pols = [tracked("periodic+drift", p),
            PolicyConfig(B1, source="p95_7d", schedule="periodic", tracking=False, gate=False, reactive=False)]
    floor_mem = {}
    out = RESULTS / a.dataset / a.out_tag
    out.mkdir(parents=True, exist_ok=True)
    man = RunManifest("16_revision_analyses", vars(a))
    minv = ctx.min_valid_frac * ctx.steps_per_hour
    for arm in a.arms.split(","):
        cache = load_cache(derived_dir(a.dataset) / f"cache_test_{arm}_a0.05.npz")
        vms = vm_inputs(cache, panel, cat, dcfg, L)
        rows = []
        for vm in vms:
            prep = prepare(vm, ctx)
            floor = int(cat.cover_many(np.array([1e-6]), np.array([vm.alloc["mem"]]))[0])
            v = prep.valid_cnt.astype(float)
            trk = v >= minv
            # weekly static-oracle size, first vs last 7 days of the window (Gate A definition, re-derived)
            wk = []
            for lo, hi in ((0, 168), (L["H"] - 168, L["H"])):
                e = prep.exc_cnt[lo:hi].sum(axis=0)
                ok = e <= math.floor(ctx.alpha * v[lo:hi].sum() + 1e-9)
                wk.append(int(np.argmax(ok)) if ok.any() else -1)
            row = {"vm_id": vm.vm_id, "group": vm.group, "arm": arm, "floor": cat.skus[floor],
                   "start": cat.skus[vm.start], "price_ratio_start_floor": float(cat.price[vm.start] / cat.price[floor]),
                   "valid_full_hours": int((v == ctx.steps_per_hour).sum()), "tracked_hours": int(trk.sum()),
                   "missing_samples": int(L["H"] * ctx.steps_per_hour - v.sum()),
                   "alarm_b_any": bool(vm.level_drift.get(p["adwin_delta"], np.zeros(1, bool)).any()),
                   "week_opt_first": cat.skus[wk[0]] if wk[0] >= 0 else None,
                   "week_opt_last": cat.skus[wk[1]] if wk[1] >= 0 else None}
            for pol in pols:
                r0 = simulate(prep, pol, ctx)
                r1 = st(prep, pol, ctx)
                for k, val in r0.items():
                    x = r1[k]
                    same = (x == val) or (isinstance(val, float) and math.isnan(val) and math.isnan(x))
                    assert same, f"instrumented simulate differs in {k} for {vm.vm_id}/{pol.name}"
                tag = "drb" if pol.name == DRB else "b1"
                x_h = np.where(v > 0, r1["_exc_by_hour"] / np.maximum(v, 1), 0.0)
                row[f"{tag}_first_size"] = cat.skus[int(r1["_size"][0])]
                row[f"{tag}_first_above_floor"] = bool(int(r1["_size"][0]) != floor)
                row[f"{tag}_exc_rate"] = r1["exc_rate"]
                row[f"{tag}_bv"] = r1["bv"]
                if pol.tracking:
                    err = r1["_err"]
                    m = trk & np.isfinite(err)
                    row["drb_hour_weighted_exc_tracked"] = float(x_h[m].mean()) if m.any() else float("nan")
                    row["drb_err_mean_tracked"] = float(err[m].mean()) if m.any() else float("nan")
                    row["drb_transfer_violations"] = int((x_h[m] > err[m] + 1e-12).sum())
                    row["drb_untracked_hours_with_exc"] = int(((~trk) & (r1["_exc_by_hour"] > 0)).sum())
                    row["drb_infeasible_events"] = int(r1["infeasible_events"])
                    row["drb_bound"] = r1.get("bound", float("nan"))
                    row["drb_bv_hour_weighted"] = bool(row["drb_hour_weighted_exc_tracked"] > ctx.alpha)
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_parquet(out / f"trace_{arm}.parquet", index=False)
        man.output(f"trace_{arm}", out / f"trace_{arm}.parquet")
        print(f"{arm}: {len(df)} VMs traced; transfer violations {int(df.drb_transfer_violations.sum())}", flush=True)
    print("manifest:", man.save())


# ------------------------------------------------------------------------------------------------ analysis helpers
def runs(ds, tag, arm):
    f = RESULTS / ds / tag / f"runs_{arm}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def wide(d, col):
    return d.pivot(index="vm_id", columns="policy", values=col)


def cluster_matrix(d, pols):
    """Per-group sums of cost_pct and bv for each policy, plus VM counts: arrays [G, P]."""
    g = d[d.policy == pols[0]].set_index("vm_id")["group"]
    c = wide(d, "cost_pct").loc[g.index, pols]
    b = wide(d, "bv").astype(float).loc[g.index, pols]
    gc = pd.concat([c, g], axis=1).groupby("group").sum()
    gb = pd.concat([b, g], axis=1).groupby("group").sum()
    n = g.groupby(g).size().loc[gc.index].to_numpy(float)
    return gc[pols].to_numpy(), gb[pols].to_numpy(), n


def resample_weights(G, rng):
    idx = rng.integers(0, G, (NB, G))
    W = np.zeros((NB, G))
    np.add.at(W, (np.repeat(np.arange(NB), G), idx.ravel()), 1.0)
    return W


def interp_frontier(xs, ys, x0):
    """Piecewise-linear frontier through grid points ordered by x; NaN outside the grid range."""
    o = np.argsort(xs, kind="mergesort")
    xs, ys = xs[o], ys[o]
    if x0 < xs[0] or x0 > xs[-1]:
        return float("nan")
    return float(np.interp(x0, xs, ys))


def matched(cost, bvr, i_trk, i_fix):
    """DRB minus frontier: (BVR at DRB's cost, cost at DRB's BVR) in pp."""
    c0, b0 = cost[i_trk], bvr[i_trk]
    fc, fb = cost[i_fix], bvr[i_fix]
    b_at_c = interp_frontier(fc, fb, c0)
    c_at_b = interp_frontier(fb, fc, b0)
    return 100 * (b0 - b_at_c), c0 - c_at_b, b_at_c, c_at_b


def a1_bootstrap(d, trk_name, rng):
    pols = [trk_name] + sorted([p for p in d.policy.unique() if p.startswith("FIX[")],
                               key=lambda s: float(s[4:s.index("]")]))
    C, B, n = cluster_matrix(d, pols)
    point = matched(C.sum(0) / n.sum(), B.sum(0) / n.sum(), 0, slice(1, None))
    W = resample_weights(len(n), rng)
    N = W @ n
    Cs, Bs = (W @ C) / N[:, None], (W @ B) / N[:, None]
    draws = np.array([matched(Cs[k], Bs[k], 0, slice(1, None))[:2] for k in range(NB)])
    out = {"policies": pols, "point_dBVR_at_cost_pp": point[0], "point_dCost_at_risk_pp": point[1],
           "frontier_bvr_at_cost": point[2], "frontier_cost_at_bvr": point[3]}
    for j, key in enumerate(("dBVR_at_cost_pp", "dCost_at_risk_pp")):
        x = draws[:, j]
        ok = np.isfinite(x)
        out[key + "_ci95"] = [float(np.percentile(x[ok], 2.5)), float(np.percentile(x[ok], 97.5))] if ok.any() else None
        out[key + "_share_lt0"] = float(np.mean(x[ok] < 0)) if ok.any() else None
        out[key + "_outside_grid"] = int((~ok).sum())
    mono = [bool(np.all(np.diff(C.sum(0)[1:]) > 0)), bool(np.all(np.diff(B.sum(0)[1:]) <= 0))]
    out["frontier_monotone_cost_up_bvr_down"] = mono
    out["levels"] = {p: {"cost": float(C.sum(0)[i] / n.sum()), "bvr": float(B.sum(0)[i] / n.sum())}
                     for i, p in enumerate(pols)}
    return out


def cluster_stats(dd, rng):
    """Same estimator as scripts/15 (ratio, CR1-type SE with G/(G-1), normal reference, bootstrap percentile CI)."""
    cs = dd.groupby("g")["d"].agg(["sum", "count"])
    n = len(cs)
    tot = cs["count"].sum()
    est = cs["sum"].sum() / tot
    u = cs["sum"] - est * cs["count"]
    se = np.sqrt(n / (n - 1) * np.sum(u ** 2)) / tot
    idx = rng.integers(0, n, (NB, n))
    bs = cs["sum"].to_numpy()[idx].sum(1) / cs["count"].to_numpy()[idx].sum(1)
    z = est / se if se > 0 else 0.0
    return {"est": float(est), "se": float(se), "p_one_less": float(norm.cdf(z)), "p_two": float(2 * norm.sf(abs(z))),
            "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
            "ci90": [float(x) for x in np.percentile(bs, [5, 95])]}


def paired(d, a, b, col):
    x = d[d.policy == a].set_index("vm_id")
    y = d[d.policy == b].set_index("vm_id").loc[x.index]
    return pd.DataFrame({"d": x[col].astype(float) - y[col].astype(float), "g": x["group"]})


def compare(d, a, b, rng):
    cb = cluster_stats(paired(d, a, b, "bv"), rng)
    cc = cluster_stats(paired(d, a, b, "cost_pct"), rng)
    x = d[d.policy == a].set_index("vm_id")["bv"].astype(bool)
    y = d[d.policy == b].set_index("vm_id").loc[x.index, "bv"].astype(bool)
    mc = mcnemar_exact(x.to_numpy(), y.to_numpy())
    return {"bvr": cb, "cost": cc, "mcnemar": mc}


def fmt_ci(ci, s=1.0, nd=2):
    return f"[{s * ci[0]:+.{nd}f}, {s * ci[1]:+.{nd}f}]" if ci else "n/a"


# ------------------------------------------------------------------------------------------------ analysis
def cmd_analyse(a):
    rng = np.random.default_rng(SEED)
    R, md = {}, ["# Revision analyses for manuscript v0.5 (exploratory, post-registration)\n",
                 "Generated by `scripts/16_revision_analyses.py analyse`. Subscription = cluster; "
                 f"{NB:,} cluster-bootstrap resamples, seed {SEED}. Registered verdicts are unchanged; everything "
                 "here is exploratory. Plan and decision rules: P2_23_Revision_Plan_v0_5.md (fixed before these "
                 "results were computed).\n"]

    # ---- A1 / A3 / A4: matched comparisons on constant-margin frontiers
    md.append("\n## A1/A3/A4. Tracking vs a grid of constant margins (same review schedule), matched by "
              "interpolation inside every cluster-bootstrap resample\n")
    md.append("Frontier = piecewise-linear curve through the grid points (constant log-margins −0.30 … +0.50), "
              "ordered by the x variable in each resample. A point between two grid margins equals the expected "
              "outcome of assigning each VM at random to one of the two neighbouring margins. "
              "ΔBVR at matched cost = tracking BVR − frontier BVR at tracking's cost; ΔCost at matched risk = "
              "tracking cost − frontier cost at tracking's BVR (pp of as-provisioned cost; negative favours tracking).\n\n")
    md.append("| Data | Schedule (both policies) | Arm | Tracking cost / BVR | Frontier BVR at matched cost | ΔBVR (pp) [95% CI] | "
              "Frontier cost at matched BVR | ΔCost (pp) [95% CI] | share of resamples < 0 (ΔBVR / ΔCost) | frontier monotone |\n"
              "|---|---|---|---|---|---|---|---|---|---|\n")
    A1 = []
    sets = [("azure_dz", "x_sweep", "periodic+drift", DRB), ("azure_v1_dz", "r_grid_pd", "periodic+drift", DRB),
            ("azure_dz", "r_grid_per", "periodic", "TRK[periodic|gate=on]"),
            ("azure_dz", "r_grid_day", "daily", "TRK[daily|gate=on]"),
            ("azure_v1_dz", "r_grid_per", "periodic", "TRK[periodic|gate=on]"),
            ("azure_v1_dz", "r_grid_day", "daily", "TRK[daily|gate=on]")]
    for ds, tag, sched, trk in sets:
        for arm in ("natural", "injected"):
            d = runs(ds, tag, arm)
            if d is None:
                continue
            if tag == "x_sweep":
                d = d.copy()
            r = a1_bootstrap(d, trk, rng)
            r.update({"ds": ds, "tag": tag, "schedule": sched, "arm": arm})
            A1.append(r)
            lv = r["levels"][trk]
            md.append(f"| {ds} | {sched} | {arm} | {lv['cost']:.2f} / {100 * lv['bvr']:.2f}% | "
                      f"{100 * r['frontier_bvr_at_cost']:.2f}% | {r['point_dBVR_at_cost_pp']:+.2f} {fmt_ci(r['dBVR_at_cost_pp_ci95'])} | "
                      f"{r['frontier_cost_at_bvr']:.2f} | {r['point_dCost_at_risk_pp']:+.2f} {fmt_ci(r['dCost_at_risk_pp_ci95'])} | "
                      f"{r['dBVR_at_cost_pp_share_lt0']:.3f} / {r['dCost_at_risk_pp_share_lt0']:.3f} | "
                      f"{'yes' if all(r['frontier_monotone_cost_up_bvr_down']) else 'no'} |\n")
            if r["dBVR_at_cost_pp_outside_grid"] or r["dCost_at_risk_pp_outside_grid"]:
                md.append(f"|  | | | resamples outside the grid: {r['dBVR_at_cost_pp_outside_grid']} / "
                          f"{r['dCost_at_risk_pp_outside_grid']} | | | | | | |\n")
    R["A1_A3_A4"] = A1
    md.append("\nGrid levels (cost % / BVR) per run are in the JSON output.\n")

    # ---- A2: validation-selected comparator, evaluated once on test
    md.append("\n## A2. Comparator margin selected on the validation group, evaluated on test\n")
    val = runs("azure_dz", "r_grid_val", "natural")
    A2 = {}
    if val is not None:
        lv = val.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"))
        drb_v = lv.loc[DRB]
        fx = lv.drop(DRB)
        fx = fx.assign(m=[float(s[4:s.index("]")]) for s in fx.index]).sort_values("m")
        risk_ok = fx[fx.bvr <= drb_v.bvr]
        cost_ok = fx[fx.cost <= drb_v.cost]
        m_risk = float(risk_ok.m.min()) if len(risk_ok) else None
        m_cost = float(cost_ok.m.max()) if len(cost_ok) else None
        A2 = {"val_drb": drb_v.to_dict(), "m_risk": m_risk, "m_cost": m_cost,
              "val_at_m_risk": fx.set_index("m").loc[m_risk].to_dict() if m_risk is not None else None,
              "val_at_m_cost": fx.set_index("m").loc[m_cost].to_dict() if m_cost is not None else None}
        md.append(f"Validation (1,000 VMs, natural): DRB cost {drb_v.cost:.2f}%, BVR {100 * drb_v.bvr:.2f}%. Rule (fixed in the "
                  f"plan): risk-matched margin = smallest grid margin (step 0.02) with validation BVR ≤ DRB's; cost-matched "
                  f"margin = largest grid margin with validation cost ≤ DRB's. Selected: m_risk = {m_risk:+.2f} "
                  f"(val {A2['val_at_m_risk']['cost']:.2f}% / {100 * A2['val_at_m_risk']['bvr']:.2f}%), m_cost = {m_cost:+.2f} "
                  f"(val {A2['val_at_m_cost']['cost']:.2f}% / {100 * A2['val_at_m_cost']['bvr']:.2f}%).\n\n")
        md.append("| Data | Arm | Comparator | Comparator cost / BVR | ΔCost DRB − comp (pp) [95% CI] | ΔBVR (pp) [95% CI] | "
                  "cluster-robust one-sided p (BVR lower) | McNemar n10 / n01 |\n|---|---|---|---|---|---|---|---|\n")
        A2["test"] = []
        for ds in ("azure_dz", "azure_v1_dz"):
            for arm in ("natural", "injected"):
                d = runs(ds, "r_a2_test", arm)
                if d is None:
                    continue
                for lab, m in (("risk-matched", m_risk), ("cost-matched", m_cost)):
                    name = f"FIX[{m:+.4f}]|periodic+drift|gate=on"
                    if name not in set(d.policy):
                        continue
                    c = compare(d, DRB, name, rng)
                    lv2 = d[d.policy == name]
                    A2["test"].append({"ds": ds, "arm": arm, "which": lab, "margin": m, **c,
                                       "comp_cost": float(lv2.cost_pct.mean()), "comp_bvr": float(lv2.bv.mean())})
                    md.append(f"| {ds} | {arm} | {lab} ({m:+.2f}) | {lv2.cost_pct.mean():.2f} / {100 * lv2.bv.mean():.2f}% | "
                              f"{c['cost']['est']:+.2f} {fmt_ci(c['cost']['ci95'])} | {100 * c['bvr']['est']:+.2f} "
                              f"{fmt_ci(c['bvr']['ci95'], 100)} | {c['bvr']['p_one_less']:.2g} | "
                              f"{c['mcnemar']['n10']} / {c['mcnemar']['n01']} |\n")
    R["A2"] = A2

    # ---- A3 part 2: percentile + tracking on V1
    md.append("\n## A3. Percentile forecaster with and without tracking on V1 (x_pctrk design)\n")
    A3p = []
    for ds in ("azure_dz", "azure_v1_dz"):
        for arm in ("natural", "injected"):
            d = runs(ds, "x_pctrk" if ds == "azure_dz" else "r_pctrk", arm)
            if d is None:
                continue
            on, off = "PCT[periodic+drift|trk=on|gate=on]", "PCT[periodic+drift|trk=off|gate=on]"
            c1 = compare(d, on, off, rng)
            c2 = compare(d, DRB, on, rng)
            lvl = d.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"))
            A3p.append({"ds": ds, "arm": arm, "tracking_effect": c1, "forecaster_effect": c2, "levels": lvl.to_dict("index")})
            md.append(f"- {ds} {arm}: percentile off {lvl.loc[off, 'cost']:.2f}% / {100 * lvl.loc[off, 'bvr']:.2f}%; "
                      f"percentile on {lvl.loc[on, 'cost']:.2f}% / {100 * lvl.loc[on, 'bvr']:.2f}%; DRB "
                      f"{lvl.loc[DRB, 'cost']:.2f}% / {100 * lvl.loc[DRB, 'bvr']:.2f}%. Tracking effect (on − off): BVR "
                      f"{100 * c1['bvr']['est']:+.2f} {fmt_ci(c1['bvr']['ci95'], 100)} pp (one-sided p {c1['bvr']['p_one_less']:.2g}), "
                      f"cost {c1['cost']['est']:+.2f} {fmt_ci(c1['cost']['ci95'])} pp. ML − percentile under tracking: BVR "
                      f"{100 * c2['bvr']['est']:+.2f} {fmt_ci(c2['bvr']['ci95'], 100)}, cost {c2['cost']['est']:+.2f} "
                      f"{fmt_ci(c2['cost']['ci95'])}.\n")
    R["A3_pctrk"] = A3p

    # ---- A5: placebo seeds
    md.append("\n## A5. Matched-rate placebo with 20 base seeds (DRB − placebo, natural and injected)\n")
    md.append("The number of placebo reviews per VM is matched to DRB's realised number of drift-triggered reviews in "
              "the same run, i.e. it is set after DRB has run (post hoc by construction). Seed 2026 reproduces the "
              "registered placebo.\n\n| Data | Arm | seeds | DRB BVR | placebo BVR, median [min, max] | ΔBVR median [min, max] (pp) | "
              "seeds with McNemar p < 0.05 favouring DRB / favouring placebo | seeds with cluster-robust one-sided p < 0.05 | "
              "ΔCost median [min, max] (pp) |\n|---|---|---|---|---|---|---|---|---|\n")
    A5 = []
    for ds in ("azure_dz", "azure_v1_dz"):
        for arm in ("natural", "injected"):
            d = runs(ds, "r_placebo", arm)
            if d is None:
                continue
            drb = d[d.policy == DRB].set_index("vm_id")
            per = []
            for sd, g in d[d.policy == B5].groupby("base_seed"):
                g = g.set_index("vm_id").loc[drb.index]
                dd = pd.DataFrame({"d": drb.bv.astype(float) - g.bv.astype(float), "g": drb.group})
                cs = cluster_stats(dd, np.random.default_rng(SEED))
                mc = mcnemar_exact(drb.bv.to_numpy(bool), g.bv.to_numpy(bool))
                per.append({"seed": int(sd), "b5_bvr": float(g.bv.mean()), "d_bvr": float(dd.d.mean()),
                            "d_cost": float((drb.cost_pct - g.cost_pct).mean()), "p_cr": cs["p_one_less"],
                            "mc_p": mc["p"], "n10": mc["n10"], "n01": mc["n01"]})
            P = pd.DataFrame(per)
            fav_drb = int(((P.mc_p < 0.05) & (P.n10 < P.n01)).sum())
            fav_pl = int(((P.mc_p < 0.05) & (P.n10 > P.n01)).sum())
            A5.append({"ds": ds, "arm": arm, "drb_bvr": float(drb.bv.mean()), "per_seed": per})
            md.append(f"| {ds} | {arm} | {len(P)} | {100 * drb.bv.mean():.2f}% | {100 * P.b5_bvr.median():.2f}% "
                      f"[{100 * P.b5_bvr.min():.2f}, {100 * P.b5_bvr.max():.2f}] | {100 * P.d_bvr.median():+.2f} "
                      f"[{100 * P.d_bvr.min():+.2f}, {100 * P.d_bvr.max():+.2f}] | {fav_drb} / {fav_pl} | "
                      f"{int((P.p_cr < 0.05).sum())} | {P.d_cost.median():+.2f} [{P.d_cost.min():+.2f}, {P.d_cost.max():+.2f}] |\n")
    R["A5"] = A5

    # ---- A5b + A6 + A7 from traces and primary runs
    md.append("\n## A5b. Drift alarms and decision changes on the same test VMs and the same 16-day window\n")
    A5b, A6, A7 = [], [], {}
    for ds in ("azure_dz", "azure_v1_dz"):
        for arm in ("natural", "injected"):
            f = RESULTS / ds / "r_trace" / f"trace_{arm}.parquet"
            prim = runs(ds, "primary", arm)
            if not f.exists() or prim is None:
                continue
            t = pd.read_parquet(f).set_index("vm_id")
            pr = prim[prim.policy == DRB].set_index("vm_id").loc[t.index]
            off = prim[prim.policy == OFF].set_index("vm_id").loc[t.index]
            b1 = prim[prim.policy == B1].set_index("vm_id").loc[t.index]
            n = len(t)
            wk_change = t.week_opt_first != t.week_opt_last
            o2_2 = pr.o2_resizes >= 2
            alarm_b = t.alarm_b_any
            alarm_any = pr.detections > 0
            ct = pd.crosstab(alarm_any, o2_2)
            A5b.append({"ds": ds, "arm": arm, "n": n, "alarm_b_share": float(alarm_b.mean()),
                        "drb_any_detection_share": float(alarm_any.mean()), "week_change_share": float(wk_change.mean()),
                        "week_change_n": int(wk_change.sum()), "o2_ge2_share": float(o2_2.mean()),
                        "o2_resizes_mean": float(pr.o2_resizes.mean()),
                        "alarm_and_o2ge2": int((alarm_any & o2_2).sum()), "alarm_not_o2ge2": int((alarm_any & ~o2_2).sum()),
                        "noalarm_o2ge2": int((~alarm_any & o2_2).sum()), "noalarm_not": int((~alarm_any & ~o2_2).sum()),
                        "alarm_and_weekchange": int((alarm_any & wk_change).sum()),
                        "p_weekchange_given_alarm": float(wk_change[alarm_any].mean()) if alarm_any.any() else None,
                        "p_weekchange_given_noalarm": float(wk_change[~alarm_any].mean()) if (~alarm_any).any() else None})
            r = A5b[-1]
            md.append(f"- {ds} {arm} ({n:,} test VMs, evaluation window): policy-independent detector (b) fires on "
                      f"{100 * r['alarm_b_share']:.1f}%; DRB's detectors (a or b) fire on {100 * r['drb_any_detection_share']:.1f}%. "
                      f"Weekly optimal size differs between first and last window week for {r['week_change_n']} "
                      f"({100 * r['week_change_share']:.1f}%). O2 makes ≥ 2 changes (initial downsize included) for "
                      f"{100 * r['o2_ge2_share']:.1f}%. Of VMs with an alarm, {100 * (r['p_weekchange_given_alarm'] or 0):.1f}% have a "
                      f"weekly size change; of VMs without, {100 * (r['p_weekchange_given_noalarm'] or 0):.1f}%. Alarm × O2≥2: "
                      f"{r['alarm_and_o2ge2']} both, {r['alarm_not_o2ge2']} alarm only, {r['noalarm_o2ge2']} O2 only, "
                      f"{r['noalarm_not']} neither.\n")

            # A6 strata
            final_above = pr.final_size != t.floor
            strata = {
                "post hoc: DRB final size above floor": final_above,
                "pre-decision: percentile rule's first size above floor": t.b1_first_above_floor,
                "pre-decision: DRB's first size above floor": t.drb_first_above_floor,
                "pre-decision: start price ≥ 3× floor price": t.price_ratio_start_floor >= 3,
                "pre-decision: start price < 2× floor price (one step)": t.price_ratio_start_floor < 2,
            }
            viol = pr.bv.astype(bool)
            for name, mask in strata.items():
                mask = mask.astype(bool)
                for lab, mm in (("in stratum", mask), ("rest", ~mask)):
                    if mm.sum() == 0:
                        continue
                    sub = pd.DataFrame({"d": pr.bv[mm].astype(float) - off.bv[mm].astype(float), "g": pr.group[mm]})
                    cs = cluster_stats(sub, rng) if sub.g.nunique() > 1 else None
                    A6.append({"ds": ds, "arm": arm, "stratum": name, "part": lab, "n": int(mm.sum()),
                               "share_vms": float(mm.mean()), "drb_violators": int(viol[mm].sum()),
                               "share_of_violators": float(viol[mm].sum() / max(viol.sum(), 1)),
                               "drb_bvr": float(pr.bv[mm].mean()), "off_bvr": float(off.bv[mm].mean()),
                               "b1_bvr": float(b1.bv[mm].mean()), "drb_cost": float(pr.cost_pct[mm].mean()),
                               "h1": cs})
            # A7 checks on traces
            A7[f"{ds}/{arm}"] = {
                "vms": n, "transfer_violation_hours": int(t.drb_transfer_violations.sum()),
                "vms_with_infeasible_events": int((t.drb_infeasible_events > 0).sum()),
                "untracked_hours_with_exceedance": int(t.drb_untracked_hours_with_exc.sum()),
                "vms_with_missing_samples": int((t.missing_samples > 0).sum()),
                "max_abs_hour_vs_sample_weighting": float((t.drb_hour_weighted_exc_tracked - t.drb_exc_rate).abs().max()),
                "vms_bv_status_changes_under_hour_weighting": int((t.drb_bv_hour_weighted != t.drb_bv).sum()),
                "vms_chosen_hour_avg_le_err_avg": int((t.drb_hour_weighted_exc_tracked <= t.drb_err_mean_tracked + 1e-12).sum()),
                "median_err_mean": float(t.drb_err_mean_tracked.median()),
                "median_chosen_hour_avg": float(t.drb_hour_weighted_exc_tracked.median()),
                "drb_one_resize": int((pr.resizes == 1).sum()), "drb_no_resize": int((pr.resizes == 0).sum()),
                "drb_ge3_resizes": int((pr.resizes >= 3).sum()), "drb_downs_mean": float(pr.downs.mean()),
                "drb_ups_mean": float(pr.ups.mean()), "drb_violators": int(viol.sum()),
                "violators_post_hoc_above_floor": int(viol[final_above].sum()),
                "violators_at_floor": int(viol[~final_above].sum()),
            }
    R["A5b"], R["A6"], R["A7_trace"] = A5b, A6, A7

    md.append("\n## A6. Risk strata: post hoc (final size) versus pre-decision attributes\n")
    md.append("Pre-decision strata use only information available at the first decision (hour 0): the allocation, "
              "the price ratio of start size to memory floor, and the size each policy chooses at hour 0 from history "
              "data. `vmcategory` is not used because the dataset derives it from the VM's utilisation over the trace.\n\n"
              "| Data | Arm | Stratum | Part | VMs (share) | DRB violators (share of all) | DRB BVR | Tracking-off BVR | "
              "Percentile BVR | H1 RD (pp) [95% CI] | DRB cost % |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in A6:
        h1 = r["h1"]
        md.append(f"| {r['ds']} | {r['arm']} | {r['stratum']} | {r['part']} | {r['n']:,} ({100 * r['share_vms']:.1f}%) | "
                  f"{r['drb_violators']} ({100 * r['share_of_violators']:.0f}%) | {100 * r['drb_bvr']:.2f}% | "
                  f"{100 * r['off_bvr']:.2f}% | {100 * r['b1_bvr']:.2f}% | "
                  f"{(100 * h1['est']) if h1 else float('nan'):+.2f} {fmt_ci(h1['ci95'], 100) if h1 else ''} | {r['drb_cost']:.2f} |\n")

    md.append("\n## A7. Verification counts\n")
    for k, v in A7.items():
        md.append(f"- **{k}**: " + "; ".join(f"{kk} = {vv:.4g}" if isinstance(vv, float) else f"{kk} = {vv}"
                                                for kk, vv in v.items()) + "\n")
    # infeasible / flagged across every existing run
    md.append("\n**Flagged (infeasible) events across all policy runs** (column `infeasible_events`, all policies):\n\n")
    flag = []
    for ds_dir in sorted(RESULTS.glob("*")):
        if ds_dir.name in ("manifests", "synthetic"):
            continue
        for tag_dir in sorted(ds_dir.glob("*")):
            for f in sorted(tag_dir.glob("runs_*.parquet")):
                d = pd.read_parquet(f, columns=["vm_id", "policy", "infeasible_events"])
                flag.append({"ds": ds_dir.name, "tag": tag_dir.name, "file": f.name, "rows": len(d),
                             "rows_with_flag": int((d.infeasible_events > 0).sum()),
                             "vms_with_flag": int(d.loc[d.infeasible_events > 0, "vm_id"].nunique())})
                md.append(f"- {ds_dir.name}/{tag_dir.name}/{f.name}: {flag[-1]['rows_with_flag']} of {len(d):,} rows\n")
    R["A7_flags"] = flag
    # H2 means in every setting; table 9 rows
    md.append("\n**Post-onset exceedance minutes, DRB vs placebo (injected arm), every setting:**\n\n")
    h2 = []
    for tag in ("primary", "lam0", "lam05", "lam8", "linprice", "theta80", "theta90", "theta100", "alpha01", "cpumax"):
        d = runs("azure_dz", tag, "injected")
        if d is None:
            continue
        m = d.groupby("policy").post_onset_exc_min.mean()
        h2.append({"tag": tag, "drb": float(m[DRB]), "placebo": float(m[B5])})
        md.append(f"- azure_dz/{tag}: DRB {m[DRB]:.1f} min, placebo {m[B5]:.1f} min\n")
    d = runs("azure_v1_dz", "primary", "injected")
    if d is not None:
        m = d.groupby("policy").post_onset_exc_min.mean()
        h2.append({"tag": "v1 primary", "drb": float(m[DRB]), "placebo": float(m[B5])})
        md.append(f"- azure_v1_dz/primary: DRB {m[DRB]:.1f} min, placebo {m[B5]:.1f} min\n")
    R["A7_h2"] = h2
    md.append("\n**Table 9 rows (DRB vs daily + tracking + gate), cost % / BVR:**\n\n")
    t9 = []
    for ds, tag in (("azure_dz", "primary"), ("azure_v1_dz", "primary"), ("azure_dz", "alpha01"), ("azure_dz", "cpumax")):
        for arm in ("natural", "injected"):
            d = runs(ds, tag, arm)
            if d is None:
                continue
            g = d.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"))
            day = "F[daily|trk=on|gate=on]"
            t9.append({"ds": ds, "tag": tag, "arm": arm, "drb": g.loc[DRB].to_dict(), "daily": g.loc[day].to_dict()})
            md.append(f"- {ds}/{tag}/{arm}: DRB {g.loc[DRB, 'cost']:.2f} / {100 * g.loc[DRB, 'bvr']:.2f}%; daily "
                      f"{g.loc[day, 'cost']:.2f} / {100 * g.loc[day, 'bvr']:.2f}%\n")
    R["A7_table9"] = t9

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "revision_v05.md").write_text("".join(md), encoding="utf-8")
    (REPORTS / "revision_v05.json").write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                               encoding="utf-8")
    print("wrote", REPORTS / "revision_v05.md")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("dataset")
    g.add_argument("--split", default="test", choices=["test", "val"])
    g.add_argument("--schedule", default="periodic+drift", choices=["periodic+drift", "periodic", "daily"])
    g.add_argument("--fine", action="store_true")
    g.add_argument("--margins", default="")
    g.add_argument("--arms", default="natural,injected")
    g.add_argument("--out-tag", required=True)
    g.add_argument("--n-jobs", type=int, default=4)
    pl = sub.add_parser("placebo")
    pl.add_argument("dataset")
    pl.add_argument("--seeds", type=int, default=20)
    pl.add_argument("--arms", default="natural,injected")
    pl.add_argument("--out-tag", required=True)
    pl.add_argument("--n-jobs", type=int, default=4)
    tr = sub.add_parser("trace")
    tr.add_argument("dataset")
    tr.add_argument("--arms", default="natural,injected")
    tr.add_argument("--out-tag", required=True)
    sub.add_parser("analyse")
    a = ap.parse_args()
    {"grid": cmd_grid, "placebo": cmd_placebo, "trace": cmd_trace, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
