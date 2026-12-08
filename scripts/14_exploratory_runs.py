"""Post-registration EXPLORATORY runs requested by the pre-submission review (4 Dec 2026).

Not part of the OSF-registered confirmatory analysis; results are labelled exploratory in the paper.

  --what sweep   Fixed-margin sweep: the H1 comparator cell (periodic+drift, tracking off, gate on) with a grid
                 of constant log-margins (incl. 0 = same start as DRB and the calibrated -0.2119), plus DRB.
                 Gives the cost-BVR frontier of constant margins, so DRB can be compared at matched cost / risk.
  --what pctrk   Percentile + tracking: the 7-day P95 forecast source with budget tracking (DRB structure and
                 periodic-only), the same cells with tracking off (margin 0), and DRB (ML source).
                 Separates the forecaster's contribution from the tracker's.
  --what recal   Recalibrated comparator for a sensitivity setting: bisection of the constant margin on the
                 VALIDATION group under the setting (same rule as 09_calibrate), then the H1 comparator and B3
                 with that margin on the test group, plus DRB.

  python scripts/14_exploratory_runs.py azure_dz --what sweep  --out-tag x_sweep
  python scripts/14_exploratory_runs.py azure_dz --what pctrk  --out-tag x_pctrk
  python scripts/14_exploratory_runs.py azure_dz --what recal  --set theta.cpu=0.9 --out-tag x_recal_theta90
  python scripts/14_exploratory_runs.py azure_dz --what recal  --alpha 0.01 --cache-tag a0.01 --out-tag x_recal_alpha01
  python scripts/14_exploratory_runs.py azure_dz --what recal  --cache-tag a0.05_cpumax --out-tag x_recal_cpumax

Parameters (gamma, ell_init, ADWIN delta) always come from configs/selected_params_azure_dz_a0.05.json.
The panel's utilisation arrays are not read (the caches hold demand), so only meta.parquet/info.json are needed.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.catalogue import load_catalogue
from drb.config import CONFIGS, RESULTS, RunManifest, dataset_cfg
from drb.panel import Panel
from drb.pipeline import derived_dir, layout, load_cache, panel_dir, run_many, sim_context, vm_inputs
from drb.simulator import PolicyConfig, prepare, simulate

DRB_NAME = "F[periodic+drift|trk=on|gate=on]"
SWEEP = [-0.3, -0.2119140625, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def apply_overrides(dcfg: dict, sets: list[str]) -> dict:
    import yaml
    for s in sets:
        k, v = s.split("=", 1)
        node = dcfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(v)
    return dcfg


def meta_only_panel(ds: str) -> Panel:
    d = panel_dir(ds)
    info = json.loads((d / "info.json").read_text(encoding="utf-8"))
    meta = pd.read_parquet(d / "meta.parquet")
    dummy = np.broadcast_to(np.zeros(1, np.float32), (len(meta), int(info["T"])))   # no memory; shape only
    return Panel(meta, {"cpu": dummy}, info)


def drb(params):
    return PolicyConfig(DRB_NAME, source="ml", schedule="periodic+drift", tracking=True, ell_init=params["ell_init"],
                        gamma=params["gamma"], gate=True, reactive=True, adwin_delta=params["adwin_delta"])


def comparator(m, params, name=None):
    return PolicyConfig(name or f"FIX[{m:+.4f}]|periodic+drift|gate=on", source="ml", schedule="periodic+drift",
                        tracking=False, log_margin=float(m), gate=True, reactive=True, adwin_delta=params["adwin_delta"])


def calibrate_margin(ds, dcfg, cat, L, ctx, tag, fm):
    cache = load_cache(derived_dir(ds) / f"cache_val_natural_{tag}.npz")
    preps = [prepare(v, ctx) for v in vm_inputs(cache, meta_only_panel(ds), cat, dcfg, L)]
    base = PolicyConfig("B3_cal", source="ml", schedule="periodic", tracking=False, gate=False, reactive=True)
    lo, hi = fm["search_low"], fm["search_high"]
    for it in range(fm["iterations"]):
        mid = (lo + hi) / 2
        ex = float(np.mean([simulate(p, base.with_(log_margin=mid), ctx)["exc_rate"] for p in preps]))
        print(f"  bisection {it + 1:2d}: m={mid:+.4f} mean val exceedance={ex:.4f}", flush=True)
        if ex > ctx.alpha:
            lo = mid
        else:
            hi = mid
    return hi, len(preps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--what", required=True, choices=["sweep", "pctrk", "recal"])
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--cache-tag", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--price-model", default="nearest", choices=["nearest", "linear"])
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--arms", default="natural,injected")
    ap.add_argument("--n-jobs", type=int, default=2)
    args = ap.parse_args()
    dcfg = apply_overrides(dataset_cfg(args.dataset), args.set)
    alpha = args.alpha if args.alpha is not None else dcfg["alpha"]
    tag = args.cache_tag or f"a{alpha:g}"
    params = json.loads((CONFIGS / "selected_params_azure_dz_a0.05.json").read_text(encoding="utf-8"))
    man = RunManifest("14_exploratory_runs", vars(args))
    cat = load_catalogue(None, args.price_model)
    panel = meta_only_panel(args.dataset)
    L = layout(panel.T, dcfg)
    ctx = sim_context(cat, dcfg, L, alpha)
    info = {"what": args.what, "alpha": alpha, "cache_tag": tag, "overrides": args.set, "params": params,
            "exploratory": True}
    if args.what == "sweep":
        policies = [drb(params)] + [comparator(m, params) for m in SWEEP]
    elif args.what == "pctrk":
        policies = [drb(params)]
        for sch in ("periodic+drift", "periodic"):
            policies.append(PolicyConfig(f"PCT[{sch}|trk=on|gate=on]", source="p95_7d", schedule=sch, tracking=True,
                                         ell_init=params["ell_init"], gamma=params["gamma"], gate=True, reactive=True,
                                         adwin_delta=params["adwin_delta"]))
            policies.append(PolicyConfig(f"PCT[{sch}|trk=off|gate=on]", source="p95_7d", schedule=sch, tracking=False,
                                         log_margin=0.0, gate=True, reactive=True, adwin_delta=params["adwin_delta"]))
    else:
        m_star, n_val = calibrate_margin(args.dataset, dcfg, cat, L, ctx, tag, dcfg["fixed_margin"])
        info.update({"recalibrated_margin": m_star, "n_val_vms": n_val, "transferred_margin": params["fixed_log_margin"]})
        print(f"recalibrated margin m* = {m_star:+.4f} (transferred {params['fixed_log_margin']:+.4f})", flush=True)
        policies = [drb(params), comparator(m_star, params, "RECAL|F[periodic+drift|trk=off|gate=on]"),
                    PolicyConfig("RECAL|F[periodic|trk=off|gate=off]", source="ml", schedule="periodic", tracking=False,
                                 log_margin=float(m_star), gate=False, reactive=True)]
    out = RESULTS / args.dataset / args.out_tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    for arm in args.arms.split(","):
        cache = load_cache(derived_dir(args.dataset) / f"cache_test_{arm}_{tag}.npz")
        vms = vm_inputs(cache, panel, cat, dcfg, L)
        print(f"[test/{arm}] {len(vms):,} VMs x {len(policies)} policies ...", flush=True)
        df = run_many(vms, ctx, policies, arm, dcfg["seed"], n_jobs=args.n_jobs, with_oracles=False)
        df.to_parquet(out / f"runs_{arm}.parquet", index=False)
        print(df.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"),
                                       resizes=("resizes_per_vm_month", "mean")).round(4).to_string(), flush=True)
        man.output(f"runs_{arm}", out / f"runs_{arm}.parquet")
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
