"""Week 4 - choose hyper-parameters on the VALIDATION group only (natural arm).

    python scripts/09_calibrate.py sap [--alpha 0.05] [--prices ...]

1. Fixed log-margin m* for "tracking off" policies: bisection so that the mean validation
   capacity-exceedance rate of B3 (ML forecast, periodic reviews, no gate) equals alpha.
2. Grid over (gamma, ell_init, ADWIN delta) for DRB; rule (configs/experiment.yaml, [FREEZE]):
   minimise mean total cost subject to validation BVR <= selection_max_bvr; otherwise minimum BVR.
Writes configs/selected_params_<ds>_<tag>.json and results/<ds>/calibration_grid_<tag>.csv.
"""
import argparse
import itertools
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.catalogue import load_catalogue
from drb.config import CONFIGS, RESULTS, RunManifest, dataset_cfg
from drb.panel import load_panel
from drb.pipeline import derived_dir, layout, load_cache, panel_dir, sim_context, vm_inputs
from drb.simulator import PolicyConfig, prepare, simulate


def evaluate(preps, pol, ctx):
    rows = [simulate(p, pol, ctx) for p in preps]
    df = pd.DataFrame(rows)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--prices", default=None)
    ap.add_argument("--tag", default=None, help="cache tag, default a<alpha>")
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    alpha = args.alpha if args.alpha is not None else dcfg["alpha"]
    tg = args.tag or f"a{alpha:g}"
    man = RunManifest("09_calibrate", vars(args))
    cat = load_catalogue(args.prices)
    panel = load_panel(panel_dir(args.dataset))
    L = layout(panel.T, dcfg)
    ctx = sim_context(cat, dcfg, L, alpha)
    cache = load_cache(derived_dir(args.dataset) / f"cache_val_natural_{tg}.npz")
    vms = vm_inputs(cache, panel, cat, dcfg, L)
    preps = [prepare(v, ctx) for v in vms]
    print(f"validation VMs: {len(preps):,}")

    fm = dcfg["fixed_margin"]
    lo, hi = fm["search_low"], fm["search_high"]
    base = PolicyConfig("B3_cal", source="ml", schedule="periodic", tracking=False, gate=False, reactive=True)
    for it in range(fm["iterations"]):
        mid = (lo + hi) / 2
        ex = evaluate(preps, base.with_(log_margin=mid), ctx)["exc_rate"].mean()
        print(f"  bisection {it + 1:2d}: m={mid:+.4f} mean exceedance={ex:.4f}")
        if ex > alpha:
            lo = mid
        else:
            hi = mid
    m_star = hi
    print(f"fixed log-margin m* = {m_star:+.4f}")

    b = dcfg["budget"]
    grid = []
    for g, l0, dlt in itertools.product(b["gamma_grid"], b["ell_init_grid"], b["adwin_delta_grid"]):
        pol = PolicyConfig("DRB_cal", source="ml", schedule="periodic+drift", tracking=True, gate=True, reactive=True,
                           gamma=float(g), ell_init=float(l0), adwin_delta=float(dlt))
        df = evaluate(preps, pol, ctx)
        grid.append({"gamma": g, "ell_init": l0, "adwin_delta": dlt, "mean_cost_pct": df["cost_pct"].mean(),
                     "bvr": df["bv"].mean(), "mean_exc_rate": df["exc_rate"].mean(),
                     "resizes_per_vm_month": df["resizes_per_vm_month"].mean(),
                     "bound_ok_share": df["bound_ok"].mean() if "bound_ok" in df else np.nan})
        r = grid[-1]
        print(f"  gamma={g:<5} ell0={l0:<4} delta={dlt:<6} cost={r['mean_cost_pct']:.2f}% BVR={r['bvr']:.3f} "
              f"resizes/VM-mo={r['resizes_per_vm_month']:.2f}")
    gdf = pd.DataFrame(grid)
    okq = gdf[gdf["bvr"] <= b["selection_max_bvr"]]
    if len(okq):
        best = okq.sort_values(["mean_cost_pct", "bvr"]).iloc[0]
        rule = f"min cost s.t. BVR <= {b['selection_max_bvr']}"
    else:
        best = gdf.sort_values(["bvr", "mean_cost_pct"]).iloc[0]
        rule = "no configuration met the BVR cap; minimum BVR chosen"
    sel = {"dataset": args.dataset, "tag": tg, "alpha": alpha, "fixed_log_margin": float(m_star),
           "gamma": float(best["gamma"]), "ell_init": float(best["ell_init"]), "adwin_delta": float(best["adwin_delta"]),
           "selection_rule": rule, "n_val_vms": len(preps)}
    out = CONFIGS / f"selected_params_{args.dataset}_{tg}.json"
    out.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    rd = RESULTS / args.dataset
    rd.mkdir(parents=True, exist_ok=True)
    gdf.to_csv(rd / f"calibration_grid_{tg}.csv", index=False)
    man.output("selected_params", out)
    print(json.dumps(sel, indent=2))
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
