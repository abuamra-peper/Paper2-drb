"""Week 3-4 - train forecasters on the training group and cache hourly forecasts and drift streams.

    python scripts/08_build_caches.py sap [--alpha 0.05] [--prices ...] [--use-cpu-max]

Outputs in data/derived/<ds>/:
    models_a<alpha>/<resource>_<retrain_t>.txt   (LightGBM boosters; XGBoost JSON when kind=xgboost)
    cache_val_natural_a<alpha>.npz, cache_test_natural_a<alpha>.npz, cache_test_injected_a<alpha>.npz
The test caches are built here but no policy is evaluated on them until 10_run_policies.py.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd

from drb.catalogue import load_catalogue
from drb.config import RunManifest, dataset_cfg
from drb.panel import load_panel
from drb.pipeline import (derived_dir, drift_streams, hourly_forecasts, inject, layout, panel_dir, rows_for,
                          save_cache, train_forecasters, utilisation)


def tag(alpha: float, cpu_max: bool) -> str:
    return f"a{alpha:g}" + ("_cpumax" if cpu_max else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--prices", default=None)
    ap.add_argument("--use-cpu-max", action="store_true", help="sensitivity: 5-min max instead of mean (Azure)")
    ap.add_argument("--splits", default="val,test")
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    alpha = args.alpha if args.alpha is not None else dcfg["alpha"]
    man = RunManifest("08_build_caches", vars(args))
    cat = load_catalogue(args.prices)
    panel = load_panel(panel_dir(args.dataset))
    L = layout(panel.T, dcfg)
    res = list(dcfg["resources"])
    sp = pd.read_csv(derived_dir(args.dataset) / "splits.csv")
    dd = derived_dir(args.dataset)
    tg = tag(alpha, args.use_cpu_max)

    tr_rows = rows_for(panel, sp.loc[sp.split == "train", "vm_id"])
    u_tr = utilisation(panel, tr_rows, res, args.use_cpu_max)
    a_tr = {r: panel.alloc(r)[tr_rows] for r in ("cpu", "mem")}
    print(f"training forecasters on {len(tr_rows):,} training VMs, retrain times {L['retrain_times']} ...")
    models = train_forecasters(u_tr, a_tr, L, dcfg, alpha)
    mdir = dd / f"models_{tg}"
    mdir.mkdir(exist_ok=True)
    info = {}
    for r, ms in models.items():
        for rt, m, nrows in ms:
            p = mdir / f"{r}_{rt}.txt"
            if hasattr(m, "booster_"):
                m.booster_.save_model(str(p))
            else:
                m.save_model(str(p.with_suffix(".json")))
            info[f"{r}_{rt}"] = nrows
    (mdir / "training_rows.json").write_text(json.dumps(info, indent=1))
    man.note(f"training rows per model: {info}")
    deltas = [float(x) for x in dcfg["budget"]["adwin_delta_grid"]]

    jobs = []
    if "val" in args.splits:
        jobs.append(("val", "natural"))
    if "test" in args.splits:
        jobs += [("test", "natural"), ("test", "injected")]
    for split, arm in jobs:
        part = sp[sp.split == split]
        rows = rows_for(panel, part["vm_id"])
        u = utilisation(panel, rows, res, args.use_cpu_max)
        alloc = {r: panel.alloc(r)[rows] for r in ("cpu", "mem")}
        onset = None
        if arm == "injected":
            man_df = pd.read_csv(dd / "dip_manifest.csv").set_index("vm_id").loc[part["vm_id"].astype(str)].reset_index()
            u = inject(u, alloc, man_df, cat, dcfg, L)
            onset = man_df["onset_hour"].to_numpy()
        print(f"[{split}/{arm}] {len(rows):,} VMs: hourly forecasts ...")
        q = hourly_forecasts(u, alloc, models, L, alpha)
        level = drift_streams(u, L, dcfg, deltas)
        u_eval = {r: u[r][:, L["eval_start"]:L["eval_start"] + L["H"] * L["sph"]] for r in res}
        path = dd / f"cache_{split}_{arm}_{tg}.npz"
        save_cache(path, part["vm_id"].astype(str), part["group"].astype(str), u_eval, q, level, onset,
                   {"dataset": args.dataset, "split": split, "arm": arm, "alpha": alpha, "layout": L,
                    "use_cpu_max": args.use_cpu_max})
        man.output(f"cache_{split}_{arm}", path)
        print(f"  saved {path}")
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
