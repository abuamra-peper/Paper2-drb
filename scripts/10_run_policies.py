"""Week 5-6 - run all policies (baselines + 16-cell factorial) and oracles on the TEST group, both arms.

    python scripts/10_run_policies.py sap                         # confirmatory run (primary settings)
    python scripts/10_run_policies.py sap --set resize_cost_hours=8 --out-tag lam8      # sensitivity
    python scripts/10_run_policies.py sap --price-model linear --out-tag linprice

Writes results/<ds>/<out-tag>/runs_<arm>.parquet, policies.csv and sanity.json.
Sanity checks (must pass): B0 cost = 100%; no budget-meeting policy run cheaper than the DP oracle;
long-run bound satisfied for every tracking run.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import pandas as pd
import yaml

from drb.catalogue import load_catalogue
from drb.config import CONFIGS, RESULTS, RunManifest, dataset_cfg
from drb.panel import load_panel
from drb.pipeline import (baseline_policies, derived_dir, factorial_policies, layout, load_cache, panel_dir,
                          policy_table, run_many, sim_context, vm_inputs)


def apply_overrides(dcfg: dict, sets: list[str]) -> dict:
    for s in sets:
        k, v = s.split("=", 1)
        v = yaml.safe_load(v)
        node = dcfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = v
    return dcfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--prices", default=None)
    ap.add_argument("--price-model", default="nearest", choices=["nearest", "linear"])
    ap.add_argument("--cache-tag", default=None)
    ap.add_argument("--params", default=None, help="selected params JSON (default from 09_calibrate)")
    ap.add_argument("--set", action="append", default=[], help="override config, e.g. resize_cost_hours=8")
    ap.add_argument("--out-tag", default="primary")
    ap.add_argument("--arms", default="natural,injected")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--max-vms", type=int, default=None, help="debug only")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val = pilot on the validation group (allowed before registration; natural arm only)")
    ap.add_argument("--registered", action="store_true",
                    help="required for test-group runs: confirms the OSF pre-registration is frozen")
    args = ap.parse_args()
    if args.split == "test" and not args.registered and args.dataset != "synthetic":
        raise SystemExit("test-group runs are confirmatory: register the protocol on OSF first, then re-run with "
                         "--registered. For the pilot use --split val.")
    if args.split == "val":
        args.arms = "natural"
        if args.out_tag == "primary":
            args.out_tag = "pilot_val"
    dcfg = apply_overrides(dataset_cfg(args.dataset), args.set)
    alpha = args.alpha if args.alpha is not None else dcfg["alpha"]
    tg = args.cache_tag or f"a{alpha:g}"
    man = RunManifest("10_run_policies", vars(args))
    cat = load_catalogue(args.prices, args.price_model)
    panel = load_panel(panel_dir(args.dataset))
    L = layout(panel.T, dcfg)
    ctx = sim_context(cat, dcfg, L, alpha)
    ppath = args.params or (CONFIGS / f"selected_params_{args.dataset}_{tg}.json")
    params = json.loads(open(ppath, encoding="utf-8").read())
    policies = baseline_policies() + factorial_policies(params)
    out = RESULTS / args.dataset / args.out_tag
    out.mkdir(parents=True, exist_ok=True)
    policy_table(policies).to_csv(out / "policies.csv", index=False)
    (out / "settings.json").write_text(json.dumps({"params": params, "overrides": args.set, "price_model": args.price_model,
                                                   "alpha": alpha, "cache_tag": tg, "layout": L}, indent=2, default=str))
    sanity = {}
    for arm in args.arms.split(","):
        cache = load_cache(derived_dir(args.dataset) / f"cache_{args.split}_{arm}_{tg}.npz")
        vms = vm_inputs(cache, panel, cat, dcfg, L)
        if args.max_vms:
            vms = vms[:args.max_vms]
        print(f"[{args.split}/{arm}] {len(vms):,} VMs x {len(policies)} policies ...")
        df = run_many(vms, ctx, policies, arm, dcfg["seed"], n_jobs=args.n_jobs or dcfg["n_jobs"])
        df.to_parquet(out / f"runs_{arm}.parquet", index=False)
        b0 = df[df.policy == "B0_as_provisioned"]
        meets = df["exc_rate"] <= alpha
        viol = df[meets & df["o2_feasible"].astype(bool) & (df["cost_total"] < df["o2_cost"] - 1e-6)]
        s = {"b0_cost_pct_max_abs_dev": float((b0["cost_pct"] - 100).abs().max()),
             "oracle_violations": int(len(viol)),
             "bound_violations": int((df.get("bound_ok", pd.Series(True, index=df.index)) == False).sum()),  # noqa: E712
             "n_rows": int(len(df))}
        sanity[arm] = s
        summ = df.groupby("policy").agg(cost_pct=("cost_pct", "mean"), bvr=("bv", "mean"), exc=("exc_rate", "mean"),
                                        resizes=("resizes_per_vm_month", "mean"), triggers=("n_triggers", "mean"))
        print(summ.round(3).to_string())
        print("sanity:", s)
        man.output(f"runs_{arm}", out / f"runs_{arm}.parquet")
    (out / "sanity.json").write_text(json.dumps(sanity, indent=2))
    bad = any(v["b0_cost_pct_max_abs_dev"] > 1e-6 or v["oracle_violations"] or v["bound_violations"] for v in sanity.values())
    man.note(f"sanity: {sanity}")
    print("manifest:", man.save())
    if bad:
        raise SystemExit("SANITY CHECK FAILED - inspect sanity.json before any analysis")


if __name__ == "__main__":
    main()
