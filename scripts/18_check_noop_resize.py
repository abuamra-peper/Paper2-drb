"""Check for phantom resizes (review of v0.5, point 1; 8 Dec 2026). EXPLORATORY / verification only.

Concern: when the requested capacity R exceeds the largest catalogue size, cover(R) falls back to the largest
size. If the VM already runs on that size, c(s) < R stays true, so a naive implementation would call RESIZE to the
same size every hour and charge a resize cost each time.

The registered simulator guards against this in do_resize() ("if new == cur: return cur"), so no cost and no
resize are recorded. This script verifies that claim on the released results without modifying src/:
  * an instrumented copy of drb.simulator.simulate (built from its source text, as in script 16) additionally
    returns (a) the number of do_resize() calls with new == cur (no-op calls, counted but not charged) and
    (b) the hourly size path;
  * for every VM, policy and arm of the registered primary run, it asserts that
      - every registered output field equals the released row in results/<ds>/primary/runs_<arm>.parquet,
      - the recorded number of resizes equals the number of actual size changes in the path
        (counting the initial review away from the start size), and
      - the resize cost equals lam * sum(price of the size left at each actual change).
Writes reports/check_noop_resize_20261208.{json,md}. src/, configs/, tests/ and scripts 01-17 are unchanged.

Usage: python scripts/18_check_noop_resize.py [--datasets azure_dz,azure_v1_dz] [--n-jobs 4]
"""
import argparse
import inspect
import json
import math
import textwrap

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

import drb.simulator as simmod
from drb.catalogue import load_catalogue
from drb.config import CONFIGS, REPORTS, RESULTS, RunManifest, dataset_cfg
from drb.pipeline import (_seed_for, baseline_policies, derived_dir, factorial_policies, layout, load_cache,
                          prepare, sim_context, vm_inputs)
from drb.simulator import placebo_hours

FIELDS = ["cost_pct", "cost_total", "cost_resize", "resizes", "ups", "downs", "bv", "exc_rate", "infeasible_events",
          "n_reviews", "n_triggers"]


def instrumented():
    src = textwrap.dedent(inspect.getsource(simmod.simulate))
    rep = [
        ("def simulate(", "def simulate_chk("),
        ("        if new == cur:\n            return cur\n",
         "        if new == cur:\n            st[\"_noop\"] = st.get(\"_noop\", 0) + 1\n            return cur\n"),
        ("    exc_by_hour = np.zeros(H, dtype=np.int64)\n",
         "    exc_by_hour = np.zeros(H, dtype=np.int64)\n    _size = np.zeros(H, dtype=np.int64)\n"),
        ("        st[\"cost\"] += price[s]\n", "        st[\"cost\"] += price[s]\n        _size[h] = s\n"),
        ("    return out\n", "    out[\"_size\"] = _size\n    out[\"_noop\"] = st.get(\"_noop\", 0)\n    return out\n"),
    ]
    for old, new in rep:
        assert src.count(old) == 1, f"anchor not unique: {old!r}"
        src = src.replace(old, new)
    ns = dict(vars(simmod))
    exec(compile(src, "<simulate_chk>", "exec"), ns)
    return ns["simulate_chk"]


def check_vm(vm, ctx, pols, arm, seed, ref):
    sim = instrumented()
    prep = prepare(vm, ctx)
    price = ctx.cat.price
    out, trig = [], {}
    order = [p for p in pols if p.schedule != "periodic+placebo"] + [p for p in pols if p.schedule == "periodic+placebo"]
    for p in order:
        if p.schedule == "periodic+placebo":
            ph = placebo_hours(trig.get((p.tracking, p.gate), 0), prep.H, ctx.period_hours, _seed_for(vm.vm_id, arm, seed))
            r = sim(prep, p, ctx, placebo=ph)
        else:
            r = sim(prep, p, ctx)
            if p.schedule == "periodic+drift":
                trig[(p.tracking, p.gate)] = r["n_triggers"]
        path = np.concatenate([[vm.start], r["_size"]])
        ch = np.nonzero(path[1:] != path[:-1])[0]
        n_changes = int(len(ch))
        rc_expected = float(ctx.lam * price[path[ch]].sum())
        row = ref.get((vm.vm_id, p.name))
        mismatch = [k for k in FIELDS if row is not None and k in row and not (
            row[k] == r[k] or (isinstance(r[k], float) and math.isclose(row[k], r[k], rel_tol=0, abs_tol=1e-9)))]
        out.append({"vm_id": vm.vm_id, "policy": p.name, "arm": arm, "found": row is not None,
                    "mismatch": ",".join(mismatch), "resizes": r["resizes"], "size_changes": n_changes,
                    "resize_cost": r["cost_resize"], "resize_cost_from_path": rc_expected,
                    "noop_calls": r["_noop"], "infeasible_events": r["infeasible_events"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="azure_dz,azure_v1_dz")
    ap.add_argument("--arms", default="natural,injected")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug only: first N VMs")
    a = ap.parse_args()
    from joblib import Parallel, delayed
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("s14", Path(__file__).resolve().parent / "14_exploratory_runs.py")
    s14 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s14)
    params = json.loads((CONFIGS / "selected_params_azure_dz_a0.05.json").read_text(encoding="utf-8"))
    man = RunManifest("18_check_noop_resize", vars(a))
    allrows = []
    for ds in a.datasets.split(","):
        dcfg = dataset_cfg(ds)
        cat = load_catalogue(None, "nearest")
        panel = s14.meta_only_panel(ds)
        L = layout(panel.T, dcfg)
        ctx = sim_context(cat, dcfg, L, dcfg["alpha"])
        pols = baseline_policies() + factorial_policies(params)
        for arm in a.arms.split(","):
            f = RESULTS / ds / "primary" / f"runs_{arm}.parquet"
            reg = pd.read_parquet(f)
            ref = {(r["vm_id"], r["policy"]): r for r in reg.to_dict("records")}
            cache = load_cache(derived_dir(ds) / f"cache_test_{arm}_a0.05.npz")
            vms = vm_inputs(cache, panel, cat, dcfg, L)
            if a.limit:
                vms = vms[:a.limit]
            batches = [vms[i:i + 25] for i in range(0, len(vms), 25)]

            def work(b):
                return [x for vm in b for x in check_vm(vm, ctx, pols, arm, dcfg["seed"],
                                                       {k: v for k, v in ref.items() if k[0] in {u.vm_id for u in b}})]
            res = Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(work)(b) for b in batches)
            df = pd.DataFrame([x for part in res for x in part])
            df["ds"] = ds
            allrows.append(df)
            print(f"{ds}/{arm}: {len(df)} sims; not found {int((~df.found).sum())}; mismatched {int((df.mismatch != '').sum())}; "
                  f"resizes != changes {int((df.resizes != df.size_changes).sum())}; noop calls {int(df.noop_calls.sum())} "
                  f"in {int((df.noop_calls > 0).sum())} runs; infeasible runs {int((df.infeasible_events > 0).sum())}", flush=True)
    df = pd.concat(allrows, ignore_index=True)
    df["rc_diff"] = (df.resize_cost - df.resize_cost_from_path).abs()
    summ = []
    for (ds, arm), g in df.groupby(["ds", "arm"]):
        inf = g[g.infeasible_events > 0]
        summ.append({"ds": ds, "arm": arm, "simulations": int(len(g)), "not_found": int((~g.found).sum()),
                     "field_mismatches": int((g.mismatch != "").sum()),
                     "resizes_ne_size_changes": int((g.resizes != g.size_changes).sum()),
                     "max_abs_resize_cost_diff": float(g.rc_diff.max()),
                     "runs_with_noop_calls": int((g.noop_calls > 0).sum()), "noop_calls_total": int(g.noop_calls.sum()),
                     "runs_with_infeasible_events": int(len(inf)),
                     "infeasible_runs": inf[["vm_id", "policy", "infeasible_events", "noop_calls", "resizes",
                                             "size_changes"]].to_dict("records")})
    out_json = REPORTS / "check_noop_resize_20261208.json"
    out_json.write_text(json.dumps(summ, indent=2, default=int), encoding="utf-8")
    lines = ["# Phantom-resize check (exploratory verification, 8 Dec 2026)", "",
             "Instrumented copy of the registered `simulate()`; every registered output compared with the released "
             "primary-run row. `noop calls` = calls of do_resize() with new == current size, which the registered "
             "code returns from without charging a cost or counting a resize.", "",
             "| Trace | Arm | Simulations | Field mismatches | Resizes ≠ size changes | Max |Δ resize cost| | Runs with no-op calls (calls) | Runs with infeasible events |",
             "|---|---|---|---|---|---|---|---|"]
    for s in summ:
        lines.append(f"| {s['ds']} | {s['arm']} | {s['simulations']} | {s['field_mismatches']} | {s['resizes_ne_size_changes']} | "
                     f"{s['max_abs_resize_cost_diff']:.2e} | {s['runs_with_noop_calls']} ({s['noop_calls_total']}) | {s['runs_with_infeasible_events']} |")
    lines += ["", "Runs with infeasible events:", ""]
    for s in summ:
        for r in s["infeasible_runs"]:
            lines.append(f"- {s['ds']}/{s['arm']} {r['vm_id']} {r['policy']}: infeasible events {r['infeasible_events']}, "
                         f"no-op calls {r['noop_calls']}, resizes {r['resizes']}, size changes {r['size_changes']}")
    (REPORTS / "check_noop_resize_20261208.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    man.output("json", out_json)
    print("manifest:", man.save())
    print("\n".join(lines))


if __name__ == "__main__":
    main()
