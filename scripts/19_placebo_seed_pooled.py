"""Seed-pooled placebo comparison with subscription-cluster intervals (review of v0.5, point 3; 8 Dec 2026).

EXPLORATORY. The 20 placebo base seeds re-use the same test VMs, so they are not 20 independent replications.
This step averages each VM's placebo outcome over the 20 seeds, forms the paired per-VM difference
DRB - (seed-averaged placebo) for BVR and cost, and reports the same cluster-robust estimator and
10,000-resample subscription-cluster bootstrap as scripts/15 and 16. Reads results/<ds>/r_placebo only.
Writes reports/placebo_seed_pooled_20261208.{json,md}.

Usage: python scripts/19_placebo_seed_pooled.py
"""
import importlib.util
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.config import REPORTS, RESULTS, RunManifest

spec = importlib.util.spec_from_file_location("s16", Path(__file__).resolve().parent / "16_revision_analyses.py")
s16 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s16)


def main():
    man = RunManifest("19_placebo_seed_pooled", {})
    out, md = [], ["# Placebo seeds pooled per VM (exploratory, 8 Dec 2026)", "",
                   "Per VM: DRB − mean over 20 placebo seeds. Cluster-robust estimate over subscriptions; "
                   "95% subscription-cluster bootstrap (10,000 resamples, seed 2026).", "",
                   "| Data | Arm | VMs | Subscriptions | ΔBVR (pp) [95% CI] | cluster-robust p (two-sided) | ΔCost (pp) [95% CI] | VMs whose placebo BV differs across seeds |",
                   "|---|---|---|---|---|---|---|---|"]
    for ds, lab in (("azure_dz", "V2"), ("azure_v1_dz", "V1")):
        for arm in ("natural", "injected"):
            d = pd.read_parquet(RESULTS / ds / "r_placebo" / f"runs_{arm}.parquet")
            drb = d[d.policy == s16.DRB].set_index("vm_id")
            pl = d[d.policy == s16.B5]
            assert pl.base_seed.nunique() == 20
            pm = pl.groupby("vm_id").agg(bv=("bv", "mean"), cost=("cost_pct", "mean"),
                                         bv_var=("bv", lambda x: x.nunique() > 1)).loc[drb.index]
            rng = np.random.default_rng(s16.SEED)
            rb = s16.cluster_stats(pd.DataFrame({"d": drb.bv.astype(float) - pm.bv, "g": drb.group}), rng)
            rc = s16.cluster_stats(pd.DataFrame({"d": drb.cost_pct - pm.cost, "g": drb.group}), rng)
            G = drb.group.nunique()
            out.append({"ds": ds, "arm": arm, "n": len(drb), "G": int(G), "bvr": rb, "cost": rc,
                        "vms_placebo_bv_varies": int(pm.bv_var.sum())})
            md.append(f"| {lab} | {arm} | {len(drb)} | {G} | {100*rb['est']:+.2f} {s16.fmt_ci(rb['ci95'], 100)} | "
                      f"{rb['p_two']:.2g} | {rc['est']:+.2f} {s16.fmt_ci(rc['ci95'])} | {int(pm.bv_var.sum())} |")
    j = REPORTS / "placebo_seed_pooled_20261208.json"
    j.write_text(json.dumps(out, indent=2), encoding="utf-8")
    (REPORTS / "placebo_seed_pooled_20261208.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    man.output("json", j)
    print("manifest:", man.save())
    print("\n".join(md))


if __name__ == "__main__":
    main()
