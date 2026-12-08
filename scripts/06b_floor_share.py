"""Descriptive: how many long-lived VMs can be CPU-downsized at all? (vmtable only; no utilisation, no policy)

    python scripts/06b_floor_share.py azure        # V2 2019
    python scripts/06b_floor_share.py azure_v1     # V1 2017

A VM is 'at its memory floor' when its start size (cheapest catalogue size covering its allocation) equals the
cheapest size that holds its memory alone; such a VM has no CPU downsizing decision in this catalogue.
Writes reports/floor_share_<ds>.md.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.adapters import azure_v2 as az
from drb.catalogue import load_catalogue
from drb.config import RAW, REPORTS, RunManifest, load_yaml
from drb.stats import wilson_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["azure", "azure_v1"])
    ap.add_argument("--prices", default=None)
    args = ap.parse_args()
    man = RunManifest("06b_floor_share", vars(args))
    a = load_yaml("datasets.yaml")[args.dataset]
    vmt = sorted(p for p in (RAW / args.dataset).glob("*vmtable*.csv*") if p.is_file())[0]
    man.input("vmtable", vmt)
    vt = az.read_vmtable(vmt, a["vmtable_columns"]).drop_duplicates("vmid")
    life = vt["vmdeleted"].clip(upper=az.TRACE_SECONDS) - vt["vmcreated"].clip(lower=0)
    ll = vt.loc[life >= 28 * 86400].copy()
    ll["vcpu"] = az._size(ll["vmcorecountbucket"], a["core_bucket_map"])
    ll["mem_gb"] = az._size(ll["vmmemorybucket"], a["memory_bucket_map"])
    cat = load_catalogue(args.prices)
    ok = ll["vcpu"].notna() & ll["mem_gb"].notna()
    keep = az.above_memory_floor(cat)(ll)
    covered = ok.to_numpy() & (cat.cover_many(ll["vcpu"].fillna(0).to_numpy(float), ll["mem_gb"].fillna(0).to_numpy(float)) >= 0)
    n, k = int(covered.sum()), int(keep.sum())
    p, lo, hi = wilson_ci(k, n)
    lines = [f"# Downsizable share of long-lived VMs: {args.dataset}\n\n",
             f"- VMs in vmtable: {len(vt):,}; long-lived (>= 28 of 30 days): {len(ll):,}; "
             f"with a catalogue size covering the allocation: {n:,}\n",
             f"- **Start size above the memory floor (a CPU downsizing decision exists): {k:,} = {p:.1%} "
             f"[{lo:.1%}, {hi:.1%}]**; subscriptions: {ll.loc[keep, 'subscriptionid'].nunique():,}\n",
             f"- Catalogue: {', '.join(cat.skus)} (prices: {cat.source})\n\n",
             "## By allocation (long-lived, covered)\n\n"]
    tab = ll.loc[covered].assign(downsizable=keep[covered]).groupby(["vcpu", "mem_gb"])["downsizable"].agg(["size", "sum"])
    tab.columns = ["VMs", "downsizable"]
    lines.append(tab.to_string() + "\n")
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"floor_share_{args.dataset}.md"
    out.write_text("".join(lines), encoding="utf-8")
    man.output("report", out)
    print("".join(lines))
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
