"""Week 1-2 - data card, eligibility counts and group-level splits.

    python scripts/05_validate_panel.py sap [--prices configs/prices_snapshot.csv]

Writes reports/data_card_<ds>.md and data/derived/<ds>/splits.csv (seeded, frozen after first run:
the script refuses to overwrite existing splits unless --force is given).
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.catalogue import load_catalogue
from drb.config import REPORTS, RunManifest, dataset_cfg
from drb.eligibility import assign_splits, cap_split, eligibility, size_class
from drb.panel import load_panel
from drb.pipeline import derived_dir, panel_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--prices", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    man = RunManifest("05_validate_panel", vars(args))
    cat = load_catalogue(args.prices)
    p = load_panel(panel_dir(args.dataset))
    spd = 24 * 3600 // dcfg["step_seconds"]
    el = eligibility(p.meta, p.T, spd, dcfg, cat)
    lines = [f"# Data card: {args.dataset}\n\n", f"- VMs in panel: {p.n:,}; steps: {p.T:,} ({p.T / spd:.1f} days of {dcfg['step_seconds']} s)\n",
             f"- arrays: {sorted(p.arrays)}\n", f"- panel info: `{p.info}`\n\n## Plausibility\n"]
    for k, a in p.arrays.items():
        sample = np.asarray(a[: min(p.n, 2000)])
        fin = sample[np.isfinite(sample)]
        lines.append(f"- `{k}`: share missing {np.isnan(sample).mean():.3%}; min {fin.min():.3f}, P50 {np.median(fin):.3f}, "
                     f"P99 {np.percentile(fin, 99):.3f}, max {fin.max():.3f}; share > 1.0: {(fin > 1).mean():.3%}\n")
    lines.append("\n## Eligibility (cumulative)\n| criterion | VMs passing |\n|---|---:|\n")
    mask = np.ones(len(el), bool)
    for c in ["ok_observed", "ok_missing", "ok_alloc", "ok_catalogue", "ok_no_owner_resize"]:
        mask &= el[c].to_numpy()
        lines.append(f"| {c} | {mask.sum():,} |\n")
    lines.append(f"\n**Eligible VMs: {int(el['eligible'].sum()):,}** of {len(el):,}\n")
    elig = el[el["eligible"]]
    sc = pd.Series(size_class(cat.vcpu[elig["start_idx"].to_numpy()])).value_counts()
    lines.append("\nStart-size classes: " + ", ".join(f"{k}: {v:,}" for k, v in sc.items()) + "\n")
    lines.append(f"\nGroups among eligible VMs: {elig['group'].nunique():,}\n")

    sp_path = derived_dir(args.dataset) / "splits.csv"
    if sp_path.exists() and not args.force:
        sp = pd.read_csv(sp_path)
        lines.append(f"\nExisting frozen splits reused: {sp_path}\n")
    else:
        sp = assign_splits(el, dcfg["splits"], dcfg["seed"], cat)
        caps = {"train": dcfg["max_train_vms"], "val": dcfg["max_val_vms"], "test": dcfg["max_test_vms"]}
        sp = cap_split(sp, caps, dcfg["seed"])
        sp.to_csv(sp_path, index=False)
    lines.append("\n## Splits (after caps)\n| split | VMs | groups |\n|---|---:|---:|\n")
    for s in ("train", "val", "test"):
        part = sp[sp["split"] == s]
        lines.append(f"| {s} | {len(part):,} | {part['group'].nunique():,} |\n")
    overlap = set(sp.loc[sp.split == "train", "group"]) & set(sp.loc[sp.split == "test", "group"])
    lines.append(f"\nGroup overlap train/test: {len(overlap)} (must be 0)\n")
    assert not overlap, "group leakage between train and test"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"data_card_{args.dataset}.md"
    out.write_text("".join(lines), encoding="utf-8")
    el.to_parquet(derived_dir(args.dataset) / "eligibility.parquet", index=False)
    man.output("data_card", out)
    man.output("splits", sp_path)
    print("".join(lines))
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
