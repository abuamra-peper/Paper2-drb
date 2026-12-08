"""Re-apply the configured Azure V2 bucket values to an already built panel's metadata (no re-download).

    python scripts/04b_apply_bucket_values.py azure

Why (29 Nov 2026): the official V2 analysis notebook maps the open buckets '>24' cores -> 30 and '>64' GB -> 70;
the first panel build used 32 and 128. V2 has no '32'-core or '128'-GB bucket, so the affected rows are
identified exactly. Utilisation arrays, VM selection, start sizes and the frozen splits are unaffected
(the catalogue sizes that cover 30/70 are the same as for 32/128); the script checks this and stops otherwise.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.catalogue import load_catalogue
from drb.config import RunManifest, load_yaml
from drb.pipeline import panel_dir

OLD_TO_KEY = {"vcpu": {32.0: ">24"}, "mem_gb": {128.0: ">64"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["azure"])
    ap.add_argument("--prices", default=None)
    args = ap.parse_args()
    man = RunManifest("04b_apply_bucket_values", vars(args))
    a = load_yaml("datasets.yaml")[args.dataset]
    new = {"vcpu": float(a["core_bucket_map"][">24"]), "mem_gb": float(a["memory_bucket_map"][">64"])}
    path = panel_dir(args.dataset) / "meta.parquet"
    meta = pd.read_parquet(path)
    cat = load_catalogue(args.prices)
    before = cat.cover_many(meta["vcpu"].to_numpy(float), meta["mem_gb"].to_numpy(float))
    changed = {}
    for col, mp in OLD_TO_KEY.items():
        for old in mp:
            m = np.isclose(meta[col].to_numpy(float), old)
            changed[col] = int(m.sum())
            meta.loc[m, col] = new[col]
    after = cat.cover_many(meta["vcpu"].to_numpy(float), meta["mem_gb"].to_numpy(float))
    if not np.array_equal(before, after):
        raise SystemExit("start sizes would change -> splits would need re-freezing; nothing written")
    meta.to_parquet(path, index=False)
    msg = f"rows changed: {changed}; new values: {new}; start sizes unchanged for all {len(meta):,} VMs"
    man.note(msg)
    man.output("meta", path)
    print(msg)
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
