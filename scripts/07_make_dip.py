"""Week 4 - generate the Drift-Injection Protocol manifest for the test group (before any confirmatory run).

    python scripts/07_make_dip.py sap

Writes data/derived/<ds>/dip_manifest.csv (refuses to overwrite unless --force).
"""
import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from drb.config import RunManifest, dataset_cfg
from drb.dip import make_manifest
from drb.panel import load_panel
from drb.pipeline import derived_dir, layout, panel_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    man = RunManifest("07_make_dip", vars(args))
    out = derived_dir(args.dataset) / "dip_manifest.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (frozen). Use --force only before registration.")
    panel = load_panel(panel_dir(args.dataset))
    L = layout(panel.T, dcfg)
    sp = pd.read_csv(derived_dir(args.dataset) / "splits.csv")
    vms = sp.loc[sp.split == "test", "vm_id"].astype(str).tolist()
    d = dcfg["dip"]
    m = make_manifest(vms, d["specs"], L["eval_start"], tuple(d["onset_offset_days"]), L["spd"], L["sph"], dcfg["seed"])
    m.to_csv(out, index=False)
    man.output("dip_manifest", out)
    print(m.groupby(["type", "severity"]).size().to_string())
    print(f"written {out}\nmanifest: {man.save()}")


if __name__ == "__main__":
    main()
