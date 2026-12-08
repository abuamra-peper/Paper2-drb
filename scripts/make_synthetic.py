"""Synthetic panel for smoke tests ONLY (never reported). Also writes a TEST-ONLY placeholder price file.

    python scripts/make_synthetic.py [--n 600] [--days 30]

Then run the pipeline with dataset name `synthetic` and `--prices configs/prices_placeholder_TEST_ONLY.csv`.
"""
import argparse

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.config import CONFIGS, load_yaml
from drb.panel import Panel, lifetime_stats, save_panel
from drb.pipeline import panel_dir


def placeholder_prices():
    sizes = pd.DataFrame(load_yaml("catalogue.yaml")["sizes"])
    # Synthetic linear prices - NOT real prices, for tests only
    sizes["price_per_hour"] = 0.04 * sizes["vcpu"] + 0.005 * sizes["mem_gb"]
    sizes["currency"] = "TEST"
    sizes["region"] = "TEST_ONLY"
    sizes["retrieved_utc"] = "synthetic"
    out = CONFIGS / "prices_placeholder_TEST_ONLY.csv"
    sizes.to_csv(out, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    spd = 288
    T = args.days * spd
    t = np.arange(T)
    alloc_choices = np.array([[2, 8], [4, 16], [8, 32], [4, 32], [16, 64], [8, 64], [2, 4]])
    cpu = np.empty((args.n, T), np.float32)
    mem = np.empty((args.n, T), np.float32)
    rows = []
    n_groups = max(10, args.n // 4)
    for i in range(args.n):
        base = rng.uniform(0.05, 0.5)
        amp = rng.uniform(0.0, 0.3) * base
        phase = rng.uniform(0, 2 * np.pi)
        daily = amp * np.sin(2 * np.pi * t / spd + phase)
        noise = rng.normal(0, 0.03 + 0.1 * base, T)
        level = np.ones(T)
        if rng.random() < 0.3:                       # natural drift for 30% of VMs
            o = rng.integers(10 * spd, 26 * spd)
            level[o:] = rng.choice([0.5, 1.5, 2.0])
        c = np.clip((base + daily + noise) * level, 0, 1)
        m = np.clip(rng.uniform(0.2, 0.7) * level ** 0.5 + rng.normal(0, 0.02, T), 0, 1)
        gaps = rng.random(T) < 0.002
        c[gaps] = np.nan
        m[gaps] = np.nan
        cpu[i] = c
        mem[i] = m
        vc, mg = alloc_choices[rng.integers(len(alloc_choices))]
        rows.append({"vm_id": f"syn{i:05d}", "group": f"g{rng.integers(n_groups):04d}", "vcpu": float(vc),
                     "mem_gb": float(mg), "owner_resized": False})
    meta = pd.DataFrame(rows)
    combined = cpu.copy()
    combined[np.isnan(mem)] = np.nan
    meta = pd.concat([meta, lifetime_stats(combined, spd)], axis=1)
    save_panel(Panel(meta, {"cpu": cpu, "mem": mem}, {"dataset": "synthetic", "note": "SYNTHETIC - smoke tests only",
                                                      "step_seconds": 300}), panel_dir("synthetic"))
    print("synthetic panel:", panel_dir("synthetic"))
    print("placeholder prices:", placeholder_prices())


if __name__ == "__main__":
    main()
