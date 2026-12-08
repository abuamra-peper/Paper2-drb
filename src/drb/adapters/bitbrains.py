"""Bitbrains GWA-T-12 adapter (per-VM CSV files, semicolon-separated, 300 s sampling)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

STEP = 300


def _col(df: pd.DataFrame, key: str) -> str:
    for c in df.columns:
        if key.lower() in c.lower():
            return c
    raise KeyError(f"column containing '{key}' not found in {list(df.columns)}")


def read_vm_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", skipinitialspace=True, engine="python")
    df.columns = [c.strip() for c in df.columns]
    ts = df[_col(df, "Timestamp")].astype(float)
    if ts.median() > 1e11:            # milliseconds
        ts = ts / 1000.0
    return pd.DataFrame({
        "ts": ts,
        "cores": df[_col(df, "CPU cores")].astype(float),
        "cpu_pct": df[_col(df, "CPU usage [%]")].astype(float),
        "mem_prov_kb": df[_col(df, "Memory capacity provisioned")].astype(float),
        "mem_use_kb": df[_col(df, "Memory usage")].astype(float),
    })


def build(folder: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    files = defaultdict(list)
    for p in sorted(folder.rglob("*.csv")):
        files[p.stem].append(p)
    if not files:
        raise FileNotFoundError(f"no CSV files under {folder}")
    per_vm = {}
    t_min, t_max = np.inf, -np.inf
    for vm, paths in files.items():
        df = pd.concat([read_vm_csv(p) for p in paths]).sort_values("ts")
        per_vm[vm] = df
        t_min = min(t_min, df["ts"].min())
        t_max = max(t_max, df["ts"].max())
    t0 = np.floor(t_min / STEP) * STEP
    T = int((t_max - t0) // STEP) + 1
    n = len(per_vm)
    cpu = np.full((n, T), np.nan, np.float32)
    mem = np.full((n, T), np.nan, np.float32)
    rows = []
    for i, (vm, df) in enumerate(sorted(per_vm.items())):
        t = ((df["ts"] - t0) // STEP).astype(int).to_numpy()
        g = pd.DataFrame({"t": t, "cpu": df["cpu_pct"].to_numpy() / 100.0,
                          "mem": df["mem_use_kb"].to_numpy() / df["mem_prov_kb"].replace(0, np.nan).to_numpy()})
        g = g.groupby("t").mean()
        cpu[i, g.index.to_numpy()] = g["cpu"].to_numpy()
        mem[i, g.index.to_numpy()] = g["mem"].to_numpy()
        cores = df["cores"].mode().iloc[0]
        memkb = df["mem_prov_kb"].mode().iloc[0]
        resized = (df["cores"].nunique() > 1) or (df["mem_prov_kb"].nunique() > 1)
        rows.append({"vm_id": f"bb_{vm}", "group": f"bb_{vm}", "vcpu": float(cores),
                     "mem_gb": float(memkb) / 1024.0 / 1024.0, "owner_resized": bool(resized)})
    meta = pd.DataFrame(rows)
    info = {"dataset": "bitbrains", "t0_epoch": float(t0), "step_seconds": STEP}
    return meta, {"cpu": cpu, "mem": mem}, info
