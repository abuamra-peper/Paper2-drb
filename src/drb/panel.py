"""Panel: dense per-VM utilisation arrays on a common 5-minute grid.

Utilisation arrays hold the fraction of the VM's ORIGINAL allocation (1.0 = fully used); NaN = missing.
Absolute demand of resource r = utilisation_r x allocation_r (vCPU or GiB).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ALLOC_COL = {"cpu": "vcpu", "mem": "mem_gb"}
META_COLS = ["vm_id", "group", "vcpu", "mem_gb", "first_t", "last_t", "owner_resized"]


@dataclass
class Panel:
    meta: pd.DataFrame                    # one row per VM, row order = array row order
    arrays: dict[str, np.ndarray]         # name -> [n_vm, T] float32 ("cpu", "mem", optional "cpu_max")
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.meta)

    @property
    def T(self) -> int:
        return next(iter(self.arrays.values())).shape[1]

    def alloc(self, resource: str) -> np.ndarray:
        return self.meta[ALLOC_COL[resource]].to_numpy(dtype=np.float64)

    def subset(self, rows: np.ndarray) -> "Panel":
        rows = np.asarray(rows)
        meta = self.meta.iloc[rows].reset_index(drop=True)
        return Panel(meta, {k: np.asarray(v[rows]) for k, v in self.arrays.items()}, dict(self.info))


def save_panel(panel: Panel, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in META_COLS if c not in panel.meta.columns]
    if missing:
        raise ValueError(f"panel meta lacks columns {missing}")
    panel.meta.to_parquet(out_dir / "meta.parquet", index=False)
    for k, v in panel.arrays.items():
        np.save(out_dir / f"{k}.npy", v.astype(np.float32, copy=False))
    info = dict(panel.info)
    info["arrays"] = sorted(panel.arrays)
    info["n_vm"] = panel.n
    info["T"] = panel.T
    (out_dir / "info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


def load_panel(in_dir: Path, mmap: bool = True, arrays: list[str] | None = None) -> Panel:
    info = json.loads((in_dir / "info.json").read_text(encoding="utf-8"))
    meta = pd.read_parquet(in_dir / "meta.parquet")
    names = arrays or info["arrays"]
    arr = {k: np.load(in_dir / f"{k}.npy", mmap_mode="r" if mmap else None) for k in names if (in_dir / f"{k}.npy").exists()}
    return Panel(meta, arr, info)


def ffill_short_gaps(a: np.ndarray, limit: int) -> np.ndarray:
    """Forward-fill NaN runs of length <= limit that follow a valid value; longer runs stay NaN.

    Works row-wise on a 2-D array; returns a new float32 array.
    """
    out = np.array(a, dtype=np.float32, copy=True)
    if limit <= 0:
        return out
    n, T = out.shape
    for i in range(n):
        row = out[i]
        isn = np.isnan(row)
        if not isn.any() or isn.all():
            continue
        # run starts/ends of NaN segments
        d = np.diff(np.concatenate(([0], isn.view(np.int8), [0])))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)          # exclusive
        for s, e in zip(starts, ends):
            if s == 0 or (e - s) > limit:
                continue
            row[s:e] = row[s - 1]
    return out


def lifetime_stats(util: np.ndarray, steps_per_day: int) -> pd.DataFrame:
    """first/last valid step, observed days and missing fraction within the observed lifetime."""
    valid = ~np.isnan(util)
    any_valid = valid.any(axis=1)
    first = np.where(any_valid, valid.argmax(axis=1), -1)
    last = np.where(any_valid, util.shape[1] - 1 - valid[:, ::-1].argmax(axis=1), -1)
    span = np.where(any_valid, last - first + 1, 0)
    n_valid = valid.sum(axis=1)
    missing = np.where(span > 0, 1.0 - n_valid / np.maximum(span, 1), 1.0)
    return pd.DataFrame({"first_t": first, "last_t": last, "observed_days": span / steps_per_day,
                         "n_valid": n_valid, "missing_frac": missing})
