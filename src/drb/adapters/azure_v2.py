"""Azure Public Dataset adapter (V2 2019 primary; V1 2017 secondary - same file layout): vmtable selection
and streamed readings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRACE_SECONDS = 30 * 86400
STEP = 300


def _read_csv_maybe_header(path: Path, names: list[str], **kw) -> pd.DataFrame:
    head = pd.read_csv(path, header=None, nrows=1, compression="infer")
    has_header = str(head.iloc[0, 0]).strip().lower() == names[0]
    return pd.read_csv(path, header=0 if has_header else None, names=names, compression="infer", **kw)


def read_vmtable(path: Path, names: list[str]) -> pd.DataFrame:
    return _read_csv_maybe_header(path, names, dtype={"vmcorecountbucket": str, "vmmemorybucket": str})


def select_vms(vt: pd.DataFrame, n: int, seed: int, min_days: float, core_map: dict | None,
               mem_map: dict | None, keep=None) -> pd.DataFrame:
    """Seeded random sample of VMs alive for >= min_days within the 30-day trace.

    keep: optional function(candidates with vcpu/mem_gb) -> boolean mask applied BEFORE sampling; it may use only
    vmtable attributes known before the trace (allocation), never utilisation. With keep=None the sample is
    identical to the first panel build (sizes are mapped row-wise and do not change the candidate order)."""
    vt = vt.drop_duplicates("vmid", keep="first").reset_index(drop=True)   # vmid must be unique for indexing
    created = vt["vmcreated"].clip(lower=0)
    deleted = vt["vmdeleted"].clip(upper=TRACE_SECONDS)
    life = deleted - created
    cand = vt.loc[life >= min_days * 86400].copy()
    cand["vcpu"] = _size(cand["vmcorecountbucket"], core_map)
    cand["mem_gb"] = _size(cand["vmmemorybucket"], mem_map)
    if keep is not None:
        cand = cand.loc[np.asarray(keep(cand), bool)]
    rng = np.random.default_rng(seed)
    if len(cand) > n:
        cand = cand.iloc[np.sort(rng.choice(len(cand), n, replace=False))]
    return cand.reset_index(drop=True)


def above_memory_floor(cat):
    """Population filter (approved 2026-11-29): start size (cheapest size covering the allocation) is more
    expensive than the cheapest size that holds the VM's memory alone, i.e. a CPU downsizing decision exists."""
    def keep(c: pd.DataFrame) -> np.ndarray:
        ok = c["vcpu"].notna() & c["mem_gb"].notna()
        vc = c["vcpu"].fillna(0).to_numpy(float)
        mg = c["mem_gb"].fillna(0).to_numpy(float)
        start = cat.cover_many(vc, mg)
        floor = np.argmax(cat.mem_gb[None, :] >= mg[:, None] - 1e-9, axis=1)
        return ok.to_numpy() & (start >= 0) & (start != floor)
    return keep


def _size(col: pd.Series, mapping: dict | None) -> pd.Series:
    """V2: bucket labels -> representative values (map). V1: exact numbers (mapping None)."""
    if mapping is None:
        return pd.to_numeric(col, errors="coerce").astype(float)
    return col.astype(str).map({str(k): v for k, v in mapping.items()}).astype(float)


def accumulate_readings(path: Path, names: list[str], index: pd.Index, cpu_avg: np.ndarray, cpu_max: np.ndarray,
                        chunksize: int = 2_000_000) -> int:
    """Write readings of selected VMs into [n, T] arrays (percent -> fraction). Returns rows kept."""
    T = cpu_avg.shape[1]
    kept = 0
    head = pd.read_csv(path, header=None, nrows=1, compression="infer")
    has_header = str(head.iloc[0, 0]).strip().lower() == names[0]
    reader = pd.read_csv(path, header=0 if has_header else None, names=names, compression="infer",
                         chunksize=chunksize, usecols=["timestamp", "vmid", "maxcpu", "avgcpu"])
    for ch in reader:
        idx = index.get_indexer(ch["vmid"])
        m = idx >= 0
        if not m.any():
            continue
        t = (ch["timestamp"].to_numpy()[m] // STEP).astype(np.int64)
        ok = (t >= 0) & (t < T)
        r = idx[m][ok]
        tt = t[ok]
        cpu_avg[r, tt] = ch["avgcpu"].to_numpy()[m][ok] / 100.0
        cpu_max[r, tt] = ch["maxcpu"].to_numpy()[m][ok] / 100.0
        kept += int(ok.sum())
    return kept
