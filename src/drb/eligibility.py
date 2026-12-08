"""Eligibility filtering and group-level train/validation/test splits."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalogue import Catalogue


def size_class(vcpu: np.ndarray) -> np.ndarray:
    v = np.asarray(vcpu, float)
    return np.select([v <= 2, v <= 8, v <= 32], ["small", "medium", "large"], "xl")


def eligibility(meta: pd.DataFrame, T: int, steps_per_day: int, cfg: dict, cat: Catalogue) -> pd.DataFrame:
    """Adds boolean columns for each criterion and 'eligible'."""
    total_days = T / steps_per_day
    e = cfg["eligibility"]
    out = meta.copy()
    out["ok_observed"] = out["observed_days"] >= e["min_observed_frac"] * total_days - 1e-9
    out["ok_missing"] = out["missing_frac"] <= e["max_missing_frac"] + 1e-12
    out["ok_alloc"] = np.isfinite(out["vcpu"]) & np.isfinite(out["mem_gb"]) & (out["vcpu"] > 0) & (out["mem_gb"] > 0)
    start = cat.cover_many(out["vcpu"].fillna(0).to_numpy(), out["mem_gb"].fillna(0).to_numpy())
    out["start_idx"] = start
    out["ok_catalogue"] = start >= 0
    out["ok_no_owner_resize"] = ~out["owner_resized"].astype(bool)
    crit = ["ok_observed", "ok_missing", "ok_alloc", "ok_catalogue", "ok_no_owner_resize"]
    out["eligible"] = out[crit].all(axis=1)
    return out


def assign_splits(elig: pd.DataFrame, fractions: dict, seed: int, cat: Catalogue) -> pd.DataFrame:
    """Assign whole groups to train/val/test within size classes (by VM counts), seeded."""
    df = elig.loc[elig["eligible"], ["vm_id", "group", "start_idx"]].copy()
    df["size_class"] = size_class(cat.vcpu[df["start_idx"].to_numpy()])
    gclass = df.groupby("group")["size_class"].agg(lambda s: s.value_counts().index[0])
    gsize = df.groupby("group").size()
    rng = np.random.default_rng(seed)
    split_of = {}
    for cls in sorted(gclass.unique()):
        groups = np.array(sorted(gclass.index[gclass == cls]))
        groups = groups[rng.permutation(len(groups))]
        sizes = gsize.loc[groups].to_numpy()
        cum = np.cumsum(sizes) / sizes.sum()
        mid = cum - sizes / sizes.sum() / 2          # position of each group's centre
        for g, m in zip(groups, mid):
            if m <= fractions["train"]:
                split_of[g] = "train"
            elif m <= fractions["train"] + fractions["val"]:
                split_of[g] = "val"
            else:
                split_of[g] = "test"
    df["split"] = df["group"].map(split_of)
    return df.reset_index(drop=True)


def cap_split(splits: pd.DataFrame, caps: dict, seed: int) -> pd.DataFrame:
    """Seeded VM-level subsample within each split (group separation is preserved)."""
    rng = np.random.default_rng(seed + 1)
    parts = []
    for name in ("train", "val", "test"):
        part = splits[splits["split"] == name]
        k = int(caps.get(name, len(part)))
        if len(part) > k:
            part = part.iloc[np.sort(rng.choice(len(part), k, replace=False))]
        parts.append(part)
    return pd.concat(parts).reset_index(drop=True)
