"""VM size catalogue with frozen prices."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIGS, load_yaml


@dataclass
class Catalogue:
    skus: list[str]
    vcpu: np.ndarray       # float64 [S]
    mem_gb: np.ndarray     # float64 [S]
    price: np.ndarray      # float64 [S], per hour; sizes sorted by price ascending
    price_model: str
    source: str

    @property
    def S(self) -> int:
        return len(self.skus)

    def cap(self, resource: str) -> np.ndarray:
        return self.vcpu if resource == "cpu" else self.mem_gb

    @property
    def largest(self) -> int:
        """Size with the largest capacity (lexicographic vCPU, memory)."""
        return int(np.lexsort((self.mem_gb, self.vcpu))[-1])

    def cover(self, req_cpu: float, req_mem: float) -> int:
        """Cheapest size whose capacity covers the request; -1 if none."""
        ok = (self.vcpu >= req_cpu) & (self.mem_gb >= req_mem)
        if not ok.any():
            return -1
        return int(np.argmax(ok))   # sorted by price, so first True is cheapest

    def cover_many(self, req_cpu: np.ndarray, req_mem: np.ndarray) -> np.ndarray:
        ok = (self.vcpu[None, :] >= np.asarray(req_cpu)[:, None]) & (self.mem_gb[None, :] >= np.asarray(req_mem)[:, None])
        idx = np.argmax(ok, axis=1)
        idx[~ok.any(axis=1)] = -1
        return idx


def load_catalogue(prices_csv: Path | None = None, price_model: str = "nearest") -> Catalogue:
    """Load sizes from catalogue.yaml and prices from a snapshot CSV (columns sku, price_per_hour)."""
    sizes = pd.DataFrame(load_yaml("catalogue.yaml")["sizes"])
    prices_csv = Path(prices_csv) if prices_csv else CONFIGS / "prices_snapshot.csv"
    if not prices_csv.exists():
        raise FileNotFoundError(f"{prices_csv} not found. Run scripts/03_price_snapshot.py first.")
    pr = pd.read_csv(prices_csv)
    df = sizes.merge(pr[["sku", "price_per_hour"]], on="sku", how="left")
    if df["price_per_hour"].isna().any():
        raise ValueError(f"missing prices for {df.loc[df.price_per_hour.isna(), 'sku'].tolist()}")
    if price_model == "linear":
        X = df[["vcpu", "mem_gb"]].to_numpy(float)
        coef, *_ = np.linalg.lstsq(X, df["price_per_hour"].to_numpy(float), rcond=None)
        df["price_per_hour"] = X @ coef
    elif price_model != "nearest":
        raise ValueError(price_model)
    df = df.sort_values(["price_per_hour", "vcpu", "mem_gb"], kind="mergesort").reset_index(drop=True)
    return Catalogue(df["sku"].tolist(), df["vcpu"].to_numpy(float), df["mem_gb"].to_numpy(float),
                     df["price_per_hour"].to_numpy(float), price_model, str(prices_csv))
