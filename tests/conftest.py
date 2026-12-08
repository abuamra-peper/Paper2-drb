import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drb.catalogue import Catalogue  # noqa: E402
from drb.simulator import SimContext, VMInput  # noqa: E402


@pytest.fixture
def cat():
    # small synthetic catalogue, sorted by price
    vcpu = np.array([1, 2, 4, 8, 16], float)
    mem = np.array([4, 8, 16, 32, 64], float)
    price = 0.05 * vcpu
    return Catalogue([f"S{int(v)}" for v in vcpu], vcpu, mem, price, "nearest", "test")


@pytest.fixture
def ctx(cat):
    return SimContext(cat=cat, resources=["cpu"], alpha=0.05, theta={"cpu": 0.85, "mem": 0.8}, period_hours=96,
                      dwell_hours=48, lam=2.0, ell_min=-1.0, qmin_frac=0.01, min_valid_frac=0.5, trig_gap_hours=24,
                      steps_per_hour=12, step_minutes=5.0, adwin_grace=24)


def make_vm(dem_cpu, alloc_cpu=8.0, start=3, qhat=None, onset=None, level=None):
    H = dem_cpu.shape[0]
    q = qhat if qhat is not None else np.full(H, np.nanpercentile(dem_cpu, 95))
    return VMInput("vm", "g", {"cpu": dem_cpu}, {"cpu": alloc_cpu, "mem": 4.0}, start,
                   {"ml": {"cpu": q}, "p95_7d": {"cpu": q}, "persistence": {"cpu": q}},
                   level or {}, onset)
