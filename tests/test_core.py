import itertools
import math

import numpy as np
import pandas as pd
import pytest

from conftest import make_vm
from drb.budget import long_run_bound
from drb.dip import apply_injection, make_manifest
from drb.eligibility import assign_splits
from drb.features import compute_features, fast_nanquantile, future_label
from drb.forecaster import training_origins
from drb.oracle import oracle_dp
from drb.panel import ffill_short_gaps
from drb.simulator import PolicyConfig, placebo_hours, prepare, simulate
from drb.stats import cliffs_delta, cluster_bootstrap_mean_diff, holm, mcnemar_exact, wilson_ci

DRB = PolicyConfig("DRB", source="ml", schedule="periodic+drift", tracking=True, gate=True, gamma=0.1)
B0 = PolicyConfig("B0", source="none", schedule="none", tracking=False, gate=False, reactive=False)


# ------------------------------------------------------------------ features / leakage
def test_fast_nanquantile_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 97)).astype(np.float32)
    x[rng.random(x.shape) < 0.2] = np.nan
    x[3] = np.nan
    qs = (0.5, 0.9, 0.99, 1.0)
    got = fast_nanquantile(x, qs)
    with np.errstate(all="ignore"), pytest.warns(RuntimeWarning):
        ref = np.nanquantile(x.astype(np.float64), qs, axis=1)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_features_do_not_look_ahead():
    rng = np.random.default_rng(1)
    u = rng.random((5, 288 * 10)).astype(np.float32)
    t = 288 * 8
    lv = np.zeros(5)
    f1 = compute_features(u, t, 288, 0.05, 288 * 2, lv, lv)
    u2 = u.copy()
    u2[:, t:] = 99.0                      # change the future only
    f2 = compute_features(u2, t, 288, 0.05, 288 * 2, lv, lv)
    np.testing.assert_array_equal(f1, f2)
    lab1 = future_label(u, t, 288, 0.05)
    u3 = u.copy()
    u3[:, :t] = 99.0                      # change the past only
    np.testing.assert_array_equal(lab1, future_label(u3, t, 288, 0.05))


def test_training_origins_labels_end_before_retrain():
    for o in training_origins(5000, 1152, 288, 2016):
        assert o + 1152 <= 5000 and o >= 2016


# ------------------------------------------------------------------ budget bound
@pytest.mark.parametrize("seed", range(8))
def test_long_run_bound_holds_on_adversarial_demand(ctx, seed):
    rng = np.random.default_rng(seed)
    H, sph = 384, 12
    alloc = 8.0
    # adversarial: regime switches, spikes to the allocation, long quiet periods
    base = rng.choice([0.05, 0.3, 0.9], size=H)[:, None] * alloc
    dem = np.clip(base + rng.normal(0, 0.5, (H, sph)), 0, alloc)
    spikes = rng.random((H, sph)) < 0.05
    dem[spikes] = alloc
    q = np.full(H, rng.uniform(0.01, 2.0))
    vm = make_vm(dem, alloc, start=2, qhat=q)
    for gamma in (0.01, 0.05, 0.2):
        for ell0 in (0.0, 1.0):
            r = simulate(prepare(vm, ctx), DRB.with_(gamma=gamma, ell_init=ell0), ctx)
            assert r["bound_ok"], r
            # chosen capacity always covers the requested capacity -> chosen exceedance <= requested exceedance
            assert r["exc_rate"] <= r["err_req_rate"] + 1e-12


def test_bound_formula():
    b = long_run_bound(0.05, 0.2, 384, 0.0, math.log(100))
    assert abs(b - (0.05 + (math.log(100) + 0.2 * 0.95) / (0.2 * 384))) < 1e-12


# ------------------------------------------------------------------ simulator behaviour
def test_b0_is_reference(ctx):
    dem = np.full((96, 12), 2.0)
    r = simulate(prepare(make_vm(dem), ctx), B0, ctx)
    assert r["resizes"] == 0 and abs(r["cost_pct"] - 100) < 1e-12


def test_gate_blocks_downsizes_when_resize_cost_is_huge(ctx):
    dem = np.full((384, 12), 0.5)
    pol = PolicyConfig("p", source="ml", schedule="periodic", tracking=False, log_margin=0.0, gate=True)
    big = ctx.__class__(**{**ctx.__dict__, "lam": 1e6})
    r_block = simulate(prepare(make_vm(dem), big), pol, big)
    r_free = simulate(prepare(make_vm(dem), ctx), pol.with_(gate=False), ctx)
    assert r_block["downs"] == 0
    assert r_free["downs"] >= 1 and r_free["cost_pct"] < 100


def test_placebo_hours_spacing():
    ph = placebo_hours(5, 384, 96, 3)
    assert len(ph) == 5 and all(h % 96 != 0 and 0 < h < 384 for h in ph)
    days = [h // 24 for h in ph]
    assert len(set(days)) >= 4


# ------------------------------------------------------------------ oracle optimality (brute force)
def test_oracle_dp_matches_brute_force():
    rng = np.random.default_rng(5)
    for _ in range(20):
        H, S = 5, 3
        exc = rng.integers(0, 4, size=(H, S))
        exc[:, -1] = 0
        exc = np.sort(exc, axis=1)[:, ::-1]           # larger (pricier) sizes exceed less
        valid = np.full(H, 12)
        price = np.array([1.0, 2.0, 4.0])
        start, alpha, lam = int(rng.integers(S)), 0.1, 1.5
        B = math.floor(alpha * valid.sum())
        best = np.inf
        for seq in itertools.product(range(S), repeat=H):
            if sum(exc[h, s] for h, s in enumerate(seq)) > B:
                continue
            c, prev = 0.0, start
            for s in seq:
                if s != prev:
                    c += lam * price[prev]
                c += price[s]
                prev = s
            best = min(best, c)
        got = oracle_dp(exc, valid, price, start, alpha, lam)["o2_cost"]
        assert abs(got - best) < 1e-9


# ------------------------------------------------------------------ DIP
def test_dip_level_shift_only_after_onset_and_capped():
    u = np.full(2000, 0.4, np.float32)
    spec = {"type": "level", "severity": 1.0, "onset_t": 1000, "inj_seed": 1}
    x = apply_injection(u, spec, 288, cap_frac=0.7, ref_slice=slice(0, 288))
    assert np.all(x[:1000] == u[:1000]) and np.allclose(x[1000:], 0.7)


def test_dip_manifest_reproducible_and_balanced():
    specs = [{"type": "level", "severity": 0.5}, {"type": "burst", "severity": 0.0}, {"type": "trend", "severity": 1.0}]
    a = make_manifest([f"v{i}" for i in range(30)], specs, 4032, (5, 12), 288, 12, 2026)
    b = make_manifest([f"v{i}" for i in range(30)], specs, 4032, (5, 12), 288, 12, 2026)
    pd.testing.assert_frame_equal(a, b)
    assert a["type"].value_counts().tolist() == [10, 10, 10]
    assert a["onset_hour"].between(120, 288).all()


# ------------------------------------------------------------------ data utilities
def test_ffill_short_gaps():
    a = np.array([[1, np.nan, np.nan, 2, np.nan, np.nan, np.nan, np.nan, 3]], np.float32)
    out = ffill_short_gaps(a, 3)
    assert out[0, 1] == 1 and out[0, 2] == 1 and np.isnan(out[0, 4:8]).all()


def test_splits_have_no_group_overlap(cat):
    rng = np.random.default_rng(0)
    n = 400
    el = pd.DataFrame({"vm_id": [f"v{i}" for i in range(n)], "group": [f"g{rng.integers(60)}" for _ in range(n)],
                       "start_idx": rng.integers(0, cat.S, n), "eligible": True})
    sp = assign_splits(el, {"train": 0.5, "val": 0.1, "test": 0.4}, 1, cat)
    gs = {s: set(sp.loc[sp.split == s, "group"]) for s in ("train", "val", "test")}
    assert not (gs["train"] & gs["test"]) and not (gs["train"] & gs["val"]) and not (gs["val"] & gs["test"])


# ------------------------------------------------------------------ statistics
def test_stats_helpers():
    p, lo, hi = wilson_ci(10, 100)
    assert abs(p - 0.1) < 1e-12 and 0.05 < lo < 0.06 and 0.17 < hi < 0.18
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    mc = mcnemar_exact(np.array([1, 1, 0, 0, 1], bool), np.array([0, 0, 0, 1, 1], bool))
    assert mc["n10"] == 2 and mc["n01"] == 1
    assert cliffs_delta([3, 4], [1, 2]) == 1.0 and cliffs_delta([1, 2], [3, 4]) == -1.0
    a = np.arange(20.0)
    r = cluster_bootstrap_mean_diff(a, a - 1, np.repeat(np.arange(5), 4), n_boot=200)
    assert r["estimate"] == pytest.approx(1.0) and r["ci_low"] == pytest.approx(1.0)


def test_fixed_memory_makes_small_sizes_infeasible_for_oracle(ctx):
    """CPU-only traces: sizes whose memory is below the VM's allocation must never be chosen (oracle included)."""
    rng = np.random.default_rng(3)
    dem = rng.uniform(0.05, 0.2, size=(96, 12))                 # tiny CPU demand: S1 would suffice on CPU alone
    vm = make_vm(dem, alloc_cpu=8.0, start=3)
    vm.alloc["mem"] = 30.0                                      # needs >= 32 GB -> S8 (index 3) or larger
    prep = prepare(vm, ctx)
    assert (prep.exc_cnt[:, :3] > prep.valid_cnt.sum()).all()     # S1, S2, S4 forbidden in every hour
    o = oracle_dp(prep.exc_cnt, prep.valid_cnt, ctx.cat.price, vm.start, ctx.alpha, ctx.lam)
    assert o["o2_feasible"] and o["o2_cost"] >= ctx.cat.price[3] * 96 - 1e-9
    m = simulate(prep, PolicyConfig(name="b1", source="p95_7d", schedule="periodic", tracking=False,
                                        log_margin=0.0, ell_init=0.0, gamma=0.05, gate=False), ctx)
    assert m["exc_rate"] == 0.0                                   # policy keeps a feasible size: no exceedance


def test_weekly_optimal_respects_fixed_requirement(cat):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("rq1", Path(__file__).resolve().parents[1] / "scripts" / "06_drift_rq1.py")
    rq1 = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    spec.loader.exec_module(rq1)
    dem = {"cpu": np.full((2, 100), 0.3)}
    valid = np.ones((2, 100), bool)
    free = rq1.weekly_optimal(dem, valid, cat, {"cpu": 0.85}, 0.05)
    tied = rq1.weekly_optimal(dem, valid, cat, {"cpu": 0.85}, 0.05, {"mem": np.array([4.0, 30.0])})
    assert free.tolist() == [0, 0] and tied.tolist() == [0, 3]
