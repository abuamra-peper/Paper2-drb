"""Week 2 - RQ1 drift characterisation and Gate A (uses demand and oracle sizes only; no policy outcomes).

    python scripts/06_drift_rq1.py sap [--prices ...]

Decision-relevant drift: the weekly hindsight-optimal size (cheapest catalogue size whose weekly
capacity-exceedance rate is <= alpha) differs between two weeks.
  RQ1  : all eligible VMs, first vs last full week of the trace.
  Gate A: test-group VMs, first vs last full week of the evaluation window (pre-specified in
         Paper2/06_Q1_Strategy_and_Gates.md: >= 10% pass; 5-10% partial; < 5% reframe).
Also reported: KS test on hourly P95 (week 1 vs last week; descriptive, autocorrelation ignored),
ADWIN detections on hourly P95 level, and owner resize events where the dataset records them.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats as sps

from drb.catalogue import load_catalogue
from drb.config import REPORTS, RunManifest, dataset_cfg
from drb.drift import hourly_p95, level_detections
from drb.panel import load_panel
from drb.pipeline import derived_dir, layout, panel_dir, rows_for
from drb.stats import holm, wilson_ci


def weekly_optimal(dem: dict, valid: np.ndarray, cat, theta: dict, alpha: float,
                   fixed: dict | None = None) -> np.ndarray:
    """dem[r]: [n, W] absolute demand; fixed[r]: [n] requirement of an unmodelled resource (e.g. memory on
    CPU-only traces) that every size must cover (same rule as the simulator; added 29 Nov 2026).
    Returns the optimal size index per VM (-1 if infeasible)."""
    n = valid.shape[0]
    exc = np.zeros((n, cat.S), dtype=np.int64)
    for s in range(cat.S):
        e = np.zeros(valid.shape, bool)
        for r, d in dem.items():
            e |= np.nan_to_num(d, nan=-np.inf) > theta[r] * cat.cap(r)[s]
        exc[:, s] = (e & valid).sum(axis=1)
    budget = np.floor(alpha * valid.sum(axis=1) + 1e-9)[:, None]
    ok = exc <= budget
    for r, req in (fixed or {}).items():
        ok &= cat.cap(r)[None, :] >= np.asarray(req, float)[:, None] - 1e-9
    idx = np.argmax(ok, axis=1)
    idx[~ok.any(axis=1)] = -1
    return idx


def analyse(panel, rows, weeks, dcfg, cat, chunk=1000):
    res = dcfg["resources"]
    spd = 24 * 3600 // dcfg["step_seconds"]
    out = {"a": [], "b": [], "ks_p": []}
    for c0 in range(0, len(rows), chunk):
        rr = rows[c0:c0 + chunk]
        alloc = {r: panel.alloc(r)[rr][:, None] for r in res}
        fixed = {r: panel.alloc(r)[rr] for r in ("cpu", "mem") if r not in res}
        sizes = []
        for (d0, d1) in weeks:
            sl = slice(d0 * spd, d1 * spd)
            dem = {r: np.asarray(panel.arrays[r][rr, sl], float) * alloc[r] for r in res}
            valid = np.ones_like(dem[res[0]], bool)
            for r in res:
                valid &= np.isfinite(dem[r])
            sizes.append(weekly_optimal(dem, valid, cat, dcfg["theta"], dcfg["alpha"], fixed))
        # floor = cheapest size that covers the fixed requirement alone (lowest size the VM could ever use)
        fl = np.ones((len(rr), cat.S), bool)
        for r, req in fixed.items():
            fl &= cat.cap(r)[None, :] >= np.asarray(req, float)[:, None] - 1e-9
        out.setdefault("floor", []).append(np.argmax(fl, axis=1))
        out["a"].append(sizes[0])
        out["b"].append(sizes[1])
        # KS on hourly P95 of CPU utilisation
        u = np.asarray(panel.arrays["cpu"][rr], float)
        sph = spd // 24

        def week_hourly_p95(d0, d1):
            x = u[:, d0 * spd:d1 * spd]
            x = x[:, : (x.shape[1] // sph) * sph].reshape(len(rr), -1, sph)
            with np.errstate(all="ignore"):
                return np.nanpercentile(x, 95, axis=2)
        A = week_hourly_p95(*weeks[0])
        B = week_hourly_p95(*weeks[1])
        for i in range(len(rr)):
            a, b = A[i][np.isfinite(A[i])], B[i][np.isfinite(B[i])]
            out["ks_p"].append(sps.ks_2samp(a, b).pvalue if len(a) > 10 and len(b) > 10 else np.nan)
    a = np.concatenate(out["a"])
    b = np.concatenate(out["b"])
    ok = (a >= 0) & (b >= 0)
    changed = ok & (a != b)
    k, n = int(changed.sum()), int(ok.sum())
    p, lo, hi = wilson_ci(k, n)
    ks = np.array(out["ks_p"])
    ksf = ks[np.isfinite(ks)]
    ks_adj = np.array(holm(ksf.tolist())) if len(ksf) else np.array([])
    floor = np.concatenate(out["floor"])
    at_floor_both = int((ok & (a == floor) & (b == floor)).sum())
    up = int((ok & (cat.price[np.maximum(b, 0)] > cat.price[np.maximum(a, 0)])).sum())
    down = int((ok & (cat.price[np.maximum(b, 0)] < cat.price[np.maximum(a, 0)])).sum())
    return {"n": n, "changed": k, "share": p, "ci_low": lo, "ci_high": hi, "up": up, "down": down,
            "infeasible": int((~ok).sum()), "at_floor_both_weeks": at_floor_both, "ks_share_q05": float((ks_adj < 0.05).mean()) if len(ks_adj) else float("nan"),
            "ks_n": int(len(ksf))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--prices", default=None)
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    man = RunManifest("06_drift_rq1", vars(args))
    cat = load_catalogue(args.prices)
    panel = load_panel(panel_dir(args.dataset))
    L = layout(panel.T, dcfg)
    nd = L["n_days"]
    el = pd.read_parquet(derived_dir(args.dataset) / "eligibility.parquet")
    elig_rows = rows_for(panel, el.loc[el.eligible, "vm_id"])
    sp = pd.read_csv(derived_dir(args.dataset) / "splits.csv")
    test_rows = rows_for(panel, sp.loc[sp.split == "test", "vm_id"])

    rq1 = analyse(panel, elig_rows, [(0, 7), (nd - 7, nd)], dcfg, cat)
    gate = analyse(panel, test_rows, [(L["history_days"], L["history_days"] + 7), (nd - 7, nd)], dcfg, cat)

    # ADWIN on hourly P95 level (any resource), reference = week 1, detections after the first week
    det_share = {}
    for dlt in dcfg["budget"]["adwin_delta_grid"]:
        acc = None
        for r in dcfg["resources"]:
            parts = []
            for c0 in range(0, len(elig_rows), 5000):          # chunked to bound memory
                lv = hourly_p95(np.asarray(panel.arrays[r][elig_rows[c0:c0 + 5000]]), L["sph"])
                parts.append(level_detections(lv, 7 * 24, (0, 7 * 24), dlt, dcfg["adwin"]["grace_hourly"]))
            d = np.vstack(parts)
            acc = d if acc is None else acc | d
        det_share[str(dlt)] = float(acc.any(axis=1).mean())
    owner = float(panel.meta["owner_resized"].astype(bool).mean())

    share = gate["share"]
    verdict = "PASS (>= 10%)" if share >= 0.10 else ("PARTIAL (5-10%): injected arm carries H2" if share >= 0.05
                                                     else "REFRAME (< 5%): author decision required")
    res = {"dataset": args.dataset, "rq1_all_eligible": rq1, "gate_a_test": gate, "gate_a_verdict": verdict,
           "adwin_daily_p99_share_with_detection": det_share, "owner_resized_share_all_vms": owner}
    out_json = REPORTS / f"rq1_{args.dataset}.json"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = [f"# RQ1 drift characterisation and Gate A: {args.dataset}\n\n",
          "Capacity exceedance only (not SLA). Optimal size = cheapest catalogue size with weekly exceedance <= alpha.\n\n",
          "| scope | VMs | size changed | share | 95% Wilson CI | up / down | infeasible |\n|---|---:|---:|---:|---|---|---:|\n"]
    for name, r in (("RQ1: all eligible, first vs last trace week", rq1), ("Gate A: test group, first vs last eval week", gate)):
        md.append(f"| {name} | {r['n']:,} | {r['changed']:,} | {r['share']:.1%} | [{r['ci_low']:.1%}, {r['ci_high']:.1%}] | "
                  f"{r['up']:,} / {r['down']:,} | {r['infeasible']:,} |\n")
    md.append(f"\n**Gate A verdict: {verdict}**\n\n")
    md.append(f"- Descriptive (not part of the gate rule): VMs whose optimal size is the smallest size able to hold "
              f"their fixed requirement in both weeks: RQ1 {rq1['at_floor_both_weeks']:,} of {rq1['n']:,}; "
              f"Gate A {gate['at_floor_both_weeks']:,} of {gate['n']:,}\n")
    md.append(f"- KS (hourly P95, week 1 vs last week; descriptive): share with Holm q < 0.05 = {rq1['ks_share_q05']:.1%} of {rq1['ks_n']:,} VMs\n")
    md.append(f"- ADWIN on hourly P95 level: share of eligible VMs with >= 1 detection: {det_share}\n")
    md.append(f"- Owner resize flag (all VMs in panel): {owner:.2%}\n")
    out_md = REPORTS / f"rq1_{args.dataset}.md"
    out_md.write_text("".join(md), encoding="utf-8")
    man.output("rq1", out_md)
    print("".join(md))
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
