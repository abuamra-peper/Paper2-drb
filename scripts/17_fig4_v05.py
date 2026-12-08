"""Fig. 4 for manuscript v0.5 (exploratory; replaces the v0.3 Fig. 4 drawn by scripts/12_figures.py).

Constant-margin cost-BVR frontier (tracking off, DRB's own periodic+drift schedule, gate on) versus
DRB, percentile + tracking and the percentile rule (B1), on V2 and V1, natural and injected arms.
Added for v0.5:
  * the matched-risk gap: a dashed segment from DRB to the interpolated frontier at DRB's BVR,
    with the cluster-bootstrap 95% CI of the cost difference (revision analysis A1/A4, Table 11);
  * the two validation-selected constant margins (+0.26 risk-matched, +0.06 cost-matched;
    revision analysis A2, Table 12) evaluated on the test group.

Every plotted number comes from files written by scripts that actually ran:
  reports/revision_v05.json (scripts/16_revision_analyses.py analyse),
  results/<ds>/{primary, x_pctrk | r_pctrk}/runs_{arm}.parquet.
scripts/12_figures.py is not modified; its style constants and helpers are imported read-only.

Outputs: figures/fig4_margin_frontier_v05.{pdf,png} (600 dpi), figures/fig_data_fig4_margin_frontier_v05.csv
Usage  : python scripts/17_fig4_v05.py [--root .]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fig12", HERE / "12_figures.py")
f12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f12)  # sets matplotlib backend and rcParams (no side effects on files)
plt = f12.plt

DRB = f12.DRB
PCT = "PCT[periodic+drift|trk=on|gate=on]"
B1 = "B1_percentile"
SETS = [("azure_dz", "V2", "x_sweep", "x_pctrk"), ("azure_v1_dz", "V1", "r_grid_pd", "r_pctrk")]


def mns(t: str) -> str:
    """Typographic minus for printed numbers."""
    return t.replace("-", "\u2212")


def means(p: Path) -> pd.DataFrame:
    d = pd.read_parquet(p)
    return d.groupby("policy").agg(cost=("cost_pct", "mean"), bvr=("bv", "mean"))


def collect(root: Path) -> pd.DataFrame:
    rep = json.loads((root / "reports/revision_v05.json").read_text())
    rows = []
    for ds, lab, tag, pctag in SETS:
        for arm in ("natural", "injected"):
            a = [r for r in rep["A1_A3_A4"] if r["ds"] == ds and r["tag"] == tag and r["arm"] == arm
                 and r["schedule"] == "periodic+drift"]
            assert len(a) == 1, (ds, tag, arm, len(a))
            a = a[0]
            for pol, v in a["levels"].items():
                if pol.startswith("FIX["):
                    kind, m = "frontier", float(pol.split("[")[1].split("]")[0])
                else:
                    kind, m = "DRB", float("nan")
                rows.append(dict(trace=lab, arm=arm, kind=kind, policy=pol, margin=m, cost_pct=v["cost"], bvr=v["bvr"]))
            rows.append(dict(trace=lab, arm=arm, kind="matched_risk", policy="frontier at DRB BVR", margin=float("nan"),
                             cost_pct=a["frontier_cost_at_bvr"], bvr=a["levels"][DRB]["bvr"],
                             d_cost_pp=a["point_dCost_at_risk_pp"], d_cost_lo=a["dCost_at_risk_pp_ci95"][0],
                             d_cost_hi=a["dCost_at_risk_pp_ci95"][1]))
            for t in rep["A2"]["test"]:
                if t["ds"] == ds and t["arm"] == arm:
                    rows.append(dict(trace=lab, arm=arm, kind="A2_" + t["which"], policy=f"FIX[{t['margin']:+.2f}] (val.-selected)",
                                     margin=t["margin"], cost_pct=t["comp_cost"], bvr=t["comp_bvr"]))
            pr = means(root / "results" / ds / "primary" / f"runs_{arm}.parquet")
            pc = means(root / "results" / ds / pctag / f"runs_{arm}.parquet")
            for kind, src, pol in (("B1", pr, B1), ("PCT_trk", pc, PCT)):
                rows.append(dict(trace=lab, arm=arm, kind=kind, policy=pol, margin=float("nan"),
                                 cost_pct=float(src.loc[pol, "cost"]), bvr=float(src.loc[pol, "bvr"])))
            # consistency: DRB level in the JSON equals the primary run
            assert abs(pr.loc[DRB, "cost"] - a["levels"][DRB]["cost"]) < 1e-6
            assert abs(pr.loc[DRB, "bvr"] - a["levels"][DRB]["bvr"]) < 1e-12
    return pd.DataFrame(rows)


def draw(df: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(f12.FULL_W, 5.4))
    panel = iter("abcd")
    for i, (_, lab, _, _) in enumerate(SETS):
        for j, arm in enumerate(("natural", "injected")):
            ax = axes[i, j]
            d = df[(df.trace == lab) & (df.arm == arm)]
            fx = d[d.kind == "frontier"].sort_values("margin")
            ax.plot(fx.cost_pct, 100 * fx.bvr, color=f12.C_FIXED, linewidth=1.4, marker="^", markersize=4.5,
                    zorder=2, label="Constant margin, tracking off (test grid)")
            for _, r in fx.iterrows():
                if round(r.margin, 4) in (-0.3, 0.0, 0.5):
                    lab1 = mns(f"{r.margin:+.1f}") if r.margin else "ℓ = 0"
                    off, ha = ((-5, -9), "right") if not r.margin else ((4, 3), "left")
                    ax.annotate(lab1, (r.cost_pct, 100 * r.bvr), xytext=off, textcoords="offset points",
                                fontsize=5.8, color=f12.C_REF, ha=ha)
            for kind, mk, lab2 in (("A2_risk-matched", "D", "+0.26"), ("A2_cost-matched", "D", "+0.06")):
                r = d[d.kind == kind].iloc[0]
                ax.scatter(r.cost_pct, 100 * r.bvr, s=26, marker=mk, facecolor="white", edgecolor=f12.C_FIXED,
                           linewidth=1.1, zorder=4,
                           label="Validation-selected constant margin" if kind.endswith("risk-matched") else None)
                ax.annotate(lab2, (r.cost_pct, 100 * r.bvr), xytext=(5, 4), textcoords="offset points",
                            fontsize=5.8, color=f12.C_REF)
            drb = d[d.kind == "DRB"].iloc[0]
            mr = d[d.kind == "matched_risk"].iloc[0]
            ax.plot([drb.cost_pct, mr.cost_pct], [100 * drb.bvr] * 2, color=f12.C_REF, linewidth=0.9,
                    linestyle=(0, (3, 2)), zorder=1)
            for kind, lab3, c, m, sz in (("PCT_trk", "Percentile + tracking", f12.C_TRACK, "s", 28),
                                         ("B1", "Percentile rule (B1)", f12.C_RULE, "s", 28),
                                         ("DRB", "DRB", f12.C_TRACK, "o", 46)):
                r = d[d.kind == kind].iloc[0]
                ax.scatter(r.cost_pct, 100 * r.bvr, s=sz, color=c, marker=m, edgecolor="white", linewidth=0.8,
                           zorder=5, label=lab3)
            ax.annotate("DRB", (drb.cost_pct, 100 * drb.bvr), xytext=(-5, -9), textcoords="offset points",
                        fontsize=6.3, ha="right", fontweight="bold")
            ax.text(0.97, 0.95,
                    "Matched-risk ΔCost: " + mns(f"{mr.d_cost_pp:+.2f} pp\n95% CI [{mr.d_cost_lo:+.2f}, {mr.d_cost_hi:+.2f}]"),
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=f12.TEXT)
            ax.set_title(f"({next(panel)}) {lab}, {arm} arm", loc="left")
            ax.set_xlabel("Total cost (% of as-provisioned)")
            ax.set_ylabel("Budget-violation rate (% of VMs)")
            ax.set_ylim(bottom=0)
            f12.style_axes(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    f12.save(fig, out, "fig4_margin_frontier_v05")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = collect(root)
    df.to_csv(out / "fig_data_fig4_margin_frontier_v05.csv", index=False)
    draw(df, out)
    print(f"Fig. 4 (v0.5) written to {out.resolve()}")


if __name__ == "__main__":
    main()
