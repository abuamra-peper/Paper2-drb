"""Fig. 4, larger lettering for the Springer two-column PDF (author request, 10 Dec 2026).

Draws exactly the numbers in figures/fig_data_fig4_margin_frontier_v05.csv (written by
scripts/17_fig4_v05.py); nothing is recomputed. Same marks, colours and content as the v0.5 figure;
only size, font sizes and label placement change. Figure width = the template's \\textwidth (6.3 in); lettering 10-11 pt at 100% (author request, second round).
Outputs: figures/fig4_margin_frontier_v06.{pdf,png}
Usage  : python scripts/22_fig4_large.py [--root .]
"""
from __future__ import annotations
import argparse, importlib.util
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fig12", HERE / "12_figures.py")
f12 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(f12)
plt = f12.plt
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10.5})
W, H = 6.3, 7.4
ANN = 9.8


def mns(t): return t.replace("-", "−")


def draw(df, out):
    fig, axes = plt.subplots(2, 2, figsize=(W, H))
    panel = iter("abcd")
    for i, lab in enumerate(("V2", "V1")):
        for j, arm in enumerate(("natural", "injected")):
            ax = axes[i, j]
            d = df[(df.trace == lab) & (df.arm == arm)]
            fx = d[d.kind == "frontier"].sort_values("margin")
            ax.plot(fx.cost_pct, 100 * fx.bvr, color=f12.C_FIXED, linewidth=1.6, marker="^", markersize=6,
                    zorder=2, label="Constant margin, tracking off (test grid)")
            for _, r in fx.iterrows():
                if round(r.margin, 4) in (-0.3, 0.0, 0.5):
                    t = mns(f"{r.margin:+.1f}") if r.margin else "ℓ = 0"
                    off, ha = ((-7, -12), "right") if not r.margin else ((5, 4), "left")
                    if round(r.margin, 4) == 0.5: off, ha = ((0, 8), "center")
                    ax.annotate(t, (r.cost_pct, 100 * r.bvr), xytext=off, textcoords="offset points",
                                fontsize=ANN, color=f12.C_REF, ha=ha)
            for kind, t in (("A2_risk-matched", "+0.26"), ("A2_cost-matched", "+0.06")):
                r = d[d.kind == kind].iloc[0]
                ax.scatter(r.cost_pct, 100 * r.bvr, s=42, marker="D", facecolor="white", edgecolor=f12.C_FIXED,
                           linewidth=1.3, zorder=4,
                           label="Validation-selected constant margin" if kind.endswith("risk-matched") else None)
                ax.annotate(t, (r.cost_pct, 100 * r.bvr), xytext=(5, 5), textcoords="offset points",
                            fontsize=ANN, color=f12.C_REF)
            drb = d[d.kind == "DRB"].iloc[0]; mr = d[d.kind == "matched_risk"].iloc[0]
            ax.plot([drb.cost_pct, mr.cost_pct], [100 * drb.bvr] * 2, color=f12.C_REF, linewidth=1.1,
                    linestyle=(0, (3, 2)), zorder=1)
            for kind, t, c, m, sz in (("PCT_trk", "Percentile + tracking", f12.C_TRACK, "s", 46),
                                      ("B1", "Percentile rule (B1)", f12.C_RULE, "s", 46),
                                      ("DRB", "DRB", f12.C_TRACK, "o", 70)):
                r = d[d.kind == kind].iloc[0]
                ax.scatter(r.cost_pct, 100 * r.bvr, s=sz, color=c, marker=m, edgecolor="white", linewidth=0.8,
                           zorder=5, label=t)
            ax.annotate("DRB", (drb.cost_pct, 100 * drb.bvr), xytext=(-7, -13), textcoords="offset points",
                        fontsize=ANN + 0.4, ha="right", fontweight="bold")
            ax.text(0.97, 0.96, "Matched-risk\nΔCost " + mns(f"{mr.d_cost_pp:+.2f} pp\n95% CI [{mr.d_cost_lo:+.2f}, {mr.d_cost_hi:+.2f}]"),
                    transform=ax.transAxes, ha="right", va="top", fontsize=ANN, color=f12.TEXT,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
            ax.set_title(f"({next(panel)}) {lab}, {arm} arm", loc="left")
            ax.set_xlabel("Total cost (% of as-provisioned)")
            ax.set_ylabel("Budget-violation rate (% of VMs)")
            ax.set_ylim(bottom=0)
            f12.style_axes(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.005),
               columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.115, 1, 1), h_pad=1.4, w_pad=1.0)
    f12.save(fig, out, "fig4_margin_frontier_v06")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=".")
    root = Path(ap.parse_args().root)
    df = pd.read_csv(root / "figures/fig_data_fig4_margin_frontier_v05.csv")
    draw(df, root / "figures")
    print("Fig. 4 (v0.6, large lettering) written")


if __name__ == "__main__":
    main()
