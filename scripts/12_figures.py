"""Publication figures for Paper 2 (regenerated from released result files only).

Fig. 1  Cost and budget-violation rate (BVR) of the nine named policies, V2 test group, natural and
        injected arms, with the DP-oracle cost (O2) as a reference line (all 19 policies in the CSV).
Fig. 2  DRB decision traces, V2 natural arm: (a) resizes per VM, (b) final log-margin per VM.
Fig. 3  H1 (DRB minus tracking-off BVR, risk difference with 95% cluster-bootstrap CI)
        across the primary run, nine pre-listed sensitivity runs and the V1 replication.

Inputs : results/<ds>/<tag>/runs_{natural,injected}.parquet, reports[/sandbox]/analysis_<ds>_<tag>.json
Outputs: figures/fig{1,2,3}_*.pdf and .png (600 dpi), figures/fig_data_*.csv (the plotted numbers)

Usage  : python scripts/12_figures.py [--root .]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour roles (validated: CVD-safe for all pairs; contrast relief provided by marker shapes
# and direct labels, and every plotted number is also written to a CSV / manuscript table).
C_TRACK = "#257de0"   # budget tracking on
C_FIXED = "#f47230"   # tracking off (calibrated fixed margin)
C_RULE = "#00b894"    # simple rules (percentile, persistence)
C_REF = "#666666"     # reference lines / neutral
C_GRID = "#e6e6e6"
TEXT = "#191919"

COL_W = 3.35   # Springer [iicol] single column, inches (~85 mm)
FULL_W = 6.93  # full width (~176 mm)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "axes.edgecolor": "#999999",
    "axes.linewidth": 0.6,
    "axes.labelcolor": TEXT,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "text.color": TEXT,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

DRB = "F[periodic+drift|trk=on|gate=on]"
NAMED = {
    DRB: "DRB",
    "B1_percentile": "Percentile (B1)",
    "B2_persistence": "Persistence (B2)",
    "F[periodic|trk=off|gate=off]": "Fixed margin (B3)",
    "F[periodic+drift|trk=off|gate=on]": "Tracking off (H1)",
    "F[daily|trk=on|gate=off]": "Always adapt (B4)",
    "F[periodic+placebo|trk=on|gate=on]": "Placebo (B5)",
    "F[daily|trk=on|gate=on]": "Daily review",
    "F[periodic|trk=on|gate=on]": "Periodic only",
}


def style_axes(ax):
    ax.grid(True, color=C_GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, out: Path, stem: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def policy_means(rd: Path) -> pd.DataFrame:
    rows = []
    for arm in ("natural", "injected"):
        d = pd.read_parquet(rd / f"runs_{arm}.parquet")
        g = d.groupby("policy").agg(cost_pct=("cost_pct", "mean"), bvr=("bv", "mean"),
                                    resizes=("resizes_per_vm_month", "mean")).reset_index()
        g["arm"] = arm
        o2 = d.drop_duplicates("vm_id")
        g["o2_cost_pct"] = float((100 * o2["o2_cost"] / o2["cost_b0"]).mean())
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


ORDER = ["Fixed margin (B3)", "Tracking off (H1)", "Percentile (B1)", "Persistence (B2)", "Periodic only",
         "Placebo (B5)", "DRB", "Daily review", "Always adapt (B4)"]


def fig1(root: Path, out: Path):
    """Dot plot: one row per named policy; cost and BVR side by side; natural vs injected arm."""
    pm = policy_means(root / "results/azure_dz/primary")
    pm.to_csv(out / "fig_data_fig1_policy_means.csv", index=False)
    pm["label"] = pm.policy.map(NAMED)
    d = pm.dropna(subset=["label"])
    y = {lab: i for i, lab in enumerate(ORDER[::-1])}
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.9), sharey=True,
                               gridspec_kw={"width_ratios": [1, 1], "wspace": 0.08})
    arms = (("natural", C_TRACK, "o", 0.14, "Natural arm"), ("injected", C_FIXED, "D", -0.14, "Injected-drift arm"))
    for ax in (a, b):
        ax.axhspan(y["DRB"] - 0.45, y["DRB"] + 0.45, color="#eef4fc", zorder=0)
    for arm, c, m, dy, lab in arms:
        s = d[d.arm == arm]
        yy = [y[l] + dy for l in s.label]
        a.scatter(s.cost_pct, yy, color=c, marker=m, s=18, edgecolor="white", linewidth=0.5, zorder=3, label=lab)
        b.scatter(100 * s.bvr, yy, color=c, marker=m, s=18, edgecolor="white", linewidth=0.5, zorder=3)
        o2 = s.o2_cost_pct.iloc[0]
        a.axvline(o2, color=c, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
        a.annotate(f"O2 {o2:.1f}%", (o2, len(ORDER) - 0.35), xytext=(2, 0), textcoords="offset points",
                   fontsize=5.8, color=TEXT, va="center", ha="left")
    a.set_yticks(list(y.values()))
    a.set_yticklabels(list(y.keys()))
    for t in a.get_yticklabels():
        if t.get_text() == "DRB":
            t.set_fontweight("bold")
    a.set_ylim(-0.6, len(ORDER) - 0.1)
    a.set_xlabel("Total cost (% of as-provisioned)\ndashed: DP-oracle lower bound O2 per arm")
    b.set_xlabel("Budget-violation rate (% of VMs)")
    a.set_title("(a) Cost", loc="left")
    b.set_title("(b) Risk", loc="left")
    b.set_xlim(left=0)
    for ax in (a, b):
        style_axes(ax)
        ax.grid(axis="y", visible=False)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.04))
    fig.tight_layout()
    save(fig, out, "fig1_cost_vs_bvr")


def fig2(root: Path, out: Path):
    d = pd.read_parquet(root / "results/azure_dz/primary/runs_natural.parquet")
    x = d[d.policy == DRB]
    cnt = x.resizes.clip(upper=5).value_counts().reindex(range(6), fill_value=0)
    pd.DataFrame({"resizes": ["0", "1", "2", "3", "4", "5+"], "vms": cnt.values}).to_csv(
        out / "fig_data_fig2a_resizes.csv", index=False)
    x[["vm_id", "ell_final"]].to_csv(out / "fig_data_fig2b_final_margin.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    labels = ["0", "1", "2", "3", "4", "5+"]
    a.bar(labels, cnt.values, color=C_TRACK, width=0.62, edgecolor="white", linewidth=1.0, zorder=3)
    for i, v in enumerate(cnt.values):
        a.annotate(f"{v:,}", (i, v), xytext=(0, 2), textcoords="offset points", ha="center",
                   va="bottom", fontsize=6.3, color=TEXT)
    a.set_title(f"(a) Resizes per VM under DRB (n = {len(x):,})", loc="left")
    a.set_xlabel("Resizes in the 16-day evaluation window")
    a.set_ylabel("VMs")
    style_axes(a)
    a.grid(axis="x", visible=False)
    ell = x.ell_final.values
    bins = np.linspace(min(-0.15, ell.min()), max(0.9, ell.max()), 50)
    b.hist(ell, bins=bins, color=C_TRACK, edgecolor="white", linewidth=0.4, zorder=3)
    b.set_yscale("log")
    b.axvline(0, color=C_REF, linestyle=(0, (3, 2)), linewidth=0.9)
    b.annotate("initial margin $\\ell_1=0$", (0, b.get_ylim()[1]), xytext=(3, -6),
               textcoords="offset points", fontsize=6.2, color=C_REF, va="top")
    q1, med, q3 = np.percentile(ell, [25, 50, 75])
    b.set_title(f"(b) Final log-margin per VM (median {med:.3f}, IQR {q1:.3f} to {q3:.3f})", loc="left")
    b.set_xlabel("Final log-margin $\\ell$")
    b.set_ylabel("VMs (log scale)")
    style_axes(b)
    fig.tight_layout()
    save(fig, out, "fig2_drb_resizes_margins")


def _load_report(root: Path, ds: str, tag: str):
    for sub in ("reports", "reports/sandbox"):
        p = root / sub / f"analysis_{ds}_{tag}.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def fig3(root: Path, out: Path):
    runs = [("azure_dz", "primary", "V2 primary (confirmatory)"),
            ("azure_dz", "lam0", "λ = 0 h"), ("azure_dz", "lam05", "λ = 0.5 h"), ("azure_dz", "lam8", "λ = 8 h"),
            ("azure_dz", "linprice", "Linear price model"),
            ("azure_dz", "theta80", "θ = 0.80"), ("azure_dz", "theta90", "θ = 0.90"), ("azure_dz", "theta100", "θ = 1.00"),
            ("azure_dz", "alpha01", "α = 0.01"), ("azure_dz", "cpumax", "5-min maximum signal"),
            ("azure_v1_dz", "primary", "V1 replication")]
    rows = []
    for ds, tag, lab in runs:
        R = _load_report(root, ds, tag)
        if R is None:
            print(f"  [fig3] missing report for {ds}/{tag} - skipped")
            continue
        for h in R["H1"]:
            rd = h["rd"]
            rows.append(dict(label=lab, arm=h["arm"], est=100 * rd["estimate"], lo=100 * rd["ci_low"],
                             hi=100 * rd["ci_high"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "fig_data_fig3_h1_forest.csv", index=False)
    labels = [lab for _, _, lab in runs if lab in set(df.label)]
    fig, ax = plt.subplots(figsize=(COL_W, 3.3))
    y = np.arange(len(labels))[::-1]
    for arm, c, m, dy in (("natural", C_TRACK, "o", 0.16), ("injected", C_FIXED, "D", -0.16)):
        s = df[df.arm == arm].set_index("label").reindex(labels)
        ax.errorbar(s.est, y + dy, xerr=[s.est - s.lo, s.hi - s.est], fmt=m, color=c, markersize=3.8,
                    elinewidth=1.0, capsize=0, markeredgecolor="white", markeredgewidth=0.5,
                    label=f"{arm.capitalize()} arm", zorder=3)
    ax.axvline(0, color="#999999", linewidth=0.7)
    ax.axvline(-2, color=C_REF, linestyle=(0, (3, 2)), linewidth=0.8)
    ax.annotate("registered threshold −2 pp", (-2, -0.55), xytext=(-3, 0), textcoords="offset points",
                fontsize=5.6, color=C_REF, va="center", ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("BVR difference, DRB − tracking off (pp)\nwith 95% cluster-bootstrap CI")
    ax.set_ylim(-0.7, len(labels) - 0.1)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=1.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, handletextpad=0.3)
    fig.tight_layout()
    save(fig, out, "fig3_h1_forest")


def fig4(root: Path, out: Path):
    """Exploratory: constant-margin cost-BVR frontier vs DRB, percentile+tracking and the percentile rule."""
    rows = []
    for arm in ("natural", "injected"):
        sw = root / "results/azure_dz/x_sweep" / f"runs_{arm}.parquet"
        pc = root / "results/azure_dz/x_pctrk" / f"runs_{arm}.parquet"
        pr = root / "results/azure_dz/primary" / f"runs_{arm}.parquet"
        if not (sw.exists() and pc.exists() and pr.exists()):
            print("  [fig4] exploratory runs missing - skipped")
            return
        for f in (sw, pc, pr):
            g = pd.read_parquet(f).groupby("policy").agg(c=("cost_pct", "mean"), b=("bv", "mean")).reset_index()
            g["arm"] = arm
            rows.append(g)
    df = pd.concat(rows).drop_duplicates(["arm", "policy"])
    df.to_csv(out / "fig_data_fig4_margin_frontier.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.8))
    for ax, arm, title in zip(axes, ("natural", "injected"), ("(a) Natural arm", "(b) Injected-drift arm")):
        d = df[df.arm == arm].set_index("policy")
        fx = d[d.index.str.startswith("FIX")].copy()
        fx["m"] = [float(s.split("[")[1].split("]")[0]) for s in fx.index]
        fx = fx.sort_values("m")
        ax.plot(fx.c, 100 * fx.b, color=C_FIXED, linewidth=1.4, marker="^", markersize=4.5, zorder=2,
                label="Constant margin (tracking off)")
        mlab = {0.0: ("ℓ = 0", (-5, -8), "right"), 0.2: ("+0.2", (3, 5), "left"), 0.5: ("+0.5", (0, 6), "center")}
        for _, r in fx.iterrows():
            if abs(r.m + 0.2119) < 1e-3:
                ax.annotate("ℓ = −0.21 (registered H1 comparator)", (r.c, 100 * r.b), xytext=(6, 0),
                            textcoords="offset points", fontsize=5.8, color=C_REF, va="center")
            elif round(r.m, 4) in mlab:
                lab, off, ha = mlab[round(r.m, 4)]
                ax.annotate(lab, (r.c, 100 * r.b), xytext=off, textcoords="offset points", fontsize=5.8,
                            color=C_REF, ha=ha)
        pts = [(DRB, "DRB", C_TRACK, "o", 46), ("PCT[periodic+drift|trk=on|gate=on]", "Percentile + tracking", C_TRACK, "s", 30),
               ("B1_percentile", "Percentile rule (B1)", C_RULE, "s", 30)]
        offs = {"DRB": (-6, -10), "Percentile + tracking": (6, -9), "Percentile rule (B1)": (6, 6)}
        for pol, lab, c, m, sz in pts:
            r = d.loc[pol]
            ax.scatter(r.c, 100 * r.b, s=sz, color=c, marker=m, edgecolor="white", linewidth=0.8, zorder=3)
            ax.annotate(lab, (r.c, 100 * r.b), xytext=offs[lab], textcoords="offset points", fontsize=6.3,
                        ha="right" if offs[lab][0] < 0 else "left", fontweight="bold" if lab == "DRB" else "normal")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Total cost (% of as-provisioned)")
        ax.set_ylabel("Budget-violation rate (% of VMs)")
        ax.set_ylim(bottom=0)
        style_axes(ax)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=False)
    fig.tight_layout()
    save(fig, out, "fig4_margin_frontier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig1(root, out)
    fig2(root, out)
    fig3(root, out)
    fig4(root, out)
    print(f"figures written to {out.resolve()}")


if __name__ == "__main__":
    main()
