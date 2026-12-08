"""Confirmatory tests (protocol v1.0: H1, H2, H4', H5), secondary tests (H3, H3b, original H4) and exploratory
summaries.

    python scripts/11_analyse.py sap [--run-tag primary]

Unit = test VM; CIs = cluster bootstrap over group keys; Holm within hypothesis families.
Writes reports/analysis_<ds>_<run-tag>.md and .json. Capacity exceedance only (not SLA).
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.config import REPORTS, RESULTS, RunManifest, dataset_cfg
from drb.pipeline import ALIASES
from drb.stats import (cliffs_delta, cluster_bootstrap_mean_diff, cluster_bootstrap_ratio, hodges_lehmann_paired, holm,
                       mcnemar_exact, wilcoxon_paired)


def paired(df: pd.DataFrame, a: str, b: str, col: str) -> pd.DataFrame:
    x = df[df.policy == a].set_index("vm_id")
    y = df[df.policy == b].set_index("vm_id")
    j = pd.DataFrame({"group": x["group"], "a": x[col]}).join(pd.DataFrame({"b": y[col]}), how="inner")
    return j.dropna()


def h3_test(runs: dict, comp: str, th: dict, nb: int, seed: int) -> dict:
    """Resizes ratio (superiority) + cost and BVR non-inferiority of DRB vs `comp`, per arm."""
    h3 = {}
    for arm, df in runs.items():
        if comp not in set(df["policy"]):
            continue
        jr = paired(df, "DRB", comp, "resizes_per_vm_month")
        jc = paired(df, "DRB", comp, "cost_pct")
        jb = paired(df, "DRB", comp, "bv")
        ratio = cluster_bootstrap_ratio(jr["a"], jr["b"], jr["group"], nb, seed)
        p_res = wilcoxon_paired(jr["a"], jr["b"])
        cost90 = cluster_bootstrap_mean_diff(jc["a"], jc["b"], jc["group"], nb, seed, conf=0.90)
        bvr90 = cluster_bootstrap_mean_diff(jb["a"], jb["b"], jb["group"], nb, seed, conf=0.90)
        p_cost_ni = wilcoxon_paired(jc["a"] - th["h3_cost_margin_pp"], jc["b"], alternative="less")
        # bootstrap one-sided p for BVR non-inferiority: share of draws with diff >= margin
        rng = np.random.default_rng(seed)
        d = (jb["a"] - jb["b"]).to_numpy()
        g = jb["group"].to_numpy()
        _, inv = np.unique(g, return_inverse=True)
        S = np.bincount(inv, weights=d)
        N = np.bincount(inv).astype(float)
        G = len(S)
        draws = []
        for _ in range(nb // 500):
            w = rng.multinomial(G, np.full(G, 1 / G), size=500)
            draws.append((w @ S) / np.maximum(w @ N, 1e-12))
        draws = np.concatenate(draws)
        p_bvr_ni = float(np.mean(draws >= th["h3_bvr_margin_pp"] / 100))
        ps = holm([p_res, p_cost_ni, p_bvr_ni])
        red = 1 - ratio["estimate"]
        sup = bool(all(x < 0.05 for x in ps) and red >= th["h3_resize_reduction"]
                   and cost90["ci_high"] <= th["h3_cost_margin_pp"] and bvr90["ci_high"] <= th["h3_bvr_margin_pp"] / 100)
        h3[arm] = {"n": len(jr), "comparator": comp, "resize_ratio": ratio, "resize_reduction": red, "p_resizes": p_res,
                   "cost_diff_pp_90ci": cost90, "bvr_diff_90ci": bvr90, "p_cost_ni": p_cost_ni, "p_bvr_ni": p_bvr_ni,
                   "p_holm": ps, "supported": sup, "role": "primary" if arm == "natural" else "secondary"}
    return h3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--run-tag", default="primary")
    args = ap.parse_args()
    dcfg = dataset_cfg(args.dataset)
    th = dcfg["thresholds"]
    nb, seed = dcfg["bootstrap"]["n"], dcfg["bootstrap"]["seed"]
    man = RunManifest("11_analyse", vars(args))
    rd = RESULTS / args.dataset / args.run_tag
    runs = {arm: pd.read_parquet(rd / f"runs_{arm}.parquet") for arm in ("natural", "injected") if (rd / f"runs_{arm}.parquet").exists()}
    if not runs:
        raise SystemExit(f"no runs_<arm>.parquet in {rd}. Run scripts/10_run_policies.py {args.dataset} --registered "
                         f"... --out-tag {args.run_tag} first (added 2026-12-02: clear error instead of a to_csv crash).")
    for arm, df in runs.items():
        inv = {v: k for k, v in ALIASES.items()}
        df["policy"] = df["policy"].map(lambda p: inv.get(p, p))
        df["bv"] = df["bv"].astype(float)
    R = {}
    md = [f"# Analysis: {args.dataset} / {args.run_tag}\n\nCapacity exceedance only; not application SLA. "
          f"VM = unit; CIs = cluster bootstrap over groups ({nb:,} resamples).\n\n"]

    # ---------------- H1: tracking vs calibrated fixed margin (both arms)
    h1 = []
    for arm, df in runs.items():
        j = paired(df, "DRB", "H1_tracking_off", "bv")
        mc = mcnemar_exact(j["a"].astype(bool), j["b"].astype(bool))
        ci = cluster_bootstrap_mean_diff(j["a"], j["b"], j["group"], nb, seed)
        h1.append({"arm": arm, "n": len(j), "bvr_drb": j["a"].mean(), "bvr_off": j["b"].mean(), **mc, "rd": ci})
    for r, padj in zip(h1, holm([r["p"] for r in h1])):
        r["p_holm"] = padj
        r["supported"] = bool(padj < 0.05 and r["rd"]["estimate"] <= -th["h1_rd_pp"] / 100)
    R["H1"] = h1

    # ---------------- H2: drift triggers vs matched-rate placebo (injected arm)
    if "injected" in runs:
        j = paired(runs["injected"], "DRB", "B5_placebo", "post_onset_exc_min")
        p = wilcoxon_paired(j["a"], j["b"])
        R["H2"] = {"n": len(j), "mean_drb": j["a"].mean(), "mean_placebo": j["b"].mean(), "p": p, "p_holm": p,
                   "hl_shift": hodges_lehmann_paired(j["a"], j["b"]),
                   "mean_diff": cluster_bootstrap_mean_diff(j["a"], j["b"], j["group"], nb, seed),
                   "cliffs_delta": cliffs_delta(j["a"], j["b"])}
        R["H2"]["supported"] = bool(p < 0.05 and R["H2"]["hl_shift"] < 0)

    # ---------------- H3a: gate + periodic/drift reviews vs always-adapt (daily reviews, no gate)
    # ---------------- H3b: gate vs no gate under the same drift-alarm-triggered reviews (added 2026-11-29)
    for key, comp in (("H3", "B4_always_adapt"), ("H3b", "H3b_alarm_no_gate")):
        R[key] = h3_test(runs, comp, th, nb, seed)

    # ---------------- H4: DRB vs percentile rule (natural arm)
    if "natural" in runs:
        df = runs["natural"]
        jc = paired(df, "DRB", "B1_percentile", "cost_pct")
        jb = paired(df, "DRB", "B1_percentile", "bv")
        cost = cluster_bootstrap_mean_diff(jc["a"], jc["b"], jc["group"], nb, seed)
        bvr = cluster_bootstrap_mean_diff(jb["a"], jb["b"], jb["group"], nb, seed)
        p_cost = wilcoxon_paired(jc["a"], jc["b"])
        mc = mcnemar_exact(jb["a"].astype(bool), jb["b"].astype(bool))
        ps = holm([p_cost, mc["p"]])
        R["H4"] = {"n": len(jc), "cost_diff_pp": cost, "bvr_diff": bvr, "p_cost": p_cost, "mcnemar": mc, "p_holm": ps,
                   "supported": bool(ps[0] < 0.05 and cost["estimate"] <= -th["h4_cost_pp"] and bvr["ci_high"] <= 0)}

    # ---------------- H4' and H5 (confirmatory since protocol v1.0, pilot-informed, disclosed):
    # DRB has non-inferior cost (one-sided 95% CI upper bound <= margin) and a lower BVR (exact McNemar) than
    # H4': the percentile rule B1; H5: matched-rate placebo reviews B5. Natural arm.
    for key, comp, margin in (("H4p", "B1_percentile", th["h4p_cost_margin_pp"]),
                              ("H5", "B5_placebo", th["h5_cost_margin_pp"])):
        if "natural" in runs and comp in set(runs["natural"]["policy"]):
            df = runs["natural"]
            jc = paired(df, "DRB", comp, "cost_pct")
            jb = paired(df, "DRB", comp, "bv")
            cost90 = cluster_bootstrap_mean_diff(jc["a"], jc["b"], jc["group"], nb, seed, conf=0.90)
            bvr = cluster_bootstrap_mean_diff(jb["a"], jb["b"], jb["group"], nb, seed)
            p_cost_ni = wilcoxon_paired(jc["a"] - margin, jc["b"], alternative="less")
            mc = mcnemar_exact(jb["a"].astype(bool), jb["b"].astype(bool))
            ps = holm([p_cost_ni, mc["p"]])
            R[key] = {"n": len(jc), "comparator": comp, "cost_margin_pp": margin, "cost_diff_pp_90ci": cost90,
                      "bvr_diff": bvr, "p_cost_ni": p_cost_ni, "mcnemar": mc, "p_holm": ps,
                      "supported": bool(all(x < 0.05 for x in ps) and cost90["ci_high"] <= margin
                                        and mc["n10"] < mc["n01"])}

    # ---------------- exploratory summary per policy
    summ = []
    for arm, df in runs.items():
        for pol, g in df.groupby("policy"):
            row = {"arm": arm, "policy": pol, "n": len(g), "cost_pct": g["cost_pct"].mean(),
                   "savings_pct": 100 - g["cost_pct"].mean(), "bvr": g["bv"].mean(), "exc_rate": g["exc_rate"].mean(),
                   "overflow_mean": g["overflow_mean"].mean(), "resizes_per_vm_month": g["resizes_per_vm_month"].mean(),
                   "triggers": g["n_triggers"].mean(), "slack_cpu": g["slack_cpu"].mean()}
            if "o2_cost" in g:
                row["regret_vs_o2_pp"] = (100 * (g["cost_total"] - g["o2_cost"]) / g["cost_b0"]).mean()
            if "post_onset_exc_min" in g:
                row["post_onset_exc_min"] = g["post_onset_exc_min"].mean()
                row["detect_delay_h_median"] = g["detect_delay_h"].median()
            if "bound_ok" in g:
                row["bound_ok_share"] = g["bound_ok"].mean()
            summ.append(row)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(rd / "policy_summary.csv", index=False)

    # ---------------- exploratory factorial GEE (natural arm)
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        df = runs["natural"]
        f = df[df.policy.str.startswith("F[") | df.policy.isin(ALIASES.keys())].copy()
        inv = {k: v for k, v in ALIASES.items()}
        f["cell"] = f["policy"].map(lambda p: inv.get(p, p))
        f["schedule"] = f["cell"].str.extract(r"F\[([^|]+)\|")[0]
        f["trk"] = f["cell"].str.contains("trk=on").astype(int)
        f["gate"] = f["cell"].str.contains("gate=on").astype(int)
        mod = smf.gee("bv ~ C(schedule) * trk * gate", "group", f, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        R["factorial_gee_bv"] = mod.summary().as_text()
        mod2 = smf.gee("cost_pct ~ C(schedule) * trk * gate", "group", f, cov_struct=sm.cov_struct.Exchangeable()).fit()
        R["factorial_gee_cost"] = mod2.summary().as_text()
    except Exception as e:  # exploratory only
        R["factorial_gee_error"] = str(e)

    def fmt(x, pct=False):
        return f"{100 * x:.2f}%" if pct else f"{x:.4g}"
    md.append("## Hypotheses (confirmatory since protocol v1.0: H1, H2, H4', H5; secondary: H3, H3b, H4)\n\n"
              "| H | arm | estimate | 95% CI / test | Holm p | supported |\n|---|---|---|---|---|---|\n")
    for key, label in (("H4p", "H4' DRB vs percentile rule: cost NI + lower BVR"),
                       ("H5", "H5 DRB vs placebo reviews: cost NI + lower BVR")):
        if key in R:
            r = R[key]
            md.append(f"| {label} | natural | BVR {fmt(r['bvr_diff']['estimate'], True)} "
                      f"[{fmt(r['bvr_diff']['ci_low'], True)}, {fmt(r['bvr_diff']['ci_high'], True)}]; "
                      f"McNemar n10={r['mcnemar']['n10']}, n01={r['mcnemar']['n01']} | cost diff 90% CI upper "
                      f"{r['cost_diff_pp_90ci']['ci_high']:.3g} pp (margin {r['cost_margin_pp']:g}) | "
                      f"{', '.join(f'{x:.3g}' for x in r['p_holm'])} | {r['supported']} |\n")
    for r in R.get("H1", []):
        md.append(f"| H1 BVR DRB - fixed margin | {r['arm']} | {fmt(r['rd']['estimate'], True)} | "
                  f"[{fmt(r['rd']['ci_low'], True)}, {fmt(r['rd']['ci_high'], True)}]; McNemar n10={r['n10']}, n01={r['n01']} | "
                  f"{r['p_holm']:.3g} | {r['supported']} |\n")
    if "H2" in R:
        r = R["H2"]
        md.append(f"| H2 post-onset exceedance min, DRB - placebo | injected | HL {r['hl_shift']:.3g} min | "
                  f"mean diff [{r['mean_diff']['ci_low']:.3g}, {r['mean_diff']['ci_high']:.3g}]; Wilcoxon | {r['p_holm']:.3g} | {r['supported']} |\n")
    for key in ("H3", "H3b"):
        for arm, r in R.get(key, {}).items():
            md.append(f"| {key} ({r['role']}) resizes ratio DRB/{r['comparator']}; cost & BVR NI | {arm} | "
                      f"reduction {fmt(r['resize_reduction'], True)} | "
                      f"cost diff 90% CI upper {r['cost_diff_pp_90ci']['ci_high']:.3g} pp; BVR diff upper "
                      f"{fmt(r['bvr_diff_90ci']['ci_high'], True)} | {', '.join(f'{x:.3g}' for x in r['p_holm'])} | "
                      f"{r['supported']} |\n")
    if "H4" in R:
        r = R["H4"]
        md.append(f"| H4 DRB - percentile rule | natural | cost {r['cost_diff_pp']['estimate']:.3g} pp; BVR {fmt(r['bvr_diff']['estimate'], True)} | "
                  f"cost CI [{r['cost_diff_pp']['ci_low']:.3g}, {r['cost_diff_pp']['ci_high']:.3g}]; BVR CI upper {fmt(r['bvr_diff']['ci_high'], True)} | "
                  f"{', '.join(f'{x:.3g}' for x in r['p_holm'])} | {r['supported']} |\n")
    md.append("\n## Policy summary (exploratory)\n\n```\n" + sdf.round(4).to_string(index=False) + "\n```\n")
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"analysis_{args.dataset}_{args.run_tag}.md"
    out.write_text("".join(md), encoding="utf-8")
    (REPORTS / f"analysis_{args.dataset}_{args.run_tag}.json").write_text(json.dumps(R, indent=2, default=float))
    man.output("analysis", out)
    print("".join(md))
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
