"""Deep audit of the SAP per-VM utilisation files (week 1, before writing the SAP adapter).

Why: the first schema audit showed date-only timestamps ("2024-08-01") in the per-VM files, while the
IMC'25 paper reports 30-300 s sampling. This script measures the real temporal resolution, coverage per
instance, value ranges, the a/b/all file relationship, and whether per-VM allocation (flavor) exists.

Usage:  python scripts/02b_sap_vm_audit.py            -> reports/sap_vm_deep_audit.md
It extracts only the per-VM CSVs and the dataset's own scripts to data/raw/sap/extracted/ (~1.1 GB).
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from drb.config import DATA, REPORTS, RunManifest

ZIP = DATA / "raw" / "sap" / "sap-cloud-infrastructure-dataset-1.0.1.zip"
OUT = DATA / "raw" / "sap" / "extracted"
VM_FILES = ["vrops_virtualmachine_cpu_usage_ratio_all.csv", "vrops_virtualmachine_memory_usage_ratio_all.csv",
            "vrops_virtualmachine_cpu_usage_ratio_a.csv", "vrops_virtualmachine_cpu_usage_ratio_b.csv"]


def describe(path, lines):
    df = pd.read_csv(path, dtype={"Instance": "string", "Host": "string", "BB": "string", "Timestamp": "string"})
    lines.append(f"\n## `{path.name}`\n")
    lines.append(f"- rows: {len(df):,}; columns: {list(df.columns)}")
    ts_raw = df["Timestamp"]
    lens = ts_raw.str.len().value_counts().head(5).to_dict()
    lines.append(f"- timestamp string lengths (count): {lens}")
    lines.append(f"- timestamp examples: {ts_raw.drop_duplicates().head(8).tolist()}")
    ts = pd.to_datetime(ts_raw, errors="coerce")
    lines.append(f"- unparseable timestamps: {int(ts.isna().sum()):,}; range: {ts.min()} .. {ts.max()}")
    lines.append(f"- distinct timestamps: {ts.nunique():,}; distinct instances: {df['Instance'].nunique():,}; "
                 f"distinct hosts: {df['Host'].nunique():,}; distinct BB: {df['BB'].nunique():,}")
    df["_ts"] = ts
    per = df.groupby("Instance")["_ts"].agg(["count", "nunique", "min", "max"])
    q = per["count"].quantile([0, .05, .25, .5, .75, .95, 1]).round(1).to_dict()
    lines.append(f"- rows per instance (quantiles 0/5/25/50/75/95/100%): {q}")
    dup = int((per["count"] - per["nunique"]).sum())
    lines.append(f"- duplicate (instance, timestamp) rows: {dup:,}")
    # step between consecutive samples of the same instance
    d = df.sort_values(["Instance", "_ts"]).groupby("Instance")["_ts"].diff().dropna().dt.total_seconds()
    if len(d):
        vc = d.value_counts().head(8)
        lines.append("- most common step between consecutive samples of one instance (seconds: count): "
                     + ", ".join(f"{int(k)}: {int(v):,}" for k, v in vc.items()))
    v = df["Value"]
    lines.append(f"- Value: min {v.min():.4g}, P1 {v.quantile(.01):.4g}, median {v.median():.4g}, "
                 f"P99 {v.quantile(.99):.4g}, max {v.max():.4g}, NaN {int(v.isna().sum()):,}, "
                 f"share > 100: {(v > 100).mean():.4%}")
    span_days = ((per["max"] - per["min"]).dt.total_seconds() / 86400).quantile([.05, .5, .95]).round(2).to_dict()
    lines.append(f"- observed span per instance in days (5/50/95%): {span_days}")
    # hosts per instance (migrations visible?)
    hp = df.groupby("Instance")["Host"].nunique()
    lines.append(f"- instances seen on >1 host (possible migrations): {int((hp > 1).sum()):,}")
    return df[["Instance", "_ts"]]


def main():
    man = RunManifest("02b_sap_vm_audit")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# SAP per-VM deep audit", f"Archive: `{ZIP.name}`"]
    with zipfile.ZipFile(ZIP) as z:
        names = z.namelist()
        lines.append("\n## Archive members containing 'flavor', 'event', 'resize', 'lifetime', 'instance', 'openstack'\n")
        hits = [n for n in names if any(k in n.lower() for k in ("flavor", "event", "resize", "lifetime", "instance", "openstack", "nova"))]
        lines.append("- " + ("\n- ".join(hits) if hits else "none"))
        targets = [n for n in names if any(n.endswith(f) for f in VM_FILES)]
        scripts = [n for n in names if "/scripts/" in n and n.endswith(".py")]
        for n in targets + scripts:
            z.extract(n, OUT)
        lines.append("\n## Dataset's own scripts (how the CSVs were produced)\n")
        for n in scripts:
            txt = io.TextIOWrapper(z.open(n), encoding="utf-8", errors="replace").read()
            lines.append(f"\n### `{n.split('/')[-1]}` ({len(txt):,} chars)\n```python\n{txt[:12000]}\n```")
    keys = {}
    for n in targets:
        p = OUT / n
        print("auditing", p.name, "...")
        keys[p.name] = describe(p, lines)
        man.input(p.name, p)
    a, b, al = (keys.get(f"vrops_virtualmachine_cpu_usage_ratio_{s}.csv") for s in ("a", "b", "all"))
    if a is not None and b is not None and al is not None:
        ia, ib, iall = set(a["Instance"]), set(b["Instance"]), set(al["Instance"])
        lines.append("\n## Relationship of cpu files a / b / all\n")
        lines.append(f"- instances: a {len(ia):,}, b {len(ib):,}, all {len(iall):,}; a∩b {len(ia & ib):,}; "
                     f"(a∪b) - all {len((ia | ib) - iall):,}; all - (a∪b) {len(iall - (ia | ib)):,}")
        lines.append(f"- date ranges: a {a['_ts'].min()}..{a['_ts'].max()}; b {b['_ts'].min()}..{b['_ts'].max()}; "
                     f"all {al['_ts'].min()}..{al['_ts'].max()}")
    cpu, mem = keys.get("vrops_virtualmachine_cpu_usage_ratio_all.csv"), keys.get("vrops_virtualmachine_memory_usage_ratio_all.csv")
    if cpu is not None and mem is not None:
        ic, im = set(cpu["Instance"]), set(mem["Instance"])
        lines.append(f"\n- cpu vs memory (all): cpu {len(ic):,}, mem {len(im):,}, both {len(ic & im):,}")
    out = REPORTS / "sap_vm_deep_audit.md"
    REPORTS.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    man.output("report", out)
    print("written", out)
    print("manifest:", man.save())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
