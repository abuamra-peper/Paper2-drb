"""Week 1-2 - build a dense 5-minute panel per dataset (data/panels/<dataset>/).

    python scripts/04_build_panel.py bitbrains
    python scripts/04_build_panel.py sap
    python scripts/04_build_panel.py azure [--keep-raw] [--max-files N]
    python scripts/04_build_panel.py azure_v1 [--keep-raw] [--max-files N]     # secondary (2017)

Azure: selects a seeded sample of long-lived VMs from vmtable, then downloads each vm_cpu_readings
file, keeps only the sampled VMs and deletes the raw file (unless --keep-raw). Progress is resumable:
processed file numbers are recorded in data/panels/azure/_progress.json.
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from drb.config import PANELS, RAW, RunManifest, dataset_cfg, file_hash, load_yaml
from drb.panel import Panel, ffill_short_gaps, lifetime_stats, save_panel


def finalise(meta: pd.DataFrame, arrays: dict, info: dict, ds: str, cfg: dict, man: RunManifest):
    spd = 24 * 3600 // cfg["step_seconds"]
    lim = cfg["missing"]["max_ffill_steps"]
    arrays = {k: ffill_short_gaps(v, lim) for k, v in arrays.items()}
    res = cfg["resources"]
    combined = arrays[res[0]].copy()
    for r in res[1:]:
        combined[np.isnan(arrays[r])] = np.nan
    lt = lifetime_stats(combined, spd)
    meta = pd.concat([meta.reset_index(drop=True), lt], axis=1)
    info.update({"dataset": ds, "step_seconds": cfg["step_seconds"], "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    out = PANELS / ds
    save_panel(Panel(meta, arrays, info), out)
    man.output("panel", out)
    print(f"panel saved: {out}  ({len(meta)} VMs, T={combined.shape[1]})")


def fetch_with_retries(requests, url: str, dest: Path, attempts: int = 8, timeout: int = 120) -> None:
    """Download with resume (HTTP Range) and exponential back-off; added 29 Nov after a read time-out."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.unlink(missing_ok=True)
    for attempt in range(1, attempts + 1):
        try:
            done = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, stream=True, timeout=timeout, headers=headers, allow_redirects=True) as r:
                if r.status_code == 416:            # nothing left to fetch
                    break
                r.raise_for_status()
                mode = "ab" if done and r.status_code == 206 else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except Exception as e:  # time-out, reset, 5xx: wait and resume
            if attempt == attempts:
                raise
            wait = min(10 * 2 ** (attempt - 1), 300)
            print(f"  download problem ({type(e).__name__}); retry {attempt}/{attempts - 1} in {wait} s")
            time.sleep(wait)
    tmp.replace(dest)


def build_azure(args, cfg, dcfg, man, key: str = "azure"):
    from drb.adapters import azure_v2 as az
    import requests
    a = cfg[key]
    d = RAW / a.get("raw_key", key)            # azure_dz reads the same raw files as azure
    links = [u.strip() for u in (d / a["links_file_name"]).read_text(encoding="utf-8").splitlines()
             if u.strip().startswith("http")]
    rd = sorted([u for u in links if "vm_cpu_readings" in u.lower()],
                key=lambda u: int(u.split("file-")[1].split("-of")[0]) if "file-" in u else 0)
    # official file name: trace_data_vmtable_vmtable.csv.gz (fixed 29 Nov: the pattern was "vmtable*")
    vmt_candidates = sorted(p for p in d.glob("*vmtable*.csv*") if p.is_file())
    if not vmt_candidates:
        raise SystemExit(f"no vmtable file in {d}; run: python scripts/01_download.py "
                         f"{'azure-meta' if key == 'azure' else 'azure-v1-meta'}")
    vmt_path = vmt_candidates[0]
    vt = az.read_vmtable(vmt_path, a["vmtable_columns"])
    keep = None
    if a.get("population") == "above_memory_floor":
        from drb.catalogue import load_catalogue
        keep = az.above_memory_floor(load_catalogue(getattr(args, "prices", None)))
    sel = az.select_vms(vt, dcfg["sample_vms"], dcfg["seed"], 28.0, a["core_bucket_map"], a["memory_bucket_map"],
                        keep=keep)
    pop = a.get("population", "all long-lived")
    print(f"vmtable: {len(vt):,} VMs; selected {len(sel):,} long-lived VMs, population = {pop} (seed {dcfg['seed']})")
    man.note(f"population: {pop}; selected {len(sel)}")
    out = PANELS / key
    out.mkdir(parents=True, exist_ok=True)
    T = 30 * 288
    prog_p = out / "_progress.json"
    work_avg = out / "_work_cpu.npy"
    work_max = out / "_work_cpu_max.npy"
    if prog_p.exists():
        prog = json.loads(prog_p.read_text())
        cpu_avg = np.load(work_avg)
        cpu_max = np.load(work_max)
    else:
        prog = {"done": [], "sha256": {}, "rows": {}}
        cpu_avg = np.full((len(sel), T), np.nan, np.float32)
        cpu_max = np.full((len(sel), T), np.nan, np.float32)
    index = pd.Index(sel["vmid"])
    todo = [u for u in rd if u not in prog["done"]]
    if args.max_files:
        todo = todo[:args.max_files]
    def checkpoint():
        np.save(work_avg, cpu_avg)
        np.save(work_max, cpu_max)
        prog_p.write_text(json.dumps(prog))

    unsaved = 0
    try:
        for k, url in enumerate(todo, 1):
            name = Path(url.split("?")[0]).name
            dest = d / "readings" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            fetch_with_retries(requests, url, dest)
            sha = file_hash(dest)
            kept = az.accumulate_readings(dest, a["readings_columns"], index, cpu_avg, cpu_max)
            prog["done"].append(url)
            prog["sha256"][name] = sha
            prog["rows"][name] = kept
            unsaved += 1
            if k % 10 == 0 or k == len(todo):      # checkpoint every 10 files (arrays are ~0.7 GB)
                checkpoint()
                unsaved = 0
            if not args.keep_raw:
                dest.unlink()
            print(f"[{len(prog['done'])}/{len(rd)}] {name}: kept {kept:,} rows in {time.time() - t0:,.0f} s")
    finally:
        # arrays and progress are consistent after every completed file, so save them on any interruption
        if unsaved:
            checkpoint()
            print(f"checkpoint saved after interruption ({len(prog['done'])}/{len(rd)} files done)")
    if len(prog["done"]) < len(rd):
        print(f"{len(rd) - len(prog['done'])} files remaining; re-run to continue.")
        return
    meta = pd.DataFrame({"vm_id": sel["vmid"].astype(str), "group": sel["subscriptionid"].astype(str),
                         "vcpu": sel["vcpu"], "mem_gb": sel["mem_gb"], "owner_resized": False,
                         "vmcategory": sel["vmcategory"].astype(str)})
    man.note(f"azure readings files processed: {len(prog['done'])}")
    (out / "readings_sha256.json").write_text(json.dumps(prog["sha256"], indent=1))
    finalise(meta, {"cpu": cpu_avg, "cpu_max": cpu_max}, {"source": a["source_label"]}, key, dcfg, man)
    work_avg.unlink(missing_ok=True)
    work_max.unlink(missing_ok=True)


def build_bitbrains(args, cfg, dcfg, man):
    from drb.adapters import bitbrains as bb
    root = RAW / "bitbrains" / cfg["bitbrains"]["subset"]
    meta, arrays, info = bb.build(root)
    finalise(meta, arrays, info, "bitbrains", dcfg, man)


def build_sap(args, cfg, dcfg, man):
    from drb.adapters import sap
    meta, arrays, info = sap.build(RAW / "sap")
    finalise(meta, arrays, info, "sap", dcfg, man)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["azure", "azure_dz", "azure_v1", "azure_v1_dz", "bitbrains", "sap"])
    ap.add_argument("--prices", default=None, help="price snapshot used by the population filter")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--max-files", type=int, default=None, help="Azure: process at most N new files this run")
    args = ap.parse_args()
    cfg = load_yaml("datasets.yaml")
    dcfg = dataset_cfg(args.dataset)
    man = RunManifest("04_build_panel", vars(args))
    {"azure": build_azure, "bitbrains": build_bitbrains, "sap": build_sap,
     "azure_v1": lambda *x: build_azure(*x, key="azure_v1"),
     "azure_dz": lambda *x: build_azure(*x, key="azure_dz"),
     "azure_v1_dz": lambda *x: build_azure(*x, key="azure_v1_dz")}[args.dataset](args, cfg, dcfg, man)
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
