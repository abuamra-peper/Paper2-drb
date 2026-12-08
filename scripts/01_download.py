"""Week 1 - download raw data with checksum verification.

Usage (from the repository root):
    python scripts/01_download.py sap                 # SAP archive (~1.0 GB), MD5-verified
    python scripts/01_download.py sap --version 1.0.0
    python scripts/01_download.py azure-meta          # Azure V2 links file + vmtable (readings are streamed later)
    python scripts/01_download.py azure-v1-meta       # Azure V1 (2017, secondary) links file + vmtable
    python scripts/01_download.py bitbrains           # checks a manually placed Bitbrains folder
"""
import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import requests

from drb.config import RAW, RunManifest, file_hash, load_yaml


def download(url: str, dest: Path, expected_md5: str | None = None, retries: int = 3) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5 and file_hash(dest, "md5") == expected_md5:
        print(f"[skip] {dest.name} already present and MD5 matches")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            done = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as r:
                if r.status_code == 416:      # already complete
                    break
                r.raise_for_status()
                mode = "ab" if done and r.status_code == 206 else "wb"
                total = int(r.headers.get("Content-Length", 0)) + (done if mode == "ab" else 0)
                got = done if mode == "ab" else 0
                t0 = time.time()
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        got += len(chunk)
                        if total:
                            sys.stdout.write(f"\r  {dest.name}: {got / 1e6:,.0f} / {total / 1e6:,.0f} MB "
                                             f"({got / max(time.time() - t0, 1e-6) / 1e6:,.1f} MB/s)   ")
                            sys.stdout.flush()
            print()
            break
        except Exception as e:  # network hiccup: resume
            print(f"\n  attempt {attempt} failed: {e}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    tmp.replace(dest)
    if expected_md5:
        got = file_hash(dest, "md5")
        if got != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {got}. Delete and retry.")
        print(f"[ok] MD5 verified: {got}")
    return dest


def cmd_sap(args, cfg, man):
    s = cfg["sap"]
    ver = args.version or s["default_version"]
    v = s["versions"][ver]
    url = s["url_pattern"].format(record=v["record"], file=v["file"])
    dest = RAW / "sap" / v["file"]
    download(url, dest, v["md5"])
    man.input("sap_zip", dest, hash_it=True)
    man.note(f"SAP version {ver}, record {v['record']}, DOI {v['doi']}")


def cmd_azure_meta(args, cfg, man, key: str = "azure"):
    a = cfg[key]
    d = RAW / key
    links = download(a["links_file_url"], d / a["links_file_name"])
    urls = [u.strip() for u in links.read_text(encoding="utf-8").splitlines() if u.strip().startswith("http")]
    vmt = [u for u in urls if "vmtable" in u.lower()]
    rd = [u for u in urls if "vm_cpu_readings" in u.lower()]
    print(f"links file: {len(urls)} URLs, {len(rd)} vm_cpu_readings files, vmtable: {vmt[:1]}")
    if not vmt:
        raise RuntimeError("no vmtable URL in the links file")
    dest = download(vmt[0], d / Path(vmt[0].split("?")[0]).name)
    man.input("azure_links", links, hash_it=True)
    man.input("azure_vmtable", dest, hash_it=True)
    man.note(f"{len(rd)} readings URLs listed; readings are streamed by 04_build_panel.py azure")


def cmd_bitbrains(args, cfg, man):
    sub = cfg["bitbrains"]["subset"]
    root = RAW / "bitbrains" / sub
    files = sorted(root.rglob("*.csv")) if root.exists() else []
    if not files:
        print(f"No Bitbrains CSV files under {root}.\n"
              f"Obtain GWA-T-12 (Bitbrains) from the Grid Workloads Archive (TU Delft) and unpack the '{sub}' "
              f"folder there (expected: {root}/<month>/<vm>.csv). No verified official URL was found on 2026-11-29; "
              f"record the source you use in docs/DECISIONS.md.")
        sys.exit(1)
    print(f"[ok] {len(files)} CSV files under {root}; first: {files[0].relative_to(root)}")
    man.note(f"bitbrains files: {len(files)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sap", "azure-meta", "azure-v1-meta", "bitbrains"])
    ap.add_argument("--version", default=None)
    args = ap.parse_args()
    cfg = load_yaml("datasets.yaml")
    man = RunManifest("01_download", vars(args))
    {"sap": cmd_sap, "azure-meta": cmd_azure_meta, "bitbrains": cmd_bitbrains,
     "azure-v1-meta": lambda a, c, m: cmd_azure_meta(a, c, m, "azure_v1")}[args.what](args, cfg, man)
    print("manifest:", man.save())


if __name__ == "__main__":
    main()
