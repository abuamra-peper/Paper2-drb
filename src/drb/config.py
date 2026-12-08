"""Configuration loading, paths and run manifests."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
PANELS = DATA / "panels"
DERIVED = DATA / "derived"
REPORTS = ROOT / "reports"
RESULTS = ROOT / "results"


def load_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def experiment() -> dict:
    return load_yaml("experiment.yaml")


def dataset_cfg(name: str) -> dict:
    """Experiment settings for one dataset merged over the global ones."""
    cfg = experiment()
    ds = dict(cfg["datasets"][name])
    merged = {k: v for k, v in cfg.items() if k != "datasets"}
    merged.update(ds)
    merged["dataset"] = name
    return merged


def file_hash(path: Path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def config_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(CONFIGS.glob("*")):
        if p.is_file():
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "scikit-learn", "lightgbm", "xgboost",
            "river", "PyYAML", "requests"]


def environment() -> dict:
    vers = {}
    for p in PACKAGES:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor(), "packages": vers}


class RunManifest:
    """Records what a script did: inputs, outputs, config hash, environment, wall time."""

    def __init__(self, script: str, args: dict | None = None):
        self.t0 = time.time()
        self.rec = {"script": script, "args": args or {}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "git_commit": _git_commit(), "config_hash": config_hash(), "environment": environment(),
                    "inputs": {}, "outputs": {}, "notes": []}

    def input(self, name: str, path: Path, hash_it: bool = False):
        self.rec["inputs"][name] = {"path": str(path), "sha256": file_hash(path) if hash_it and path.is_file() else None}

    def output(self, name: str, path: Path):
        self.rec["outputs"][name] = str(path)

    def note(self, text: str):
        self.rec["notes"].append(text)

    def save(self) -> Path:
        self.rec["wall_seconds"] = round(time.time() - self.t0, 2)
        d = RESULTS / "manifests"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{self.rec['script']}_{time.strftime('%Y%m%dT%H%M%S')}.json"
        p.write_text(json.dumps(self.rec, indent=2, default=str), encoding="utf-8")
        return p
