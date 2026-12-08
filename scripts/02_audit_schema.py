"""Week 1 - schema audit of a raw dataset, written to reports/schema_audit_<dataset>.md.

Lists every file in the archive/folder with size; for tabular files prints columns, dtypes, a few rows,
row counts (sampled for very large files), and for long-format metric files the distinct metric names.
Share the report so the SAP adapter can be written against the real layout.

    python scripts/02_audit_schema.py sap
    python scripts/02_audit_schema.py azure
    python scripts/02_audit_schema.py bitbrains
"""
import argparse
import io
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from drb.config import RAW, REPORTS, RunManifest, load_yaml

TABULAR = (".csv", ".csv.gz", ".tsv", ".parquet", ".txt", ".gz")
MAX_FILES_DETAILED = 40
SAMPLE_ROWS = 200_000


def describe_frame(df: pd.DataFrame, name: str, lines: list[str]):
    lines.append(f"\n#### `{name}`\n")
    lines.append(f"columns ({len(df.columns)}): `{list(df.columns)}`\n")
    lines.append("dtypes: " + ", ".join(f"`{c}`: {t}" for c, t in df.dtypes.astype(str).items()) + "\n")
    lines.append("```\n" + df.head(5).to_string(max_colwidth=60) + "\n```\n")
    for c in df.columns:
        lc = str(c).lower()
        if df[c].dtype == object and df[c].nunique(dropna=True) <= 60:
            vals = df[c].dropna().astype(str).value_counts().head(60)
            lines.append(f"- distinct values of `{c}` (sample, top 60): " + ", ".join(f"`{v}` ({n})" for v, n in vals.items()) + "\n")
        elif any(k in lc for k in ("time", "ts", "date")):
            lines.append(f"- `{c}` range in sample: {df[c].min()} .. {df[c].max()}\n")
        elif any(k in lc for k in ("name", "metric", "__name__")):
            vals = df[c].dropna().astype(str).value_counts().head(60)
            lines.append(f"- metric-like column `{c}`: " + ", ".join(f"`{v}`" for v in vals.index) + "\n")
    for c in df.columns:
        if df[c].dtype == object:
            n_u = df[c].nunique(dropna=True)
            lines.append(f"- `{c}`: {n_u} distinct values in the first {len(df):,} rows\n")


def read_sample(fobj, name: str) -> pd.DataFrame | None:
    low = name.lower()
    try:
        if low.endswith(".parquet"):
            return pd.read_parquet(fobj).head(SAMPLE_ROWS)
        comp = "gzip" if low.endswith(".gz") else None
        sep = "\t" if ".tsv" in low else None
        return pd.read_csv(fobj, nrows=SAMPLE_ROWS, compression=comp, sep=sep, engine="python")
    except Exception as e:
        print(f"  could not parse {name}: {e}")
        return None


def audit_zip(path: Path, lines: list[str]):
    with zipfile.ZipFile(path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        lines.append(f"## Archive `{path.name}`: {len(infos)} files, {sum(i.file_size for i in infos) / 1e9:.2f} GB uncompressed\n")
        lines.append("| file | size (MB) |\n|---|---:|\n")
        for i in infos:
            lines.append(f"| `{i.filename}` | {i.file_size / 1e6:,.1f} |\n")
        tab = [i for i in infos if i.filename.lower().endswith(TABULAR)]
        lines.append(f"\n### Tabular files (detailed view of up to {MAX_FILES_DETAILED})\n")
        for i in tab[:MAX_FILES_DETAILED]:
            with z.open(i) as f:
                df = read_sample(io.BytesIO(f.read(min(i.file_size, 400_000_000))), i.filename)
            if df is not None:
                describe_frame(df, i.filename, lines)
        others = [i.filename for i in infos if i.filename.lower().endswith((".md", ".txt", ".yml", ".yaml", ".json"))]
        for name in others[:10]:
            with z.open(name) as f:
                txt = f.read(20000).decode("utf-8", errors="replace")
            lines.append(f"\n### `{name}` (first 20 kB)\n```\n{txt}\n```\n")


def audit_folder(root: Path, lines: list[str]):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines.append(f"## Folder `{root}`: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB\n")
    for p in files[:30]:
        lines.append(f"- `{p.relative_to(root)}` ({p.stat().st_size / 1e6:,.1f} MB)\n")
    for p in [f for f in files if f.name.lower().endswith(TABULAR)][:5]:
        df = read_sample(p, p.name)
        if df is not None:
            describe_frame(df, str(p.relative_to(root)), lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["sap", "azure", "azure_v1", "bitbrains"])
    args = ap.parse_args()
    man = RunManifest("02_audit_schema", vars(args))
    lines = [f"# Schema audit: {args.dataset}\n"]
    if args.dataset == "sap":
        zips = sorted((RAW / "sap").glob("*.zip"))
        if not zips:
            raise SystemExit("no SAP zip under data/raw/sap; run 01_download.py sap first")
        for zp in zips:
            audit_zip(zp, lines)
            man.input(zp.name, zp)
    elif args.dataset in ("azure", "azure_v1"):
        audit_folder(RAW / args.dataset, lines)
    else:
        audit_folder(RAW / "bitbrains" / load_yaml("datasets.yaml")["bitbrains"]["subset"], lines)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"schema_audit_{args.dataset}.md"
    out.write_text("".join(lines), encoding="utf-8")
    man.output("report", out)
    print(f"written {out}\nmanifest: {man.save()}")


if __name__ == "__main__":
    main()
