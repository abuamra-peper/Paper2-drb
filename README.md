# paper2-drb — Drift-aware, risk-budgeted VM rightsizing (research code, v0.1)

Code for Paper 2: *Drift Alarms Are Frequent, Decision-Relevant Drift Is Rare: Risk-Budgeted, Cost-Aware VM Rightsizing on Public Cloud Traces.* Protocol: `Paper2/04_Phase3_Methodology.md`; pre-registration draft:
`Paper2/05_Preregistration_Draft.md` (project files).

**Status (29 Nov 2026):** pipeline complete and tested on synthetic data only (23 unit tests, end-to-end
smoke run). No real-data result exists yet. **Primary dataset = Azure Public Dataset V2** (SAP rejected on 29 Nov:
per-VM data are daily averages without VM sizes; see `docs/DECISIONS.md`).

Risk is **capacity exceedance** (demand > theta x capacity), never an application SLA violation.

## 1. Setup (Windows, PowerShell, Python 3.13) — about 5 minutes

```powershell
cd D:\reserch\paper2-drb
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m pytest -q            # expect: 23 passed
```

If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 2. Smoke test on synthetic data (about 5 minutes; checks your installation end to end)

```powershell
$P = "configs/prices_placeholder_TEST_ONLY.csv"
python scripts/make_synthetic.py --n 600
python scripts/05_validate_panel.py synthetic --prices $P --force
python scripts/06_drift_rq1.py synthetic --prices $P
python scripts/07_make_dip.py synthetic --force
python scripts/08_build_caches.py synthetic --prices $P
python scripts/09_calibrate.py synthetic --prices $P
python scripts/10_run_policies.py synthetic --prices $P
python scripts/11_analyse.py synthetic
```
Synthetic numbers and placeholder prices are meaningless and must never be reported.

## 3. Real data — week 1 (run in this order)

| Step | Command | Time (estimate) | Send back to Claude |
|---|---|---|---|
| 1 | `python scripts/01_download.py sap` | ~1.0 GB download, MD5-checked | console output |
| 2 | `python scripts/02_audit_schema.py sap` | minutes | `reports/schema_audit_sap.md` |
| 3 | `python scripts/03_price_snapshot.py` | < 1 min | `configs/prices_snapshot.csv` |
| 4 | `python scripts/01_download.py azure-meta` | links file + vmtable | console output |
| 5 | Bitbrains: place the Rnd folder in `data/raw/bitbrains/Rnd/`, then `python scripts/01_download.py bitbrains` | manual | console output |

After step 2, the SAP adapter (`src/drb/adapters/sap.py`) is completed from the real file layout.

## 4. Full pipeline per dataset (after the adapter exists)

```powershell
python scripts/04_build_panel.py sap                # azure: streams ~156 GB, resumable, deletes raw files
python scripts/05_validate_panel.py sap             # data card, eligibility, frozen splits
python scripts/06_drift_rq1.py sap                  # RQ1 + Gate A  -> STOP: author decision
python scripts/07_make_dip.py sap                   # frozen injection manifest
python scripts/08_build_caches.py sap               # forecasters (train group) + hourly forecasts
python scripts/09_calibrate.py sap                  # validation group only
#   ---> freeze parameters and register the pre-registration on OSF BEFORE the next step <---
python scripts/10_run_policies.py sap               # confirmatory run on the test group
python scripts/11_analyse.py sap                    # H1-H4 + exploratory summaries
```

Sensitivity examples (exploratory): `--set resize_cost_hours=8 --out-tag lam8`, `--price-model linear --out-tag linprice`,
`--set theta.cpu=0.9 --out-tag theta90`. Alpha sensitivity needs new caches: `08_build_caches.py sap --alpha 0.01`.

Azure download: `python scripts/04_build_panel.py azure --max-files 20` processes 20 files per run (resume anytime).

## 5. Layout

```
configs/   experiment.yaml (all parameters, [FREEZE] items), catalogue.yaml, datasets.yaml, prices_snapshot.csv
scripts/   01-11 pipeline steps, make_synthetic.py
src/drb/   panel, catalogue, features, forecaster, budget (risk-budget tracker + bound), drift (ADWIN),
           dip (drift injections), simulator (policies), oracle (DP + static), stats, eligibility, pipeline,
           adapters/ (azure_v2, bitbrains, sap)
tests/     unit tests: no look-ahead in features, long-run bound on adversarial demand, oracle vs brute force,
           gate logic, DIP reproducibility, split leakage, adapters on documented formats, statistics
docs/      DECISIONS.md (implementation decisions/deviations), AI_USAGE_LOG.md
data/ results/ reports/   created at run time (not versioned)
```

Every script writes a run manifest (`results/manifests/*.json`: config hash, git commit, package versions, inputs, outputs, wall time).

## 6. Policies

| Name | Description |
|---|---|
| B0_as_provisioned | no change (cost reference = 100%) |
| B1_percentile | every P days: P95 of last 7 days / theta -> cheapest size (Advisor-like) |
| B2_persistence | every P days: (1-alpha)-quantile of last P days / theta |
| F[schedule, tracking, gate] | 16-cell factorial with the ML forecaster; schedule in {daily, periodic, periodic+drift, periodic+placebo} |
| aliases | DRB = F[periodic+drift, on, on]; B3 = F[periodic, off, off]; B4 = F[daily, on, off]; B5 placebo = F[periodic+placebo, on, on] |
| oracles | O2 = DP optimum under the window budget and resize cost; O1 = static per interval |

## 7. Troubleshooting

- `FileNotFoundError ... prices_snapshot.csv`: run `03_price_snapshot.py` (needs internet).
- `NotImplementedError: SAP adapter`: expected until the schema audit has been shared.
- `SANITY CHECK FAILED`: do not analyse; send `results/<ds>/<tag>/sanity.json`.
- Memory: panels are memory-mapped; the largest step (Azure accumulation) holds ~0.7 GB.
