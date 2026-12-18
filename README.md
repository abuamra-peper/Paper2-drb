# paper2-drb — code for "When Does Complexity Pay Off in VM Rightsizing?"

Code and analysis scripts for the paper

> A.M. Abuamra, O.M. AbuAmra, M. Abuamra. *When Does Complexity Pay Off in VM Rightsizing? A Decision-Level Study on Azure Traces.* Manuscript (2026); reference to be added on publication. Earlier title: *Drift Alarms Are Frequent, Decision-Relevant Drift Is Rare: When Does Complexity Pay Off in VM Rightsizing on Public Cloud Traces?*

* Pre-registration (OSF): https://osf.io/f4mwe (registered 1 Dec 2026, before any test-group run). The registered code archive has SHA-256 `8f33cb60078ff4191ec02a56f82f4c05627c88a0ee29c011cde717bbfa5a4713`. The registration keeps the study's original title.
* Archive with per-VM results, splits, drift-injection manifests and reports (all versions): https://doi.org/10.5281/zenodo.25016739 (v1.0: https://doi.org/10.5281/zenodo.25016740; v1.1 adds the review analyses of `scripts/23`)
* Licence: MIT (code, `LICENSE`). The Azure Public Dataset traces that the code reads are not redistributed. They remain under their own licence (CC BY 4.0).

Risk in this study is **capacity exceedance**: demand above θ × the chosen size's CPU capacity. It is never an application SLA violation. All results are trace-driven simulations.

## What is in the repository

```
configs/   experiment.yaml (all parameters), catalogue.yaml (15 Azure Dsv5/Esv5 sizes), datasets.yaml,
           prices_snapshot.csv (Azure retail prices, East US, frozen 2026-11-28 22:46 UTC),
           selected_params_azure_dz_a0.05.json (parameters selected on the validation group; used for every test run)
src/drb/   panel, catalogue, features, forecaster (LightGBM), budget (risk-budget tracker + Proposition 1 bound),
           drift (ADWIN via River), dip (drift injection), simulator (policies), oracle (DP + static),
           stats (McNemar, Wilcoxon, cluster bootstrap, cluster-robust tests), eligibility, pipeline, adapters/
scripts/   01–12 registered pipeline; 14–19 and 23 post-registration (exploratory) analyses; 20–22 manuscript helpers
tests/     unit tests (no look-ahead in features, long-run bound on adversarial demand, DP oracle vs brute force,
           gate logic, drift-injection reproducibility, split leakage, adapters, statistics)
figures/   Figs 1–4 (PDF/PNG) and the data behind each figure (fig_data_*.csv)
docs/      DECISIONS.md (dated decision log), AI_USAGE_LOG.md (generative-AI use)
```
The directories `data/`, `results/` and `reports/` are created at run time. They are not in this repository. Their published contents (per-VM results, splits, manifests, reports) are in the Zenodo archive.

## 1. Installation (Python 3.13; tested on Windows 11, PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt       # exact pins
pip install -e .
python -m pytest -q
```
On Linux/macOS use `python3.13 -m venv .venv` and `source .venv/bin/activate`.

## 2. Smoke test on synthetic data (about 5 minutes; the numbers are meaningless)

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

## 3. Reproducing the confirmatory results (Azure V2, dataset key `azure_dz`)

The V2 panel streams about 156 GB of trace readings (resumable; raw shards are deleted after accumulation).

```powershell
python scripts/01_download.py azure-meta
python scripts/04_build_panel.py azure_dz                 # resumable; --max-files N to work in chunks
python scripts/05_validate_panel.py azure_dz              # data card, eligibility, frozen splits (seed 2026)
python scripts/06_drift_rq1.py azure_dz                   # RQ1: drift alarms vs decision-relevant drift
python scripts/06b_floor_share.py                         # share of VMs above the memory floor
python scripts/07_make_dip.py azure_dz                    # frozen drift-injection manifest
python scripts/08_build_caches.py azure_dz --splits val
python scripts/09_calibrate.py azure_dz                   # parameter selection on validation VMs only
python scripts/08_build_caches.py azure_dz --splits test
python scripts/10_run_policies.py azure_dz --registered   # confirmatory run (out-tag "primary")
python scripts/11_analyse.py azure_dz                     # reports/analysis_azure_dz_primary.{md,json}
```
Do **not** run `03_price_snapshot.py` for a reproduction: it would overwrite the frozen price snapshot.
The confirmatory run was repeated on 3 Dec 2026 and reproduced both result files byte for byte.

## 4. Replication and sensitivity (exploratory)

```powershell
# Azure V1 (2017), parameters transferred unchanged from V2
python scripts/01_download.py azure-v1-meta
python scripts/04_build_panel.py azure_v1_dz
python scripts/05_validate_panel.py azure_v1_dz
python scripts/06_drift_rq1.py azure_v1_dz
python scripts/07_make_dip.py azure_v1_dz
python scripts/08_build_caches.py azure_v1_dz --splits test
python scripts/10_run_policies.py azure_v1_dz --registered --params configs/selected_params_azure_dz_a0.05.json
python scripts/11_analyse.py azure_v1_dz

# Sensitivity settings on V2 (each then: python scripts/11_analyse.py azure_dz --run-tag <tag>)
python scripts/10_run_policies.py azure_dz --registered --set resize_cost_hours=0 --out-tag lam0    # 0.5 -> lam05, 8 -> lam8
python scripts/10_run_policies.py azure_dz --registered --set theta.cpu=0.8 --out-tag theta80       # 0.9 -> theta90, 1.0 -> theta100
python scripts/10_run_policies.py azure_dz --registered --price-model linear --out-tag linprice
python scripts/08_build_caches.py azure_dz --alpha 0.01 --splits test
python scripts/10_run_policies.py azure_dz --registered --alpha 0.01 --params configs/selected_params_azure_dz_a0.05.json --out-tag alpha01
python scripts/08_build_caches.py azure_dz --use-cpu-max --splits test
python scripts/10_run_policies.py azure_dz --registered --cache-tag a0.05_cpumax --params configs/selected_params_azure_dz_a0.05.json --out-tag cpumax
```

Post-registration analyses (all exploratory; see §7.5 of the paper and `docs/DECISIONS.md`):

| Script | Paper section | Output |
|---|---|---|
| `14_exploratory_runs.py` | §6.5–§6.6 (constant-margin sweep, percentile forecaster with tracking, recalibrated comparators) | `results/*/x_*` |
| `15_review_reanalysis.py` | cluster-robust tests, within-window oracle changes, memory-floor strata | `reports/review_reanalysis.*` |
| `16_revision_analyses.py` | §5.1 same-window alarms, §5.5 pre-decision strata, §6.5 bootstrap matching and fixed calendars, §6.7 placebo seeds and hour-level transfer check | `reports/revision_v05.*` |
| `17_fig4_v05.py` | Fig. 4 | `figures/fig4_margin_frontier_v05.*` |
| `18_check_noop_resize.py` | §6.7 no-op resize check | `reports/check_noop_resize_*` |
| `19_placebo_seed_pooled.py` | Supplementary Table S9 (seed-averaged placebo) | `reports/placebo_seed_pooled_*` |
| `23_review_fgcs.py` | §5.1 sliding windows, alternative catalogues and subscription-cluster intervals (Table 4, S10, S14); §6.3 gate under higher restart costs (S11); §6.6 validation-tuned percentile rules (S12); §4.9 per-component timing (S13). Steps: `repro`, `windows`, `gate`, `pct`, `timing`, `round2`, `analyse x` | `results/*/rv_*`, `reports/review_fgcs.json` |
| `12_figures.py` | Figs 1–3 | `figures/` |

Run `python scripts/<script>.py --help` for the options. Every script writes a manifest to `results/manifests/` (config hash, git commit, package versions, inputs, outputs, wall time).

## 5. Policies

| Name in result files | Paper | Description |
|---|---|---|
| `B0_as_provisioned` | B0 | never resizes; cost reference (100%) |
| `B1_percentile` | B1 | every 4 days: 95th percentile of the last 7 days / θ → cheapest covering size |
| `B2_persistence` | B2 | every 4 days: (1−α)-quantile of the last 4 days / θ |
| `F[schedule|trk=…|gate=…]` | factorial cells | forecaster + {daily, periodic, periodic+drift, periodic+placebo} × tracking {on, off} × gate {on, off} |
| `DRB`, `B3_fixed_margin`, `B4_always_adapt`, `B5_placebo`, `H1_tracking_off`, `H3b_alarm_no_gate` | named cells | see Table 2 of the paper |
| O1, O2 | oracles | static per-interval oracle; dynamic-programming oracle under the window budget and resize cost |

## 6. Hardware and run time

Confirmatory runs: personal computer (Intel Core i7, 16 GB RAM, no GPU), Python 3.13. The full confirmatory policy run (19 policies × 3,000 VMs × 2 arms, plus oracles) took 914 s with four worker processes. Some exploratory revision analyses (including all of `scripts/23`) ran in a separate Linux environment with the same pinned versions (Intel Xeon 2.3 GHz, 4 vCPU), after a reproduction gate that re-ran DRB and B1 and matched the released per-VM results exactly (see the paper's declarations).

## 7. How to cite

Please cite the paper (reference to be added on publication) and this archive: https://doi.org/10.5281/zenodo.25016739

## 8. Use of generative AI

Claude (Anthropic) assisted with code, analysis scripts and text, under the authors' oversight. Details: `docs/AI_USAGE_LOG.md` and the paper's declarations.
