# Paper 2 — Exploratory analyses for the 7-point review (spec written before any run)

Written 2026-12-18 03:00 (Asia/Riyadh), before any of the runs below. Approved scope: author decision card, 18 Dec 02:37 (option A).
All analyses are post-registration and EXPLORATORY. src/, configs/, tests/ and scripts 01–22 are used unchanged; new code is `scripts/23_review_fgcs.py`. Inputs: the released caches/panels (V2 `azure_dz`, V1 `azure_v1_dz`), staged read-only from the author's PC. Run environment: Linux container, same pinned package versions (requirements.txt). Before any new step, the script re-runs DRB and B1 on the V2 test group and asserts per-VM equality with the released result files (reproduction gate); if it fails, nothing is reported.

## R2 — decision changes in sliding windows (review comment 2)
- Data: test group, evaluation window (16 days), natural arm, both traces; demand and detector-(b) alarms from the caches (same inputs as §5.1).
- Static-oracle size (cheapest size with exceedance ≤ α in the window; memory floor respected) in 7-day windows starting every 24 h (10 windows).
- Report: share of VMs whose sliding-window optimal size changes at least once (Wilson 95% CI); number of changes per VM; day of the first change; share with an up- vs down-change; and the association with alarms: change share among VMs with vs without ≥1 alarm, and, for VMs with both, the time from the first alarm to the first change.
- No decision rule: descriptive. Wording in the paper changes to "first-versus-last-week" for the registered measure regardless of the result.

## R3 — resize gate under higher restart costs (comment 3)
- DRB and DRB with gate off (same tracker/schedule), λ ∈ {2 (primary), 12, 24, 48, 72, 96} h, test group, both arms, both traces.
- Instrumented copy of simulate() counts downsizes proposed at reviews and those blocked by the payback test vs by the dwell; outputs asserted identical to simulate().
- Report: blocked share, cost and BVR of gate on vs off (paired, subscription-cluster bootstrap 95% CI, 10,000 resamples).
- Statement rule: the gate "pays off" at a λ only if gate-on cost is lower than gate-off cost with a CI below zero and BVR not higher (CI upper bound ≤ +0.5 pp).

## R4 — α-matched percentile rules tuned on validation (comment 4)
- Family: percentile forecast q ∈ {0.90, 0.95, 0.99, 1.00} over w ∈ {1, 3, 7} days (12 rules; B1 = q0.95, 7 d), B1 structure (periodic 4-day review, no margin, no gate, no reactive upsize).
- Selection on the V2 validation group only (1,000 VMs, natural): the cheapest rule whose validation BVR ≤ DRB's validation BVR at the same α (risk-matched). Done separately for α = 0.05 and α = 0.01 (the α = 0.01 caches). Ties: lower cost, then shorter window.
- Evaluated once on test (both arms at α = 0.05; natural at α = 0.01, as for the registered α = 0.01 sensitivity run), against DRB and against the selected rule + tracking + daily review (the "simple stack").
- Report: paired cost and BVR differences with cluster-robust inference (scripts/15 estimator) and exact McNemar; no Holm (exploratory). Same on V1 test using the V2-selected rule (V1 has no validation group).

## R6 — operating cost per component (comment 6)
- Wall-clock and peak memory, single process, on the container (CPU model reported): LightGBM training for one retraining time; forecast inference per VM-hour; simulate() per VM for B1, fixed margin, tracking only, DRB (tracking + ADWIN + gate); ADWIN update per VM-hour; per-policy reviews and resizes per VM-month (from released results).
- Median of 5 repetitions on 300 test VMs. Descriptive; hardware-dependent.

---
# Addendum (round 2), written 2026-12-18 14:40 (Asia/Riyadh), before any run. Approved: author message 14:26 ("what needs editing before sending" list, items 1–2).

## R7 — catalogue sensitivity of the decision-change measure (round-2 item 1)
- Same VMs and windows as Table 4 / R2 (test group, natural arm, evaluation window; and all eligible VMs, first vs last trace week). Memory requirement fixed at the allocation and stated.
- Catalogues: C0 registered (15 Dsv5/Esv5 sizes, snapshot prices; must reproduce 4.4% / 5.4%); C1 fine grid: vCPU 1–64 in steps of 1 × memory 2, 4 or 8 GB per vCPU, prices from the registered linear price model (least squares on the snapshot); C2 memory decoupled: vCPU ladder {1, 2, 4, 8, 16, 20, 32, 48, 64}, memory always sufficient (provisioned separately), price linear in vCPU; C3 memory decoupled with vCPU 1–64 in steps of 1.
- Report per catalogue: first-vs-last-week change share, sliding-window any-change share, share whose optimal size equals the memory/lowest floor in both weeks; Wilson and subscription-cluster bootstrap 95% CIs. Descriptive; no decision rule. The paper reports all four, whatever they show.

## R8 — subscription-cluster uncertainty for Table 4 (round-2 item 2)
- Ratio estimator with subscription clusters, 10,000 bootstrap resamples (seed 2026), percentile 95% CI, for: alarm share (detector b, δ = 0.01; natural and injected), first-vs-last change share (natural, injected; test and all-eligible), share of VMs with an alarm and no first-vs-last change, and change share given an alarm.
