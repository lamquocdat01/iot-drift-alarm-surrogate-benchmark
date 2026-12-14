# PILOT_SPEC_PA1_H15 — PA1 pilot specification, frozen before computation (10-12-2026)
English translation of the hashed specification file `PILOT_SPEC_PA1_H15.md`. SHA-256 of the original (Vietnamese) file: d473ea9ccc0e3e4018046051da121b45fe99cc2896ad47eb8f0c8bb79246caec. The original is available to editors and reviewers on request. Names of people and of software assistants are replaced by role words, references to internal instruction files and to publication planning are omitted, and local folders are replaced by environment-variable names.

In this translation "SDS" denotes the authors' related study of sensor drift (cited in the paper), whose internal code name is omitted.

Every change after hashing is recorded in `PILOT_SPEC_PA1_DEVIATIONS.md`; this file is not edited.

## 0. Nature of the pilot
- This is **exploratory**, not confirmatory. UNSW IoT traces is the **DEV** set. CIC IoT 2022 Active (n = 41) **has already been seen** in the 23-11 confirmation round (`results\confirm_cic_*.json`), so results on CIC in this pilot **may not be called "confirmation"**. True confirmation is reserved for prereg v3 (CIC Idle + the attack bundle not yet opened).
- The α^(1/κ) law is an unproven hypothesis; the pilot tries to refute it with the G-LAW gate written below.
- No new data are downloaded, the attack bundle is not opened, `code\h15lib.py` is not modified, prereg v1/v2 are not modified.

## 1. Common constants
- α = 0.05; ε = 0.92 (power martingale), threshold 1/α = 20. Root seed **20261208**.
- Functions reused from `code\h15lib.py`: `load_scores`, `conformal_p`, `power_first_cross`, `make_stream`, `flat`.
- R = 200 replicates for streams D, E, F, B (and D, E, F of the block CTM). If the estimated time of the R = 200 loop is > 6 hours then R = 100, recorded in DEVIATIONS.
- Random generation: each run uses `np.random.default_rng([20261208, dataset_code, part_code, ord(stream), device_index, r])` with dataset_code UNSW = 1, CIC = 2; part_code κ̂/π = 1, block CTM = 2 (plus L in minutes), positive control = 3. The same rng generates the surrogate and then θ for `conformal_p`.
- Stream A: a single run (r = 0) ⇒ reports only 0/1; the same θ is used for κ̂.

## 2. Datasets and units
| Dataset | Score source | Train / monitoring | Minute window | Exclusion rule | n |
|---|---|---|---|---|---|
| UNSW (DEV) | `load_scores(ntrain=3, root=$H15_ROOT_UNSW, excl_a5=False)` | 3 / 16 days | 0–1440 | act < 10 % (prereg v1 §1); **A5 not applied for the main analysis** | 17 |
| CIC Active | `load_scores(ntrain=5, root=$H15_ROOT_CIC\agg_main, excl_a5=True)` | 5 / 14 days | 540–900 (13:00–19:00 UTC, A14) | act < 10 % + A5 (as in `cic_confirm.py` configuration `main`) | 41 |
- **Choice of interpretation (the study plan was not tight):** the study plan states "UNSW (17 devices, after A5 exclusion)" but A5 on UNSW with 3 training days excludes 4 devices ⇒ 13 remain (`prereg\REGRESSION_v2.txt`). n = 17 is chosen as main because that is the number the study plan states and it matches the main-analysis rule of prereg v1 (A5(a) keeps n = 17); n = 13 (dropping the 4 degenerate devices) is reported alongside as sensitivity. UNSW enters no gate, so this choice does not change PASS/FAIL.

## 3. Step 2 — κ̂ per device
1. Monitoring stream S (n_days × number of window minutes, NaN = minute does not exist). x = flat(S) in order of day then minute; p = conformal_p(x, θ); g_t = log ε + (ε − 1)·log p_t.
2. σ² = sample variance (ddof = 1) of all g_t.
3. Batches: for b ∈ {15, 60, 180} minutes, batch = phase interval [kb, (k+1)b) within **the same day**; only batches with b full valid minutes are used. For b = 1 day, batch = all valid minutes of the day (n_j may differ). No batch falls partly outside the window (the window is divisible by b).
4. κ̂_d(b) = Σ_j n_j (ḡ_j − ḡ)² / ((J − 1)·σ²), with ḡ = mean of all g in the usable batches, J = number of batches. When n_j = b for all j, this formula equals exactly b·Var(batch mean)/σ² (ddof = 1). The weighted form is chosen to handle the 1380-minute day (DST) of UNSW.
5. **Main κ̂ = b = 180 minutes** (pre-specified). b = 15, 60, 1 day reported alongside only (sensitivity).
6. Control: the same computation on one replicate of stream B (r = 0) per device. Expected κ̂ ≈ 1.
7. Stream E of `make_stream` (shuffle minutes within each day, keep day order) is the "stream G" of an internal exploratory note; no new surrogate is written.

## 4. Step 3 — prediction versus observation (G-LAW gate)
1. Observed: π̂_d(S) = fraction of replicates (out of R) in which the power martingale crosses 1/α, S ∈ {D, E, F, B}; π_d(A) ∈ {0, 1}. Stored results (`confirm_cic_*.json`, `s1d1_falsealarm.json`) have only 5 seeds ⇒ not enough for R = 200 ⇒ **rerun**.
2. Prediction: π_pred,d = min(1, α^(1/κ̂_d)) with the main κ̂ (stream A); κ̂ = 0 ⇒ π_pred = 0. Main comparison: π_pred,d versus π̂_d(D).
3. Decomposition table: π̄ by A, D, F, E, B; differences D − F (phase alignment), F − E (within-day dependence once phase alignment is removed), E − B (day effect).
4. **G-LAW gate** (on CIC n = 41 only). PASS when **all simultaneously**:
   - (L1) Spearman(π_pred, π̂(D)) ≥ 0.5;
   - (L2) MAE = mean_d |π_pred,d − π̂_d(D)| ≤ 0.20;
   - (L3) median κ̂(B) ∈ [0.8; 1.25];
   - (L4) π̄(B) ≤ α + MC error, with MC error ≔ 2·√(α(1−α)/(R·n)) (≈ 0.0048 with R = 200, n = 41). The pooled binomial form under the assumption π = α is chosen because this is the error of π̄(B) itself when the null is true;
   - (L5) π̄(E) ≤ 0.20. If π̄(E) > 0.20: record **"day effect dominates"** and G-LAW = FAIL even if (L1)–(L4) pass.
   Spearman with ties: average ranks (scipy.stats.spearmanr). If π_pred or π̂(D) is constant over all 41 devices then Spearman is undefined ⇒ (L1) FAIL.
5. Reported alongside, not in the gate: (L1)–(L5) on UNSW (n = 17 and n = 13); (L1), (L2) with κ̂ at b = 15, 60, 1 day.
6. Formulas are not changed after seeing the numbers. Other forms (if tried) are recorded in the POST-HOC section.

## 5. Step 4 — block CTM (G-FIX gate); dropped if step 1 concludes INTERNAL OVERLAP
1. L ∈ {15, 60, 180 minutes, 1 day}; the window is split into Q = W/L contiguous phase blocks (UNSW W = 1440 ⇒ Q = 96, 24, 8, 1; CIC W = 360 ⇒ Q = 24, 6, 2, 1).
2. Block statistic Y_{j,q} = mean anomaly score over the valid minutes of the block; a block with no valid minutes is dropped (not in the sequence, not in the reference).
3. Block p-value: iterate over monitoring days j in order, within a day iterate q = 1…Q. Reference of (j, q) = {Y_{i,q}: i is a training day} ∪ {Y_{i,q}: i is a monitoring day before j} (**same phase q**). p = (#{ref > Y} + θ·(#{ref = Y} + 1))/(|ref| + 1), θ ~ U(0,1) — exactly the formula of `conformal_p`, only changing the unit to blocks and restricting the reference by phase, with training days added as the study plan requires.
4. Streams: A, D, E, F (R = 200 for D, E, F). Surrogates are applied to monitoring days as in `make_stream`. **Choice of interpretation:** for E and F (transformations within each day) the same transformation is applied to the training days too, because otherwise training blocks keep the phase structure while monitoring blocks do not, and the reference would no longer follow the same law under the null of that stream; for A, D the training days are kept intact (D only permutes the order of monitoring days; the reference is a set, so training order has no effect).
5. Power martingale ε = 0.92 on the block p sequence, threshold 1/α.
6. **"Holds α" criterion**, quoted verbatim from prereg v1 §1 (`prereg\PREREG_H15.md`):
   > - **"Holds α"** ≔ π̄ ≤ α **and** k ≤ 1 (CP lower bound ≤ α). α = 0.05.
   with π_d = fraction of replicates with an alarm for device d (in prereg v1 the mean over 5 seeds; here over R replicates), π̄ = mean of π_d, k = #{d: π_d ≥ 0.5}.
7. **G-FIX gate.** PASS if at least one L ∈ {15, 60, 180 minutes} achieves "holds α" on stream D in **both** UNSW (n = 17) **and** CIC (n = 41). If only L = 1 day passes (on both datasets): record **"the fix only remains at day level"** (not counted as new). If no L passes: FAIL.
8. Preliminary power (descriptive, no gate), for each L that achieves "holds α" on D in both datasets (if no L < 1 day passes then run for L = 1 day if the day passes): baseline = stream D (R_pc = 20 replicates/device, seeds per section 1), add δ·σ_d to every minute from the 3rd monitoring day (index 2) to the end; σ_d = sample standard deviation of the daily means of monitoring stream A; δ ∈ {1, 2, 4}. Report: P(alarm before the injection day), P(alarm after injection), median delay (in number of blocks and in minutes, counted from the first block after injection, only over alarms after injection). Corresponding T1 floor: with ν = number of same-phase blocks before injection (= training days + 2), minimum number of days m* = min{m: α·C(ν+m, m) ≥ 1} (T1, null exchangeable across days within each phase), converted to blocks = (m* − 1)·Q + 1 and to minutes. T3 requires ρ > 0 and Δ, which are not present in this setting ⇒ record "not applicable".

## 6. Step 1 — internal overlap check with SDS
Read §2 of the theory note of the authors' related sensor-drift study (read only). Answer (a), (b), (c) in the report. If (a) = yes or (b) no longer differs ⇒ **INTERNAL OVERLAP**, drop section 5.

## 7. Outputs
- New scripts: `code\pa1_*.py`. Results: `results\pa1_pilot_*.json`, `results\pa1_gates.json` (gates, thresholds, values, SHA-256 of this specification file and of `code\h15lib.py`).
- Report: `P1\PILOT_PA1_H15.md` ≤ 2 pages. Any number that cannot be reproduced from the JSON is not put in the report.
