# H15 pilot specification (blocks V, A, F) · written 12-12-2026 before computing new numbers
English translation of the hashed specification file `Q1P_SPEC_H15.md`. SHA-256 of the original (Vietnamese) file: 2e2b2a71e351cf407eca1fb23197f2feac12a153bd9bc3e67b90647e4e8e8b0c. The original is available to editors and reviewers on request. Names of people and of software assistants are replaced by role words, references to internal instruction files and to publication planning are omitted, and local folders are replaced by environment-variable names.

In this translation "SDS" denotes the authors' related study of sensor drift (cited in the paper), whose internal code name is omitted.

Definition source: an internal exploratory note, sections 1, 3 (rows PB1, PB2, PB3) and 6.
**Exploratory.** UNSW and CIC Active **have both already been seen** (pilot S1a, S1d.1, CIC confirmation 23-11, PA1 10-12). There is no blind set. Do not open the CIC attack packages, do not run CIC Idle, do not download data.
Seed 20261212 · α = 0.05 · R = 200 · this specification is hashed with SHA-256 → `Q1P_SPEC_H15.sha256`; afterwards every change is recorded in `Q1P_SPEC_DEVIATIONS.md`.

## 0. SDS duplication check (step 0; read §2–3 of the theory note of the authors' related sensor-drift study)
| Block | Consequence / renaming of SDS Theorem 1 / 1(b) / 2? | Quote from SDS in the sentence |
|---|---|---|
| A (within-day contrast) | **No.** SDS Th.1/1(b): parametric e-process exp(λY − λ²Y²/2) on block sums, requires symmetry (B1), gap g ≥ m or β-mixing, null = drift within tolerance. Block A: conformal rank p-value of the contrast (block − day median) compared at the same phase across days, null = days exchangeable, no symmetry, no gap; the validity of the within-day product version is a HYPOTHESIS (precisely the point where SDS Th.1 needs the gap). Th.2 (α allocation by epoch, FDR) is not related | "blocking with gap g ≥ m (or β-mixing, penalty (L−1)β(g)) restores the validity of the sequential test under autocorrelation" (Th.1, 1(b)); the within-day e-value averaging version must be described as a different way of avoiding the assumption of independence between adjacent blocks |
| F (cross-device rank) | **No.** SDS Th.2/Proposition 0 is an allocation of the α level over many sensors/epochs (lifecycle FDR), it does not produce a p-value; block F produces a p-value from the **cross-device** rank of the self-standardised daily residual, null = devices exchangeable after device-specific location–scale standardisation | If the combined paper discusses false-alarm control over the whole device fleet: cite SDS Th.2 / Proposition 0 (lifecycle FDR over sensor–epoch pairs); do not claim α allocation as a contribution |
Conclusion: **no block is a DUPLICATE** ⇒ run all of V, A, F.

## 1. Data and common conventions (as PA1, `pa1_pilot.CFG`)
| Set | Path | Train (ν_IF) | Phase window W | Monitoring days | Devices | Exclusions |
|---|---|---|---|---|---|---|
| UNSW | `$H15_ROOT_UNSW\agg_1min.npz` (SHA ffaa5711…) | 3 days | minutes 0–1440 (W = 1 440) | 16 | **17** | act < 10 %; A5 is **not** applied (as PA1, prereg v1); sensitivity n = 13 drops the 4 A5 devices (constant scores) |
| CIC Active | `$H15_ROOT_CIC\agg_main\agg_1min.npz` (SHA 2a164502…) | 5 days | minutes 540–900 (W = 360) | 14 | **41** | act < 10 %, A5, gateway per A17 (already applied in agg) |
- Score = per-minute Isolation Forest from `h15lib.load_scores` (unmodified). All computations below use only the monitoring days, except where "train" is stated.
- **σ_day(d)** = standard deviation (ddof 1) of the daily means over the monitoring days (as PA1).
- **σ_60(d)** = standard deviation (ddof 1) of the 60-minute block means (blocks with no missing minutes) over the monitoring days. *Choice:* the scale of the 60-minute cluster is set by the 60-minute block unit itself.
- **60-minute cluster +δσ:** each iteration draws a start minute s ~ uniform on {0, …, W − 60}, fixed across the days of the iteration; add δ·σ_60(d) to minutes s … s + 59 of every day that has the cluster. *Choice:* random start minute, not aligned to block boundaries (the attacker does not know the block grid).
- **Day-level shift +δσ_day:** add δ·σ_day(d) to every minute of the shifted days (as PA1/S1D1).
- Days "from monitoring day 3" = monitoring-day index 2 (0-based) onward.
- **"Holds α"** = π̄ ≤ α **and** k ≤ 1, k = #{devices with π_d ≥ 0.5} (prereg v1 §1). π_d = fraction of iterations with ≥ 1 alarm in the monitoring period; stream A (real) is **one** run (fixed seed), so π_d(A) ∈ {0, 1}.
- **Per-device ICC** (shared with BENCH_SPEC): one-way ANOVA, group = monitoring day, replicate = valid minute; ICC(1) = (MSB − MSW)/(MSB + (n₀ − 1)MSW), n₀ = (N − Σn_j²/N)/(k − 1). Computed for (i) the score, (ii) the exceedance indicator 1{score > Q_{0.95} pooled over all monitoring minutes of the device}. Zero variance (constant score / constant indicator) ⇒ ICC undefined (NaN), excluded from the median, the number of NaN devices is reported. Negative ICC is not truncated to 0.
- Surrogate streams: `h15lib.make_stream` (A, D, E, F). Do not modify `h15lib.py`, `pa1_pilot.py` (only import functions).

## 2. Block V — variance components + per-day threshold (PB2) · `code\q1p_v.py`
1. ICC(score), ICC(indicator) per device; report median, min, max per set (n = 17 and n = 13 for UNSW; n = 41 CIC).
2. **Per-day threshold rule:** q_j = the 1 − α quantile of the minutes of day j under the *inverted CDF* definition (order statistic number ⌈(1 − α)n_j⌉, so the fraction of minutes > q_j is ≤ α). τ_ν = max_{j ≤ ν} q_j over the **first** ν monitoring days. Nominal guarantee when days are exchangeable: P(FPR of a new day ≤ α) ≥ ν/(ν + 1).
3. **Forward-in-time check:** calibrate on monitoring days 1…ν, evaluate on every later day; FPR_j = fraction of minutes of day j with score > τ_ν. Device coverage = fraction of evaluation days with FPR_j ≤ α; **set coverage = mean over devices**. ν = 5 primary; additionally report ν ∈ {3, 7, 10}.
   Reported alongside (not gated): (a) naive threshold = the 1 − α quantile (inverted CDF) of **all pooled minutes** of the first ν days, with the same forward-in-time check; (b) coverage under day permutation (R = 200 permutations, same rule) to compare forward-in-time with exchangeable.
4. **Cluster detection:** on each evaluation day (ν = 5), add a 60-minute cluster +δσ_60 (δ ∈ {1, 2, 4}; R = 200 start minutes); TPR = fraction of the 60 minutes of the cluster with score > τ_5. Device cluster detection = mean over days and iterations; **set = mean over devices**. The gate uses δ = 4.
5. **Stopping condition (= FAIL), verbatim from section 3:** forward-in-time coverage of the ν = 5 threshold (nominal 0.83) < 0.70 in either of the two sets; **or** that threshold detects the 60-minute +4σ cluster < 0.50 (*choice:* "in either of the two sets", parallel to the coverage condition); **or** the median ICC of the exceedance indicator < 0.01 in both sets. None of the conditions occurs ⇒ **PASS**. The gate is computed on n = 17 (UNSW) and n = 41 (CIC); n = 13 is only a sensitivity analysis.

## 3. Block A — within-day contrast (PB1) · `code\q1p_a.py`
1. L = 60 minutes (Q = W/60: UNSW 24, CIC 6). Y[j, q] = block mean (`pa1_pilot.block_stats`). **Contrast** C[j, q] = Y[j, q] − median_q Y[j, ·] (median of that same day, NaN dropped).
2. p-value: `pa1_pilot.block_pvals` on C — compared at the same phase q with the train days (transformed as in PA1 for E/F) and the earlier monitoring days; upper tail, randomised on ties.
3. **Mixture betting:** grid ε = {0.01; 0.02; …; 0.99} (99 points), uniform weights, e(ε) = ε·p^{ε−1}.
   - **Main version (product):** wealth W(ε) = product of e over all valid blocks in order (day, phase); alarm when mean_ε W(ε) ≥ 1/α (`ctm_lib.mixture_first_cross`).
   - **Secondary version (average):** each day e_day(ε) = mean_q e(ε, p_{j,q}); W(ε) = product of e_day over days; checked at the end of each day, alarm when mean_ε W(ε) ≥ 1/α.
4. Streams A (1 run), D, E, F (R = 200). π̄, k, holds α as in §1.
5. **Positive control:** background = stream D (R = 200 per device), 60-minute cluster +δσ_60 repeated daily from monitoring day 3, δ ∈ {1, 2, 4}. **P(alarm ≤ 2 days)** = fraction of iterations whose first alarm falls on monitoring day 3 or 4 (after the day-3 cluster has started); **P(alarm before cluster)** = first alarm before the first phase block touched by the day-3 cluster (average version: alarm on day 1–2). Mean over devices. Stated in advance: **blind to whole-day level shifts** (the contrast cancels uniform level shifts; power ≈ α by design, not tested).
6. **Stop** (verbatim): the product version does not hold α on D in either of the two sets **and** the average version has P(alarm ≤ 2 days | cluster +4σ) < 0.50; or π̄(A) > 0.10 in either of the two sets.
   **PASS:** one version (the same version for both sets) simultaneously holds α on D, has π̄(A) ≤ 0.10, and has P(alarm ≤ 2 days | +4σ) ≥ 0.50 with P(alarm before cluster) ≤ 0.05, in both sets. Otherwise ⇒ **FAIL** (additionally record "stopping condition did/did not occur").

## 4. Block F — cross-device rank (PB3) · `code\q1p_f.py`
1. m[d, t] = daily mean (window W) for every day (train + monitoring). Self-standardised residual for monitoring day t: z[d, t] = (m[d, t] − mean(m[d, :t]))/sd(m[d, :t], ddof 1), reference = train days + earlier monitoring days (*choice:* the same reference as the block CTM of PA1). sd = 0: z = 0 if m equals the mean, ±∞ by sign otherwise.
2. Daily cross rank: p[d, t] = (#{d′: z[d′, t] > z[d, t]} + U·#{d′: z[d′, t] = z[d, t]})/N, U ~ uniform (including d itself) — upper tail.
3. Each device: mixture betting as in §3.3 over the monitoring days; alarm when ≥ 1/α.
4. Stream A (1 run) and D = **the same permutation of monitoring days for all devices** (R = 200; *choice:* keeps the common shock of each day, only destroys the temporal order). E, F (within-day shuffling) do not change daily means ⇒ not run.
5. Positive control: background D; target device d* in turn every device, add +δσ_day(d*) to every monitoring day from day 3; R = 200 per target; δ ∈ {1, 2, 4}. **P(alarm ≤ 3 days)** = fraction of iterations in which d* first alarms on monitoring day 3, 4 or 5; also report P(d* alarms before day 3). Mean over d*.
6. **Stop (= FAIL), verbatim:** π̄(A) > 0.15 in either of the two sets; or does not "hold α" on D (in either of the two sets); or CIC: P(alarm ≤ 3 days | +4σ_day on one device) < 0.50. No condition ⇒ **PASS**.

## 5. Non-gated diagnostic · in `code\q1p_v.py`
Per-minute power CTM ε = 0.92 (`h15lib.conformal_p` + `power_first_cross`, threshold 1/α) on the monitoring scores after: (0) unchanged; (a) subtracting the daily mean; (b) per-day standardisation (subtract the mean, divide by the daily sd; sd = 0 ⇒ 0); (c) conversion to within-day rank /(n_j + 1) (ties = average rank). Stream A (1 run), D and E (R = 200). Reading: (a) alarms disappear ⇒ the day effect is location; only (b) removes them ⇒ scale; only (c) removes them ⇒ shape.

## 6. Decision rule (written in advance)
- **PASS opens the planned follow-up line of work** when block V PASS **and** (block A PASS **or** block F PASS) ⇒ the PA4 benchmark becomes one section of the planned follow-up line of work, not written up separately.
- Only V PASS ⇒ V is merged into the PA4 benchmark write-up.
- No block PASS ⇒ the PA4 benchmark is written up as is.
- (A or F PASS while V FAIL: not covered by the rule in section 6 of that note ⇒ record as is, treat as "the planned follow-up line of work is not opened", report to a reviewer.)

## 7. Time, outputs, honesty rules
- Estimate the run time before the R = 200 loop; > 8 hours ⇒ R = 100, record in DEVIATIONS.
- Outputs: `results\q1p_<V|A|F>_<UNSW|CIC>.json`, `results\q1p_gates.json` (thresholds, values, PASS/FAIL, specification SHA, script SHA, data SHA, library versions).
- Do not change thresholds, L, primary ν, R after seeing the numbers. Do not drop devices outside the rule of §1. Numbers not in the JSON do not go into the report. Do not call it "first".
