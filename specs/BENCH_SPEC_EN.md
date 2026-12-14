# BENCH_SPEC H15 — benchmark PA4 (8 detectors × surrogate ladder × 3 datasets) · written 12-12-2026, before running the benchmark
English translation of the hashed specification file `BENCH_SPEC_H15.md`. SHA-256 of the original (Vietnamese) file: fbfaf7df9157d32f7409b61f3010d4da64dfe6e30ff2fb1f33bb4d0a69eb302b. The original is available to editors and reviewers on request. Names of people and of software assistants are replaced by role words, references to internal instruction files are omitted, and local folders are replaced by environment-variable names.

Written **after** hashing `P1\Q1P_SPEC_H15.md` (2e2b2a71…, 15:19:17 ICT) and **after** the DEV pass (section 9); SHA-256 hash → `BENCH_SPEC_H15.sha256`; afterwards every change is recorded in `BENCH_SPEC_DEVIATIONS.md`. Seed 20261211. α = 0,05.
**Nature:** the benchmark is **descriptive with pre-registered hypotheses**, not independent confirmation: UNSW and CIC Active were already looked at in S1a/S1d.1/the 23-11 confirmation/PA1; CESNET was already looked at in S1d.2.

## 0. Questions (fixed)
On the **clean** anomaly-score streams of UNSW, CIC Active and CESNET-TimeSeries24: (Q1) how often does each detector alarm on each rung A, D, F, E, B; (Q2) which part of the alarms follows the day effect (E − B), short-range dependence (F − E), phase alignment (D − F); (Q3) is there any detector that holds α on the real stream while still having power on the positive control within 14 days.

## 1. Competitors (abstracts read 12-12; one line per paper)
| Paper | What they did | Not done / where this paper differs |
|---|---|---|
| Iovine, Ziffer, Della Valle, arXiv 2611.33424 — abstract read on arxiv.org 12-12 | Benchmark framework for drift detectors with a definition of "drift observability and alarm semantics", finite detection window, repeated alarms; 10 detectors × 9 learners × 16 datasets | The abstract does not mention network/IoT traffic, CTM/anytime-valid, or separating the sources of false alarms on clean streams into day effect / short-range dependence / phase alignment. This paper: real clean streams + surrogate ladder to attribute false alarms to mechanisms |
| Vaarandi & Guerra-Manzanares, NAD-CD, 10.1016/j.jisa.2026.104663 — abstract **could not be read** 12-12 (DOI → redirect page; Crossref has no abstract); used the analyst's literature notes (abstract read 22-11) | NIDS alert dataset of 1,5 years for concept drift in SOC alert classification; compares adaptation approaches | Does not measure false alarms of drift detectors on clean streams, no surrogate ladder, no CTM. This paper: the object is a monitor on per-IoT-device anomaly scores, not an alert classifier |
| Escudero Garcia & DeCastro-Garcia, 10.1016/j.jisa.2025.104120 — abstract **could not be read** 12-12 (as above); literature notes 22-11 | Conformal prediction for pseudo-labelling and online model updating under concept drift in cybersecurity; results "inconsistent across datasets and models" | Conformal is used for labelling, not sequential testing/alarm monitoring; does not separate the day effect. This paper: alarm frequency of monitors (including CTM) on clean traffic and its origin |
| (Context) Han et al., arXiv 2610.07038 | Sample spacing for autocorrelation due to overlapping labels | That fix **does not apply** to the day-effect mechanism (do not write "contrary to") |

## 2. Data and common inputs
| Dataset | Scores | Time unit | Train / reference | Monitoring | Units |
|---|---|---|---|---|---|
| UNSW | per-minute IF, `h15lib.load_scores` (ntrain 3, no A5; as PA1) | minute, window 0–1440 | 3 days | 16 days × 1 440 = 23 040 points | 17 devices (n = 13 sensitivity, dropping 4 devices with constant A5 scores) |
| CIC Active | per-minute IF (ntrain 5, A5, gateway A17; as PA1) | minute, phase window 540–900 | 5 days | 14 days × 360 = 5 040 points | 41 devices |
| CESNET-TS24 | hourly IF, cache `s1d2_scores.npz` (322 "ok" series of S1d.2) | hour, 24 hours/day | days 112–139 (28 days, = D_REF of S1d.2) | days 140–279 (140 days × 24 = 3 360 points; last day missing 2 hours) | 322 series (276 institution + 46 IP) |
- New cache files `bench_scores_<dataset>.npz` next to the data; source SHA: UNSW ffaa5711…, CIC 2a164502…, CESNET 0e2ca8b4…
- Note on the wording "UNSW (17 devices, after A5)": 17 is the count after the act < 10 % rule; A5 does not apply to UNSW (PA1, prereg v1); n = 13 is sensitivity.
- Every detector receives **the same raw IF scores** of the monitoring stream (river does not receive p-values), in time order, NaN points dropped. Detectors start fresh at the beginning of the monitoring period.

## 3. Detectors (8, fixed — no additions, no removals after hashing)
| # | Detector | Settings (verbatim) |
|---|---|---|
| 1 | ADWIN | `river.drift.ADWIN()` river 0.27.0 defaults: delta = 0.002, clock = 32, max_buckets = 5, min_window_length = 5, grace_period = 10 |
| 2 | KSWIN | `river.drift.KSWIN` algorithm defaults: alpha = 0.005, window_size = 100, stat_size = 30, window = None; **seed** (default None = random) set = iteration index r (stream A: 0) for reproducibility. Run with the numba version `bench_lib.kswin_alarms` that reproduces exactly the windows, RNG `random.Random(seed).sample`, threshold p ≤ 0.005 ⇔ 30·D ≥ 14 (the exact p of ks_2samp 30/30 depends only on D), condition st > 0.1, reset at the step after an alarm; DEV: **matches river alarm by alarm on 12/12 streams** (reason: river KSWIN ≈ 57 s/UNSW stream ⇒ ≈ 270 hours) |
| 3 | Page-Hinkley | `river.drift.PageHinkley()`: min_instances = 30, delta = 0.005, threshold = 50.0, alpha = 0.9999, mode = "both" |
| 4 | HDDM_A | `river.drift.binary.HDDMA()`: drift_confidence = 0.001, warning_confidence = 0.005, two_sided_test = False. Receives IF scores ∈ (0, 1) (Hoeffding bound valid on [0, 1]) |
| 5 | HDDM_W | `river.drift.binary.HDDMW()`: drift_confidence = 0.001, warning_confidence = 0.005, lambda_val = 0.05, two_sided_test = False |
| 6 | Two-sided CUSUM | z = (x − μ_tr)/σ_tr, μ_tr, σ_tr (ddof 1) = the device's train scores (σ_tr = 0 ⇒ z = 0 when x = μ_tr, ±10⁶ otherwise); S⁺ = max(0, S⁺ + z − k), S⁻ = max(0, S⁻ − z − k), k = 0,5; alarm when S⁺ ≥ h or S⁻ ≥ h, then set S⁺ = S⁻ = 0. **h**: one-sided ARL₀ by Siegmund ARL₁(h) = (e^{2kb} − 2kb − 1)/(2k²), b = h + 1,166; two-sided 1/ARL₂ = 2/ARL₁; set ARL₂ = 1/(1 − (1 − α)^{1/N}) (probability of an alarm within N steps = α under the geometric approximation, N = nominal number of monitoring points). h: UNSW 11,849 (N = 23 040), CIC 10,329 (N = 5 040), CESNET 9,924 (N = 3 360) |
| 7 | CTM power | `h15lib.conformal_p` + power martingale ε = 0,92, threshold 1/α, reference = the earlier monitoring points |
| 8 | CTM block L = 1 day | `pa1_pilot.block_stats/block_pvals` Q = 1 (daily mean compared with the train days + earlier monitoring days), power ε = 0,92, threshold 1/α; train days transformed as in PA1 for E/F, kept unchanged for A/D/B |
- **Counting alarms:** river resets itself after an alarm (count every alarm); CUSUM resets; CTM (7, 8): wealth is reset to 1 after each threshold crossing (to count alarms; π_d uses only the first alarm).

## 4. Surrogate ladder and quantities
- Stream A (real, 1 time), D, F, E, B from `h15lib.make_stream` on the matrix monitoring days × W. R = **200** (UNSW, CIC); CESNET **R = 100** (pre-registered rule: 100 if the estimated CESNET wall-clock time ≤ 3 hours, otherwise 50; DEV estimates 3,7 CPU hours ⇒ ≈ 0,5 wall-clock hours on 8 processes).
- π_d = fraction of iterations with ≥ 1 alarm in the monitoring period; π̄ = mean over devices; k = #{π_d ≥ 0,5}. Mean number of alarms per device-day = (number of alarms / number of monitoring days), averaged over iterations and devices.
- Three component differences (as PA1, on π̄): **D − F** (phase alignment), **F − E** (short-range dependence), **E − B** (day effect); A − D reported alongside. 95 % CI by bootstrap over devices (2 000 resamples, seed 0).
- **"Holds α"** = π̄ ≤ α **and** k ≤ 1 (prereg v1 §1).
- **Per-device ICC**: exactly the definition of `Q1P_SPEC_H15.md` §1 (one-way ANOVA, group = monitoring day; scores). UNSW/CIC: **reuse** the values of block V (`results\q1p_V_<dataset>.json`); CESNET: computed within the benchmark with the same definition (replicate = hour). Report Spearman(ICC_d, π_d(A)) for each detector × dataset (NaN ICC dropped; constant π_d(A) ⇒ NaN); report Spearman(ICC_d, π_d(D)) alongside.
- Report the distribution of π_d across devices (do not write "same effect size" for 0,559/0,552; only "the qualitative ordering repeats" if the numbers show that).

## 5. Positive control (UNSW, CIC; all detectors; background = stream D)
- R_pc = 50 iterations per device × δ ∈ {1, 2, 4} × two forms:
  - **Sustained level shift**: + δ·σ_day(d) on every point from monitoring day 3 (σ_day as in PA1/Q1P §1).
  - **60-minute burst**: + δ·σ_60(d) over 60 minutes starting at minute s ~ uniform {0…W − 60} (fixed across days within an iteration), repeated daily from monitoring day 3 (σ_60 as in Q1P §1).
- Quantities: **P(alarm after injection)** = fraction of iterations whose first alarm is at/after the first injected point; **P(alarm before)** = first alarm before the injected point; **median delay** (monitoring minutes, from the first injected point to the first alarm, over the alarms after injection). Averaged over devices. Block detectors alarm at the end of the block.
- Add **CTM block L = 180 minutes** (Q = 2) on CIC: run on the A/D/E/F/B ladder (R = 200) and the two-form positive control (suspected to have no power).

## 6. Pre-registered hypotheses (each one line PASS/FAIL; computed on n = 17 UNSW, n = 41 CIC)
- **B1:** ≥ 6/8 detectors have π̄(A) > 2α = 0,10 on **both** UNSW and CIC.
- **B2:** for ≥ 6/8 detectors, (E − B) > (F − E) **and** (E − B) > (D − F) on **both** UNSW and CIC (compared on π̄, no test).
- **B3:** no detector both holds α on stream A of **both** UNSW and CIC and has P(alarm after injection) ≥ 0,8 at δ = 4σ on stream D of **both** datasets. *Choice made:* "has power" if reached in **the level-shift form or the burst form** (either form counts; makes B3 harder to PASS).
- **B4 (CESNET):** the "fails diagnostic" stratum has higher π̄(A) than the "passes" stratum for ≥ 6/8 detectors: one-sided Fisher exact test (fails > passes) on the 2×2 table (alarm/no alarm on stream A × stratum), level 0,05 after Holm across the 8 detectors. **Stratum** = the **weekly** periodicity diagnostic of S1d.2 (`pass_week`: passes 40, fails 282), because the daily-periodicity stratum is empty (0/322, already known from S1d.2).

## 7. Running, outputs
- `code\bench_lib.py` (detectors), `bench_data.py` (cache), `bench_dev.py` (DEV), `bench_run.py` (parallel run on 8 processes), `bench_tables.py` (tables, figures, hypotheses). Do not modify `h15lib.py`, `pa1_pilot.py`.
- Time rule: estimate > 12 wall-clock hours ⇒ R = 100 for UNSW/CIC, record in DEVIATIONS; > 24 hours ⇒ STOP. DEV estimates a total of ≈ 20,5 CPU hours (UNSW 9,8; CIC 2,4; CESNET 3,7; PC 4,6) ≈ 3 wall-clock hours on 8 processes ⇒ keep R = 200.
- `results\bench_<dataset>_<detector>.json` + `results\bench_summary.json` (spec SHA, code SHA, data SHA, library versions, seed 20261211).
- Tables 1–4, Figure 1 (black and white, two panels UNSW/CIC) → `P4\tables\*.tex`, `P4\fig\*.pdf`, every number via `P4\numbers_bench.json`.

## 8. Honesty rules
Negative results are reported verbatim (if B1/B2 FAIL, state it clearly, do not change the hypotheses). Do not choose detector parameters after looking at the numbers. Do not drop devices outside the rule of §2. Do not call it "the first". Numbers not in the JSON do not enter the report.

## 9. DEV numbers (label **DEV**, run before hashing; `results\bench_dev.json`)
| Detector | UNSW stream A, R = 20: π̄ (k), n = 17 |
|---|---|
| ADWIN | 0,706 (12) |
| KSWIN | 0,679 (12) |
| Page-Hinkley | 0,588 (10) |
| CUSUM | 1,000 (17) |
Time for 8 detectors/stream: UNSW 2,58 s, CIC 0,27 s, CESNET 0,10 s. KSWIN numba matches river on 12/12 streams (6 UNSW, 6 CIC). The detector list and hypotheses are **not** changed after DEV.
