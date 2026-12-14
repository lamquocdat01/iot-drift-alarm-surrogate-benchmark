# M1 SPEC H15 — pilot "structured background + placebo" for the drift-detector benchmark · written 13-12-2026, BEFORE computing
English translation of the hashed specification file `M1_SPEC_H15.md`. SHA-256 of the original (Vietnamese) file: a22bcf226da6af3bfd8131a4dc45658b65710c7713599579b7d08fbe11c53746. The original is available to editors and reviewers on request. Names of people and of software assistants are replaced by role words, references to internal instruction files are omitted, and local folders are replaced by environment-variable names.

Gate source: an internal exploratory note (section 3, row M1). Competitors: the analyst's literature notes. SHA-256 hash → `M1_SPEC_H15.sha256`; after that every change is logged in `M1_SPEC_DEVIATIONS.md`. Seed **20261213**. α = 0.05.
**Nature:** exploratory. UNSW and CIC Active have both already been looked at (S1a → benchmark PA4). Backgrounds D and B already have baseline alarm figures in the benchmark (Table 1), so conditions (a), (b) are partly predictable — **the gate is kept unchanged, not relaxed**.

## 1. Detectors, sets, scores (fixed)
- **8 detectors**, exactly the implementation and parameters of `P4\BENCH_SPEC_H15.md` §3 (SHA fbfaf7df…): ADWIN, KSWIN (seed = r), Page-Hinkley, HDDM_A, HDDM_W (river 0.27.0 defaults), two-sided CUSUM (h as in the benchmark: UNSW 11.849; CIC 10.329), CTM power ε = 0.92, CTM block L = 1 day. CTM 180 minutes on CIC is **not** one of the 8 detectors of the gate (reported alongside if available, not ranked).
- **Sets:** UNSW (17 devices, rule act < 10 %, as in the benchmark; n = 13 sensitivity) and CIC Active (41; A5, A17). **Scores:** per-minute IF, benchmark cache `$H15_CACHE\bench_scores_<set>.npz` (UNSW W = 1440, 3 training days, 16 monitoring days; CIC W = 360, 5 training days, 14 monitoring days).
- Implementation: call the functions of `bench_lib.py` (river_alarms, kswin_alarms, cusum_alarms, ctm_power_alarms, ctm_block_alarms, flat_pos) in **exactly the call order and RNG consumption of `bench_lib.run_all`**, but keep **all** alarm times (run_all returns only the first alarm). Do not modify `bench_*.py`, `h15lib.py`, `pa1_pilot.py`.

## 2. Background, injection, pairing
- **Background:** D (whole-day permutation) and B (full shuffle) from `h15lib.make_stream` on the monitoring-day × W matrix.
- **Injection** (as in benchmark §5), starting on monitoring day 3 (day index 2):
  - **Sustained level shift** (the **main** form for the gate): + δ·σ_day(d) at every point from day 3; change point = 2·W.
  - **60-minute burst** (reported alongside): + δ·σ_60(d) on minutes [s, s + 60) of every day from day 3; change point = 2·W + s.
  - σ_day, σ_60 = `bench_run.sigmas` on the real (unshuffled) monitoring days. δ ∈ {0, 1, 2, 4}; **δ = 0 is the placebo: same change point, data unchanged.**
- **Pairing:** for device d, background b, run r: `rng_p = default_rng([20261213, code, ord(b), d, r])` → background stream = make_stream(Sm, b, rng_p), then s = rng_p.integers(0, W − 60 + 1). Use the **same** background stream and s for all four δ and both forms. Detector RNG (CTM) `rng_d = default_rng([20261213, code, ord(b), d, r, 1])`, created anew for each (form, δ) ⇒ same random numbers for every δ. KSWIN seed = r. At δ = 0 the two forms have the same data ⇒ run once, evaluate against the change point of each form.
- **R_pc = 50** runs/device/background. Estimate the time beforehand; > 12 wall-clock hours ⇒ R = 30, log in DEVIATIONS.

## 3. Metrics (W_win = 1 monitoring day = W minute points of the within-day window)
Alarm time t = (day)·W + (minute within window) of the point that triggers the alarm (NaN minutes skipped); block detectors alarm at the end of the block (as in the benchmark).
- **TDR_W(δ; background)** of a device = fraction of runs with ≥ 1 alarm in [change point, change point + W). Readiness at the change point: **all 8 detectors restart themselves after every alarm** (river resets internally; CUSUM sets S± = 0; the two CTMs set wealth = 1) ⇒ by the readiness rule they are treated as always ready, every run is counted (note: KSWIN needs 100 points to fill its window after a reset, the daily CTM needs the day to end — no run is excluded).
- **FAR(background)** = fraction of runs with ≥ 1 alarm in [change point − W, change point) (independent of δ because the detectors are causal; computed on δ = 0, checked with δ = 4).
- **ΔTDR(δ)** = TDR_W(δ; background) − TDR_W(0; background), paired; averaged over devices; 95 % bootstrap CI over devices (2000, seed 0).
- Set aggregate = mean over devices (n = 17 UNSW, 41 CIC).

## 4. Rankings (level-shift form, δ = 4)
- **rank-B** = order the 8 detectors by TDR_W(4; B)·(1 − FAR(B)) (descending).
- **rank-D** = order by ΔTDR(4) on background D.
- Ties: average rank; **Kendall τ-b** (scipy) between the two score vectors of the 8 detectors. If one vector is constant ⇒ τ undefined (NaN) ⇒ (c) **does not occur** (cannot be > 0.50), stated explicitly.
- **Secondary rankings (from the analyst's literature notes, not part of the gate):** (i) detection F1 in the style of 2606.07789: per run TP = 1 if ≥ 1 alarm in [change point, change point + W); FP = number of alarms in the monitoring period outside that window (repeated alarms within the window are not counted); per device P = ΣTP/(ΣTP + ΣFP) (0 if no alarm), Rc = ΣTP/R, F1 = 2·P·Rc/(P + Rc); mean over devices. (ii) M1 in the style of 2611.33424: TDR·P·(1 − MTD/W), MTD = mean delay from the change point to the first alarm within the window. Each secondary ranking is computed on background B (δ = 4) and on background D by the attributable part (metric(δ = 4) − metric(δ = 0)); descriptive τ-b reported.

## 5. Gate G-M1 (verbatim from the exploratory note, §3; STOP if ONE of the three occurs)
- (a) < 4/8 detectors have TDR_W(0; D) ≥ 0.20 on **both sets**;
- (b) < 4/8 detectors have [TDR_W(0; D) − TDR_W(0; B)] ≥ 0.15 on **both sets**;
- (c) Kendall τ between rank-B and rank-D > 0.50 on **either of the two sets**.
- **PASS** when none of the conditions occurs. Injection form of the gate: level shift.
- *Chosen reading of "on both sets":* a detector is counted when the condition holds on UNSW **and** on CIC (same reading as B1 of the benchmark); counts per individual set reported alongside.
- Prediction recorded in the exploratory note (HYPOTHESIS): (a) is likely to fail on CIC.

## 6. Regression before computing (mandatory)
With benchmark seed 20261211 and the positive-control procedure of `bench_run.task` (background D, level shift, δ = 4, R_pc = 50), the M1 run function recomputes P(alarm after injection) and P(alarm before injection) per the benchmark definition; it must **match exactly** `results\bench_summary.json` (table3, level, "4") for **Page-Hinkley and CTM power on both UNSW and CIC**; the other 6 detectors reported alongside. Mismatch ⇒ STOP.

## 7. Outputs
`code\m1_lib.py`, `m1_regress.py`, `m1_run.py`, `m1_tables.py`; `results\m1_regress.json`, `results\m1_<set>_<detector>.json`, `results\m1_gates.json` (thresholds, values, PASS/FAIL per condition, spec SHA, script, data); raw `results\m1_raw_<set>.npz`; per-task parts in `$H15_CACHE\m1_parts\`. Tables M1-1, M1-2 (+ secondary: burst form, secondary rankings) → `P1\m1_tables\*.tex`; Figure M1 (8 panels, backgrounds D and B, including δ = 0, black and white) → `P1\m1_fig\`; all numbers via `P1\numbers_m1.json`.

## 8. Honesty rules
Do not change thresholds, W, the main injection form, the ranking metrics, or R after seeing the numbers. Do not drop detectors or devices outside the rule of §1. Negative results reported verbatim. Numbers not in the JSON do not enter the report. Do not call it "the first". Other analyses (different W, burst form for the gate, n = 13) only in the POST-HOC section, without changing the gate conclusion.
