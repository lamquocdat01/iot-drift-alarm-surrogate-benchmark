# Why drift alarms fire on clean IoT traffic — code, specifications and results

Release `v1.0-jisa` accompanies the manuscript of the same title.

Reproduction package for the paper *Why drift alarms fire on clean IoT traffic: a surrogate-ladder benchmark of eight detectors*. License: MIT (see `LICENSE`). The package contains no traffic data; the three datasets are public (see "Data").

## Contents

| Folder | What |
|---|---|
| `code/` | All analysis code. `pilot_aggregate.py` (UNSW per-minute aggregates), `cic_aggregate.py` + `cic_confirm.py` (CIC per-minute aggregates), `s1d2_main.py` (CESNET scores), `h15lib.py` (Isolation-Forest scores, surrogate streams), `ctm_lib.py` (conformal p-values and martingales), `bench_*` (benchmark), `m1_*` (placebo pilot), `pa1_*` (block-martingale pilot, repairs 1–2), `q1p_*` (repairs 3–5 and the diagnostic), `r3_run.py` (post hoc and sensitivity analyses), `s1c2_selfcheck.py` (simulation checks of Supplement S6), `design_numbers.py` (dataset sizes, dates and constants quoted in the paper), `jisa_figs.py` (Figures 1 and 2 of the paper, redrawn from the result files at print width), `reproduce_*` (checks below) |
| `results/` | Every result file used in the paper (`bench_*`, `m1_*`, `pa1_*`, `q1p_*`, `r3_*`, `s1c2_selfcheck.json`, `design_numbers.json`) and the per-run summaries `bench_raw_*.npz`, `m1_raw_*.npz` |
| `P4/`, `P1/` | Output folders of `bench_tables.py` and `m1_tables.py`: `P4/numbers_bench.json`, `P1/numbers_m1.json` and the published Figure 1 (`P4/fig/fig1_ladder_published.png`) used by Check 1 |
| `specs/` | English translations of the hashed specifications and of their deviation logs (benchmark, placebo pilot, repairs 3–5, block-martingale pilot). Each translation states the SHA-256 of the hashed original; the originals are available to editors and reviewers on request. `R3_ADDENDUM_SPEC.md` (written in English, hash in `R3_ADDENDUM_SPEC.sha256`) specifies the post hoc analyses. Where the translations speak of registration ("prereg v1/v2" refers to the two design specifications), they mean that a document was hashed before the run; no specification was lodged with an external registry |
| `SHA_MAP.md` | SHA-256 of each script as recorded in the result files and as shipped here, with an AST check (see below) |

**What differs from the scripts that produced the results.** Comments, docstrings and human-readable strings were translated into English, default data folders were made relative (they are overridden by the same environment variables), and where a script recorded the hash of its own specification the hash expression is replaced by the literal hash it produced. `SHA_MAP.md` lists, for every script, whether the syntax tree with docstrings removed and string constants masked is identical to the original. The result files were produced by the original scripts; their text fields (notes, rules, verdict words) were translated by a script that leaves every number unchanged.

## Environment

Python 3.11.9 and the pinned packages: `python -m venv venv`, then `venv/Scripts/python -m pip install -r requirements.txt` (Linux/macOS: `venv/bin/python`).

## Check 1 — tables and figure from the result files (no data needed)

`cd code` and `python -I reproduce_from_json.py`. This rebuilds the surrogate-ladder table (Table 2), the component table with bootstrap intervals (Table 3) and Figure 1 and compares them with `results/bench_summary.json` and with the figure written by the benchmark run (`P4/fig/fig1_ladder_published.png`). The paper shows the same data redrawn with larger fonts by `jisa_figs.py`. Expected: `120/120` and `96/96` cells match and `RESULT: MATCH`. With the pinned package versions the maximum pixel difference to the published PNG is 0; other matplotlib versions can give small pixel differences, which do not affect the table check.

## Check 2 — rerun one detector on UNSW (needs the UNSW aggregate)

Set `H15_ROOT_UNSW` to the folder containing `agg_1min.npz` and `H15_CACHE` to a writable folder, then `cd code` and `python -I reproduce_ph_unsw.py 200 7` (R = 200 replications, 7 processes). This fits the Isolation-Forest scores again and reruns Page–Hinkley on all five rungs with the benchmark seeds, comparing per-device alarm probabilities with `results/bench_UNSW_PageHinkley.json` and `results/bench_summary.json`. Expected: `RESULT: MATCH`.

## Check 3 — rebuild the UNSW aggregate from the public captures

This check needs the raw UNSW CSV files, which were not available on the authors' machine when this release was prepared, so it has **not** been run for this release (Checks 1 and 2 were run in a fresh environment with the pinned versions). Download the daily CSV files of the UNSW IoT traces (`YY-MM-DD.csv.zip`, 23 September to 11 October 2016) into `$H15_DATA/UNSW_IoT_traces/csv/`, run `python -I pilot_aggregate.py`, and compare the SHA-256 of `$H15_DATA/UNSW_IoT_traces/agg_1min.npz` with `results/bench_summary.json` → `data_sha256.UNSW`. The CIC aggregate is built from the benign *Active* captures with `cic_aggregate.py` followed by `cic_confirm.py`; the CESNET scores with `s1d2_main.py`.

## Full reruns

| Step | Command (from `code/`) | Notes |
|---|---|---|
| Benchmark | `python -I bench_run.py UNSW CIC CESNET`, then `python -I bench_tables.py` | about 4 h on 7 processes (`BENCH_WORKERS`); per-task results go to `$H15_CACHE/bench_parts` |
| Placebo pilot | `python -I m1_regress.py`, `python -I m1_run.py`, `python -I m1_tables.py` | about 2.2 h on 7 processes (`M1_WORKERS`) |
| Repairs 3–5 | `python -I q1p_v.py`, `q1p_a.py`, `q1p_f.py`, `q1p_gates.py` | |
| Repairs 1–2 | `python -I pa1_pilot.py`, `pa1_gates.py` | data under `$H15_DATA/UNSW_IoT_traces` and `$H15_DATA/CIC_IoT_2022/agg_main` |
| Post hoc analyses | `python -I r3_run.py e1 e2 e4 e5 e6` | `R3_WORKERS` processes; E4 takes about 45 min on 7 processes. E3 (nested surrogates) is implemented but was stopped at its time budget and is not reported (`specs/R3_ADDENDUM_DEVIATIONS.md`) |
| Design numbers | `python -I design_numbers.py` | |
| Paper figures | `python -I jisa_figs.py` | from `P4/numbers_bench.json` and `P1/numbers_m1.json` |

Environment variables: `H15_ROOT_UNSW`, `H15_ROOT_CIC`, `H15_ROOT_CESNET` (data folders), `H15_CACHE` (score cache and per-task results), `H15_DATA` (parent folder used by the aggregation and pilot scripts).

## Data

- UNSW IoT traces (Sivanathan et al.), <https://iotanalytics.unsw.edu.au/iottraces.html>.
- CIC IoT Dataset 2022 (Dadkhah et al.), <https://www.unb.ca/cic/datasets/iotdataset-2022.html>: benign captures only.
- CESNET-TimeSeries24, <https://doi.org/10.5281/zenodo.13382427>.

The SHA-256 of every input file is recorded in `results/bench_summary.json` (`data_sha256`).

## Known limitation of the result files

For CESNET, three of the 322 series share a name with another series, so the per-device dictionary `pi_by_device` in `results/bench_CESNET_*.json` holds 319 entries. The summary fields of the same files (`mean_pi`, `k`, `decomp`) were computed from all 322 series, and `reproduce_from_json.py` uses those for CESNET.
