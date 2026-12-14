"""H15 · pilot M1 (P1\\M1_SPEC_H15.md, SHA a22bcf22…) — run the 8 detectors keeping ALL alarm times.
Reproduces exactly the call order and RNG consumption of bench_lib.run_all; does not modify bench_*.py / h15lib.py / pa1_pilot.py.
Alarm time = day*W + minute (block detectors: end of block), as in run_all.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bench_lib as B  # noqa: E402
from h15lib import flat  # noqa: E402
from pa1_pilot import transform_days  # noqa: E402

DETS = B.DETS


def run_full(Str_raw, Sg, kind, rng, ks_seed, h, Q_day=1, extra_Q=None):
    """As bench_lib.run_all, return dict det -> int64 array of alarm times (day*W + minute)."""
    nd, W = Sg.shape
    x = flat(Sg); dd, mm = B.flat_pos(Sg); res = {}
    tpos = lambda al: (dd[al].astype(np.int64) * W + mm[al].astype(np.int64)) if al.size else np.zeros(0, np.int64)
    for nm in ("ADWIN", "PageHinkley", "HDDM_A", "HDDM_W"):
        res[nm] = tpos(B.river_alarms(nm, x))
    res["KSWIN"] = tpos(B.kswin_alarms(x, ks_seed))
    tr = flat(Str_raw); mu = float(tr.mean()); sd = float(tr.std(ddof=1)) if tr.size > 1 else 0.0
    res["CUSUM"] = tpos(B.cusum_alarms(x, mu, sd, h))
    res["CTM_power"] = tpos(B.ctm_power_alarms(x, rng))
    Tr = transform_days(Str_raw, kind, rng) if kind in ("E", "F") else Str_raw
    al, pos = B.ctm_block_alarms(Tr, Sg, Q_day, rng); Lmin = W // Q_day
    res["CTM_day"] = (pos[al, 0].astype(np.int64) * W + (pos[al, 1].astype(np.int64) + 1) * Lmin - 1) if al.size else np.zeros(0, np.int64)
    if extra_Q is not None:
        al, pos = B.ctm_block_alarms(Tr, Sg, extra_Q, rng); Lm = W // extra_Q
        res[f"CTM_block{Lm}"] = (pos[al, 0].astype(np.int64) * W + (pos[al, 1].astype(np.int64) + 1) * Lm - 1) if al.size else np.zeros(0, np.int64)
    return res


def first_tuple(t, W):
    """(alarm count, first-alarm day, first-alarm minute) as in run_all."""
    if t.size == 0: return (0, -1, -1)
    return (int(t.size), int(t[0] // W), int(t[0]))
