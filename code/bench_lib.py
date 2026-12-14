"""H15 · PA4 benchmark — detector library (the 8 detectors of P4\\BENCH_SPEC_H15.md).
Does not modify h15lib.py / pa1_pilot.py: only imports functions.
- river 0.27.0, default parameters: ADWIN, PageHinkley, HDDM_A, HDDM_W (river called directly).
- KSWIN: numba version reproducing EXACTLY the river.drift.KSWIN algorithm (window 100, sample 30, alpha 0.005, st > 0.1,
  full reset at the step after an alarm, RNG = random.Random(seed).sample as in river); alarm-by-alarm match checked by kswin_selfcheck().
- Two-sided CUSUM on scores standardised by train, k = 0.5, h from the Siegmund approximation for the nominal ARL0.
- CTM power ε = 0.92 (h15lib) and block CTM L = 1 day (pa1_pilot.block_pvals), restarted after each alarm to count alarms.
"""
import os, sys, random, math
import numpy as np
from numba import njit
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from h15lib import conformal_p, make_stream, flat  # noqa: E402
from pa1_pilot import block_stats, block_pvals, transform_days  # noqa: E402

ALPHA = 0.05; EPS = 0.92
DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]


# ---------------- river ----------------
def river_alarms(name, x):
    from river import drift
    from river.drift import binary
    d = {"ADWIN": drift.ADWIN, "PageHinkley": drift.PageHinkley, "HDDM_A": binary.HDDMA, "HDDM_W": binary.HDDMW}[name]()
    out = []
    for t, v in enumerate(x):
        d.update(float(v))
        if d.drift_detected:
            out.append(t)
    return np.array(out, np.int64)


# ---------------- KSWIN (numba, matches river) ----------------
_KS_W, _KS_S, _KS_A = 100, 30, 0.005
_IDX_CACHE = {}


def kswin_idx(seed, n):
    """Index sequence random.Random(seed).sample(range(70), 30) — exactly the call made by river.KSWIN."""
    key = seed
    have = _IDX_CACHE.get(key)
    if have is not None and have.shape[0] >= n:
        return have
    r = random.Random(seed); m = max(n, 1)
    a = np.array([r.sample(range(_KS_W - _KS_S), _KS_S) for _ in range(m)], np.int8)  # 0..69; int8 to reduce memory
    if len(_IDX_CACHE) > 24: _IDX_CACHE.clear()  # 12-12: old cap 400 × int64 ≈ 2.2 GB/process ⇒ machine ran out of memory
    _IDX_CACHE[key] = a
    return a


def _ks_dcrit():
    """Smallest k (D = k/30) such that the exact p of ks_2samp(30, 30) ≤ 0.005 — p depends only on D."""
    for k in range(1, 31):
        a = np.arange(30.0); b = a + k  # D = k/30
        st, p = stats.ks_2samp(a, b, method="auto")
        assert abs(st - k / 30) < 1e-12
        if p <= _KS_A and st > 0.1:
            return k
    raise RuntimeError


KS_KCRIT = _ks_dcrit()


@njit(cache=True)
def _ks_k(a, b):
    """n·D (integer) of the two-sample KS with sizes 30/30, ties handled as in scipy (cdf side='right' at every pooled point)."""
    sa = np.sort(a); sb = np.sort(b); n = sa.size
    best = 0; i = 0; j = 0
    while i < n or j < n:
        if j >= n or (i < n and sa[i] < sb[j]): v = sa[i]
        else: v = sb[j]
        while i < n and sa[i] <= v: i += 1
        while j < n and sb[j] <= v: j += 1
        d = abs(i - j)
        if d > best: best = d
    return best


@njit(cache=True)
def _kswin_run(x, idx, kcrit):
    W = 100; S = 30; buf = np.empty(W); ln = 0; ptr = 0; det = False
    out = np.empty(x.size, np.int64); c = 0
    a = np.empty(S); b = np.empty(S)
    for t in range(x.size):
        if det:
            ln = 0; ptr = 0; det = False
        if ln < W:
            buf[ln] = x[t]; ln += 1
        else:
            for u in range(W - 1): buf[u] = buf[u + 1]
            buf[W - 1] = x[t]
        if ln >= W:
            for u in range(S):
                a[u] = buf[idx[ptr, u]]; b[u] = buf[W - S + u]
            ptr += 1
            k = _ks_k(a, b)
            if k >= kcrit and k > 3:  # st > 0.1  <=>  k/30 > 0.1  <=>  k >= 4
                det = True; out[c] = t; c += 1
    return out[:c]


def kswin_alarms(x, seed):
    x = np.ascontiguousarray(x, float)
    return _kswin_run(x, kswin_idx(seed, x.size), KS_KCRIT)


def kswin_selfcheck(streams, seeds):
    """Compare alarm by alarm with river.drift.KSWIN(seed=s). Return number of matching streams / total."""
    from river import drift
    ok = 0
    for x, s in zip(streams, seeds):
        d = drift.KSWIN(seed=s); ref = []
        for t, v in enumerate(x):
            d.update(float(v))
            if d.drift_detected: ref.append(t)
        ok += bool(np.array_equal(np.array(ref, np.int64), kswin_alarms(x, s)))
    return ok, len(streams)


# ---------------- CUSUM ----------------
def siegmund_arl(h, k=0.5):
    b = h + 1.166
    return (math.exp(2 * k * b) - 2 * k * b - 1) / (2 * k * k)


def cusum_h(N, alpha=ALPHA, k=0.5):
    """h such that the two-sided ARL0 = 1/(1 − (1 − α)^(1/N)), with 1/ARL2 = 2/ARL1 (Siegmund)."""
    target2 = 1.0 / (1.0 - (1.0 - alpha) ** (1.0 / N)); target1 = 2 * target2
    lo, hi = 0.0, 60.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if siegmund_arl(m, k) < target1: lo = m
        else: hi = m
    return hi


@njit(cache=True)
def _cusum_run(z, h, k):
    sp = 0.0; sm = 0.0; out = np.empty(z.size, np.int64); c = 0
    for t in range(z.size):
        sp = max(0.0, sp + z[t] - k); sm = max(0.0, sm - z[t] - k)
        if sp >= h or sm >= h:
            out[c] = t; c += 1; sp = 0.0; sm = 0.0
    return out[:c]


def cusum_alarms(x, mu, sd, h, k=0.5):
    if sd > 0:
        z = (x - mu) / sd
    else:
        z = np.where(x == mu, 0.0, np.sign(x - mu) * 1e6)
    return _cusum_run(np.ascontiguousarray(z, float), h, k)


# ---------------- CTM ----------------
@njit(cache=True)
def _power_all(p, eps, thr):
    lm = 0.0; lthr = np.log(thr); out = np.empty(p.size, np.int64); c = 0
    for t in range(p.size):
        lm += np.log(eps) + (eps - 1.0) * np.log(p[t])
        if lm >= lthr:
            out[c] = t; c += 1; lm = 0.0
    return out[:c]


def ctm_power_alarms(x, rng):
    p = conformal_p(np.ascontiguousarray(x, float), rng.uniform(size=x.size))
    return _power_all(p, EPS, 1 / ALPHA)


def ctm_block_alarms(Str, Sg, Q, rng):
    """Str (ntr,W) training days (transformed), Sg (nm,W) stream. Return (alarm block indices, pos (n,2) = (day, phase))."""
    Ytr, Ym = block_stats(Str, Q), block_stats(Sg, Q)
    p, pos = block_pvals(Ytr, Ym, rng.uniform(size=Ym.size))
    return _power_all(p, EPS, 1 / ALPHA), pos


# ---------------- position utilities ----------------
def flat_pos(S):
    """(day, minute) of each element of flat(S) (NaN dropped), in row order."""
    d, m = np.nonzero(~np.isnan(S)); return d, m


def run_all(Str_raw, Sg, kind, rng, ks_seed, h, Q_day=1, extra_Q=None):
    """Run the 8 detectors on one stream. Str_raw = raw training days (used for CUSUM μ, σ and the day-CTM reference);
    Sg = monitoring stream (after make_stream). Return dict det -> (alarm count, first-alarm day, first-alarm minute (day*W + minute) or -1)."""
    nd, W = Sg.shape
    x = flat(Sg); dd, mm = flat_pos(Sg); res = {}

    def pack(al):
        if al.size == 0: return (0, -1, -1)
        t = int(al[0]); return (int(al.size), int(dd[t]), int(dd[t]) * W + int(mm[t]))
    for nm in ("ADWIN", "PageHinkley", "HDDM_A", "HDDM_W"):
        res[nm] = pack(river_alarms(nm, x))
    res["KSWIN"] = pack(kswin_alarms(x, ks_seed))
    tr = flat(Str_raw); mu = float(tr.mean()); sd = float(tr.std(ddof=1)) if tr.size > 1 else 0.0
    res["CUSUM"] = pack(cusum_alarms(x, mu, sd, h))
    res["CTM_power"] = pack(ctm_power_alarms(x, rng))
    Tr = transform_days(Str_raw, kind, rng) if kind in ("E", "F") else Str_raw
    al, pos = ctm_block_alarms(Tr, Sg, Q_day, rng)
    Lmin = W // Q_day
    res["CTM_day"] = (0, -1, -1) if al.size == 0 else (int(al.size), int(pos[al[0], 0]), int(pos[al[0], 0]) * W + (int(pos[al[0], 1]) + 1) * Lmin - 1)
    if extra_Q is not None:
        al, pos = ctm_block_alarms(Tr, Sg, extra_Q, rng); Lm = W // extra_Q
        res[f"CTM_block{Lm}"] = (0, -1, -1) if al.size == 0 else (int(al.size), int(pos[al[0], 0]), int(pos[al[0], 0]) * W + (int(pos[al[0], 1]) + 1) * Lm - 1)
    return res
