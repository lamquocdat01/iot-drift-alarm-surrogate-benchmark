"""H15 · follow-up pilot — shared functions for q1p_v/a/f.py (spec SHA 2e2b2a71…).
IF scores obtained via bench_data.get (cache built with h15lib.load_scores using the PA1 configuration; h15lib not modified)."""
import os, sys, hashlib, platform, warnings
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SPEC = os.path.join(HERE, "..", "P1", "Q1P_SPEC_H15.md")
ALPHA = 0.05; SEED = 20261212; R = 200
EGRID = np.linspace(0.01, 0.99, 99)
CODE = {"UNSW": 1, "CIC": 2}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def load(ds):
    import bench_data
    D = bench_data.get(ds)
    return D


def meta(script):
    import scipy, sklearn, numba
    return {"spec_sha256": "2e2b2a71e351cf407eca1fb23197f2feac12a153bd9bc3e67b90647e4e8e8b0c", "script_sha256": sha(script), "common_sha256": sha(os.path.abspath(__file__)),
            "h15lib_sha256": sha(os.path.join(HERE, "h15lib.py")), "pa1_pilot_sha256": sha(os.path.join(HERE, "pa1_pilot.py")),
            "seed": SEED, "alpha": ALPHA, "R": R,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                         "sklearn": sklearn.__version__, "numba": numba.__version__}}


def sigmas(Sm):
    """σ_day (sd of daily means) and σ_60 (sd of means of complete 60-minute blocks), over monitoring days."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = float(np.std(np.nanmean(Sm, axis=1), ddof=1))
        nd, W = Sm.shape; Y = Sm.reshape(nd, W // 60, 60)
        ok = ~np.isnan(Y).any(axis=2); b = Y.mean(axis=2)[ok]
        s60 = float(np.std(b, ddof=1)) if b.size > 1 else 0.0
    return sd, s60


def icc1(S):
    """ICC(1) one-way ANOVA, group = row (day), replicates = valid columns. NaN if variance is 0."""
    groups = [r[~np.isnan(r)] for r in S]; groups = [g for g in groups if g.size > 0]
    k = len(groups); n = np.array([g.size for g in groups], float); N = n.sum()
    allv = np.concatenate(groups); gm = allv.mean()
    ssb = sum(g.size * (g.mean() - gm) ** 2 for g in groups); ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if k < 2 or N - k < 1: return float("nan")
    msb = ssb / (k - 1); msw = ssw / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    if den <= 0 or (ssb == 0 and ssw == 0): return float("nan")
    return float((msb - msw) / den)


def holds(pis):
    pis = np.asarray(pis, float); k = int((pis >= .5).sum())
    return {"mean_pi": round(float(pis.mean()), 4), "k": k, "n": int(pis.size), "holds_alpha": bool(pis.mean() <= ALPHA and k <= 1)}


@njit(cache=True)
def mixture_first(p, egrid, lthr):
    """Mixture bet multiplied over all elements; returns the first crossing index or -1."""
    lm = np.zeros(egrid.size)
    for t in range(p.size):
        lp = np.log(p[t]); mx = -1e300
        for j in range(egrid.size):
            lm[j] += np.log(egrid[j]) + (egrid[j] - 1.0) * lp
            if lm[j] > mx: mx = lm[j]
        acc = 0.0
        for j in range(egrid.size): acc += np.exp(lm[j] - mx)
        if mx + np.log(acc / egrid.size) >= lthr:
            return t
    return -1


@njit(cache=True)
def mixture_avg_first_day(p, day, egrid, lthr):
    """Averaged version: e_day(ε) = mean of e(ε, p) within the day; multiplied across days; checked at end of day. p in day order.
    Returns the first alarm day (value of the day array), or -1."""
    lm = np.zeros(egrid.size); n = p.size; i = 0
    while i < n:
        d = day[i]; j0 = i
        while i < n and day[i] == d: i += 1
        mx = -1e300
        for g in range(egrid.size):
            e = egrid[g]; s = 0.0
            for u in range(j0, i): s += e * p[u] ** (e - 1.0)
            lm[g] += np.log(s / (i - j0))
            if lm[g] > mx: mx = lm[g]
        acc = 0.0
        for g in range(egrid.size): acc += np.exp(lm[g] - mx)
        if mx + np.log(acc / egrid.size) >= lthr:
            return d
    return -1
