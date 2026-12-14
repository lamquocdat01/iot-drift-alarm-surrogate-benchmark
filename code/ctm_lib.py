"""CTM monitors (ii) mixture and (iii) e-CUSUM — copied verbatim from pilot_run.py / s1d1_main.py so they can be imported without re-running the scripts."""
import numpy as np
from numba import njit


@njit(cache=True)
def mixture_first_cross(p, egrid, thr):
    lm = np.zeros(egrid.size); lthr = np.log(thr)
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
def cusum_first_cross(p, eps, thr):
    lg = 0.0; lthr = np.log(thr)
    for t in range(p.size):
        lg = max(lg, 0.0) + np.log(eps) + (eps - 1.0) * np.log(p[t])
        if lg >= lthr:
            return t
    return -1
