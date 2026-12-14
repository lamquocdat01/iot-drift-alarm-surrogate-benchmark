"""Shared H15 functions (from S1b). pilot_run.py is kept unchanged as the frozen pilot version."""
import os, numpy as np
from numba import njit
from scipy.stats import beta
from sklearn.ensemble import IsolationForest

ALPHA = 0.05; EPS = 0.92; MIN_ACT = 0.10
# Parameterisation (A12). Defaults reproduce UNSW exactly as in the frozen v1.
#   H15_DATASET : subfolder of the dataset root containing agg_1min.npz (X[dev,day,minute,feat], mask[day,minute], days, names)
#   H15_NTRAIN  : number of training days (default 3 = v1; prereg v2 uses 5, sensitivity 3/7)
#   H15_EXCL_A5 : "1" => additionally exclude devices with no traffic in train or constant IF score on train (prereg v2 §3)
DATASET = os.environ.get("H15_DATASET", "UNSW_IoT_traces")
NTRAIN = int(os.environ.get("H15_NTRAIN", "3"))
EXCL_A5 = os.environ.get("H15_EXCL_A5", "0") == "1"
ROOT = os.path.join(os.environ.get("H15_DATA", "data"), DATASET)


def load_scores(ntrain=None, root=None, excl_a5=None):
    """Return dict: names, days, mask, scores[dev] = (n_days,1440) IF scores (NaN = missing minute), excluded.
    Defaults (no environment variables) match pilot/v1."""
    ntrain = NTRAIN if ntrain is None else ntrain
    root = ROOT if root is None else root
    excl_a5 = EXCL_A5 if excl_a5 is None else excl_a5
    d = np.load(os.path.join(root, "agg_1min.npz"))
    X, mask, days, names = d["X"], d["mask"], list(d["days"]), list(d["names"])
    act = (X[..., 0] > 0)[:, mask].mean(axis=1)
    keep = [i for i in range(len(names)) if act[i] >= MIN_ACT]
    excluded = {names[i]: "act<10%" for i in range(len(names)) if i not in keep}
    sc = {}
    for di in keep:
        F = np.log1p(X[di])
        if excl_a5 and not (X[di, :ntrain, :, 0][mask[:ntrain]] > 0).any():
            excluded[names[di]] = "A5:no_traffic_train"; continue
        iso = IsolationForest(n_estimators=200, random_state=0).fit(F[:ntrain][mask[:ntrain]])
        s = np.full((len(days), 1440), np.nan); s[mask] = -iso.score_samples(F[mask])
        if excl_a5 and np.ptp(s[:ntrain][mask[:ntrain]]) == 0:
            excluded[names[di]] = "A5:const_score_train"; continue
        sc[names[di]] = s
    return {"names": [n for n in names if n in sc], "days": days, "mask": mask, "scores": sc, "excluded": excluded, "ntrain": ntrain}


@njit(cache=True)
def conformal_p(s, theta):
    n = s.size
    order = np.argsort(s, kind="mergesort")
    rank = np.empty(n, np.int64); r = 0
    for k in range(n):
        if k > 0 and s[order[k]] != s[order[k - 1]]:
            r += 1
        rank[order[k]] = r + 1
    m = r + 1; tree = np.zeros(m + 1, np.int64); p = np.empty(n)
    for t in range(n):
        q = rank[t]; le = 0; i = q
        while i > 0:
            le += tree[i]; i -= i & (-i)
        lt = 0; i = q - 1
        while i > 0:
            lt += tree[i]; i -= i & (-i)
        p[t] = ((t - le) + theta[t] * (le - lt + 1)) / (t + 1)
        i = q
        while i <= m:
            tree[i] += 1; i += i & (-i)
    return p


@njit(cache=True)
def power_first_cross(p, eps, thr):
    lm = 0.0; lthr = np.log(thr)
    for t in range(p.size):
        lm += np.log(eps) + (eps - 1.0) * np.log(p[t])
        if lm >= lthr:
            return t
    return -1


def make_stream(S, kind, rng):
    """S (nd,1440). A real; B full shuffle; C shuffle within phase across days; D day permutation;
    E shuffle within each day, keeping day order; F rotate each day by a random offset (keeps within-day dependence, breaks phase alignment)."""
    nd, T = S.shape
    if kind == "A": return S.copy()
    if kind == "B":
        f = S.ravel().copy(); rng.shuffle(f); return f.reshape(S.shape)
    if kind == "C":
        o = S.copy()
        for m in range(T): o[:, m] = S[rng.permutation(nd), m]
        return o
    if kind == "D": return S[rng.permutation(nd)].copy()
    if kind == "E":
        o = S.copy()
        for j in range(nd): o[j] = S[j, rng.permutation(T)]
        return o
    if kind == "F":
        o = S.copy()
        for j in range(nd): o[j] = np.roll(S[j], int(rng.integers(T)))
        return o
    raise ValueError(kind)


def cp(k, n):
    return (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)))


def flat(S):
    s = S.ravel(); return s[~np.isnan(s)]
