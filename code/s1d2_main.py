"""S1d.2 — CESNET-TimeSeries24 (unlabelled operational traffic), per amendment A6 (H3′, H3″, H5′) + A7 (EXPLORATORY drift).
Run: python code/s1d2_main.py [--limit N] [--stage scores|rules|all]
IF scores cached at %H15_DATA%/CESNET_TimeSeries24/s1d2_scores.npz.
"""
import os, sys, json, time, glob, platform, argparse
import numpy as np, pandas as pd, scipy, sklearn, numba
from math import lgamma, log, comb
from numba import njit
from scipy import stats
from sklearn.ensemble import IsolationForest

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from h15lib import conformal_p, power_first_cross, cp
from ctm_lib import mixture_first_cross, cusum_first_cross

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--stage", default="all")
ARGS = ap.parse_args()
DS = os.path.join(os.environ.get("H15_DATA", "data"), "CESNET_TimeSeries24")
EXT = os.path.join(DS, "ext"); RES = os.path.join(HERE, "..", "results")
ALPHA = 0.05; LTHR = log(1 / ALPHA); EPS = 0.92; EGRID = np.linspace(0.01, 0.99, 99)
NH = 6718; H_TRAIN = 4 * 168
D_DIAG = (28, 140); D_REF = (112, 140); D_MON = (140, 280)          # days (0-based, half-open)
W_DIAG = (4, 20); W_MON = (20, 40)                                   # weeks
KS = [1, 2, 4, 8, 24]; SEEDS = [0, 1, 2, 3, 4]
t0 = time.time()
SUF = f"_lim{ARGS.limit}" if ARGS.limit else ""


def log_(*a):
    print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)


# ---------------- 1. series selection + scores ----------------
def series_list():
    inst = sorted(glob.glob(os.path.join(EXT, "institutions", "agg_1_hour", "*.csv")))
    ips = sorted(glob.glob(os.path.join(EXT, "ip_addresses_sample", "agg_1_hour", "*.csv")))
    pick = np.random.default_rng(20261122).choice(len(ips), 500, replace=False)
    return [("inst", p) for p in inst] + [("ip", ips[i]) for i in sorted(pick)]


def score_series(path):
    df = pd.read_csv(path)
    X = np.full((NH, df.shape[1] - 1), np.nan)
    idx = df["id_time"].to_numpy(); ok = (idx >= 0) & (idx < NH)
    cols = [c for c in df.columns if c != "id_time"]
    V = df[cols].to_numpy(float)
    for j, c in enumerate(cols):
        if c.startswith(("n_", "sum_")): V[:, j] = np.log1p(np.maximum(V[:, j], 0))
    X[idx[ok]] = V[ok]
    miss = float(np.isnan(X).any(axis=1).mean())
    s = np.full(NH, np.nan)
    if miss > 0.10: return s, miss, "missing>10%"
    have = ~np.isnan(X).any(axis=1); tr = have.copy(); tr[H_TRAIN:] = False
    if tr.sum() < 24: return s, miss, "train<24h"
    iso = IsolationForest(n_estimators=200, random_state=0).fit(X[tr])
    s[have] = -iso.score_samples(X[have])
    if np.nanmax(s[:H_TRAIN]) == np.nanmin(s[:H_TRAIN]): return s, miss, "train_score_constant"
    return s, miss, "ok"


CACHE = os.path.join(DS, f"s1d2_scores{SUF}.npz")
if os.path.exists(CACHE) and ARGS.stage != "scores":
    z = np.load(CACHE, allow_pickle=True); NAMES, KIND, S, MISS, STATUS = list(z["names"]), list(z["kind"]), z["S"], z["miss"], list(z["status"])
else:
    L = series_list()
    if ARGS.limit: L = L[:ARGS.limit // 2] + L[-(ARGS.limit - ARGS.limit // 2):]
    NAMES, KIND, S, MISS, STATUS = [], [], [], [], []
    for i, (kd, p) in enumerate(L):
        s, m, st = score_series(p)
        NAMES.append(os.path.basename(p)[:-4]); KIND.append(kd); S.append(s); MISS.append(m); STATUS.append(st)
        if i % 100 == 0: log_("score", i, len(L))
    S = np.array(S); MISS = np.array(MISS)
    np.savez_compressed(CACHE, names=NAMES, kind=KIND, S=S, miss=MISS, status=STATUS)
log_("series", len(NAMES), {k: STATUS.count(k) for k in set(STATUS)})
if ARGS.stage == "scores": sys.exit(0)
OK = [i for i, st in enumerate(STATUS) if st == "ok"]


# ---------------- 2. cycle statistics ----------------
def day_mat(s):  # (280, 24) hourly; day 279 lacks the last 2 hours
    a = np.full(280 * 24, np.nan); a[:NH] = s; return a.reshape(280, 24)


def week_mat(s):
    a = np.full(40 * 168, np.nan); a[:NH] = s; return a.reshape(40, 168)


def blocks(M, K):
    w = M.shape[1] // K
    with np.errstate(all="ignore"):
        return np.stack([np.nanmean(M[:, b * w:(b + 1) * w], axis=1) for b in range(K)], axis=1)


def clean(Y):
    return Y[~np.isnan(Y).any(axis=1)]


def cleanv(Y, nref):
    """Drop NaN cycles; returns (Y, effective ν = number of remaining reference cycles)."""
    m = ~np.isnan(Y).any(axis=1); return Y[m], int(m[:nref].sum())


# ---------------- 3. fast rank-LR (log) ----------------
@njit(cache=True)
def lcomb(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


@njit(cache=True)
def rank_lr_logw(Y, ks, logw):
    """log wealth Σ_k w_k M^{(k)}_t, t = 1..n. Y (n,K); ks 1-based. Same as dayblock_rank.rank_lr_wealth (checked below)."""
    n, K = Y.shape; out = np.full(n, -np.inf)
    for i in range(ks.size):
        k = ks[i]; lw = logw[i]
        mx = np.full(K, -np.inf)
        for b in range(K):
            for j in range(k - 1): mx[b] = max(mx[b], Y[j, b])
        mn = np.full(K, np.inf); alive = True
        for t in range(1, n + 1):
            if t < k:
                v = lw
            else:
                if alive:
                    for b in range(K):
                        mn[b] = min(mn[b], Y[t - 1, b])
                        if mn[b] <= mx[b]: alive = False
                v = lw + K * lcomb(t, t - k + 1) if alive else -np.inf
            o = out[t - 1]
            if v > -np.inf:
                out[t - 1] = max(o, v) + np.log1p(np.exp(-abs(o - v))) if o > -np.inf else v
    return out


@njit(cache=True)
def slide_logw(Y, ks, logw, w):
    """EXPLORATORY: sliding reference — M^{(k)}_t = C(w+m, m)·1{min Y[k..t] > max Y[k−w..k−1]} (K = 1)."""
    n = Y.shape[0]; out = np.full(n, -np.inf)
    for i in range(ks.size):
        k = ks[i]; lw = logw[i]
        if k - 1 - w < 0: continue
        mx = -np.inf
        for j in range(k - 1 - w, k - 1): mx = max(mx, Y[j, 0])
        mn = np.inf; alive = True
        for t in range(1, n + 1):
            if t < k: v = lw
            else:
                if alive:
                    mn = min(mn, Y[t - 1, 0])
                    if mn <= mx: alive = False
                v = lw + lcomb(w + t - k + 1, t - k + 1) if alive else -np.inf
            o = out[t - 1]
            if v > -np.inf:
                out[t - 1] = max(o, v) + np.log1p(np.exp(-abs(o - v))) if o > -np.inf else v
    return out


def first_t(lw):
    h = np.where(lw >= LTHR - 1e-12)[0]; return int(h[0]) + 1 if h.size else -1


def ru(Y, nu):
    if nu < 1 or Y.shape[0] <= nu: return -2  # cannot be evaluated
    n = Y.shape[0]; ks = np.arange(nu + 1, n + 1); return first_t(rank_lr_logw(Y, ks, np.full(ks.size, -log(ks.size))))


def ro(Y, k):
    if k < 2 or Y.shape[0] < k: return -2
    return first_t(rank_lr_logw(Y, np.array([k]), np.zeros(1)))


def ror(Y, k, U):
    if k < 2 or Y.shape[0] < k: return -2
    lw = rank_lr_logw(Y, np.array([k]), np.zeros(1)); n = lw.size
    h = np.where(lw[:n - 1] >= LTHR - 1e-12)[0]
    if h.size: return int(h[0]) + 1
    return n if lw[n - 1] > log(U / ALPHA) else -1


# check agreement with the reference implementation
from dayblock_rank import rank_lr_wealth
_r = np.random.default_rng(1)
for _ in range(30):
    Yt = _r.standard_normal((12, 2)); Yt[8:] += 3 * _r.random()
    w = {k: 1 / 11 for k in range(2, 13)}
    a = np.log(np.maximum(rank_lr_wealth(Yt, w), 1e-300)); b = rank_lr_logw(Yt, np.arange(2, 13), np.full(11, -log(11)))
    assert np.allclose(np.where(np.isinf(b), np.log(1e-300), b), a, atol=1e-9), (a, b)
log_("rank_lr_logw matches dayblock_rank.rank_lr_wealth (30 cases)")


# ---------------- 4. diagnostics ----------------
def lag1_p(y, rng, B=2000):
    r1 = np.corrcoef(y[:-1], y[1:])[0, 1]
    perm = np.array([np.corrcoef(q[:-1], q[1:])[0, 1] for q in (rng.permutation(y) for _ in range(B))])
    return (1 + np.sum(np.abs(perm) >= abs(r1))) / (B + 1)


def diagnose(y, wd, rng):
    m = ~np.isnan(y); y = y[m]
    if y.size < 8 or np.ptp(y) == 0: return None
    ps = [stats.spearmanr(np.arange(y.size), y).pvalue, lag1_p(y, rng)]
    if wd is not None:
        wd = wd[m]; ps.insert(1, stats.kruskal(*[y[wd == d] for d in range(7)]).pvalue)
    return [float(p) for p in ps], [float(q) for q in stats.false_discovery_control(ps, method="bh")]


# ---------------- 5. drift (A7) ----------------
def tv_hist(a, b, edges):
    ha = np.histogram(np.clip(a, edges[0], edges[-1]), edges)[0]; hb = np.histogram(np.clip(b, edges[0], edges[-1]), edges)[0]
    return 0.5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum()


def drift_stats(cycles, lags, rng, nperm=20):
    """cycles: list of per-cycle score arrays (NaN removed). Returns dict lag -> (TV, energy), and the permutation baseline at lag 1."""
    allv = np.concatenate(cycles); edges = np.linspace(allv.min(), allv.max(), 21)

    def stat(cyc, lag):
        tv = [tv_hist(cyc[i], cyc[i + lag], edges) for i in range(len(cyc) - lag)]
        en = [stats.energy_distance(cyc[i], cyc[i + lag]) for i in range(len(cyc) - lag)]
        return float(np.mean(tv)), float(np.mean(en))
    out = {f"lag{l}": stat(cycles, l) for l in lags if len(cycles) > l}
    bg = np.array([stat([cycles[j] for j in rng.permutation(len(cycles))], 1) for _ in range(nperm)])
    out["bg_lag1"] = (float(bg[:, 0].mean()), float(bg[:, 1].mean()))
    out["rho_tv"] = max(0.0, out["lag1"][0] - out["bg_lag1"][0]); out["rho_en"] = max(0.0, out["lag1"][1] - out["bg_lag1"][1])
    return out


# ---------------- 6. main loop ----------------
WD = np.arange(280) % 7   # 2023-10-09 is a Monday (UTC)
rows = []
for c, i in enumerate(OK):
    s = S[i]; rng = np.random.default_rng([i, 1402]); Dm = day_mat(s); Wm = week_mat(s)
    yd = blocks(Dm, 1)[:, 0]; yw = blocks(Wm, 1)[:, 0]
    r = {"name": NAMES[i], "kind": KIND[i], "miss": float(MISS[i])}
    dd = diagnose(yd[D_DIAG[0]:D_DIAG[1]], WD[D_DIAG[0]:D_DIAG[1]], rng); dw = diagnose(yw[W_DIAG[0]:W_DIAG[1]], None, rng)
    r["diag_day"] = dd; r["pass_day"] = bool(dd is not None and min(dd[1]) >= 0.05)
    r["diag_week"] = dw; r["pass_week"] = bool(dw is not None and min(dw[1]) >= 0.05)
    # rule sequence: cycle matrix (ref + monitoring); permutation applied to ROWS (whole cycles) before blocking and dropping NaN cycles
    DmR = Dm[D_REF[0]:D_MON[1]]; WmR = Wm[W_DIAG[0]:W_MON[1]]; nud, nuw = 28, 16

    def rules(DmX, WmX, U2):
        sq = {K: cleanv(blocks(DmX, K), nud) for K in KS}; sw, nw = cleanv(blocks(WmX, 1), nuw)
        o = {f"day_RU_K{K}": ru(*sq[K]) for K in KS}
        o |= {"day_RO_K1": ro(sq[1][0], sq[1][1] + 1), "day_ROR_K1": ror(sq[1][0], sq[1][1] + 1, U2[0]),
              "week_RU_K1": ru(sw, nw), "week_RO_K1": ro(sw, nw + 1), "week_ROR_K1": ror(sw, nw + 1, U2[1])}
        o["nu_eff_day"] = sq[1][1]; o["nu_eff_week"] = nw; o["n_day"] = int(sq[1][0].shape[0]); o["n_week"] = int(sw.shape[0])
        return o, sq, sw
    r["A"], seqd, seqw = rules(DmR, WmR, rng.uniform(size=2))
    Y1, nu1 = seqd[1]; ks = np.arange(nu1 + 1, Y1.shape[0] + 1)
    for w in (7, 14, 28):
        r["A"][f"EXP_slide{w}"] = first_t(slide_logw(Y1, ks, np.full(ks.size, -log(ks.size)), w)) if ks.size else -2
    # CTM (EXPLORATORY, descriptive) on hourly scores of the day rule sequence
    x = s[D_REF[0] * 24:]; x = x[~np.isnan(x)]; p = conformal_p(x, rng.uniform(size=x.size))
    r["A"] |= {"EXP_ctm_i": int(power_first_cross(p, EPS, 1 / ALPHA)), "EXP_ctm_ii": int(mixture_first_cross(p, EGRID, 1 / ALPHA)),
               "EXP_ctm_iii": int(cusum_first_cross(p, EPS, x.size / ALPHA))}
    # D: whole-cycle permutation (same day permutation for all K)
    r["D"] = []
    for sd in SEEDS:
        g = np.random.default_rng([i, sd, 1403])
        o, _, _ = rules(DmR[g.permutation(DmR.shape[0])], WmR[g.permutation(WmR.shape[0])], g.uniform(size=2))
        r["D"].append(o)
    # A7 drift
    cyc_d = [v[~np.isnan(v)] for v in Dm[D_DIAG[0]:D_DIAG[1]]]; cyc_d = [v for v in cyc_d if v.size >= 2]
    cyc_w = [v[~np.isnan(v)] for v in Wm[W_DIAG[0]:W_DIAG[1]]]; cyc_w = [v for v in cyc_w if v.size >= 2]
    r["drift_day"] = drift_stats(cyc_d, (1, 7, 14), rng); r["drift_week"] = drift_stats(cyc_w, (1,), rng)
    # positive control (raw storage only; filtering at aggregation)
    sig_d = float(np.nanstd(yd[D_DIAG[0]:D_DIAG[1]], ddof=1)); sig_w = float(np.nanstd(yw[W_DIAG[0]:W_DIAG[1]], ddof=1))
    pc = []
    if r["pass_day"] or r["pass_week"]:
        for sd in SEEDS:
            g = np.random.default_rng([i, sd, 1404])
            pDm = DmR[g.permutation(DmR.shape[0])]; pWm = WmR[g.permutation(WmR.shape[0])]
            bd = {K: cleanv(blocks(pDm, K), nud) for K in KS}; bw = {1: cleanv(blocks(pWm, 1), nuw)}
            for delta in (1, 2, 4):
                for cyc, base, sig, Klist, on in (("day", bd, sig_d, KS, r["pass_day"]), ("week", bw, sig_w, [1], r["pass_week"])):
                    if not on: continue
                    for m in (1, 2, 3, None):
                        for K in Klist:
                            Y, nu = base[K]; Y = Y.copy(); kc = nu + 3  # 3rd monitoring cycle
                            nfull = Y.shape[0]; ksu = np.arange(nu + 1, nfull + 1); lwu = np.full(ksu.size, -log(ksu.size))
                            hz = (kc - 1 + m) if m else Y.shape[0]
                            if nu < 1 or nfull < hz or hz < kc: continue
                            Y = Y[:hz]; Y[kc - 1:] += delta * sig
                            Uu = g.uniform()
                            e = {"cyc": cyc, "seed": sd, "delta": delta, "m": m if m else "ext", "K": K, "nup": kc - 1, "nmon": nfull - nu,
                                 "RU": first_t(rank_lr_logw(Y, ksu, lwu)), "RO": ro(Y, kc)}
                            if m: e["ROR"] = ror(Y, kc, Uu)
                            pc.append(e)
    r["pc"] = pc
    rows.append(r)
    if c % 50 == 0: log_("rules", c, len(OK))
log_("rules done")
json.dump({"versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                        "numba": numba.__version__, "pandas": pd.__version__},
           "n_series_total": len(NAMES), "status_counts": {k: STATUS.count(k) for k in set(STATUS)},
           "excluded": [{"name": NAMES[i], "kind": KIND[i], "miss": float(MISS[i]), "status": STATUS[i]} for i in range(len(NAMES)) if STATUS[i] != "ok"],
           "rows": rows, "runtime_s": round(time.time() - t0, 1)},
          open(os.path.join(RES, f"s1d2_raw{SUF}.json"), "w", encoding="utf-8"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
log_("saved")
