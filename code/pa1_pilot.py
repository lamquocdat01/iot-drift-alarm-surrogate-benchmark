"""H15 · PA1 pilot per P1/PILOT_SPEC_PA1_H15.md (SHA-256 d473ea9c…).
Step 2 (κ̂), step 3 (predicted vs observed), step 4 (block-wise CTM + positive control).
Usage: python -I pa1_pilot.py <UNSW|CIC> [R]   → results/pa1_pilot_<dataset>.json
Does not modify h15lib.py.
"""
import os, sys, json, time, hashlib, platform, datetime as dt
from math import comb
import numpy as np, scipy, sklearn, numba
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from h15lib import load_scores, conformal_p, power_first_cross, make_stream, flat

ALPHA = 0.05; EPS = 0.92; SEED = 20261208
RES = os.path.join(HERE, "..", "results")
DSROOT = os.environ.get("H15_DATA", "data")
CFG = {"UNSW": dict(code=1, root=os.path.join(DSROOT, "UNSW_IoT_traces"), ntrain=3, excl=False, lo=0, hi=1440),
       "CIC": dict(code=2, root=os.path.join(DSROOT, "CIC_IoT_2022", "agg_main"), ntrain=5, excl=True, lo=540, hi=900)}
BATCH = [15, 60, 180, "day"]; LBLK = [15, 60, 180, "day"]
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------- step 2: κ̂ ----------
def g_incr(S, rng):
    x = flat(S); p = conformal_p(x, rng.uniform(size=x.size))
    return p, np.log(EPS) + (EPS - 1.0) * np.log(p)


def kappa(S, g, b):
    """S (nd, W) with NaN; g follows flat(S). Within-day batches of b fully valid minutes; 'day' = whole day."""
    nd, W = S.shape
    G = np.full(S.shape, np.nan); G[~np.isnan(S)] = g
    sig2 = np.var(g, ddof=1)
    if sig2 <= 0: return float("nan")
    means, ns = [], []
    if b == "day":
        for j in range(nd):
            v = G[j][~np.isnan(G[j])]
            if v.size: means.append(v.mean()); ns.append(v.size)
    else:
        for j in range(nd):
            for k in range(W // b):
                v = G[j, k * b:(k + 1) * b]
                if not np.isnan(v).any(): means.append(v.mean()); ns.append(b)
    means, ns = np.array(means), np.array(ns, float)
    if len(means) < 2: return float("nan")
    gbar = (means * ns).sum() / ns.sum()
    return float((ns * (means - gbar) ** 2).sum() / ((len(means) - 1) * sig2))


# ---------- step 4: block CTM ----------
def block_stats(S, Q):
    nd, W = S.shape; L = W // Q
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(S.reshape(nd, Q, L), axis=2)  # NaN if block is empty


@njit(cache=True)
def block_pvals(Ytr, Ymon, theta):
    """Ytr (ntr,Q), Ymon (nm,Q). Iterate over days then phases; reference = same phase in train + earlier monitoring days.
    Returns p (sequence in order of valid blocks) and positions (day, phase)."""
    nm, Q = Ymon.shape; ntr = Ytr.shape[0]
    p = np.empty(nm * Q); pos = np.empty((nm * Q, 2), np.int64); c = 0
    for j in range(nm):
        for q in range(Q):
            y = Ymon[j, q]
            if np.isnan(y): continue
            gt = 0; eq = 0; n = 0
            for i in range(ntr):
                v = Ytr[i, q]
                if np.isnan(v): continue
                n += 1
                if v > y: gt += 1
                elif v == y: eq += 1
            for i in range(j):
                v = Ymon[i, q]
                if np.isnan(v): continue
                n += 1
                if v > y: gt += 1
                elif v == y: eq += 1
            p[c] = (gt + theta[c] * (eq + 1)) / (n + 1); pos[c, 0] = j; pos[c, 1] = q; c += 1
    return p[:c], pos[:c]


def transform_days(S, kind, rng):
    """Within-day transforms (E, F) applied to training days, as in make_stream."""
    return make_stream(S, kind, rng) if kind in "EF" else S.copy()


def run_block(Str, Smon, kind, Q, rng):
    Sg = make_stream(Smon, kind, rng)
    Tr = transform_days(Str, kind, rng)
    Ytr, Ym = block_stats(Tr, Q), block_stats(Sg, Q)
    th = rng.uniform(size=Ym.size)
    p, pos = block_pvals(Ytr, Ym, th)
    return power_first_cross(p, EPS, 1 / ALPHA), pos


def holds(pis):
    pis = np.asarray(pis, float); k = int((pis >= .5).sum())
    return {"mean_pi": round(float(pis.mean()), 4), "k": k, "n": len(pis), "holds_alpha": bool(pis.mean() <= ALPHA and k <= 1)}


def t1_floor(nu):
    m = 1
    while ALPHA * comb(nu + m, m) < 1: m += 1
    return m


# ---------- main ----------
def main(ds, R):
    c = CFG[ds]
    D = load_scores(ntrain=c["ntrain"], root=c["root"], excl_a5=c["excl"])
    NAMES = D["names"]; ntr = c["ntrain"]; W = c["hi"] - c["lo"]
    log(ds, "n =", len(NAMES), "excluded", D["excluded"])
    degenerate = sorted(D["excluded"].keys())
    # 4 degenerate UNSW devices (A5) for the n = 13 sensitivity
    a5 = load_scores(ntrain=ntr, root=c["root"], excl_a5=True)["excluded"]
    a5_names = sorted(k for k, v in a5.items() if v.startswith("A5"))
    out = {"dataset": ds, "R": R, "n": len(NAMES), "devices": NAMES, "excluded": D["excluded"], "a5_sensitivity_drop": a5_names,
           "ntrain": ntr, "window": [c["lo"], c["hi"]], "dev": {}}
    # timing: try 1 device
    for di, dev in enumerate(NAMES):
        Sfull = D["scores"][dev][:, c["lo"]:c["hi"]]
        Str, Smon = Sfull[:ntr], Sfull[ntr:]
        rec = {}
        # A: κ̂ + indicators
        rng = np.random.default_rng([SEED, c["code"], 1, ord("A"), di, 0])
        p, g = g_incr(Smon, rng)
        rec["kappa_A"] = {str(b): kappa(Smon, g, b) for b in BATCH}
        rec["alarm_A"] = int(power_first_cross(p, EPS, 1 / ALPHA) >= 0)
        rec["g_mean_A"] = float(g.mean()); rec["g_var_A"] = float(np.var(g, ddof=1)); rec["N"] = int(g.size)
        # B: control κ̂ (r = 0)
        rngB = np.random.default_rng([SEED, c["code"], 1, ord("B"), di, 0])
        SB = make_stream(Smon, "B", rngB); pB, gB = g_incr(SB, rngB)
        rec["kappa_B"] = {str(b): kappa(SB, gB, b) for b in BATCH}
        # π̂ per stream
        rec["pi"] = {}
        for kind in "DEFB":
            al = 0
            for r in range(R):
                rr = np.random.default_rng([SEED, c["code"], 1, ord(kind), di, r])
                S = make_stream(Smon, kind, rr); x = flat(S)
                al += power_first_cross(conformal_p(x, rr.uniform(size=x.size)), EPS, 1 / ALPHA) >= 0
            rec["pi"][kind] = al / R
        # block CTM
        rec["block"] = {}
        for L in LBLK:
            Q = 1 if L == "day" else W // L
            bl = {"A": int(run_block(Str, Smon, "A", Q, np.random.default_rng([SEED, c["code"], 2, ord("A"), di, 0, Q]))[0] >= 0)}
            for kind in "DEF":
                al = 0
                for r in range(R):
                    al += run_block(Str, Smon, kind, Q, np.random.default_rng([SEED, c["code"], 2, ord(kind), di, r, Q]))[0] >= 0
                bl[kind] = al / R
            rec["block"][str(L)] = bl
        # σ_d for positive control
        with np.errstate(all="ignore"):
            rec["sigma_day"] = float(np.std(np.nanmean(Smon, axis=1), ddof=1))
        out["dev"][dev] = rec
        log(ds, di, dev, "kA180=%.2f" % rec["kappa_A"]["180"], "A", rec["alarm_A"], rec["pi"], {k: v["D"] for k, v in rec["block"].items()})
    # block CTM summary
    out["block_summary"] = {}
    for L in LBLK:
        out["block_summary"][str(L)] = {k: holds([out["dev"][d]["block"][str(L)][k] for d in NAMES]) for k in "ADEF"}
        if ds == "UNSW":
            keep = [d for d in NAMES if d not in a5_names]
            out["block_summary"][str(L)]["D_n13"] = holds([out["dev"][d]["block"][str(L)]["D"] for d in keep])
    return out, D


def poscontrol(ds, D, Ls, Rpc=20):
    c = CFG[ds]; NAMES = D["names"]; ntr = c["ntrain"]; W = c["hi"] - c["lo"]
    res = {}
    for L in Ls:
        Q = 1 if L == "day" else W // L; Lmin = W // Q
        nu = ntr + 2; mstar = t1_floor(nu)
        rows = {}
        for delta in (1, 2, 4):
            early, after, dl = [], [], []
            for di, dev in enumerate(NAMES):
                Sfull = D["scores"][dev][:, c["lo"]:c["hi"]]
                Str, Smon = Sfull[:ntr], Sfull[ntr:]
                with np.errstate(all="ignore"):
                    sig = float(np.std(np.nanmean(Smon, axis=1), ddof=1))
                e = a = 0
                for r in range(Rpc):
                    rng = np.random.default_rng([SEED, c["code"], 3, Q, delta, di, r])
                    base = make_stream(Smon, "D", rng); base[2:] += delta * sig
                    Ytr, Ym = block_stats(Str, Q), block_stats(base, Q)
                    p, pos = block_pvals(Ytr, Ym, rng.uniform(size=Ym.size))
                    t = power_first_cross(p, EPS, 1 / ALPHA)
                    if t < 0: continue
                    if pos[t, 0] < 2: e += 1; continue
                    a += 1
                    first = int(np.argmax(pos[:, 0] >= 2))
                    dl.append(t - first + 1)
                early.append(e / Rpc); after.append(a / Rpc)
            dl = np.array(dl)
            rows[str(delta)] = {"P_early_mean": round(float(np.mean(early)), 4), "P_after_mean": round(float(np.mean(after)), 4),
                                "n_after_runs": int(dl.size),
                                "delay_blocks_median": (float(np.median(dl)) if dl.size else None),
                                "delay_minutes_median": (float(np.median(dl)) * Lmin if dl.size else None)}
        res[str(L)] = {"Q": Q, "block_minutes": Lmin, "nu_days_before_injection": nu, "T1_floor_days": mstar,
                       "T1_floor_blocks": (mstar - 1) * Q + 1, "T1_floor_minutes": ((mstar - 1) * Q + 1) * Lmin,
                       "T3": "not applicable (ρ = 0)", "by_delta": rows, "Rpc": Rpc}
        log(ds, "PC", L, res[str(L)]["by_delta"])
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ds = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if not os.path.exists(os.path.join(CFG[ds]["root"], "agg_1min.npz")):
        print("MISSING DATA:", CFG[ds]["root"]); sys.exit(2)
    out, D = main(ds, R)
    pcL = [s for s in os.environ.get("PA1_PC_L", "").split(",") if s]
    if pcL:
        out["poscontrol"] = poscontrol(ds, D, [x if x == "day" else int(x) for x in pcL])
    out["meta"] = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
                   "spec_sha256": "d473ea9ccc0e3e4018046051da121b45fe99cc2896ad47eb8f0c8bb79246caec",
                   "h15lib_sha256": sha(os.path.join(HERE, "h15lib.py")), "script_sha256": sha(os.path.abspath(__file__)),
                   "seed": SEED, "alpha": ALPHA, "eps": EPS, "runtime_s": round(time.time() - t0, 1),
                   "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                                "sklearn": sklearn.__version__, "numba": numba.__version__}}
    fn = os.environ.get("PA1_OUT", f"pa1_pilot_{ds}.json")
    json.dump(out, open(os.path.join(RES, fn), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("done", fn)
