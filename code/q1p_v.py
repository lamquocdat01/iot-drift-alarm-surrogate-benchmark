"""H15 · follow-up pilot block V (spec §2) + non-gating diagnostics (§5).
Usage: python -I q1p_v.py <UNSW|CIC>  → results/q1p_V_<dataset>.json"""
import os, sys, json, time
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from q1p_common import load, meta, sigmas, icc1, holds, ALPHA, SEED, R, RES, CODE
from h15lib import conformal_p, power_first_cross, make_stream, flat

NUS = (3, 5, 7, 10); DELTAS = (1, 2, 4)


def qday(x):
    return float(np.quantile(x, 1 - ALPHA, method="inverted_cdf"))


def fpr(x, tau):
    return float((x > tau).mean())


def coverage(days, nu):
    """days: list of per-day minute arrays (given order). Returns (day-rule coverage, pooled-threshold coverage, per-day FPR)."""
    tau = max(qday(d) for d in days[:nu]); tn = qday(np.concatenate(days[:nu]))
    ev = days[nu:]
    f = [fpr(d, tau) for d in ev]; fn = [fpr(d, tn) for d in ev]
    return float(np.mean([v <= ALPHA for v in f])), float(np.mean([v <= ALPHA for v in fn])), f, tau


def transform(S, how):
    o = S.copy()
    for j in range(S.shape[0]):
        r = S[j]; m = ~np.isnan(r); v = r[m]
        if v.size == 0: continue
        if how == "0": continue
        if how == "a": o[j, m] = v - v.mean()
        elif how == "b":
            sd = v.std(ddof=1) if v.size > 1 else 0.0
            o[j, m] = (v - v.mean()) / sd if sd > 0 else 0.0
        elif how == "c": o[j, m] = rankdata(v) / (v.size + 1)
    return o


def main(ds):
    t0 = time.time(); D = load(ds); names = D["names"]; ntr = D["ntrain"]; W = D["W"]; code = CODE[ds]
    a5 = [str(x) for x in D["a5_drop"]]
    out = {"dataset": ds, "n": len(names), "devices": names, "a5_drop": a5, "W": W, "ntrain": ntr, "dev": {}}
    for di, nm in enumerate(names):
        Sm = D["S"][di, ntr:]; nd = Sm.shape[0]; rec = {}
        sd, s60 = sigmas(Sm); rec["sigma_day"], rec["sigma_60"] = sd, s60
        x = flat(Sm); thr = float(np.quantile(x, 1 - ALPHA))
        ind = np.where(np.isnan(Sm), np.nan, (Sm > thr).astype(float))
        rec["icc_score"] = icc1(Sm); rec["icc_ind"] = icc1(ind)
        days = [r[~np.isnan(r)] for r in Sm]
        rec["cov_fwd"], rec["cov_naive_fwd"], rec["cov_perm"], rec["tau"] = {}, {}, {}, {}
        for nu in NUS:
            c, cn, f, tau = coverage(days, nu)
            rec["cov_fwd"][str(nu)] = c; rec["cov_naive_fwd"][str(nu)] = cn; rec["tau"][str(nu)] = tau
            if nu == 5: rec["fpr_days_nu5"] = [round(v, 4) for v in f]
            rng = np.random.default_rng([SEED, code, 11, nu, di]); cp_ = []
            for r in range(R):
                perm = rng.permutation(nd); cp_.append(coverage([days[i] for i in perm], nu)[0])
            rec["cov_perm"][str(nu)] = float(np.mean(cp_))
        # burst catch, ν = 5
        tau = rec["tau"]["5"]; rec["catch"] = {}
        for dl in DELTAS:
            rng = np.random.default_rng([SEED, code, 12, dl, di]); tp = []
            for r in range(R):
                s = int(rng.integers(0, W - 60 + 1))
                for j in range(5, nd):
                    seg = Sm[j, s:s + 60]; seg = seg[~np.isnan(seg)]
                    if seg.size: tp.append(float(((seg + dl * s60) > tau).mean()))
            rec["catch"][str(dl)] = float(np.mean(tp))
        # diagnostics: minute CTM on transformed scores
        rec["diag"] = {}
        for how in "0abc":
            T = transform(Sm, how); d = {}
            rng = np.random.default_rng([SEED, code, 13, ord(how), di, 0]); xa = flat(T)
            d["A"] = int(power_first_cross(conformal_p(xa, rng.uniform(size=xa.size)), 0.92, 1 / ALPHA) >= 0)
            for kind in "DE":
                al = 0
                for r in range(R):
                    rr = np.random.default_rng([SEED, code, 13, ord(how), ord(kind), di, r]); xs = flat(make_stream(T, kind, rr))
                    al += power_first_cross(conformal_p(xs, rr.uniform(size=xs.size)), 0.92, 1 / ALPHA) >= 0
                d[kind] = al / R
            rec["diag"][how] = d
        out["dev"][nm] = rec
        print(f"[{time.time()-t0:5.0f}s] {ds} {di} {nm} icc={rec['icc_score']:.3f}/{rec['icc_ind']:.3f} cov5={rec['cov_fwd']['5']:.2f} catch4={rec['catch']['4']:.2f}", flush=True)

    def summ(devs):
        g = lambda k: np.array([out["dev"][d][k] for d in devs], float)
        q = lambda v: (lambda w: {"median": float(np.median(w)) if w.size else None, "min": float(w.min()) if w.size else None,
                                  "max": float(w.max()) if w.size else None, "n_defined": int(w.size), "n_nan": int(np.isnan(v).sum())})(v[~np.isnan(v)])
        s = {"n": len(devs), "icc_score": q(g("icc_score")), "icc_ind": q(g("icc_ind"))}
        for key in ("cov_fwd", "cov_naive_fwd", "cov_perm"):
            s[key] = {str(nu): round(float(np.mean([out["dev"][d][key][str(nu)] for d in devs])), 4) for nu in NUS}
        s["nominal"] = {str(nu): round(nu / (nu + 1), 4) for nu in NUS}
        s["catch"] = {str(dl): round(float(np.mean([out["dev"][d]["catch"][str(dl)] for d in devs])), 4) for dl in DELTAS}
        s["diag"] = {how: {"A": holds([out["dev"][d]["diag"][how]["A"] for d in devs]),
                           "D": holds([out["dev"][d]["diag"][how]["D"] for d in devs]),
                           "E": holds([out["dev"][d]["diag"][how]["E"] for d in devs])} for how in "0abc"}
        return s
    out["summary"] = {"main": summ(names)}
    if a5: out["summary"]["n13"] = summ([d for d in names if d not in a5])
    out["meta"] = meta(os.path.abspath(__file__)) | {"data_src_sha256": D["src_sha256"], "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(RES, f"q1p_V_{ds}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"]["main"], ensure_ascii=False)[:3000])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main(sys.argv[1])
