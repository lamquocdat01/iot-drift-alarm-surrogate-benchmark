"""H15 · follow-up pilot block F — cross-device rank of self-standardised daily residuals (spec §4).
Usage: python -I q1p_f.py <UNSW|CIC>  → results/q1p_F_<dataset>.json"""
import os, sys, json, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from q1p_common import load, meta, sigmas, holds, mixture_first, ALPHA, SEED, R, RES, CODE, EGRID

LTHR = np.log(1 / ALPHA); DELTAS = (1, 2, 4)


def zres(M, ntr):
    """M (N, nd_total) daily means. z[d, j] for monitoring day j (reference = all earlier days)."""
    N, T = M.shape; Z = np.empty((N, T - ntr))
    for t in range(ntr, T):
        ref = M[:, :t]; mu = ref.mean(axis=1); sd = ref.std(axis=1, ddof=1)
        diff = M[:, t] - mu
        with np.errstate(all="ignore"):
            z = np.where(sd > 0, diff / np.where(sd > 0, sd, 1), np.where(diff == 0, 0.0, np.sign(diff) * np.inf))
        Z[:, t - ntr] = z
    return Z


def xpvals(Z, rng):
    N, nm = Z.shape; P = np.empty_like(Z); U = rng.uniform(size=Z.shape)
    for j in range(nm):
        z = Z[:, j]
        gt = (z[None, :] > z[:, None]).sum(axis=1); eq = (z[None, :] == z[:, None]).sum(axis=1)
        P[:, j] = (gt + U[:, j] * eq) / N
    return P


def first_alarm(P):
    return np.array([mixture_first(P[d], EGRID, LTHR) for d in range(P.shape[0])])


def main(ds):
    t0 = time.time(); D = load(ds); names = D["names"]; ntr = D["ntrain"]; code = CODE[ds]; N = len(names)
    a5 = [str(x) for x in D["a5_drop"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = np.nanmean(D["S"], axis=2)  # (N, ntr + nm)
    nm = M.shape[1] - ntr
    sdd = np.array([sigmas(D["S"][d, ntr:])[0] for d in range(N)])
    out = {"dataset": ds, "n": N, "devices": names, "a5_drop": a5, "n_mon_days": nm}
    # A
    tA = first_alarm(xpvals(zres(M, ntr), np.random.default_rng([SEED, code, 31, ord("A"), 0])))
    piA = (tA >= 0).astype(float)
    # D: same monitoring-day permutation for all devices
    alD = np.zeros(N)
    for r in range(R):
        rng = np.random.default_rng([SEED, code, 31, ord("D"), r]); perm = rng.permutation(nm)
        Mp = np.concatenate([M[:, :ntr], M[:, ntr:][:, perm]], axis=1)
        alD += first_alarm(xpvals(zres(Mp, ntr), rng)) >= 0
    piD = alD / R
    out["pi"] = {"A": dict(zip(names, piA.tolist())), "D": dict(zip(names, piD.round(4).tolist())),
                 "first_alarm_day_A": dict(zip(names, tA.tolist()))}
    print(f"[{time.time()-t0:5.0f}s] {ds} A={piA.mean():.3f} D={piD.mean():.3f}", flush=True)
    # PC: target device +δσ_day from monitoring day 3
    pc = {}
    for dl in DELTAS:
        w3 = np.zeros(N); er = np.zeros(N)
        for ds_ in range(N):
            for r in range(R):
                rng = np.random.default_rng([SEED, code, 32, dl, ds_, r]); perm = rng.permutation(nm)
                Mp = np.concatenate([M[:, :ntr], M[:, ntr:][:, perm]], axis=1)
                Mp[ds_, ntr + 2:] += dl * sdd[ds_]
                P = xpvals(zres(Mp, ntr), rng)
                t = mixture_first(P[ds_], EGRID, LTHR)
                if t >= 0:
                    er[ds_] += t < 2; w3[ds_] += 2 <= t <= 4
        pc[str(dl)] = {"P_within3_by_dev": dict(zip(names, (w3 / R).round(4).tolist())), "P_early_by_dev": dict(zip(names, (er / R).round(4).tolist()))}
        print(f"[{time.time()-t0:5.0f}s] {ds} PC δ={dl} within3={np.mean(w3/R):.3f} early={np.mean(er/R):.3f}", flush=True)
    out["pc"] = pc

    def summ(devs):
        idx = [names.index(d) for d in devs]
        return {"n": len(devs), "A": holds(piA[idx]), "D": holds(piD[idx]),
                "pc": {str(dl): {"P_within3": round(float(np.mean([pc[str(dl)]["P_within3_by_dev"][d] for d in devs])), 4),
                                 "P_early": round(float(np.mean([pc[str(dl)]["P_early_by_dev"][d] for d in devs])), 4)} for dl in DELTAS}}
    out["summary"] = {"main": summ(names)}
    if a5: out["summary"]["n13_subset_of_n17_run"] = summ([d for d in names if d not in a5])
    out["meta"] = meta(os.path.abspath(__file__)) | {"data_src_sha256": D["src_sha256"], "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(RES, f"q1p_F_{ds}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main(sys.argv[1])
