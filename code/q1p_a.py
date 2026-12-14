"""H15 · follow-up pilot block A — within-day contrast (spec §3).
Usage: python -I q1p_a.py <UNSW|CIC>  → results/q1p_A_<dataset>.json"""
import os, sys, json, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from q1p_common import load, meta, sigmas, holds, mixture_first, mixture_avg_first_day, ALPHA, SEED, R, RES, CODE, EGRID
from h15lib import make_stream
from pa1_pilot import block_stats, block_pvals, transform_days

LTHR = np.log(1 / ALPHA); DELTAS = (1, 2, 4); L = 60


def contrast(S, Q):
    Y = block_stats(S, Q)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return Y - np.nanmedian(Y, axis=1, keepdims=True)


def run(Str, Sg, kind, rng, Q):
    Tr = transform_days(Str, kind, rng) if kind in ("E", "F") else Str
    Ctr, Cm = contrast(Tr, Q), contrast(Sg, Q)
    p, pos = block_pvals(Ctr, Cm, rng.uniform(size=Cm.size))
    t = mixture_first(p, EGRID, LTHR)
    prod = (-1, -1) if t < 0 else (int(pos[t, 0]), int(pos[t, 1]))
    avg = int(mixture_avg_first_day(p, pos[:, 0].copy(), EGRID, LTHR))
    return prod, avg


def main(ds):
    t0 = time.time(); D = load(ds); names = D["names"]; ntr = D["ntrain"]; W = D["W"]; Q = W // L; code = CODE[ds]
    a5 = [str(x) for x in D["a5_drop"]]
    out = {"dataset": ds, "n": len(names), "devices": names, "a5_drop": a5, "Q": Q, "L": L, "dev": {}}
    for di, nm in enumerate(names):
        Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]; sd, s60 = sigmas(Sm); rec = {"sigma_60": s60}
        pa = run(Str, Sm, "A", np.random.default_rng([SEED, code, 21, ord("A"), di, 0]), Q)
        rec["pi"] = {"prod": {"A": int(pa[0][0] >= 0)}, "avg": {"A": int(pa[1] >= 0)}}
        for kind in "DEF":
            ap = aa = 0
            for r in range(R):
                rng = np.random.default_rng([SEED, code, 21, ord(kind), di, r])
                pr, av = run(Str, make_stream(Sm, kind, rng), kind, rng, Q)
                ap += pr[0] >= 0; aa += av >= 0
            rec["pi"]["prod"][kind] = ap / R; rec["pi"]["avg"][kind] = aa / R
        rec["pc"] = {}
        for dl in DELTAS:
            c = {"prod_within2": 0, "prod_early": 0, "avg_within2": 0, "avg_early": 0}
            for r in range(R):
                rng = np.random.default_rng([SEED, code, 22, dl, di, r])
                Sg = make_stream(Sm, "D", rng); s = int(rng.integers(0, W - 60 + 1)); Sg[2:, s:s + 60] += dl * s60
                qf = s // L
                pr, av = run(Str, Sg, "D", rng, Q)
                if pr[0] >= 0:
                    early = pr[0] < 2 or (pr[0] == 2 and pr[1] < qf)
                    c["prod_early"] += early; c["prod_within2"] += (not early) and pr[0] in (2, 3)
                if av >= 0:
                    c["avg_early"] += av < 2; c["avg_within2"] += av in (2, 3)
            rec["pc"][str(dl)] = {k: v / R for k, v in c.items()}
        out["dev"][nm] = rec
        print(f"[{time.time()-t0:5.0f}s] {ds} {di} {nm} prod={rec['pi']['prod']} avg={rec['pi']['avg']} pc4={rec['pc']['4']}", flush=True)

    def summ(devs):
        s = {"n": len(devs)}
        for v in ("prod", "avg"):
            s[v] = {k: holds([out["dev"][d]["pi"][v][k] for d in devs]) for k in "ADEF"}
            s[v]["pc"] = {str(dl): {"P_within2": round(float(np.mean([out["dev"][d]["pc"][str(dl)][f"{v}_within2"] for d in devs])), 4),
                                    "P_early": round(float(np.mean([out["dev"][d]["pc"][str(dl)][f"{v}_early"] for d in devs])), 4)} for dl in DELTAS}
        return s
    out["summary"] = {"main": summ(names)}
    if a5: out["summary"]["n13"] = summ([d for d in names if d not in a5])
    out["meta"] = meta(os.path.abspath(__file__)) | {"data_src_sha256": D["src_sha256"], "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(RES, f"q1p_A_{ds}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"]["main"], ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main(sys.argv[1])
