"""H15 · regression check of the new data paths.
Reproduce π_d(E), π_d(B) (CTM power ε = 0.92, R = 200, PA1 seed) for UNSW and CIC from the new data roots,
compared with results/pa1_pilot_<dataset>.json. Does not modify h15lib.py / pa1_pilot.py: only imports and re-points root.
Usage: python -I bench_regress_paths.py <DSROOT_UNSW> <DSROOT_CIC> → results/bench_regress_paths.json
"""
import os, sys, json, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pa1_pilot as P
from h15lib import load_scores, conformal_p, power_first_cross, make_stream, flat

RES = os.path.join(HERE, "..", "results")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(ds, root, R=200):
    c = P.CFG[ds]
    D = load_scores(ntrain=c["ntrain"], root=root, excl_a5=c["excl"])
    old = json.load(open(os.path.join(RES, f"pa1_pilot_{ds}.json"), encoding="utf-8"))
    assert D["names"] == old["devices"], "device list mismatch"
    rows, maxdiff = {}, 0.0
    for di, dev in enumerate(D["names"]):
        Smon = D["scores"][dev][:, c["lo"]:c["hi"]][c["ntrain"]:]
        rec = {}
        for kind in "EB":
            al = 0
            for r in range(R):
                rr = np.random.default_rng([P.SEED, c["code"], 1, ord(kind), di, r])
                S = make_stream(Smon, kind, rr); x = flat(S)
                al += power_first_cross(conformal_p(x, rr.uniform(size=x.size)), P.EPS, 1 / P.ALPHA) >= 0
            rec[kind] = al / R
            maxdiff = max(maxdiff, abs(rec[kind] - old["dev"][dev]["pi"][kind]))
        rows[dev] = rec
    pbar = {k: float(np.mean([rows[d][k] for d in rows])) for k in "EB"}
    pold = {k: float(np.mean([old["dev"][d]["pi"][k] for d in rows])) for k in "EB"}
    return {"root": root, "src_sha256": sha(os.path.join(root, "agg_1min.npz")), "n": len(rows),
            "pibar_new": pbar, "pibar_pa1": pold, "max_abs_diff_device": maxdiff, "match": maxdiff == 0.0}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time(); out = {}
    for ds, root in zip(("UNSW", "CIC"), sys.argv[1:3]):
        out[ds] = run(ds, root); print(ds, out[ds], f"{time.time()-t0:.0f}s", flush=True)
    out["verdict"] = "MATCH" if all(out[d]["match"] for d in ("UNSW", "CIC")) else "NO MATCH"
    out["script_sha256"] = sha(os.path.abspath(__file__)); out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RES, "bench_regress_paths.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out["verdict"])
