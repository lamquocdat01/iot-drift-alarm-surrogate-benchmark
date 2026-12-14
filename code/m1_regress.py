"""H15 · M1 · regression check (M1_SPEC §6): benchmark positive control (background D, level shift, δ = 4, R_pc = 50, seed 20261211)
recomputed with m1_lib.run_full; compare P_after / P_early with results/bench_summary.json table3.
PH and CTM power must match exactly on UNSW and CIC. Usage: python -I m1_regress.py → results/m1_regress.json
"""
import os, sys, json, time, hashlib
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SEED = 20261211; RPC = 50; DELTA = 4
NMON = {"UNSW": 16 * 1440, "CIC": 14 * 360}


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def task(a):
    ds, di = a
    import bench_data, bench_lib as B, bench_run as BR, m1_lib as M
    from h15lib import make_stream
    D = bench_data.get(ds); code = {"UNSW": 1, "CIC": 2}[ds]; ntr = D["ntrain"]; W = D["W"]
    Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]; h = B.cusum_h(NMON[ds]); exQ = 2 if ds == "CIC" else None
    sd, _ = BR.sigmas(Sm); out = {}
    for r in range(RPC):
        rng = np.random.default_rng([SEED, code, 7, ord("l"), DELTA, di, r])
        Sg = make_stream(Sm, "D", rng); Sg[2:] += DELTA * sd; inj = 2 * W
        res = M.run_full(Str, Sg, "D", rng, 10000 + r, h, 1, exQ)
        for k, t in res.items():
            f = M.first_tuple(t, W) if not k.startswith("CTM_") else ((0, -1, -1) if t.size == 0 else (int(t.size), int(t[0] // W), int(t[0])))
            out.setdefault(k, []).append((f[0] > 0 and f[2] >= inj, f[0] > 0 and f[2] < inj))
    return a, {k: np.array(v, bool) for k, v in out.items()}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time()
    import bench_data
    S = json.load(open(os.path.join(RES, "bench_summary.json"), encoding="utf-8"))["table3"]
    tasks = [(ds, di) for ds in ("UNSW", "CIC") for di in range(len(bench_data.get(ds)["names"]))]
    with Pool(7) as p: res = dict(p.map(task, tasks, chunksize=1))
    out = {"checks": {}, "required": ["PageHinkley", "CTM_power"]}
    for ds in ("UNSW", "CIC"):
        n = len(bench_data.get(ds)["names"])
        for det in res[(ds, 0)]:
            A = np.array([res[(ds, i)][det][:, 0].mean() for i in range(n)]); E = np.array([res[(ds, i)][det][:, 1].mean() for i in range(n)])
            new = {"P_after": round(float(A.mean()), 4), "P_early": round(float(E.mean()), 4)}
            old = {k: S[ds][det]["level"]["4"][k] for k in ("P_after", "P_early")}
            out["checks"][f"{ds}|{det}"] = {"new": new, "bench": old, "match": new == old}
    req = [out["checks"][f"{ds}|{d}"]["match"] for ds in ("UNSW", "CIC") for d in out["required"]]
    out["verdict"] = "MATCH" if all(req) else "NO MATCH"
    out["all_match"] = all(v["match"] for v in out["checks"].values())
    out["script_sha256"] = sha(os.path.abspath(__file__)); out["m1_lib_sha256"] = sha(os.path.join(HERE, "m1_lib.py"))
    out["runtime_s"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(RES, "m1_regress.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v["match"] for k, v in out["checks"].items()}), out["verdict"], out["runtime_s"])
