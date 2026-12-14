"""H15 · pilot M1 · run per P1\\M1_SPEC_H15.md (SHA a22bcf22…). Backgrounds D, B × δ ∈ {0,1,2,4} × two forms, paired seeds.
Each task = (dataset, device, background), R_pc runs. Saves:
  - ALL alarm times: <H15_CACHE>\\m1_parts\\<task>.npz (key "<form>|<δ>|<det>|t" concatenates runs, "|off" start index of each run)
  - per-run summary: results/m1_raw_<dataset>.npz, key "<background>|<device>|<form>|<δ>|<det>" → (R, 5) =
    (alarm in [onset, onset+W), alarm in [onset−W, onset), number of alarms outside [onset, onset+W), delay of first alarm in window or −1, total alarms)
Usage: python -I m1_run.py [UNSW CIC]   (variable M1_R overrides R_pc; M1_WORKERS number of processes)
"""
import os, sys, json, time, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SEED = 20261213; RPC = int(os.environ.get("M1_R", "50")); DELTAS = (0, 1, 2, 4); BASES = "DB"
NMON = {"UNSW": 16 * 1440, "CIC": 14 * 360}
CACHE = os.environ.get("H15_CACHE", "cache")
PART = os.path.join(CACHE, "m1_parts")


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def summarize(t, m, W):
    inw = (t >= m) & (t < m + W)
    pre = bool(((t >= m - W) & (t < m)).any())
    d = int(t[inw][0] - m) if inw.any() else -1
    return (int(inw.any()), int(pre), int((~inw).sum()), d, int(t.size))


def task(a):
    ds, di, b = a
    import bench_data, bench_lib as B, bench_run as BR, m1_lib as M
    from h15lib import make_stream
    D = bench_data.get(ds); code = {"UNSW": 1, "CIC": 2}[ds]; ntr = D["ntrain"]; W = D["W"]
    Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]; h = B.cusum_h(NMON[ds]); exQ = 2 if ds == "CIC" else None
    sd, s60 = BR.sigmas(Sm)
    summ, times = {}, {}
    svals = []
    for r in range(RPC):
        rng_p = np.random.default_rng([SEED, code, ord(b), di, r])
        S0 = make_stream(Sm, b, rng_p); s = int(rng_p.integers(0, W - 60 + 1)); svals.append(s)
        variants = [("0", 0, S0)]
        for dl in DELTAS[1:]:
            L = S0.copy(); L[2:] += dl * sd; variants.append(("level", dl, L))
            C = S0.copy(); C[2:, s:s + 60] += dl * s60; variants.append(("cluster", dl, C))
        for form, dl, Sg in variants:
            rng_d = np.random.default_rng([SEED, code, ord(b), di, r, 1])
            res = M.run_full(Str, Sg, b, rng_d, r, h, 1, exQ)
            for det, t in res.items():
                forms = (("level", 2 * W), ("cluster", 2 * W + s)) if form == "0" else ((form, 2 * W if form == "level" else 2 * W + s),)
                for f, m in forms:
                    summ.setdefault(f"{f}|{dl}|{det}", []).append(summarize(t, m, W))
                times.setdefault(f"{form}|{dl}|{det}", []).append(t)
    tz = {}
    for k, lst in times.items():
        tz[k + "|t"] = np.concatenate(lst) if lst else np.zeros(0, np.int64)
        tz[k + "|off"] = np.cumsum([0] + [x.size for x in lst[:-1]]).astype(np.int64)
    tz["s"] = np.array(svals, np.int64); tz["sigma"] = np.array([sd, s60])
    return a, {k: np.array(v, np.int64) for k, v in summ.items()}, tz


def main(dss):
    from multiprocessing import Pool
    import bench_data
    t0 = time.time(); os.makedirs(PART, exist_ok=True)
    tasks = [(ds, di, b) for ds in dss for di in range(len(bench_data.get(ds)["names"])) for b in BASES]
    pf = lambda a: os.path.join(PART, "_".join(map(str, a)) + ".npz")
    sf = lambda a: os.path.join(PART, "_".join(map(str, a)) + "_summ.npz")
    res = {}
    for a in tasks:
        if os.path.exists(sf(a)):
            z = np.load(sf(a)); res[a] = {k: z[k] for k in z.files}
    todo = [a for a in tasks if a not in res]
    print(f"{len(tasks)} task, done {len(res)}, remaining {len(todo)}, R_pc = {RPC}", flush=True)
    with Pool(int(os.environ.get("M1_WORKERS", "7"))) as pool:
        for i, (a, summ, tz) in enumerate(pool.imap_unordered(task, todo, chunksize=1)):
            np.savez_compressed(pf(a), **tz); np.savez_compressed(sf(a), **summ); res[a] = summ
            print(f"[{time.time()-t0:7.0f}s] {i+1}/{len(todo)} {a}", flush=True)
    for ds in dss:
        arr = {f"{b}|{di}|{k}": v for (d2, di, b), o in res.items() if d2 == ds for k, v in o.items()}
        np.savez_compressed(os.path.join(RES, f"m1_raw_{ds}.npz"), **arr)
    meta = {"spec_sha256": "a22bcf226da6af3bfd8131a4dc45658b65710c7713599579b7d08fbe11c53746",
            "m1_run_sha256": sha(os.path.abspath(__file__)), "m1_lib_sha256": sha(os.path.join(HERE, "m1_lib.py")),
            "bench_lib_sha256": sha(os.path.join(HERE, "bench_lib.py")), "bench_data_sha256": sha(os.path.join(HERE, "bench_data.py")),
            "bench_run_sha256": sha(os.path.join(HERE, "bench_run.py")), "h15lib_sha256": sha(os.path.join(HERE, "h15lib.py")),
            "pa1_pilot_sha256": sha(os.path.join(HERE, "pa1_pilot.py")), "seed": SEED, "R_pc": RPC,
            "wall_s": round(time.time() - t0, 1), "datasets": dss, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(RES, "m1_run_meta.json"), "w"), indent=1)
    print("done", meta["wall_s"], flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:] or ["UNSW", "CIC"])
