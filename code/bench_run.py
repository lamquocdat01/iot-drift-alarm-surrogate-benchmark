"""H15 · PA4 · run the benchmark per P4\\BENCH_SPEC_H15.md (SHA fbfaf7df…). 8 processes.
Usage: python -I bench_run.py [UNSW CIC CESNET]   → results/bench_raw_<dataset>.npz (raw) + results/bench_<dataset>_<detector>.json
"""
import os, sys, json, time, hashlib, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SEED = 20261211; RS = {"UNSW": 200, "CIC": 200, "CESNET": 100}; RPC = 50
NMON = {"UNSW": 16 * 1440, "CIC": 14 * 360, "CESNET": 140 * 24}
STREAMS = "ADFEB"; DELTAS = (1, 2, 4)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


_D = {}


def data(ds):
    if ds not in _D:
        import bench_data; _D[ds] = bench_data.get(ds)
    return _D[ds]


def sigmas(Sm):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = float(np.std(np.nanmean(Sm, axis=1), ddof=1))
        nd, W = Sm.shape; Y = Sm.reshape(nd, W // 60, 60)
        ok = ~np.isnan(Y).any(axis=2); b = Y.mean(axis=2)[ok]
        s60 = float(np.std(b, ddof=1)) if b.size > 1 else 0.0
    return sd, s60


def task(args):
    """('L', ds, di, kind) ladder; ('P', ds, di, form) positive control. Return (args, dict det -> array (R, 3))."""
    import bench_lib as B
    from h15lib import make_stream
    typ, ds, di, x = args; D = data(ds); code = {"UNSW": 1, "CIC": 2, "CESNET": 3}[ds]
    ntr = D["ntrain"]; Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]; W = D["W"]
    h = B.cusum_h(NMON[ds]); exQ = 2 if ds == "CIC" else None
    out = {}
    if typ == "L":
        R = 1 if x == "A" else RS[ds]
        for r in range(R):
            rng = np.random.default_rng([SEED, code, ord(x), di, r])
            Sg = make_stream(Sm, x, rng)
            res = B.run_all(Str, Sg, x, rng, 0 if x == "A" else r, h, 1, exQ)
            for k, v in res.items(): out.setdefault(k, []).append(v)
    else:
        sd, s60 = sigmas(Sm)
        for delta in DELTAS:
            for r in range(RPC):
                rng = np.random.default_rng([SEED, code, 7, ord(x[0]), delta, di, r])
                Sg = make_stream(Sm, "D", rng)
                if x == "level":
                    Sg[2:] += delta * sd; inj = 2 * W
                else:
                    s = int(rng.integers(0, W - 60 + 1)); Sg[2:, s:s + 60] += delta * s60; inj = 2 * W + s
                res = B.run_all(Str, Sg, "D", rng, 10000 + r, h, 1, exQ)
                for k, v in res.items(): out.setdefault(f"{k}|{delta}", []).append(v + (inj,))
    return args, {k: np.array(v, np.int64) for k, v in out.items()}


def main(dss):
    from multiprocessing import Pool
    t0 = time.time()
    tasks = []
    for ds in dss:
        n = len(data(ds)["names"])
        if ds != "CESNET": tasks += [("P", ds, di, f) for di in range(n) for f in ("level", "cluster")]  # heavy first
        tasks += [("L", ds, di, k) for di in range(n) for k in STREAMS]
    print(f"{len(tasks)} task", flush=True)
    # 12-12 (after a run stopped for lack of memory): save each task to results/bench_parts/; on re-run, skip tasks already present
    PART = os.path.join(os.environ.get("H15_CACHE", "cache"), "bench_parts"); os.makedirs(PART, exist_ok=True)  # 12-12 21:xx: outside the synced folder
    pf = lambda a: os.path.join(PART, "_".join(map(str, a)) + ".npz")
    res = {}
    for a in tasks:
        if os.path.exists(pf(a)):
            z = np.load(pf(a)); res[a] = {k: z[k] for k in z.files}
    todo = [a for a in tasks if a not in res]
    print(f"done {len(res)}, remaining {len(todo)}", flush=True)
    with Pool(int(os.environ.get("BENCH_WORKERS", "6"))) as pool:
        for i, (a, o) in enumerate(pool.imap_unordered(task, todo, chunksize=1)):
            np.savez_compressed(pf(a), **o); res[a] = o
            if i % 25 == 0: print(f"[{time.time()-t0:7.0f}s] {i+1}/{len(todo)} {a}", flush=True)
    for ds in dss:
        D = data(ds); n = len(D["names"]); arr = {}
        for (typ, d2, di, x), o in res.items():
            if d2 != ds: continue
            for k, v in o.items(): arr[f"{typ}|{di}|{x}|{k}"] = v
        np.savez_compressed(os.path.join(RES, f"bench_raw_{ds}.npz"), **arr)
        print(ds, "saved", len(arr), f"{time.time()-t0:.0f}s", flush=True)
    meta = {"spec_sha256": "fbfaf7df9157d32f7409b61f3010d4da64dfe6e30ff2fb1f33bb4d0a69eb302b",
            "bench_run_sha256": sha(os.path.abspath(__file__)), "bench_lib_sha256": sha(os.path.join(HERE, "bench_lib.py")),
            "bench_data_sha256": sha(os.path.join(HERE, "bench_data.py")), "h15lib_sha256": sha(os.path.join(HERE, "h15lib.py")),
            "pa1_pilot_sha256": sha(os.path.join(HERE, "pa1_pilot.py")), "seed": SEED, "R": RS, "R_pc": RPC,
            "wall_s": round(time.time() - t0, 1), "datasets": dss, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(RES, f"bench_run_meta_{'_'.join(dss)}.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:] or ["UNSW", "CIC", "CESNET"])
