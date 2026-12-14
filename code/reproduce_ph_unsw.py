"""Rerun Page-Hinkley on UNSW for every surrogate rung (A, D, F, E, B) with the benchmark seeds and
R replications (default 200, as in the benchmark) and compare per-device alarm probabilities with
results/bench_UNSW_PageHinkley.json and results/bench_summary.json.

Page-Hinkley uses no random numbers, so each surrogate stream is generated exactly as in bench_run.py
(numpy Generator seeded by [20261211, 1, ord(rung), device, r]) and the alarm indicator is recomputed.

Needs the UNSW aggregate file agg_1min.npz (see README): set H15_ROOT_UNSW to its folder and
H15_CACHE to a writable folder for the score cache.
Usage: python -I reproduce_ph_unsw.py [R] [workers]
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SEED = 20261211; CODE = 1; STREAMS = "ADFEB"


def one(args):
    di, x, R = args
    import bench_data, bench_lib as B
    from h15lib import make_stream, flat
    D = bench_data.get("UNSW"); Sm = D["S"][di, D["ntrain"]:]
    reps = 1 if x == "A" else R; hits = 0
    for r in range(reps):
        rng = np.random.default_rng([SEED, CODE, ord(x), di, r])
        Sg = make_stream(Sm, x, rng)
        hits += int(B.river_alarms("PageHinkley", flat(Sg)).size > 0)
    return di, x, hits / reps


def main():
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    W = int(sys.argv[2]) if len(sys.argv) > 2 else max(1, (os.cpu_count() or 2) - 1)
    import bench_data
    D = bench_data.get("UNSW"); names = D["names"]; n = len(names)
    S = json.load(open(os.path.join(RES, "bench_summary.json"), encoding="utf-8"))
    print(f"UNSW data sha256 {D['src_sha256'][:12]} (benchmark: {S['data_sha256']['UNSW'][:12]}); {n} devices; R = {R}; {W} workers", flush=True)
    t0 = time.time()
    from multiprocessing import Pool
    tasks = [(di, x, R) for x in STREAMS for di in range(n)]
    pi = {x: np.zeros(n) for x in STREAMS}
    with Pool(W) as pool:
        for di, x, p in pool.imap_unordered(one, tasks):
            pi[x][di] = p
    ref = json.load(open(os.path.join(RES, "bench_UNSW_PageHinkley.json"), encoding="utf-8"))
    out = {"R": R, "wall_s": round(time.time() - t0, 1), "rungs": {}}
    all_ok = True
    for x in STREAMS:
        refd = np.array([ref["ladder"][x]["pi_by_device"][nm] for nm in names])
        mean_pi, k = round(float(pi[x].mean()), 4), int((pi[x] >= .5).sum())
        dev_ok = bool(np.all(np.abs(pi[x].round(4) - refd) < 1e-9))
        sum_ok = abs(mean_pi - S["table1"]["UNSW"]["PageHinkley"][x]["mean_pi"]) < 5e-4 and k == S["table1"]["UNSW"]["PageHinkley"][x]["k"]
        ok = dev_ok and sum_ok if R == 200 else sum_ok
        all_ok &= ok
        out["rungs"][x] = {"mean_pi": mean_pi, "k": k, "per_device_identical": dev_ok, "summary_match": bool(sum_ok)}
        print(f"rung {x}: mean pi {mean_pi:.4f} (k = {k}); per-device identical to benchmark: {dev_ok}; bench_summary match: {sum_ok}", flush=True)
    out["RESULT"] = "MATCH" if all_ok else "MISMATCH"
    os.makedirs(os.path.join(HERE, "..", "reproduced"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "..", "reproduced", "ph_unsw_rerun.json"), "w", encoding="utf-8"), indent=1)
    print("RESULT:", out["RESULT"], f"({out['wall_s']} s)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
