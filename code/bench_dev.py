"""H15 · PA4 · DEV pass (BEFORE hashing BENCH_SPEC): (1) check numba KSWIN matches river alarm by alarm;
(2) 4 detectors (ADWIN, KSWIN, Page-Hinkley, CUSUM) × UNSW stream A, R = 20 (only KSWIN varies with seed);
(3) time 8 detectors / stream on the 3 datasets to estimate total runtime. Writes results/bench_dev.json (label DEV)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bench_data, bench_lib as B
from h15lib import make_stream, flat

sys.stdout.reconfigure(encoding="utf-8")
t0 = time.time(); out = {"label": "DEV", "date": time.strftime("%Y-%m-%d %H:%M:%S")}
U = bench_data.get("UNSW"); C = bench_data.get("CIC"); E = bench_data.get("CESNET")
# (1) KSWIN matches river: 6 UNSW streams (A and D) + 6 CIC streams, different seeds
streams, seeds = [], []
for D, n in ((U, 3), (C, 3)):
    for i in range(n):
        Sm = D["S"][i, D["ntrain"]:]
        streams.append(flat(Sm)); seeds.append(i)
        streams.append(flat(make_stream(Sm, "D", np.random.default_rng(i)))); seeds.append(100 + i)
ok, n = B.kswin_selfcheck(streams, seeds)
out["kswin_selfcheck"] = {"match": ok, "n": n, "kcrit_of_30": B.KS_KCRIT}
print("KSWIN matches river:", ok, "/", n, "kcrit", B.KS_KCRIT, round(time.time() - t0), "s", flush=True)
# (2) DEV 4 detectors × UNSW A, R = 20
hU = B.cusum_h(16 * 1440)
dev = {d: [] for d in ("ADWIN", "KSWIN", "PageHinkley", "CUSUM")}
for i, nm in enumerate(U["names"]):
    Str, Sm = U["S"][i, :3], U["S"][i, 3:]
    x = flat(Sm); tr = flat(Str)
    a = [B.river_alarms("ADWIN", x).size > 0] * 20
    p = [B.river_alarms("PageHinkley", x).size > 0] * 20
    k = [B.kswin_alarms(x, r).size > 0 for r in range(20)]
    c = [B.cusum_alarms(x, tr.mean(), tr.std(ddof=1), hU).size > 0] * 20
    for d, v in zip(dev, (a, k, p, c)): dev[d].append(float(np.mean(v)))
out["dev_UNSW_A_R20"] = {d: {"mean_pi": round(float(np.mean(v)), 4), "k": int(np.sum(np.array(v) >= .5)), "n": len(v)} for d, v in dev.items()}
out["cusum_h"] = {"UNSW": hU, "CIC": B.cusum_h(14 * 360), "CESNET": B.cusum_h(140 * 24)}
print("DEV:", out["dev_UNSW_A_R20"], flush=True)
# (3) time of 8 detectors / stream
tm = {}
for ds, D, N in (("UNSW", U, 16 * 1440), ("CIC", C, 14 * 360), ("CESNET", E, 140 * 24)):
    h = B.cusum_h(N); ts = []
    for i in range(3):
        rng = np.random.default_rng(i); Str, Sm = D["S"][i, :D["ntrain"]], D["S"][i, D["ntrain"]:]
        t = time.time(); B.run_all(Str, make_stream(Sm, "D", rng), "D", rng, 1000 + i, h); ts.append(time.time() - t)
    tm[ds] = round(float(np.median(ts)), 3)
out["sec_per_stream_8det"] = tm
nd = {"UNSW": len(U["names"]), "CIC": len(C["names"]), "CESNET": len(E["names"])}
out["n_devices"] = nd
est = {}
for ds, R in (("UNSW", 200), ("CIC", 200), ("CESNET", 50), ("CESNET_R100", 100)):
    k = ds.split("_")[0]; est[ds] = round(nd[k] * (4 * R + 1) * tm[k] / 3600, 2)
est["PC_UNSW_R50"] = round(nd["UNSW"] * 50 * 3 * 2 * tm["UNSW"] / 3600, 2); est["PC_CIC_R50"] = round(nd["CIC"] * 50 * 3 * 2 * tm["CIC"] / 3600, 2)
out["cpu_hours_est"] = est; out["runtime_s"] = round(time.time() - t0, 1)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(os.path.join(HERE, "..", "results", "bench_dev.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
