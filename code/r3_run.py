"""R3 addendum analyses (submission_package/JISA/R3_ADDENDUM_SPEC.md). Post hoc / sensitivity only.
Writes results/r3_<analysis>.json; never modifies existing result files.
Usage: python -I r3_run.py e1|e2|e3|e4|e5|e6 [...]     (R3_WORKERS sets the number of processes)
"""
import os, sys, json, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
SPEC = os.path.join(HERE, "..", "specs", "R3_ADDENDUM_SPEC.md")
SEED = 20261214; BSEED = 20261211; ALPHA = 0.05
CODE = {"UNSW": 1, "CIC": 2, "CESNET": 3}
NMON = {"UNSW": 16 * 1440, "CIC": 14 * 360, "CESNET": 140 * 24}
DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]
STREAMS = "ADFEB"; WORKERS = int(os.environ.get("R3_WORKERS", "7"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def r4(x):
    return None if x is None else round(float(x), 4)


def meta():
    return {"spec_sha256": sha(SPEC), "script_sha256": sha(os.path.abspath(__file__)),
            "finished": time.strftime("%Y-%m-%d %H:%M:%S %z")}


def save(name, obj):
    obj = {"meta": meta(), **obj}
    json.dump(obj, open(os.path.join(RES, f"r3_{name}.json"), "w", encoding="utf-8"), indent=1)
    print("wrote", name, flush=True)


_D = {}


def data(ds):
    if ds not in _D:
        import bench_data
        _D[ds] = bench_data.get(ds)
    return _D[ds]


def pool_map(fn, tasks):
    from multiprocessing import Pool
    out = []
    t0 = time.time()
    with Pool(WORKERS) as pool:
        for i, o in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            out.append(o)
            if i % 20 == 0:
                print(f"[{time.time() - t0:6.0f}s] {i + 1}/{len(tasks)}", flush=True)
    return out


def tau(a, b):
    from scipy.stats import kendalltau
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(kendalltau(a, b).statistic)


# ---------------- E1 ----------------
def e1():
    import bench_lib as B
    from h15lib import flat
    D = data("UNSW"); names = D["names"]; n = len(names)
    const = [str(x) for x in D["a5_drop"]]; idx = [i for i, nm in enumerate(names) if nm not in const]
    out = {"n": n, "n_nonconstant": len(idx), "constant_devices": const, "ceiling": r4(len(idx) / n)}
    z = np.load(os.path.join(RES, "bench_raw_UNSW.npz")); raw = {k: z[k] for k in z.files}
    pc = {}
    for det in DETS:
        pc[det] = {}
        for form in ("level", "cluster"):
            pc[det][form] = {}
            for dl in (1, 2, 4):
                aft, ear = [], []
                for i in idx:
                    A = raw[f"P|{i}|{form}|{det}|{dl}"]; fm, inj = A[:, 2], A[:, 3]; hit = A[:, 0] > 0
                    aft.append(float((hit & (fm >= inj)).mean())); ear.append(float((hit & (fm < inj)).mean()))
                pc[det][form][str(dl)] = {"P_after": r4(np.mean(aft)), "P_early": r4(np.mean(ear))}
    out["poscontrol_n13"] = pc
    z = np.load(os.path.join(RES, "m1_raw_UNSW.npz")); m1 = {k: z[k] for k in z.files}
    pl = {}
    for det in DETS:
        pl[det] = {}
        for b in "DB":
            pl[det][b] = {}
            for f in ("level", "cluster"):
                tdr = {dl: float(np.mean([m1[f"{b}|{i}|{f}|{dl}|{det}"][:, 0].mean() for i in idx])) for dl in (0, 1, 2, 4)}
                far = float(np.mean([m1[f"{b}|{i}|{f}|0|{det}"][:, 1].mean() for i in idx]))
                pl[det][b][f] = {"TDR": {str(k): r4(v) for k, v in tdr.items()}, "FAR": r4(far)}
    out["placebo_n13"] = pl
    taus = {}
    for f in ("level", "cluster"):
        sB = [pl[d]["B"][f]["TDR"]["4"] * (1 - pl[d]["B"][f]["FAR"]) for d in DETS]
        sD = [pl[d]["D"][f]["TDR"]["4"] - pl[d]["D"][f]["TDR"]["0"] for d in DETS]
        taus[f] = r4(tau(sB, sD))
    out["tau_b_n13"] = taus
    # power counted over all 17 devices for the constant devices (TDR_W at delta = 4, level, background D)
    out["const_tdr4_D_level"] = {det: r4(np.mean([m1[f"D|{names.index(c)}|level|4|{det}"][:, 0].mean() for c in const])) for det in DETS}
    out["const_after4_level"] = {det: r4(np.mean([((raw[f"P|{names.index(c)}|level|{det}|4"][:, 0] > 0) & (raw[f"P|{names.index(c)}|level|{det}|4"][:, 2] >= raw[f"P|{names.index(c)}|level|{det}|4"][:, 3])).mean() for c in const])) for det in DETS}
    # CUSUM on constant devices
    h = B.cusum_h(NMON["UNSW"]); cz = {}
    for c in const:
        i = names.index(c); tr = flat(D["S"][i, :D["ntrain"]]); m = flat(D["S"][i, D["ntrain"]:])
        mu = float(tr.mean()); sd = float(tr.std(ddof=1))
        al = B.cusum_alarms(m, mu, sd, h)
        cz[c] = {"train_unique_values": int(np.unique(tr).size), "monitor_unique_values": int(np.unique(m).size),
                 "score_value": float(m[0]), "train_mean": mu, "train_sd": sd, "monitor_equals_train_mean": bool(np.all(m == mu)),
                 "branch": "sd > 0" if sd > 0 else "sd == 0", "z": float((m[0] - mu) / sd) if sd > 0 else 0.0,
                 "alarms_A": int(al.size), "alarms_per_day_A": r4(al.size / 16)}
    out["cusum_constant"] = cz
    apd = [raw[f"L|{i}|A|CUSUM"][:, 0].mean() / 16 for i in range(n)]
    out["cusum_apd_A_all"] = r4(np.mean(apd))
    out["cusum_apd_A_n13"] = r4(np.mean([apd[i] for i in idx]))
    out["cusum_apd_A_constant_share"] = r4(sum(apd[names.index(c)] for c in const) / sum(apd))
    out["cusum_h_UNSW"] = h
    save("e1", out)


# ---------------- E2 ----------------
def pooled_shuffle(Str, Sm, rng):
    """Pool training and monitored values, shuffle, refill the non-missing positions in order."""
    full = np.vstack([Str, Sm]); ok = ~np.isnan(full); v = full[ok].copy(); rng.shuffle(v)
    o = full.copy(); o[ok] = v
    return o[:Str.shape[0]], o[Str.shape[0]:]


def e2_task(a):
    ds, di, R = a
    import bench_lib as B
    from h15lib import make_stream, flat
    D = data(ds); ntr = D["ntrain"]; Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]
    h = B.cusum_h(NMON[ds]); tr = flat(Str); mu0 = float(tr.mean()); sd0 = float(tr.std(ddof=1)) if tr.size > 1 else 0.0
    own = {x: 0 for x in STREAMS}; bstd = {"CUSUM_B": 0, "CTMday_B": 0, "CUSUM_Bstar": 0, "CTMday_Bstar": 0}
    for r in range(R):
        for x in STREAMS:
            rng = np.random.default_rng([SEED, CODE[ds], 2, ord(x), di, r])
            Sg = make_stream(Sm, x, rng); v = flat(Sg); mu = float(v.mean()); sd = float(v.std(ddof=1))
            own[x] += int(B.cusum_alarms(v, mu, sd, h).size > 0)
            if x == "B":
                bstd["CUSUM_B"] += int(B.cusum_alarms(v, mu0, sd0, h).size > 0)
                al, _ = B.ctm_block_alarms(Str, Sg, 1, rng); bstd["CTMday_B"] += int(al.size > 0)
        rng = np.random.default_rng([SEED, CODE[ds], 2, ord("*"), di, r])
        T2, M2 = pooled_shuffle(Str, Sm, rng); t2 = flat(T2); v2 = flat(M2)
        bstd["CUSUM_Bstar"] += int(B.cusum_alarms(v2, float(t2.mean()), float(t2.std(ddof=1)), h).size > 0)
        al, _ = B.ctm_block_alarms(T2, M2, 1, rng); bstd["CTMday_Bstar"] += int(al.size > 0)
    return ds, di, {f"CUSUM_own_{x}": own[x] / R for x in STREAMS} | {k: v / R for k, v in bstd.items()}, sd0


def e2():
    R = 50; tasks = [(ds, di, R) for ds in ("UNSW", "CIC", "CESNET") for di in range(len(data(ds)["names"]))]
    res = pool_map(e2_task, tasks); out = {"R": R}
    for ds in ("UNSW", "CIC", "CESNET"):
        rows = sorted([x for x in res if x[0] == ds], key=lambda t: t[1])
        keys = list(rows[0][2].keys()); zero = [r[1] for r in rows if not r[3] > 1e-12]
        pos = [r for r in rows if r[1] not in zero]
        out[ds] = {"n": len(rows), "n_zero_train_sd": len(zero),
                   "mean_pi": {k: r4(np.mean([r[2][k] for r in rows])) for k in keys},
                   "k": {k: int(sum(r[2][k] >= .5 for r in rows)) for k in keys},
                   "mean_pi_nonzero_sd": {k: r4(np.mean([r[2][k] for r in pos])) for k in keys}}
    save("e2", out)


# ---------------- E3 ----------------
def e3_task(a):
    ds, di, kind, R = a
    import bench_lib as B
    from h15lib import make_stream
    D = data(ds); ntr = D["ntrain"]; Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]
    h = B.cusum_h(NMON[ds]); hits = {d: 0 for d in DETS}
    for r in range(R):
        rng = np.random.default_rng([SEED, CODE[ds], 3, ord(kind), di, r])
        Sg = make_stream(make_stream(Sm, "D", rng), kind, rng)
        res = B.run_all(Str, Sg, kind, rng, r, h, 1, None)
        for d in DETS:
            hits[d] += int(res[d][0] > 0)
    return ds, di, kind, {d: hits[d] / R for d in DETS}


def e3():
    RS = {"UNSW": 200, "CIC": 200, "CESNET": 100}
    tasks = [(ds, di, k, RS[ds]) for ds in ("UNSW", "CESNET", "CIC") for di in range(len(data(ds)["names"])) for k in "FE"]
    res = pool_map(e3_task, tasks); out = {"R": RS}
    S = json.load(open(os.path.join(RES, "bench_summary.json"), encoding="utf-8"))
    for ds in RS:
        n = len(data(ds)["names"]); out[ds] = {}
        for d in DETS:
            pi = {k: np.zeros(n) for k in "FE"}
            for x in res:
                if x[0] == ds: pi[x[2]][x[1]] = x[3][d]
            t1 = S["table1"][ds][d]
            out[ds][d] = {"FoD": {"mean_pi": r4(pi["F"].mean()), "k": int((pi["F"] >= .5).sum())},
                          "EoD": {"mean_pi": r4(pi["E"].mean()), "k": int((pi["E"] >= .5).sum())},
                          "D_minus_FoD": r4(t1["D"]["mean_pi"] - pi["F"].mean()),
                          "FoD_minus_EoD": r4(pi["F"].mean() - pi["E"].mean()),
                          "EoD_minus_B": r4(pi["E"].mean() - t1["B"]["mean_pi"])}
    save("e3", out)


# ---------------- E4 ----------------
def ks_kcrit(level):
    from scipy import stats
    for k in range(1, 31):
        a = np.arange(30.0); b = a + k
        st, p = stats.ks_2samp(a, b, method="exact")
        if p <= level and k >= 4:
            return k
    return 31


def _maxstat_factory():
    from numba import njit

    @njit(cache=True)
    def maxstat(z, k):
        sp = 0.0; sm = 0.0; m = 0.0
        for t in range(z.size):
            sp = max(0.0, sp + z[t] - k); sm = max(0.0, sm - z[t] - k)
            if sp > m: m = sp
            if sm > m: m = sm
        return m
    return maxstat


def e4_task(a):
    ds, di, R = a
    import bench_lib as B
    from h15lib import make_stream, flat
    maxstat = _maxstat_factory()
    D = data(ds); ntr = D["ntrain"]; Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]
    N = NMON[ds]; kc = ks_kcrit(ALPHA / N); h0 = B.cusum_h(N)
    tr = flat(Str); mu = float(tr.mean()); sd = float(tr.std(ddof=1)) if tr.size > 1 else 0.0
    ztr = (tr - mu) / sd if sd > 0 else np.zeros_like(tr)
    rb = np.random.default_rng([SEED, CODE[ds], 4, di])
    nm = int(np.sum(~np.isnan(Sm)))
    mx = np.array([maxstat(np.ascontiguousarray(ztr[rb.integers(0, ztr.size, nm)]), 0.5) for _ in range(200)])
    hd = float(np.quantile(mx, 0.95))
    out = {}
    for x in STREAMS:
        c = {"KSWIN_def": 0, "KSWIN_aN": 0, "CUSUM_def": 0, "CUSUM_emp": 0}
        for r in range(R):
            if x == "A":
                v = flat(Sm)
            else:
                rng = np.random.default_rng([BSEED, CODE[ds], ord(x), di, r]); v = flat(make_stream(Sm, x, rng))
            v = np.ascontiguousarray(v, float); idx = B.kswin_idx(r, v.size)
            c["KSWIN_def"] += int(B._kswin_run(v, idx, B.KS_KCRIT).size > 0)
            c["KSWIN_aN"] += int(B._kswin_run(v, idx, kc).size > 0)
            c["CUSUM_def"] += int(B.cusum_alarms(v, mu, sd, h0).size > 0)
            c["CUSUM_emp"] += int(B.cusum_alarms(v, mu, sd, hd).size > 0)
        out[x] = {k: v / R for k, v in c.items()}
    return ds, di, out, hd, kc, sd


def e4():
    R = 50; tasks = [(ds, di, R) for ds in ("UNSW", "CIC", "CESNET") for di in range(len(data(ds)["names"]))]
    res = pool_map(e4_task, tasks); out = {"R": R}
    for ds in ("UNSW", "CIC", "CESNET"):
        rows = sorted([x for x in res if x[0] == ds], key=lambda t: t[1]); n = len(rows)
        nz = [r for r in rows if r[5] > 1e-12]
        out[ds] = {"n": n, "kswin_kcrit_aN": rows[0][4], "kswin_kcrit_default": None,
                   "h_emp_median": r4(np.median([r[3] for r in nz])), "h_emp_min": r4(min(r[3] for r in nz)), "h_emp_max": r4(max(r[3] for r in nz)),
                   "h_default": r4(__import__("bench_lib").cusum_h(NMON[ds])), "n_zero_train_sd": n - len(nz)}
        for x in STREAMS:
            for key in ("KSWIN_def", "KSWIN_aN", "CUSUM_def", "CUSUM_emp"):
                v = np.array([r[2][x][key] for r in rows]); w = np.array([r[2][x][key] for r in nz])
                out[ds].setdefault(key, {})[x] = {"mean_pi": r4(v.mean()), "k": int((v >= .5).sum()), "mean_pi_nonzero_sd": r4(w.mean())}
    import bench_lib
    for ds in ("UNSW", "CIC", "CESNET"):
        out[ds]["kswin_kcrit_default"] = int(bench_lib.KS_KCRIT)
    save("e4", out)


# ---------------- E5 ----------------
def e5_task(a):
    ds, di, R = a
    import bench_lib as B, m1_lib as M
    D = data(ds); ntr = D["ntrain"]; W = D["W"]; Str, Sm = D["S"][di, :ntr], D["S"][di, ntr:]
    h = B.cusum_h(NMON[ds]); m = 2 * W; wins = tuple(sorted({60, 360, W}))
    anyal = {d: 0 for d in DETS}; inw = {d: {w: 0 for w in wins} for d in DETS}
    for r in range(R):
        rng = np.random.default_rng([SEED, CODE[ds], 5, di, r])
        res = M.run_full(Str, Sm.copy(), "A", rng, r, h, 1, None)
        for d in DETS:
            t = res[d]; anyal[d] += int(t.size > 0)
            for w in wins:
                inw[d][w] += int(((t >= m) & (t < m + w)).any())
    return ds, di, {d: {"pi": anyal[d] / R, **{f"tdr_{w}": inw[d][w] / R for w in wins}} for d in DETS}


def e5_parts(ds, W):
    part = os.path.join(os.environ.get("H15_CACHE", ""), "m1_parts"); n = len(data(ds)["names"])
    wins = tuple(sorted({60, 360, W})); m = 2 * W; out = {}
    for b in "DB":
        acc = {(d, dl, w): [] for d in DETS for dl in (0, 4) for w in wins}
        for di in range(n):
            z = np.load(os.path.join(part, f"{ds}_{di}_{b}.npz"))
            for d in DETS:
                for dl, key in ((0, f"0|0|{d}"), (4, f"level|4|{d}")):
                    t, off = z[key + "|t"], z[key + "|off"]; ends = np.r_[off[1:], t.size]
                    for w in wins:
                        acc[(d, dl, w)].append(np.mean([((t[s:e] >= m) & (t[s:e] < m + w)).any() for s, e in zip(off, ends)]))
        out[b] = {d: {str(dl): {str(w): r4(np.mean(acc[(d, dl, w)])) for w in wins} for dl in (0, 4)} for d in DETS}
    return out


def e5():
    R = 50; tasks = [(ds, di, R) for ds in ("UNSW", "CIC") for di in range(len(data(ds)["names"]))]
    res = pool_map(e5_task, tasks); out = {"R": R}
    for ds in ("UNSW", "CIC"):
        W = data(ds)["W"]; rows = sorted([x for x in res if x[0] == ds], key=lambda t: t[1])
        out[ds] = {"W_day": W, "A": {d: {k: r4(np.mean([r[2][d][k] for r in rows])) for k in rows[0][2][d]} | {"k": int(sum(r[2][d]["pi"] >= .5 for r in rows))} for d in DETS},
                   "placebo_backgrounds": e5_parts(ds, W)}
    save("e5", out)


# ---------------- E6 ----------------
def e6():
    from scipy.stats import beta
    S = json.load(open(os.path.join(RES, "bench_summary.json"), encoding="utf-8")); out = {"cp95_piA": {}}
    for ds in ("UNSW", "CIC", "CESNET"):
        z = np.load(os.path.join(RES, f"bench_raw_{ds}.npz")); n = len(data(ds)["names"]); out["cp95_piA"][ds] = {}
        for d in DETS:
            k = int(sum(z[f"L|{i}|A|{d}"][0, 0] > 0 for i in range(n)))
            lo = 0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1)); hi = 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))
            assert abs(k / n - S["table1"][ds][d]["A"]["mean_pi"]) < 5e-4
            out["cp95_piA"][ds][d] = {"k": k, "n": n, "lo": r4(lo), "hi": r4(hi)}
    out["tau_boot"] = {}
    for ds in ("UNSW", "CIC"):
        z = np.load(os.path.join(RES, f"m1_raw_{ds}.npz")); n = len(data(ds)["names"])
        g = lambda b, dl, d, c: np.array([z[f"{b}|{i}|level|{dl}|{d}"][:, c].mean() for i in range(n)])
        T4B = {d: g("B", 4, d, 0) for d in DETS}; FB = {d: g("B", 0, d, 1) for d in DETS}
        T4D = {d: g("D", 4, d, 0) for d in DETS}; T0D = {d: g("D", 0, d, 0) for d in DETS}
        rng = np.random.default_rng(0); taus = []
        point = tau([T4B[d].mean() * (1 - FB[d].mean()) for d in DETS], [(T4D[d] - T0D[d]).mean() for d in DETS])
        for _ in range(2000):
            ix = rng.integers(0, n, n)
            t = tau([T4B[d][ix].mean() * (1 - FB[d][ix].mean()) for d in DETS], [(T4D[d][ix] - T0D[d][ix]).mean() for d in DETS])
            if t is not None: taus.append(t)
        taus = np.array(taus)
        out["tau_boot"][ds] = {"point": r4(point), "lo": r4(np.quantile(taus, .025)), "hi": r4(np.quantile(taus, .975)),
                               "share_gt_0.5": r4((taus > 0.5).mean()), "n_valid": int(taus.size)}
    save("e6", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in sys.argv[1:]:
        t0 = time.time(); globals()[a](); print(a, f"{time.time() - t0:.0f} s", flush=True)
