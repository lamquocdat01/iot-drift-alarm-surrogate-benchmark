"""H15 · CIC IoT 2022 · step 1: confirmation per PREREG_H15_v2.md + A13–A16.
Input : sparse agg from cic_aggregate.py, results/cic_branch.json, results/cic_coverage.json.
Output: results/confirm_cic_<config>.json, results/confirm_cic_summary.json.
Usage : python -I cic_confirm.py <active_sparse.npz>
"""
import os, sys, json, time, datetime as dt, platform
import numpy as np, scipy, sklearn, numba
from scipy.stats import binom, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import h15lib
from h15lib import load_scores, conformal_p, power_first_cross, make_stream, cp, flat, ALPHA, EPS
from ctm_lib import mixture_first_cross, cusum_first_cross
from dayblock_rank import rank_lr_wealth, first_cross

RES = os.path.join(HERE, "..", "results")
BASE = os.path.join(os.environ.get("H15_DATA", "data"), "CIC_IoT_2022")
SEEDS = [0, 1, 2, 3, 4]; TAG = 1401
EGRID = np.linspace(0.01, 0.99, 99)
STREAMS = "ABCDF"
NB = 2000
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def macstr(m):
    return ":".join(f"{(int(m) >> (8 * (5 - i))) & 255:02x}" for i in range(6))


def is_group(m):
    return ((int(m) >> 40) & 1) == 1


def dnum(s):
    return (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days


# ---------- z_fixed of BL V1 (copied verbatim from s1d1_main.py) ----------
def z_fixed(Str, Sg):
    med = np.nanmedian(Str, axis=0); mad = np.nanmedian(np.abs(Str - med), axis=0)
    floor = max(1e-3 * np.nanmedian(np.abs(Str - np.nanmedian(Str))), 1e-9)
    return (Sg - med) / np.maximum(mad, floor)


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()


def wil_gt0(x):
    x = np.asarray(x, float)
    if np.all(x == 0): return 1.0
    return float(wilcoxon(x, alternative="greater").pvalue)


def boot_ci(x, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (NB, len(x)))].mean(axis=1)
    return [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]


def summarize(pis):
    pis = np.asarray(pis, float); k = int((pis >= .5).sum()); lo, hi = cp(k, len(pis))
    return {"mean_pi": round(float(pis.mean()), 4), "boot95": boot_ci(pis), "k_majority": k, "n": len(pis),
            "cp95": [round(lo, 4), round(hi, 4)], "holds_alpha": bool(pis.mean() <= ALPHA and k <= 1)}


def kblocks(H, K):
    """A15(b): hours per group differ by ≤ 1; remainder gives one extra hour to each group from the first. Returns list of (first hour, last hour+1) as indices within the window."""
    q, r = divmod(H, K); out = []; s = 0
    for i in range(K):
        n = q + (1 if i < r else 0); out.append((s, s + n)); s += n
    return out


# ---------- sparse data ----------
def load_sparse(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


GW_A17 = ("d2:fb:a8:6e:fd:0a", "3c:18:a0:41:c3:a0")  # A17(a): drop both


def is_la(m):
    return ((int(m) >> 41) & 1) == 1  # U/L bit of the first octet


def choose_units(sp, train_days, drop=GW_A17):
    """prereg v2 §2 + A17(a): source MACs (eth.src) in the train phase window, excluding group MACs (I/G) and MACs in `drop`.
    Partner counts under two counting schemes are still reported (not used for selection)."""
    P = sp["pairs"]; day = P[:, 0] // 1440
    Pt = P[np.isin(day, train_days)]
    src = np.unique(Pt[:, 1]); cand = [m for m in src if not is_group(m)]
    a = np.concatenate([Pt[:, 1], Pt[:, 2]]); b = np.concatenate([Pt[:, 2], Pt[:, 1]])
    ab = np.unique(np.stack([a, b], 1), axis=0); ab = ab[ab[:, 0] != ab[:, 1]]
    cnt_all = {}; cnt_uni = {}
    for x, y in ab:
        cnt_all[x] = cnt_all.get(x, 0) + 1
        if not is_group(y): cnt_uni[x] = cnt_uni.get(x, 0) + 1
    rank_all = sorted(cand, key=lambda m: -cnt_all.get(m, 0)); rank_uni = sorted(cand, key=lambda m: -cnt_uni.get(m, 0))
    units = sorted(m for m in cand if macstr(m) not in drop)
    info = {"n_src_macs_train": int(len(src)), "n_group_src_removed": int(len(src) - len(cand)),
            "dropped_gateway_A17": [d for d in drop if d in {macstr(m) for m in cand}],
            "top5_partners_all": [(macstr(m), cnt_all.get(m, 0)) for m in rank_all[:5]],
            "top5_partners_unicast": [(macstr(m), cnt_uni.get(m, 0)) for m in rank_uni[:5]],
            "n_after_gateway": len(units), "n_locally_administered_after_gateway": int(sum(is_la(m) for m in units)),
            "locally_administered": [macstr(m) for m in units if is_la(m)]}
    return units, info


def build_npz(sp, units, days, cov_rows, outdir, state="Active", off_h=4):
    """X[dev, day, 1440, 4] (log1p applied in load_scores), mask = phase minutes fully covered by captures of `state` (C2)."""
    plo, phi_ = int(sp["phase_lo"]), int(sp["phase_hi"])
    iv = sorted((r["start"], r["end"]) for r in cov_rows if r["state"] == state)
    mask = np.zeros((len(days), 1440), bool)
    for j, d in enumerate(days):
        for m in range(plo, phi_):
            a = d * 86400 + off_h * 3600 + m * 60
            mask[j, m] = any(x <= a and a + 60 <= y for x, y in iv)
    ui = {int(m): i for i, m in enumerate(units)}; di = {int(d): j for j, d in enumerate(days)}
    X = np.zeros((len(units), len(days), 1440, 4))
    K, V = sp["keys"], sp["vals"]
    for (mac, kt), v in zip(K, V):
        i = ui.get(int(mac)); j = di.get(int(kt) // 1440)
        if i is None or j is None: continue
        X[i, j, int(kt) % 1440] = v
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, "agg_1min.npz"), X=X, mask=mask,
                        days=np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(d))).isoformat() for d in days]),
                        names=np.array([macstr(m) for m in units]))
    return mask


# ---------- one configuration ----------
def run_config(name, root, ntrain, mon_start, plo, phi_, excl=True, streams=STREAMS, ks=(1, 2, 4)):
    if excl:
        D = load_scores(ntrain=ntrain, root=root, excl_a5=True)
    else:
        old = h15lib.MIN_ACT; h15lib.MIN_ACT = 0.0
        try: D = load_scores(ntrain=ntrain, root=root, excl_a5=False)
        finally: h15lib.MIN_ACT = old
    NAMES = D["names"]; nd = len(D["days"]); nmon = nd - mon_start
    H = (phi_ - plo) // 60
    WU = {k: 1 / (nmon - 1) for k in range(2, nmon + 1)}
    log(name, "n =", len(NAMES), "excluded", len(D["excluded"]), "train", ntrain, "mon days", nmon)
    rec = {}
    for di, dev in enumerate(NAMES):
        Sfull = D["scores"][dev][:, plo:phi_]
        Str, Sg = Sfull[:ntrain], Sfull[mon_start:]
        for s in SEEDS:
            for kind in streams:
                rng = np.random.default_rng([s, ord(kind), di, TAG])
                S = make_stream(Sg, kind, rng); x = flat(S); N = x.size
                p = conformal_p(x, rng.uniform(size=N))
                r = {"i_power": power_first_cross(p, EPS, 1 / ALPHA), "ii_mixture": mixture_first_cross(p, EGRID, 1 / ALPHA),
                     "iii_ecusum": cusum_first_cross(p, EPS, N / ALPHA)}
                z = flat(z_fixed(Str, S)); pz = conformal_p(z, rng.uniform(size=z.size))
                r["BL_V1"] = power_first_cross(pz, EPS, 1 / ALPHA)
                for K in ks:
                    if K > H: continue
                    Y = np.stack([np.nanmean(S[:, a * 60:b * 60], axis=1) for a, b in kblocks(H, K)], axis=1)
                    r[f"RU_K{K}"] = first_cross(rank_lr_wealth(Y, WU), ALPHA)
                for m, t in r.items():
                    rec.setdefault((m, kind), {}).setdefault(dev, []).append(int(t) >= 0)
    A = {k: np.array([np.mean(v[d]) for d in NAMES]) for k, v in rec.items()}
    summ = {f"{m}|{k}": summarize(A[(m, k)]) | {"pi_by_device": dict(zip(NAMES, A[(m, k)].round(2).tolist()))} for (m, k) in A}
    out = {"config": name, "n": len(NAMES), "devices": NAMES, "excluded": D["excluded"], "ntrain": ntrain,
           "mon_start_day_index": mon_start, "n_mon_days": nmon, "days": list(map(str, D["days"])), "summary": summ}
    # H1c
    n = len(NAMES)
    ks_ = {m: int((A[(m, "A")] >= .5).sum()) for m in ("i_power", "ii_mixture", "iii_ecusum")}
    praw = [float(binom.sf(ks_[m] - 1, n, ALPHA)) if ks_[m] > 0 else 1.0 for m in ks_]
    padj = holm(praw)
    out["H1c"] = {"k": ks_, "n": n, "p_raw": dict(zip(ks_, np.round(praw, 6).tolist())), "p_holm": dict(zip(ks_, np.round(padj, 6).tolist())),
                  "verdict": ("cannot be evaluated (n < 10)" if n < 10 else ("PASS" if min(padj) < .05 else "FAIL"))}
    if set("BCDF") <= set(streams):
        pD, pC, pF, pB = (A[("i_power", k)] for k in "DCFB")
        P = .5 * ((pD - pF) + (pC - pB)); W = .5 * ((pD - pC) + (pF - pB))
        pp, pw = wil_gt0(P), wil_gt0(W); a2 = holm([pp, pw])
        out["H2c"] = {"P_mean": round(float(P.mean()), 4), "W_mean": round(float(W.mean()), 4),
                      "p_raw": {"P": round(pp, 6), "W": round(pw, 6)}, "p_holm": {"P": round(a2[0], 6), "W": round(a2[1], 6)},
                      "verdict": "PASS" if (a2[0] < .05 and a2[1] < .05) else "FAIL",
                      "report_only_W_gt_P": {"median_W_minus_P": round(float(np.median(W - P)), 4), "frac_W_gt_P": round(float(np.mean(W > P)), 4)},
                      "P_by_device": dict(zip(NAMES, P.round(3).tolist())), "W_by_device": dict(zip(NAMES, W.round(3).tolist()))}
    log(name, "H1c", out["H1c"]["verdict"], ks_, "H2c", out.get("H2c", {}).get("verdict"))
    return out


def main(sparse_path, idle_path=None):
    sp = load_sparse(sparse_path)
    br = json.load(open(os.path.join(RES, "cic_branch.json"), encoding="utf-8"))
    cov = json.load(open(os.path.join(RES, "cic_coverage.json"), encoding="utf-8"))["files"]
    days = [dnum(s) for s in br["usable_days"]]; plo, phi_ = int(sp["phase_lo"]), int(sp["phase_hi"])
    assert list(sp["days"]) == days
    dfree = [d for d in days if d >= dnum("2021-11-08")]
    u_main, info_main = choose_units(sp, days[:5])
    u_df, info_df = choose_units(sp, dfree[:5])
    u_keep, _ = choose_units(sp, days[:5], drop=(GW_A17[1],))
    u_nola = [m for m in u_main if not is_la(m)]
    roots = {k: os.path.join(BASE, "agg_" + k) for k in ("main", "dstfree", "keep_d2fb", "drop_LA")}
    m1 = build_npz(sp, u_main, days, cov, roots["main"])
    build_npz(sp, u_df, dfree, cov, roots["dstfree"])
    build_npz(sp, u_keep, days, cov, roots["keep_d2fb"])
    build_npz(sp, u_nola, days, cov, roots["drop_LA"])
    maskinfo = {"masked_frac_in_phase_by_day": {br["usable_days"][j]: round(1 - float(m1[j, plo:phi_].mean()), 4) for j in range(len(days))}}
    R = {}
    R["main"] = run_config("main", roots["main"], 5, 5, plo, phi_)
    R["dstfree"] = run_config("dstfree", roots["dstfree"], 5, 5, plo, phi_)
    R["sens_nt3"] = run_config("sens_nt3", roots["main"], 3, 3, plo, phi_)
    R["sens_nt7"] = run_config("sens_nt7", roots["main"], 7, 7, plo, phi_)
    R["sens_nt3_mon_from_d8"] = run_config("sens_nt3_mon_from_d8", roots["main"], 3, 7, plo, phi_)
    R["sens_nt5_mon_from_d8"] = run_config("sens_nt5_mon_from_d8", roots["main"], 5, 7, plo, phi_)
    R["sens_noexcl"] = run_config("sens_noexcl", roots["main"], 5, 5, plo, phi_, excl=False)
    R["sens_keep_d2fb"] = run_config("sens_keep_d2fb", roots["keep_d2fb"], 5, 5, plo, phi_)
    R["sens_drop_LA"] = run_config("sens_drop_LA", roots["drop_LA"], 5, 5, plo, phi_)
    idle = {}
    if idle_path:
        si = load_sparse(idle_path)
        bi = json.load(open(os.path.join(RES, "cic_branch_idle.json"), encoding="utf-8"))
        nd = [dnum(s) for s in bi["usable_days"]]; assert list(si["days"]) == nd
        ilo, ihi = int(si["phase_lo"]), int(si["phase_hi"])
        for nm, nights in (("idle_main", nd), ("idle_dstfree", [d for d in nd if d >= dnum("2021-11-08")])):
            if len(nights) < 14:
                idle[nm] = {"verdict": "cannot be evaluated", "n_nights": len(nights)}; continue
            u, inf = choose_units(si, nights[:5])
            rt = os.path.join(BASE, "agg_" + nm)
            build_npz(si, u, nights, cov, rt, state="Idle", off_h=16)
            R[nm] = run_config(nm, rt, 5, 5, ilo, ihi, streams="AB", ks=()) | {"units": inf, "label": "SECONDARY (A15(c), A17(c))"}
            idle[nm] = R[nm]["H1c"]
    h1m, h1d = R["main"]["H1c"]["verdict"], R["dstfree"]["H1c"]["verdict"]
    if h1m == "PASS" and h1d == "PASS": final = "CONFIRMED"
    elif h1m == "PASS" and h1d != "PASS": final = "not confirmed: time-shift confounding cannot be ruled out"
    elif h1m.startswith("cannot be evaluated"): final = "cannot be evaluated"
    else: final = "R1 not replicated on CIC IoT 2022"
    ver = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "numba": numba.__version__}
    meta = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
            "prereg_v2_sha256": "5e64723667a831ec67c994dd619068c6b29131355783028ed0b89efea940b469",
            "amendments": ["A13", "A14", "A15", "A16", "A17"], "alpha": ALPHA, "seeds": SEEDS, "versions": ver,
            "phase_minutes_from_0400UTC": [plo, phi_], "units_main": info_main, "units_dstfree": info_df,
            "n_units": {"main": len(u_main), "dstfree": len(u_df), "keep_d2fb": len(u_keep), "drop_LA": len(u_nola)}} | maskinfo
    dump = lambda nm, obj: json.dump(obj, open(os.path.join(RES, nm), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
                                     default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for k, v in R.items(): dump(f"confirm_cic_{k}.json", meta | v)
    summ = {"H1c_main": R["main"]["H1c"], "H1c_dstfree": R["dstfree"]["H1c"], "H1c_final_A15a": final,
            "H2c_main": {k: v for k, v in R["main"].get("H2c", {}).items() if not k.endswith("by_device")},
            "H2c_dstfree": {k: v for k, v in R["dstfree"].get("H2c", {}).items() if not k.endswith("by_device")},
            "idle_PHU": idle, "runtime_s": round(time.time() - t0, 1)}
    dump("confirm_cic_summary.json", meta | summ)
    log("FINAL H1c:", final)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
