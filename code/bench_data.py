"""H15 · PA4 — load IF scores for the 3 datasets, cache bench_scores_<dataset>.npz next to the data (new files, named bench_*).
UNSW, CIC: h15lib.load_scores with the PA1 configuration (pa1_pilot.CFG). CESNET: s1d2_scores.npz (322 'ok' series),
day × 24-hour matrix; train/reference = days 112–139, monitoring = days 140–279 (as S1d.2 D_REF, D_MON).
"""
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
# 12-12 21:xx: data copied to a local datasets folder (names contain spaces; CIC has no agg_main\).
# Override each dataset with H15_ROOT_<DATASET>; new cache goes to H15_CACHE (default "cache"), not next to the data.
ROOTS = {"UNSW": os.environ.get("H15_ROOT_UNSW", os.path.join("data", "UNSW")),
         "CIC": os.environ.get("H15_ROOT_CIC", os.path.join("data", "CIC")),
         "CESNET": os.environ.get("H15_ROOT_CESNET", os.path.join("data", "CESNET"))}
CACHE = os.environ.get("H15_CACHE", "cache")
SRC = {"UNSW": "agg_1min.npz", "CIC": "agg_1min.npz", "CESNET": "s1d2_scores.npz"}
CODE = {"UNSW": 1, "CIC": 2, "CESNET": 3}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def get(ds):
    root = ROOTS[ds]; os.makedirs(CACHE, exist_ok=True); cache = os.path.join(CACHE, f"bench_scores_{ds}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        out = {k: z[k] for k in z.files}
        out["names"] = list(out["names"]); out["ntrain"] = int(out["ntrain"]); out["W"] = int(out["W"])
        out["cache"] = cache; out["src_sha256"] = str(out["src_sha256"])
        if "tier_week_pass" in out: out["tier_week_pass"] = out["tier_week_pass"].astype(bool)
        return out
    if ds in ("UNSW", "CIC"):
        from h15lib import load_scores
        cfg = {"UNSW": (3, False, 0, 1440), "CIC": (5, True, 540, 900)}[ds]
        D = load_scores(ntrain=cfg[0], root=root, excl_a5=cfg[1])
        S = np.stack([D["scores"][n][:, cfg[2]:cfg[3]] for n in D["names"]])
        a5 = load_scores(ntrain=cfg[0], root=root, excl_a5=True)["excluded"]
        a5n = sorted(k for k, v in a5.items() if str(v).startswith("A5") and k in D["names"])
        extra = {"a5_drop": np.array(a5n), "excluded": json.dumps({str(k): v for k, v in D["excluded"].items()})}
        ntrain, W = cfg[0], cfg[3] - cfg[2]
    else:
        z = np.load(os.path.join(root, SRC[ds]), allow_pickle=True)
        st = list(z["status"]); ok = [i for i, s in enumerate(st) if s == "ok"]
        names = [str(z["names"][i]) for i in ok]
        raw = json.load(open(os.path.join(RES, "s1d2_raw.json"), encoding="utf-8"))
        tier = {r["name"]: bool(r["pass_week"]) for r in raw["rows"]}
        S = []
        for i in ok:
            a = np.full(280 * 24, np.nan); a[:6718] = z["S"][i]; S.append(a.reshape(280, 24)[112:280])
        S = np.stack(S); ntrain, W = 28, 24
        D = {"names": names}
        extra = {"tier_week_pass": np.array([tier[n] for n in names]), "a5_drop": np.array([], dtype=str), "excluded": "{}"}
    out = {"names": np.array(D["names"]), "S": S, "ntrain": ntrain, "W": W, "src_sha256": sha(os.path.join(root, SRC[ds])), **extra}
    np.savez_compressed(cache, **out)
    return get(ds)


if __name__ == "__main__":
    for ds in sys.argv[1:] or ["UNSW", "CIC", "CESNET"]:
        d = get(ds); print(ds, d["S"].shape, d["ntrain"], d["W"], d["src_sha256"][:8], sha(d["cache"])[:8])
