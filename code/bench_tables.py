"""H15 · PA4 · aggregation: results/bench_<dataset>_<detector>.json, bench_summary.json, B1–B4,
P4/tables/*.tex, P4/fig/*.pdf, P4/numbers_bench.json. Per BENCH_SPEC_H15.md (SHA fbfaf7df…)."""
import os, sys, json, hashlib, platform, datetime as dt
import numpy as np
from scipy.stats import spearmanr, fisher_exact

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results"); P4 = os.path.join(HERE, "..", "P4")
import bench_data
from q1p_common import icc1

ALPHA = 0.05; DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]
SHORT = {"ADWIN": "ADWIN", "KSWIN": "KSWIN", "PageHinkley": "PH", "HDDM_A": "HDDM-A", "HDDM_W": "HDDM-W", "CUSUM": "CUSUM",
         "CTM_power": "CTM", "CTM_day": "CTM-day", "CTM_block180": "CTM-180"}
NMD = {"UNSW": 16, "CIC": 14, "CESNET": 140}; STREAMS = "ADFEB"; DELTAS = (1, 2, 4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def holds(pis):
    pis = np.asarray(pis, float); k = int((pis >= .5).sum())
    return {"mean_pi": round(float(pis.mean()), 4), "k": k, "n": int(pis.size), "holds_alpha": bool(pis.mean() <= ALPHA and k <= 1)}


def boot(x, nb=2000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    b = x[rng.integers(0, x.size, (nb, x.size))].mean(axis=1)
    return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def load_raw(ds):
    z = np.load(os.path.join(RES, f"bench_raw_{ds}.npz"))
    return {k: z[k] for k in z.files}


def icc_map(ds, names):
    if ds in ("UNSW", "CIC"):
        V = json.load(open(os.path.join(RES, f"q1p_V_{ds}.json"), encoding="utf-8"))
        return np.array([V["dev"][n]["icc_score"] for n in names], float), "q1p_V"
    D = bench_data.get(ds); return np.array([icc1(D["S"][i, D["ntrain"]:]) for i in range(len(names))]), "bench (CESNET)"


def sp(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 3 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0: return None
    return round(float(spearmanr(a[m], b[m]).statistic), 4)


def per_dataset(ds):
    D = bench_data.get(ds); names = D["names"]; n = len(names); raw = load_raw(ds)
    a5 = [str(x) for x in D["a5_drop"]]; idx13 = [i for i, nm in enumerate(names) if nm not in a5]
    dets = DETS + (["CTM_block180"] if ds == "CIC" else [])
    icc, icc_src = icc_map(ds, names)
    res = {}
    for det in dets:
        pi = {s: np.array([(raw[f"L|{i}|{s}|{det}"][:, 0] > 0).mean() for i in range(n)]) for s in STREAMS}
        apd = {s: float(np.mean([raw[f"L|{i}|{s}|{det}"][:, 0].mean() / NMD[ds] for i in range(n)])) for s in STREAMS}
        r = {"dataset": ds, "detector": det, "n": n,
             "ladder": {s: holds(pi[s]) | {"alarms_per_device_day": round(apd[s], 4), "pi_by_device": dict(zip(names, pi[s].round(4).tolist()))} for s in STREAMS}}
        dec = {"D_minus_F": pi["D"] - pi["F"], "F_minus_E": pi["F"] - pi["E"], "E_minus_B": pi["E"] - pi["B"], "A_minus_D": pi["A"] - pi["D"]}
        r["decomp"] = {k: {"mean": round(float(v.mean()), 4), "boot95": boot(v)} for k, v in dec.items()}
        r["pi_D_distribution"] = {"ge_0.9": int((pi["D"] >= .9).sum()), "le_0.1": int((pi["D"] <= .1).sum()), "between": int(((pi["D"] > .1) & (pi["D"] < .9)).sum())}
        r["icc_source"] = icc_src
        r["spearman_icc_piA"] = sp(icc, pi["A"]); r["spearman_icc_piD"] = sp(icc, pi["D"])
        if idx13 and ds == "UNSW":
            r["n13"] = {"ladder": {s: holds(pi[s][idx13]) for s in STREAMS},
                        "decomp": {k: round(float(v[idx13].mean()), 4) for k, v in dec.items()}}
        if ds == "CESNET":
            tier = D["tier_week_pass"]; a = pi["A"] > 0
            tab = [[int(a[~tier].sum()), int((~a[~tier]).sum())], [int(a[tier].sum()), int((~a[tier]).sum())]]
            p = float(fisher_exact(tab, alternative="greater").pvalue)
            r["tiers"] = {"not_pass_n": int((~tier).sum()), "pass_n": int(tier.sum()),
                          "piA_not_pass": round(float(a[~tier].mean()), 4), "piA_pass": round(float(a[tier].mean()), 4),
                          "table_[notpass,pass]x[alarm,noalarm]": tab, "fisher_one_sided_p": p,
                          "ladder_by_tier": {t: {s: holds(pi[s][m]) for s in STREAMS} for t, m in (("not_pass", ~tier), ("pass", tier))}}
        if ds != "CESNET":
            pc = {}
            for form in ("level", "cluster"):
                pc[form] = {}
                for dl in DELTAS:
                    after, early, delays = [], [], []
                    for i in range(n):
                        A = raw[f"P|{i}|{form}|{det}|{dl}"]  # (Rpc, 4): count, day, minute, inj
                        fm, inj = A[:, 2], A[:, 3]; hit = A[:, 0] > 0
                        after.append(float((hit & (fm >= inj)).mean())); early.append(float((hit & (fm < inj)).mean()))
                        delays += (fm - inj)[hit & (fm >= inj)].tolist()
                    pc[form][str(dl)] = {"P_after": round(float(np.mean(after)), 4), "P_early": round(float(np.mean(early)), 4),
                                         "median_delay_min": (float(np.median(delays)) if delays else None), "n_after_runs": len(delays)}
            r["poscontrol"] = pc
        res[det] = r
        json.dump(r, open(os.path.join(RES, f"bench_{ds}_{det}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res, names


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj.tolist()


def hypotheses(R):
    U, C, E = R["UNSW"], R["CIC"], R["CESNET"]
    b1 = {d: bool(U[d]["ladder"]["A"]["mean_pi"] > 2 * ALPHA and C[d]["ladder"]["A"]["mean_pi"] > 2 * ALPHA) for d in DETS}

    def dom(r):
        e = r["decomp"]["E_minus_B"]["mean"]; return bool(e > r["decomp"]["F_minus_E"]["mean"] and e > r["decomp"]["D_minus_F"]["mean"])
    b2 = {d: bool(dom(U[d]) and dom(C[d])) for d in DETS}
    b3 = {}
    for d in DETS:
        hA = U[d]["ladder"]["A"]["holds_alpha"] and C[d]["ladder"]["A"]["holds_alpha"]
        pw = any(U[d]["poscontrol"][f]["4"]["P_after"] >= 0.8 and C[d]["poscontrol"][f]["4"]["P_after"] >= 0.8 for f in ("level", "cluster"))
        b3[d] = {"holds_A_both": bool(hA), "power_4sigma_both_any_form": bool(pw), "both": bool(hA and pw)}
    ps = [E[d]["tiers"]["fisher_one_sided_p"] for d in DETS]; adj = holm(ps)
    b4 = {d: {"p": round(p, 6), "p_holm": round(a, 6), "sig": bool(a < 0.05)} for d, p, a in zip(DETS, ps, adj)}
    H = {"B1": {"per_detector": b1, "count": sum(b1.values()), "PASS": sum(b1.values()) >= 6},
         "B2": {"per_detector": b2, "count": sum(b2.values()), "PASS": sum(b2.values()) >= 6},
         "B3": {"per_detector": b3, "violators": [d for d in DETS if b3[d]["both"]], "PASS": not any(v["both"] for v in b3.values())},
         "B4": {"per_detector": b4, "count": sum(v["sig"] for v in b4.values()), "PASS": sum(v["sig"] for v in b4.values()) >= 6}}
    return H


def f3(x): return "--" if x is None else f"{x:.3f}"


def tex(name, head, rows, cap):
    s = "\\begin{table}[t]\\centering\\small\n\\caption{" + cap + "}\n\\begin{tabular}{" + "l" * 1 + "r" * (len(head) - 1) + "}\n\\hline\n"
    s += " & ".join(head) + " \\\\\n\\hline\n" + "".join(" & ".join(map(str, r)) + " \\\\\n" for r in rows) + "\\hline\n\\end{tabular}\n\\end{table}\n"
    open(os.path.join(P4, "tables", name), "w", encoding="utf-8").write(s)


def main():
    os.makedirs(os.path.join(P4, "tables"), exist_ok=True); os.makedirs(os.path.join(P4, "fig"), exist_ok=True)
    R = {}; NM = {}
    for ds in ("UNSW", "CIC", "CESNET"): R[ds], NM[ds] = per_dataset(ds)
    H = hypotheses(R)
    # Table 1
    rows = []
    for d in DETS + ["CTM_block180"]:
        row = [SHORT[d]]
        for ds in ("UNSW", "CIC", "CESNET"):
            if d not in R[ds]: row += ["--"] * 5; continue
            row += [f"{R[ds][d]['ladder'][s]['mean_pi']:.2f} ({R[ds][d]['ladder'][s]['k']})" for s in STREAMS]
        rows.append(row)
    tex("tab1_ladder.tex", ["Detector"] + [f"{ds} {s}" for ds in ("UNSW", "CIC", "CESNET") for s in STREAMS], rows,
        "Mean alarm probability $\\bar\\pi$ (number of units with $\\pi_d\\ge0.5$) on clean streams, by surrogate rung.")
    rows = []
    for d in DETS:
        row = [SHORT[d]]
        for ds in ("UNSW", "CIC", "CESNET"):
            for k in ("D_minus_F", "F_minus_E", "E_minus_B"):
                v = R[ds][d]["decomp"][k]; row.append(f"{v['mean']:.2f} [{v['boot95'][0]:.2f}, {v['boot95'][1]:.2f}]")
        rows.append(row)
    tex("tab2_decomp.tex", ["Detector"] + [f"{ds} {k}" for ds in ("UNSW", "CIC", "CESNET") for k in ("D$-$F", "F$-$E", "E$-$B")], rows,
        "Component differences of $\\bar\\pi$ (95\\% bootstrap CI over units).")
    rows = []
    for d in DETS + ["CTM_block180"]:
        for form in ("level", "cluster"):
            row = [f"{SHORT[d]} {form}"]
            for ds in ("UNSW", "CIC"):
                if d not in R[ds]: row += ["--"] * 3; continue
                for dl in DELTAS:
                    v = R[ds][d]["poscontrol"][form][str(dl)]
                    row.append(f"{v['P_after']:.2f}/{v['P_early']:.2f}/{f3(v['median_delay_min']) if v['median_delay_min'] is None else int(v['median_delay_min'])}")
            rows.append(row)
    tex("tab3_poscontrol.tex", ["Detector, form"] + [f"{ds} $\\delta$={dl}" for ds in ("UNSW", "CIC") for dl in DELTAS], rows,
        "Positive control on rung D: P(first alarm after injection) / P(first alarm before) / median delay (min).")
    rows = [[SHORT[d], R["CESNET"][d]["tiers"]["piA_not_pass"], R["CESNET"][d]["tiers"]["piA_pass"],
             f"{H['B4']['per_detector'][d]['p']:.4f}", f"{H['B4']['per_detector'][d]['p_holm']:.4f}"] for d in DETS]
    tex("tab4_cesnet.tex", ["Detector", "$\\bar\\pi$(A) not-pass (282)", "$\\bar\\pi$(A) pass (40)", "Fisher $p$", "Holm $p$"], rows,
        "CESNET-TimeSeries24: alarm rate on the real stream by weekly diagnostic tier.")
    # Figure 1
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "v"), ("-", "D"), ("--", "x"), (":", "*"), ("-.", "P")]
    for ax, ds in zip(axs, ("UNSW", "CIC")):
        for (ls, mk), d in zip(styles, DETS):
            ax.plot(range(5), [R[ds][d]["ladder"][s]["mean_pi"] for s in STREAMS], color="black", ls=ls, marker=mk, ms=5, lw=1, label=SHORT[d])
        ax.axhline(ALPHA, color="gray", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(list(STREAMS)); ax.set_title(ds); ax.set_xlabel("surrogate rung")
    axs[0].set_ylabel(r"$\bar\pi$"); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=8, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(P4, "fig", "fig1_ladder.pdf")); fig.savefig(os.path.join(P4, "fig", "fig1_ladder.png"), dpi=150)
    # summary
    metas = [json.load(open(os.path.join(RES, f), encoding="utf-8")) for f in os.listdir(RES) if f.startswith("bench_run_meta_")]
    import river, scipy, numba, sklearn
    summ = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
            "spec_sha256": "fbfaf7df9157d32f7409b61f3010d4da64dfe6e30ff2fb1f33bb4d0a69eb302b",
            "code_sha256": {f: sha(os.path.join(HERE, f)) for f in ("bench_lib.py", "bench_data.py", "bench_run.py", "bench_tables.py", "bench_dev.py", "h15lib.py", "pa1_pilot.py")},
            "data_sha256": {ds: bench_data.get(ds)["src_sha256"] for ds in R},
            "cache_sha256": {ds: sha(bench_data.get(ds)["cache"]) for ds in R},
            "raw_sha256": {ds: sha(os.path.join(RES, f"bench_raw_{ds}.npz")) for ds in R},
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "river": river.__version__,
                         "numba": numba.__version__, "sklearn": sklearn.__version__},
            "seed": 20261211, "run_meta": metas, "hypotheses": H,
            "table1": {ds: {d: {s: R[ds][d]["ladder"][s] | {"pi_by_device": None} for s in STREAMS} for d in R[ds]} for ds in R},
            "table2": {ds: {d: R[ds][d]["decomp"] for d in R[ds]} for ds in R},
            "table3": {ds: {d: R[ds][d]["poscontrol"] for d in R[ds]} for ds in ("UNSW", "CIC")},
            "table4": {d: R["CESNET"][d]["tiers"] for d in DETS},
            "icc_spearman": {ds: {d: {"piA": R[ds][d]["spearman_icc_piA"], "piD": R[ds][d]["spearman_icc_piD"]} for d in R[ds]} for ds in R},
            "pi_D_distribution": {ds: {d: R[ds][d]["pi_D_distribution"] for d in R[ds]} for ds in R},
            "unsw_n13": {d: R["UNSW"][d].get("n13") for d in R["UNSW"]}}
    json.dump(summ, open(os.path.join(RES, "bench_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({k: summ[k] for k in ("hypotheses", "table1", "table2", "table3", "table4", "icc_spearman", "pi_D_distribution", "unsw_n13")},
              open(os.path.join(P4, "numbers_bench.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: {"PASS": v["PASS"], **{x: v[x] for x in ("count", "violators") if x in v}} for k, v in H.items()}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
