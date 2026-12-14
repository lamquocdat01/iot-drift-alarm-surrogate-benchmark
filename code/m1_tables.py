"""H15 · pilot M1 · metrics, ranks, gate G-M1, tables, figure per P1\\M1_SPEC_H15.md (SHA a22bcf22…).
Reads results/m1_raw_<dataset>.npz → results/m1_<dataset>_<detector>.json, results/m1_gates.json,
P1/numbers_m1.json, P1/m1_tables/*.tex, P1/m1_fig/fig_m1_tdr.{pdf,png}.
"""
import os, sys, json, hashlib, datetime as dt
import numpy as np
from scipy.stats import kendalltau, rankdata

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results"); P1 = os.path.join(HERE, "..", "P1")
import bench_data

DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]
SHORT = {"ADWIN": "ADWIN", "KSWIN": "KSWIN", "PageHinkley": "PH", "HDDM_A": "HDDM-A", "HDDM_W": "HDDM-W", "CUSUM": "CUSUM",
         "CTM_power": "CTM", "CTM_day": "CTM-day", "CTM_block180": "CTM-180"}
DELTAS = (0, 1, 2, 4); BASES = "DB"; FORMS = ("level", "cluster")
TH_A, TH_B, TH_C, NMIN = 0.20, 0.15, 0.50, 4


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def boot(x, nb=2000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    b = x[rng.integers(0, x.size, (nb, x.size))].mean(axis=1)
    return [round(float(np.quantile(b, .025)), 4), round(float(np.quantile(b, .975)), 4)]


def r4(x): return round(float(x), 4)


def per_det(raw, n, W, det, idx=None):
    idx = list(range(n)) if idx is None else idx
    out = {}
    for b in BASES:
        out[b] = {}
        for f in FORMS:
            g = lambda dl: [raw[f"{b}|{i}|{f}|{dl}|{det}"] for i in idx]
            tdr = {dl: np.array([a[:, 0].mean() for a in g(dl)]) for dl in DELTAS}
            far0 = np.array([a[:, 1].mean() for a in g(0)]); far4 = np.array([a[:, 1].mean() for a in g(4)])
            sec = {}
            for dl in DELTAS:
                F1, MC = [], []
                for a in g(dl):
                    tp, fp = a[:, 0].sum(), a[:, 2].sum(); R = a.shape[0]
                    P = tp / (tp + fp) if tp + fp > 0 else 0.0; Rc = tp / R
                    F1.append(2 * P * Rc / (P + Rc) if P + Rc > 0 else 0.0)
                    d = a[:, 3][a[:, 0] == 1]; mtd = d.mean() / W if d.size else 1.0
                    MC.append(Rc * P * (1 - mtd))
                sec[dl] = (np.array(F1), np.array(MC))
            out[b][f] = {
                "TDR": {str(dl): r4(tdr[dl].mean()) for dl in DELTAS},
                "TDR_by_device": {str(dl): tdr[dl].round(4).tolist() for dl in DELTAS},
                "FAR": r4(far0.mean()), "FAR_check_delta4_equal": bool(np.array_equal(far0, far4)),
                "dTDR": {str(dl): {"mean": r4((tdr[dl] - tdr[0]).mean()), "boot95": boot(tdr[dl] - tdr[0])} for dl in DELTAS[1:]},
                "F1": {str(dl): r4(sec[dl][0].mean()) for dl in DELTAS}, "M1c": {str(dl): r4(sec[dl][1].mean()) for dl in DELTAS},
                "alarms_per_run_mean": {str(dl): r4(np.mean([a[:, 4].mean() for a in g(dl)])) for dl in DELTAS}}
    return out


def tau(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0: return None
    return r4(kendalltau(a, b).statistic)  # τ-b (scipy default)


def ranks(R, f):
    """R[det] = per_det. Return scores and ranks (1 = best, average rank on ties)."""
    sB = [R[d]["B"][f]["TDR"]["4"] * (1 - R[d]["B"][f]["FAR"]) for d in DETS]
    sD = [R[d]["D"][f]["dTDR"]["4"]["mean"] for d in DETS]
    o = {"score_B": dict(zip(DETS, map(r4, sB))), "score_D": dict(zip(DETS, map(r4, sD))),
         "rank_B": dict(zip(DETS, rankdata([-x for x in sB]).tolist())), "rank_D": dict(zip(DETS, rankdata([-x for x in sD]).tolist())),
         "tau_b": tau(sB, sD)}
    sec = {}
    for m in ("F1", "M1c"):
        b_ = [R[d]["B"][f][m]["4"] for d in DETS]; d_ = [R[d]["D"][f][m]["4"] - R[d]["D"][f][m]["0"] for d in DETS]
        sec[m] = {"score_B": dict(zip(DETS, map(r4, b_))), "score_D_attrib": dict(zip(DETS, map(r4, d_))), "tau_b": tau(b_, d_)}
    o["secondary"] = sec
    return o


def tex(name, head, rows, cap, align=None):
    os.makedirs(os.path.join(P1, "m1_tables"), exist_ok=True)
    al = align or ("l" + "r" * (len(head) - 1))
    s = "\\begin{table}[t]\\centering\\small\n\\caption{" + cap + "}\n\\begin{tabular}{" + al + "}\n\\hline\n"
    s += " & ".join(head) + " \\\\\n\\hline\n" + "".join(" & ".join(map(str, r)) + " \\\\\n" for r in rows) + "\\hline\n\\end{tabular}\n\\end{table}\n"
    open(os.path.join(P1, "m1_tables", name), "w", encoding="utf-8").write(s)


def main():
    R, RK, extra, n13 = {}, {}, {}, {}
    for ds in ("UNSW", "CIC"):
        D = bench_data.get(ds); n = len(D["names"]); W = D["W"]
        z = np.load(os.path.join(RES, f"m1_raw_{ds}.npz")); raw = {k: z[k] for k in z.files}
        R[ds] = {d: per_det(raw, n, W, d) for d in DETS}
        for d in DETS:
            json.dump({"dataset": ds, "detector": d, "n": n, **R[ds][d]}, open(os.path.join(RES, f"m1_{ds}_{d}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if ds == "CIC":
            extra["CTM_block180"] = per_det(raw, n, W, "CTM_block180")
            json.dump({"dataset": ds, "detector": "CTM_block180", "n": n, "note": "reported alongside, not one of the 8 gate detectors", **extra["CTM_block180"]},
                      open(os.path.join(RES, f"m1_{ds}_CTM_block180.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        RK[ds] = {f: ranks(R[ds], f) for f in FORMS}
        if ds == "UNSW":  # POST-HOC n = 13
            a5 = [str(x) for x in D["a5_drop"]]; idx = [i for i, nm in enumerate(D["names"]) if nm not in a5]
            P = {d: per_det(raw, n, W, d, idx) for d in DETS}
            n13 = {"n": len(idx), "TDR0_D": {d: P[d]["D"]["level"]["TDR"]["0"] for d in DETS},
                   "TDR0_B": {d: P[d]["B"]["level"]["TDR"]["0"] for d in DETS}, "ranks_level": ranks(P, "level")}
    # gate
    ca = {d: {ds: R[ds][d]["D"]["level"]["TDR"]["0"] for ds in R} for d in DETS}
    cb = {d: {ds: r4(R[ds][d]["D"]["level"]["TDR"]["0"] - R[ds][d]["B"]["level"]["TDR"]["0"]) for ds in R} for d in DETS}
    na = [d for d in DETS if all(ca[d][ds] >= TH_A for ds in R)]; nb = [d for d in DETS if all(cb[d][ds] >= TH_B for ds in R)]
    taus = {ds: RK[ds]["level"]["tau_b"] for ds in R}
    occ_a = len(na) < NMIN; occ_b = len(nb) < NMIN; occ_c = any(t is not None and t > TH_C for t in taus.values())
    G = {"a": {"rule": "< 4/8 detectors with TDR_W(0; D) ≥ 0.20 on both datasets", "values": ca, "qualifying": na, "count": len(na),
               "count_by_dataset": {ds: sum(ca[d][ds] >= TH_A for d in DETS) for ds in R}, "occurs": occ_a},
         "b": {"rule": "< 4/8 detectors with [TDR_W(0; D) − TDR_W(0; B)] ≥ 0.15 on both datasets", "values": cb, "qualifying": nb, "count": len(nb),
               "count_by_dataset": {ds: sum(cb[d][ds] >= TH_B for d in DETS) for ds in R}, "occurs": occ_b},
         "c": {"rule": "Kendall τ-b between rank-B and rank-D > 0.50 on either dataset (level-shift form, δ = 4)", "tau_b": taus, "occurs": occ_c},
         "verdict": "STOP" if (occ_a or occ_b or occ_c) else "PASS"}
    G["verdict_line"] = f"G-M1 {G['verdict']}: (a) {'occurs' if occ_a else 'no'} [{len(na)}/8], (b) {'occurs' if occ_b else 'no'} [{len(nb)}/8], (c) {'occurs' if occ_c else 'no'} [τ {taus}]"
    # table M1-1 (level shift) and supplementary (cluster)
    for f, nm in (("level", "tab_m1_1_level.tex"), ("cluster", "tab_m1_1b_cluster.tex")):
        rows = []
        for ds in R:
            for d in DETS:
                q = R[ds][d]
                rows.append([f"{ds} {SHORT[d]}"] + [f"{q['D'][f]['TDR'][str(x)]:.2f}" for x in DELTAS] + [f"{q['B'][f]['TDR'][str(x)]:.2f}" for x in DELTAS]
                            + [f"{q['D'][f]['FAR']:.2f}", f"{q['B'][f]['FAR']:.2f}"])
        tex(nm, ["Dataset, detector"] + [f"D $\\delta$={x}" for x in DELTAS] + [f"B $\\delta$={x}" for x in DELTAS] + ["FAR D", "FAR B"], rows,
            f"TDR$_W$ (W = 1 day) on day-permutation (D) and full-shuffle (B) backgrounds; $\\delta=0$ is the placebo ({'sustained level shift' if f == 'level' else 'daily 60-min cluster'}).")
    rows = []
    for ds in R:
        rk = RK[ds]["level"]
        for d in DETS:
            q = R[ds][d]["D"]["level"]["dTDR"]
            rows.append([f"{ds} {SHORT[d]}"] + [f"{q[str(x)]['mean']:.2f}" for x in (1, 2)] + [f"{q['4']['mean']:.2f} [{q['4']['boot95'][0]:.2f}, {q['4']['boot95'][1]:.2f}]",
                        f"{rk['rank_B'][d]:g}", f"{rk['rank_D'][d]:g}"])
        rows.append([f"{ds} Kendall $\\tau_b$", "", "", "", "", "--" if rk["tau_b"] is None else f"{rk['tau_b']:.2f}"])
    tex("tab_m1_2_rank.tex", ["Dataset, detector", "$\\Delta$TDR $\\delta$=1", "$\\delta$=2", "$\\delta$=4 [95\\% CI]", "rank-B", "rank-D"], rows,
        "Attributable detection $\\Delta$TDR$(\\delta)$ = TDR$_W(\\delta)$ $-$ TDR$_W(0)$ on background D (level shift), and detector ranks under the shuffle protocol (B) vs. the structured null (D).")
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(P1, "m1_fig"), exist_ok=True)
    fig, axs = plt.subplots(2, 4, figsize=(10, 5), sharex=True, sharey=True)
    for ax, d in zip(axs.ravel(), DETS):
        for ds, mk in (("UNSW", "o"), ("CIC", "s")):
            for b, ls in (("D", "-"), ("B", "--")):
                ax.plot(DELTAS, [R[ds][d][b]["level"]["TDR"][str(x)] for x in DELTAS], color="black", ls=ls, marker=mk, ms=4, lw=1,
                        mfc="black" if b == "D" else "white", label=f"{ds} {b}")
        ax.set_title(SHORT[d], fontsize=9); ax.set_xticks(DELTAS); ax.set_ylim(-0.03, 1.03)
    for ax in axs[1]: ax.set_xlabel(r"$\delta$ ($\sigma$)")
    for ax in axs[:, 0]: ax.set_ylabel(r"TDR$_W$")
    h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(P1, "m1_fig", "fig_m1_tdr.pdf")); fig.savefig(os.path.join(P1, "m1_fig", "fig_m1_tdr.png"), dpi=150)
    # summary
    meta = json.load(open(os.path.join(RES, "m1_run_meta.json"), encoding="utf-8"))
    G["meta"] = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
                 "spec_sha256": "a22bcf226da6af3bfd8131a4dc45658b65710c7713599579b7d08fbe11c53746",
                 "scripts_sha256": {f: sha(os.path.join(HERE, f)) for f in ("m1_lib.py", "m1_run.py", "m1_tables.py", "m1_regress.py", "bench_lib.py", "bench_data.py", "bench_run.py", "h15lib.py", "pa1_pilot.py")},
                 "data_sha256": {ds: bench_data.get(ds)["src_sha256"] for ds in R},
                 "raw_sha256": {ds: sha(os.path.join(RES, f"m1_raw_{ds}.npz")) for ds in R},
                 "regress": json.load(open(os.path.join(RES, "m1_regress.json"), encoding="utf-8"))["verdict"], "run_meta": meta,
                 "thresholds": {"a": TH_A, "b": TH_B, "c": TH_C, "min_detectors": NMIN}}
    json.dump(G, open(os.path.join(RES, "m1_gates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    strip = lambda q: {b: {f: {k: v for k, v in q[b][f].items() if k != "TDR_by_device"} for f in FORMS} for b in BASES}
    num = {"gates": {k: G[k] for k in ("a", "b", "c", "verdict", "verdict_line")},
           "table_m1": {ds: {d: strip(R[ds][d]) for d in DETS} for ds in R}, "ranks": RK,
           "CIC_CTM_block180": strip(extra["CTM_block180"]), "posthoc_unsw_n13": n13}
    json.dump(num, open(os.path.join(P1, "numbers_m1.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(G["verdict_line"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
