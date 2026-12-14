"""Rebuild the surrogate-ladder table (Table 2 of the paper), the component table (Table 3) and Figure 1
from the per-detector result files results/bench_<dataset>_<detector>.json, and check them against
results/bench_summary.json and the published figure.

UNSW and CIC: every cell is recomputed from the per-device alarm probabilities ("pi_by_device").
CESNET: three of the 322 series share a name with another series, so the per-device dictionary keeps
only 319 entries; for CESNET the script therefore uses the summary fields of the same file
(mean_pi, k, decomp), which were computed from all 322 series, and checks them against bench_summary.json.

Usage: python -I reproduce_from_json.py [output_dir]      (default: ../reproduced)
No data are needed.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "reproduced"))
DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]
SHORT = {"ADWIN": "ADWIN", "KSWIN": "KSWIN", "PageHinkley": "PH", "HDDM_A": "HDDM-A", "HDDM_W": "HDDM-W",
         "CUSUM": "CUSUM", "CTM_power": "CTM", "CTM_day": "CTM-day"}
STREAMS = "ADFEB"; ALPHA = 0.05; DSS = ("UNSW", "CIC", "CESNET")


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {ds: {d: json.load(open(os.path.join(RES, f"bench_{ds}_{d}.json"), encoding="utf-8")) for d in DETS} for ds in DSS}
    S = json.load(open(os.path.join(RES, "bench_summary.json"), encoding="utf-8"))
    # Table 2: mean alarm probability (k) by rung
    lines = ["Detector | " + " | ".join(f"{ds} {s}" for ds in DSS for s in STREAMS)]
    n_ok = n_all = 0
    for d in DETS:
        cells = []
        for ds in DSS:
            for s in STREAMS:
                L = R[ds][d]["ladder"][s]
                if ds == "CESNET":
                    mean_pi, k = L["mean_pi"], L["k"]
                else:
                    pis = np.array(list(L["pi_by_device"].values()), float); assert pis.size == L["n"]
                    mean_pi, k = round(float(pis.mean()), 4), int((pis >= .5).sum())   # recomputed from per-device values
                ref = S["table1"][ds][d][s]
                n_all += 1; n_ok += int(abs(mean_pi - ref["mean_pi"]) < 5e-4 and k == ref["k"])
                cells.append(f"{mean_pi:.2f} ({k})")
        lines.append(SHORT[d] + " | " + " | ".join(cells))
    open(os.path.join(OUT, "table2_ladder.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"Table 2 (ladder): {n_ok}/{n_all} cells match bench_summary.json")
    # Table 3: components with bootstrap CI (recomputed from per-device values, same bootstrap seed)
    lines = ["Detector | " + " | ".join(f"{ds} {c}" for ds in DSS for c in ("E-B", "F-E", "D-F", "A-D"))]
    m_ok = m_all = 0
    for d in DETS:
        cells = []
        for ds in DSS:
            pi = {s: np.array(list(R[ds][d]["ladder"][s]["pi_by_device"].values()), float) for s in STREAMS}
            for key, a, b in (("E_minus_B", "E", "B"), ("F_minus_E", "F", "E"), ("D_minus_F", "D", "F"), ("A_minus_D", "A", "D")):
                if ds == "CESNET":
                    mean, (lo, hi) = R[ds][d]["decomp"][key]["mean"], R[ds][d]["decomp"][key]["boot95"]
                else:
                    v = pi[a] - pi[b]; rng = np.random.default_rng(0)
                    bt = v[rng.integers(0, v.size, (2000, v.size))].mean(axis=1)
                    mean = round(float(v.mean()), 4)
                    lo, hi = round(float(np.quantile(bt, .025)), 4), round(float(np.quantile(bt, .975)), 4)
                ref = S["table2"][ds][d][key]
                m_all += 1; m_ok += int(abs(mean - ref["mean"]) < 5e-4 and abs(lo - ref["boot95"][0]) < 5e-4 and abs(hi - ref["boot95"][1]) < 5e-4)
                cells.append(f"{mean:.2f} [{lo:.2f}, {hi:.2f}]")
        lines.append(SHORT[d] + " | " + " | ".join(cells))
    open(os.path.join(OUT, "table3_components.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"Table 3 (components, mean and 95% CI): {m_ok}/{m_all} cells match bench_summary.json")
    # Figure 1 (same drawing code as bench_tables.py)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "v"), ("-", "D"), ("--", "x"), (":", "*"), ("-.", "P")]
    for ax, ds in zip(axs, ("UNSW", "CIC")):
        for (ls, mk), d in zip(styles, DETS):
            ax.plot(range(5), [R[ds][d]["ladder"][s]["mean_pi"] for s in STREAMS], color="black", ls=ls, marker=mk, ms=5, lw=1, label=SHORT[d])
        ax.axhline(ALPHA, color="gray", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(list(STREAMS)); ax.set_title(ds); ax.set_xlabel("surrogate rung")
    axs[0].set_ylabel(r"$\bar\pi$"); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=8, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, "fig1_ladder.pdf")); png = os.path.join(OUT, "fig1_ladder.png"); fig.savefig(png, dpi=150)
    a = plt.imread(png); b = plt.imread(os.path.join(HERE, "..", "P4", "fig", "fig1_ladder_published.png"))
    if a.shape == b.shape:
        diff = float(np.abs(a - b).max()); print(f"Figure 1: same size as published PNG, max pixel difference {diff:.4f}")
    else:
        print(f"Figure 1: size {a.shape} differs from published {b.shape}")
    ok = n_ok == n_all and m_ok == m_all
    print("RESULT:", "MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
