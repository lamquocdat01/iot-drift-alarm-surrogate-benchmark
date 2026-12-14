"""Figures 1 and 2 of the paper, redrawn from the result files at the printed width (larger fonts).
Figure 1 uses the same data and drawing order as bench_tables.py; Figure 2 the same as m1_tables.py.
Reads P4/numbers_bench.json and P1/numbers_m1.json; writes fig1_ladder.pdf and fig2_placebo.pdf to the folder given
as the first argument (default: ./paper_fig)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "paper_fig"))
os.makedirs(OUT, exist_ok=True)
DETS = ["ADWIN", "KSWIN", "PageHinkley", "HDDM_A", "HDDM_W", "CUSUM", "CTM_power", "CTM_day"]
SHORT = {"ADWIN": "ADWIN", "KSWIN": "KSWIN", "PageHinkley": "PH", "HDDM_A": "HDDM-A", "HDDM_W": "HDDM-W", "CUSUM": "CUSUM",
         "CTM_power": "CTM", "CTM_day": "CTM-day"}
STREAMS = ("A", "D", "F", "E", "B")
ALPHA = 0.05
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})

NB = json.load(open(os.path.join(ROOT, "P4", "numbers_bench.json"), encoding="utf-8"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.9), sharey=True)
styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "v"), ("-", "D"), ("--", "x"), (":", "*"), ("-.", "P")]
for ax, ds in zip(axs, ("UNSW", "CIC")):
    for (ls, mk), d in zip(styles, DETS):
        ax.plot(range(5), [NB["table1"][ds][d][s]["mean_pi"] for s in STREAMS], color="black", ls=ls, marker=mk, ms=5, lw=1, label=SHORT[d])
    ax.axhline(ALPHA, color="gray", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(list(STREAMS)); ax.set_title(ds)
    ax.set_xlabel("surrogate rung")
axs[0].set_ylabel(r"$\bar\pi$")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.15, 1, 1))
fig.savefig(os.path.join(OUT, "fig1_ladder.pdf"))

M = json.load(open(os.path.join(ROOT, "P1", "numbers_m1.json"), encoding="utf-8"))["table_m1"]
DELTAS = (0, 1, 2, 4)
fig, axs = plt.subplots(2, 4, figsize=(7.0, 4.6), sharex=True, sharey=True)
for ax, d in zip(axs.ravel(), DETS):
    for ds, mk in (("UNSW", "o"), ("CIC", "s")):
        for b, ls in (("D", "-"), ("B", "--")):
            ax.plot(DELTAS, [M[ds][d][b]["level"]["TDR"][str(x)] for x in DELTAS], color="black", ls=ls, marker=mk, ms=4, lw=1,
                    mfc="black" if b == "D" else "white", label=f"{ds}, background {b}")
    ax.set_title(SHORT[d]); ax.set_xticks(DELTAS); ax.set_ylim(-0.03, 1.03)
for ax in axs[1]:
    ax.set_xlabel(r"$\delta$ ($\sigma$)")
for ax in axs[:, 0]:
    ax.set_ylabel(r"TDR$_W$")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig(os.path.join(OUT, "fig2_placebo.pdf"))
print("wrote", OUT)
