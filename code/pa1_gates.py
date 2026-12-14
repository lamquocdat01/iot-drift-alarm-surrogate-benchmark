"""H15 · PA1 · evaluation of gates G-LAW, G-FIX per P1/PILOT_SPEC_PA1_H15.md §4, §5.
Reads results/pa1_pilot_<UNSW|CIC>.json (a missing dataset is recorded as 'cannot be evaluated'). Writes results/pa1_gates.json.
"""
import os, sys, json, hashlib, datetime as dt
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results")
ALPHA = 0.05; BATCH = ["15", "60", "180", "day"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def law(J, devs, kb="180"):
    k = np.array([J["dev"][d]["kappa_A"][kb] for d in devs])
    pred = np.where(k > 0, np.minimum(1, ALPHA ** (1 / np.where(k > 0, k, 1))), 0.0)
    obs = np.array([J["dev"][d]["pi"]["D"] for d in devs])
    rho = float("nan") if (np.ptp(pred) == 0 or np.ptp(obs) == 0) else float(spearmanr(pred, obs).statistic)
    return {"spearman": rho, "mae": float(np.mean(np.abs(pred - obs))), "pred": dict(zip(devs, np.round(pred, 4).tolist()))}


def summary(J, devs):
    n = len(devs); R = J["R"]
    kA = {b: [J["dev"][d]["kappa_A"][b] for d in devs] for b in BATCH}
    kB = {b: [J["dev"][d]["kappa_B"][b] for d in devs] for b in BATCH}
    pis = {s: np.array([J["dev"][d]["pi"][s] for d in devs]) for s in "DEFB"}
    pis["A"] = np.array([J["dev"][d]["alarm_A"] for d in devs], float)
    m = {s: float(v.mean()) for s, v in pis.items()}
    mc = 2 * np.sqrt(ALPHA * (1 - ALPHA) / (R * n))
    L = law(J, devs)
    crit = {"L1_spearman_ge_0.5": {"value": L["spearman"], "pass": bool(L["spearman"] >= 0.5) if L["spearman"] == L["spearman"] else False},
            "L2_mae_le_0.20": {"value": L["mae"], "pass": bool(L["mae"] <= 0.20)},
            "L3_median_kappaB_in_[0.8,1.25]": {"value": float(np.median(kB["180"])), "pass": bool(0.8 <= np.median(kB["180"]) <= 1.25)},
            "L4_piB_le_alpha_plus_MC": {"value": m["B"], "threshold": float(ALPHA + mc), "pass": bool(m["B"] <= ALPHA + mc)},
            "L5_piE_le_0.20": {"value": m["E"], "pass": bool(m["E"] <= 0.20)}}
    q = lambda v: [round(float(np.nanmin(v)), 3), round(float(np.nanquantile(v, .25)), 3), round(float(np.nanmedian(v)), 3),
                   round(float(np.nanquantile(v, .75)), 3), round(float(np.nanmax(v)), 3)]
    return {"n": n, "R": R, "kappa_A_min_q1_med_q3_max": {b: q(kA[b]) for b in BATCH},
            "kappa_B_min_q1_med_q3_max": {b: q(kB[b]) for b in BATCH},
            "pi_mean": {s: round(v, 4) for s, v in m.items()},
            "decomp": {"D_minus_F": round(m["D"] - m["F"], 4), "F_minus_E": round(m["F"] - m["E"], 4), "E_minus_B": round(m["E"] - m["B"], 4), "A_minus_D": round(m["A"] - m["D"], 4)},
            "law_main_b180": {"spearman": L["spearman"], "mae": L["mae"]}, "criteria": crit,
            "law_sensitivity": {b: {k: v for k, v in law(J, devs, b).items() if k != "pred"} for b in BATCH},
            "mc_error": float(mc), "pred_b180": L["pred"],
            "obs_D": {d: J["dev"][d]["pi"]["D"] for d in devs}, "kappaA_b180": {d: J["dev"][d]["kappa_A"]["180"] for d in devs},
            "day_effect_dominates": bool(m["E"] > 0.20)}


def main():
    J = {}
    for ds in ("UNSW", "CIC"):
        p = os.path.join(RES, f"pa1_pilot_{ds}.json")
        if os.path.exists(p): J[ds] = json.load(open(p, encoding="utf-8"))
    S = {}
    if "UNSW" in J:
        U = J["UNSW"]; S["UNSW_n17"] = summary(U, U["devices"])
        S["UNSW_n13"] = summary(U, [d for d in U["devices"] if d not in U["a5_sensitivity_drop"]])
    if "CIC" in J: S["CIC_n41"] = summary(J["CIC"], J["CIC"]["devices"])
    # G-LAW
    if "CIC_n41" in S:
        cr = S["CIC_n41"]["criteria"]; ok = all(v["pass"] for v in cr.values())
        glaw = {"verdict": "PASS" if ok else "FAIL", "criteria": cr,
                "note": ("day effect dominates" if S["CIC_n41"]["day_effect_dominates"] else "")}
    else:
        glaw = {"verdict": "CANNOT BE EVALUATED", "reason": "missing results/pa1_pilot_CIC.json (CIC agg_main data not available on this machine)"}
    # G-FIX
    hold = {ds: {L: J[ds]["block_summary"][L]["D"]["holds_alpha"] for L in BATCH} for ds in J}
    blk = {ds: J[ds]["block_summary"] for ds in J}
    if set(J) == {"UNSW", "CIC"}:
        sub = [L for L in ("15", "60", "180") if hold["UNSW"][L] and hold["CIC"][L]]
        if sub: gfix = {"verdict": "PASS", "L_pass": sub}
        elif hold["UNSW"]["day"] and hold["CIC"]["day"]: gfix = {"verdict": "FAIL", "note": "fix only holds at day level"}
        else: gfix = {"verdict": "FAIL", "note": "no L passes"}
    else:
        gfix = {"verdict": "CANNOT BE EVALUATED", "reason": "missing CIC dataset", "UNSW_only_holds_D": hold.get("UNSW")}
    out = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"),
           "spec_sha256": "d473ea9ccc0e3e4018046051da121b45fe99cc2896ad47eb8f0c8bb79246caec",
           "h15lib_sha256": sha(os.path.join(HERE, "h15lib.py")), "gates_script_sha256": sha(os.path.abspath(__file__)),
           "inputs_sha256": {ds: sha(os.path.join(RES, f"pa1_pilot_{ds}.json")) for ds in J},
           "G_LAW": glaw, "G_FIX": gfix, "thresholds": {"spearman": 0.5, "mae": 0.20, "kappaB": [0.8, 1.25], "piE": 0.20, "alpha": ALPHA},
           "block_summary": blk, "summaries": S}
    json.dump(out, open(os.path.join(RES, "pa1_gates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("G_LAW", "G_FIX")}, ensure_ascii=False, indent=1))
    for k, s in S.items():
        print(k, json.dumps({x: s[x] for x in ("kappa_A_min_q1_med_q3_max", "kappa_B_min_q1_med_q3_max", "pi_mean", "decomp", "law_main_b180", "law_sensitivity")}, ensure_ascii=False))
        print(" criteria", json.dumps(s["criteria"], ensure_ascii=False))
    for ds in blk: print(ds, json.dumps(blk[ds], ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
