"""H15 · follow-up pilot — evaluation of gates V, A, F per spec §2.5, §3.6, §4.6 and decision rule §6.
Reads results/q1p_{V,A,F}_{UNSW,CIC}.json → results/q1p_gates.json"""
import os, sys, json, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from q1p_common import sha, SPEC, RES, ALPHA
import bench_data

DS = ("UNSW", "CIC")


def J(b, ds):
    return json.load(open(os.path.join(RES, f"q1p_{b}_{ds}.json"), encoding="utf-8"))


def gate_v():
    S = {ds: J("V", ds)["summary"]["main"] for ds in DS}
    c1 = {ds: S[ds]["cov_fwd"]["5"] for ds in DS}; c2 = {ds: S[ds]["catch"]["4"] for ds in DS}
    c3 = {ds: S[ds]["icc_ind"]["median"] for ds in DS}
    stop = {"cov_fwd_nu5_lt_0.70_any": any(v < 0.70 for v in c1.values()),
            "catch_4sigma_lt_0.50_any": any(v < 0.50 for v in c2.values()),
            "median_icc_ind_lt_0.01_both": all((v is not None and v < 0.01) for v in c3.values())}
    return {"verdict": "FAIL" if any(stop.values()) else "PASS", "stop_conditions": stop,
            "values": {"cov_fwd_nu5": c1, "catch_4sigma": c2, "median_icc_ind": c3},
            "thresholds": {"cov": 0.70, "catch": 0.50, "icc": 0.01, "nominal_nu5": round(5 / 6, 4)}}


def gate_a():
    S = {ds: J("A", ds)["summary"]["main"] for ds in DS}
    ok = {}
    for v in ("prod", "avg"):
        ok[v] = {ds: {"holds_D": S[ds][v]["D"]["holds_alpha"], "piA": S[ds][v]["A"]["mean_pi"],
                      "P_within2_4s": S[ds][v]["pc"]["4"]["P_within2"], "P_early_4s": S[ds][v]["pc"]["4"]["P_early"]} for ds in DS}
        for ds in DS:
            o = ok[v][ds]; o["pass"] = bool(o["holds_D"] and o["piA"] <= 0.10 and o["P_within2_4s"] >= 0.50 and o["P_early_4s"] <= 0.05)
        ok[v]["pass_both"] = all(ok[v][ds]["pass"] for ds in DS)
    stop = {"prod_notholdD_any_AND_avg_within2_lt_0.5":
            any(not ok["prod"][ds]["holds_D"] for ds in DS) and any(ok["avg"][ds]["P_within2_4s"] < 0.5 for ds in DS),
            "piA_gt_0.10_any": any(ok[v][ds]["piA"] > 0.10 for v in ("prod", "avg") for ds in DS)}
    # note: which version is π̄(A) > 0.10 checked for? The spec does not say ⇒ report both versions; gate PASS relies only on "Pass"
    stop["piA_gt_0.10_any_by_version"] = {v: any(ok[v][ds]["piA"] > 0.10 for ds in DS) for v in ("prod", "avg")}
    passed = ok["prod"]["pass_both"] or ok["avg"]["pass_both"]
    return {"verdict": "PASS" if passed else "FAIL", "by_version": ok, "stop_conditions": stop,
            "version_passing": [v for v in ("prod", "avg") if ok[v]["pass_both"]]}


def gate_f():
    S = {ds: J("F", ds)["summary"]["main"] for ds in DS}
    stop = {"piA_gt_0.15_any": any(S[ds]["A"]["mean_pi"] > 0.15 for ds in DS),
            "not_hold_D_any": any(not S[ds]["D"]["holds_alpha"] for ds in DS),
            "CIC_P_within3_4s_lt_0.50": S["CIC"]["pc"]["4"]["P_within3"] < 0.50}
    return {"verdict": "FAIL" if any(stop.values()) else "PASS", "stop_conditions": stop,
            "values": {ds: {"piA": S[ds]["A"]["mean_pi"], "kA": S[ds]["A"]["k"], "piD": S[ds]["D"]["mean_pi"], "kD": S[ds]["D"]["k"],
                            "P_within3_4s": S[ds]["pc"]["4"]["P_within3"], "P_early_4s": S[ds]["pc"]["4"]["P_early"]} for ds in DS}}


def main():
    V, A, F = gate_v(), gate_a(), gate_f()
    v, a, f = V["verdict"] == "PASS", A["verdict"] == "PASS", F["verdict"] == "PASS"
    if v and (a or f): dec = "Follow-up line opened (V passes and A or F passes) ⇒ PA4 benchmark becomes one section of the follow-up study"
    elif v: dec = "Only V passes ⇒ follow-up line not opened; V merged into the PA4 study"
    elif not (a or f): dec = "No block passes ⇒ follow-up line not opened; PA4 unchanged"
    else: dec = "A or F passes but V fails: outside the rule of §6 ⇒ follow-up line not opened"
    hs = {f"q1p_{b}_{ds}.json": sha(os.path.join(RES, f"q1p_{b}_{ds}.json")) for b in "VAF" for ds in DS}
    out = {"date": dt.datetime.now().astimezone().isoformat(timespec="minutes"), "spec_sha256": "2e2b2a71e351cf407eca1fb23197f2feac12a153bd9bc3e67b90647e4e8e8b0c",
           "scripts_sha256": {s: sha(os.path.join(HERE, s)) for s in ("q1p_common.py", "q1p_v.py", "q1p_a.py", "q1p_f.py", "q1p_gates.py", "bench_data.py")},
           "data_sha256": {ds: bench_data.get(ds)["src_sha256"] for ds in DS}, "inputs_sha256": hs,
           "V": V, "A": A, "F": F, "decision": dec}
    json.dump(out, open(os.path.join(RES, "q1p_gates.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("V", "A", "F", "decision")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
