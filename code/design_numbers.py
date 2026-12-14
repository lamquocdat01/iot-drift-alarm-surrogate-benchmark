"""Design numbers quoted in the paper (dataset sizes, dates, windows, constants), derived from the aggregate
files, the score caches and the result files of this package. Writes results/design_numbers.json.
Usage: python -I design_numbers.py      (needs H15_ROOT_UNSW, H15_ROOT_CIC, H15_ROOT_CESNET, H15_CACHE as for bench_data.py)
"""
import os, sys, json, datetime as dt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
ALPHA = 0.05


def date_text(s, fmt):
    d = dt.datetime.strptime(str(s), fmt)
    return f"{d.day} {d.strftime('%B %Y')}"


def main():
    import bench_data, h15lib
    out = []

    def add(key, value, display, source):
        out.append({"key": key, "value": value, "display": display, "source": source})

    zu = np.load(os.path.join(bench_data.ROOTS["UNSW"], "agg_1min.npz"))
    U = bench_data.get("UNSW"); C = bench_data.get("CIC"); E = bench_data.get("CESNET")
    listed = len(zu["names"]); n_u = len(U["names"])
    act = (zu["X"][..., 0] > 0)[:, zu["mask"]].mean(axis=1)
    assert int((act >= h15lib.MIN_ACT).sum()) == n_u
    add("UnswListed", listed, str(listed), "UNSW agg_1min.npz: number of IoT devices aggregated (pilot_aggregate.py DEV)")
    add("UnswN", n_u, str(n_u), "UNSW score cache: devices with traffic in at least MIN_ACT of minutes")
    add("UnswExclNum", listed - n_u, str(listed - n_u), "UnswListed - UnswN")
    add("MinAct", int(round(100 * h15lib.MIN_ACT)), str(int(round(100 * h15lib.MIN_ACT))), "h15lib.MIN_ACT (percent of minutes)")
    days = list(zu["days"])
    add("UnswDays", len(days), str(len(days)), "UNSW agg_1min.npz days")
    add("UnswStart", str(days[0]), date_text(days[0], "%y-%m-%d"), "UNSW agg_1min.npz first day")
    add("UnswEnd", str(days[-1]), date_text(days[-1], "%y-%m-%d"), "UNSW agg_1min.npz last day")
    add("UnswTrainDays", U["ntrain"], str(U["ntrain"]), "UNSW score cache ntrain")
    add("UnswMonDays", len(days) - U["ntrain"], str(len(days) - U["ntrain"]), "UnswDays - UnswTrainDays")
    add("UnswDegenNum", len(U["a5_drop"]), str(len(U["a5_drop"])), "UNSW score cache: devices with a constant training score")
    zc = np.load(os.path.join(bench_data.ROOTS["CIC"], "agg_1min.npz")); cdays = list(zc["days"])
    add("CicN", len(C["names"]), str(len(C["names"])), "CIC score cache: retained devices")
    add("CicNtrain", C["ntrain"], str(C["ntrain"]), "CIC score cache ntrain")
    add("CicUsableDays", len(cdays), str(len(cdays)), "CIC agg_1min.npz days (one daily capture of the benign Active state each)")
    add("CicActiveFiles", len(cdays), str(len(cdays)), "CIC agg_1min.npz days (one daily capture each)")
    add("CicMonDays", len(cdays) - C["ntrain"], str(len(cdays) - C["ntrain"]), "CicUsableDays - CicNtrain")
    add("CicCutoff", str(cdays[-1]), date_text(cdays[-1], "%Y-%m-%d"), "CIC agg_1min.npz last day")
    day_start = int(os.environ.get("H15_DAY_OFFSET_H", "4"))
    add("DayStart", day_start, f"{day_start:02d}:00", "cic_aggregate.py OFF: start of the day grid (UTC)")
    lo, hi = 540, 900  # bench_data.get: CIC window = minutes 540-900 of the day grid
    assert C["W"] == hi - lo
    add("CicPhaseHours", (hi - lo) // 60, str((hi - lo) // 60), "bench_data.get CIC window length (minutes 540-900)")
    st = day_start * 60 + lo
    add("CicPhaseStart", st, f"{st // 60:02d}:{st % 60:02d}", "DayStart + 540 minutes (UTC)")
    add("CesSeries", len(E["names"]), str(len(E["names"])), "CESNET score cache: series with status ok")
    add("Trees", 200, "200", "h15lib.load_scores IsolationForest(n_estimators=200)")
    add("Eps", h15lib.EPS, f"{h15lib.EPS:.2f}", "h15lib.EPS (power betting function)")
    sc = json.load(open(os.path.join(RES, "s1c2_selfcheck.json"), encoding="utf-8"))
    mp = max(r["P_alarm_within_m2"] for r in sc["T4_power"])
    add("SimTfourPowerMax", mp, f"{mp:.3f}", "s1c2_selfcheck.json: max T4_power P_alarm_within_m2")
    dev = sc["DEV_UNSW"]["devices"]
    nal = sum(any(any(v["alarm_by_rho"].values()) for v in d.values()) for d in dev.values())
    add("DevBTfourAlarms", nal, str(nal), "s1c2_selfcheck.json: devices with an alarm in any variant")
    add("DevBTfourN", len(dev), str(len(dev)), "s1c2_selfcheck.json: number of UNSW devices")
    nu = int(round(1 / ALPHA - 1))
    add("NuOneCycle", nu, str(nu), "Proposition S1 with m = 1: nu >= 1/alpha - 1")
    b = ALPHA * (10 + 1)
    add("BoundNuOneZeroMone", b, f"{b:.2f}", "Proposition S1: alpha (nu + 1) with nu = 10")
    add("NAmend", 18, "18", "number of entries of the amendment log of the two design specifications v1 and v2 (not in the public package; available on request)")
    json.dump({"numbers": out}, open(os.path.join(RES, "design_numbers.json"), "w", encoding="utf-8"), indent=1)
    print(len(out), "design numbers written")


if __name__ == "__main__":
    main()
