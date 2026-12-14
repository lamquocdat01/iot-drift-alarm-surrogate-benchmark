"""S1a step 1: aggregate UNSW IoT traces (packet CSV) into 1-minute windows per device.
Input : %H15_DATA%/UNSW_IoT_traces/csv/YY-MM-DD.csv.zip (MIT-0, iotanalytics.unsw.edu.au)
Output: %H15_DATA%/UNSW_IoT_traces/agg_1min.npz  (X[dev, day, minute, feat], mask[day, minute])
Features: 0 packet count (both directions), 1 bytes (both directions), 2 distinct destination IPs (outgoing), 3 destination-port entropy (outgoing, bits).
Minutes in Australia/Sydney local time; 2016-10-02 lacks 02:00–02:59 (DST) -> mask=False.
"""
import os, zipfile, io, numpy as np, pandas as pd, datetime as dt, zoneinfo, json, sys

ROOT = os.path.join(os.environ.get("H15_DATA", "data"), "UNSW_IoT_traces")
DAYS = [f"16-09-{d:02d}" for d in range(23, 31)] + [f"16-10-{d:02d}" for d in range(1, 12)]  # 19 complete days
TZ = zoneinfo.ZoneInfo("Australia/Sydney")
# IoT devices (excluding phones, laptops, tablets, router, printer) — per List_Of_Devices.txt
DEV = {
    "Smart Things": ["d0:52:a8:00:67:5e"], "Amazon Echo": ["44:65:0d:56:cc:d3"],
    "Netatmo Welcome": ["70:ee:50:18:34:43"], "TP-Link Cam": ["f4:f2:6d:93:51:f1"],
    "Samsung SmartCam": ["00:16:6c:ab:6b:88"], "Dropcam": ["30:8c:fb:2f:e4:b2"],
    "Insteon Camera": ["00:62:6e:51:27:2e", "e8:ab:fa:19:de:4f"], "Withings Baby Monitor": ["00:24:e4:11:18:a8"],
    "Belkin Wemo switch": ["ec:1a:59:79:f4:89"], "TP-Link Smart plug": ["50:c7:bf:00:56:39"],
    "iHome": ["74:c6:3b:29:d7:1d"], "Belkin Wemo motion": ["ec:1a:59:83:28:11"],
    "NEST Protect": ["18:b4:30:25:be:e4"], "Netatmo weather": ["70:ee:50:03:b8:ac"],
    "Withings scale": ["00:24:e4:1b:6f:96"], "Blipcare BP meter": ["74:6a:89:00:2e:25"],
    "Withings Aura": ["00:24:e4:20:28:c6"], "LiFX Bulb": ["d0:73:d5:01:83:08"],
    "Triby Speaker": ["18:b7:9e:02:20:44"], "PIX-STAR frame": ["e0:76:d0:33:bb:85"],
    "Nest Dropcam": ["30:8c:fb:b6:ea:45"],
}
names = list(DEV)
mac2i = {m: i for i, n in enumerate(names) for m in DEV[n]}
X = np.zeros((len(names), len(DAYS), 1440, 4), dtype=np.float64)
mask = np.zeros((len(DAYS), 1440), dtype=bool)


def entropy(counts):
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


for di, d in enumerate(DAYS):
    midnight = dt.datetime.strptime("20" + d, "%Y-%m-%d").replace(tzinfo=TZ)
    t0 = int(midnight.timestamp())
    # valid minutes: local minutes that exist in the day
    for m in range(1440):
        h, mm = divmod(m, 60)
        loc = midnight.replace(hour=h, minute=mm)
        # zoneinfo: non-existent time (DST gap) -> round-trip mismatch
        rt = dt.datetime.fromtimestamp(loc.timestamp(), TZ)
        mask[di, m] = (rt.hour, rt.minute) == (h, mm) and rt.date() == midnight.date()
    with zipfile.ZipFile(os.path.join(ROOT, "csv", d + ".csv.zip")) as z:
        df = pd.read_csv(z.open(z.namelist()[0]), usecols=["TIME", "Size", "eth.src", "eth.dst", "IP.dst", "port.dst"],
                         dtype={"TIME": np.int64, "Size": np.int64, "eth.src": str, "eth.dst": str, "IP.dst": str, "port.dst": "float64"})
    # local minute-of-day
    ts = pd.to_datetime(df["TIME"], unit="s", utc=True).dt.tz_convert("Australia/Sydney")
    df["minute"] = (ts.dt.hour * 60 + ts.dt.minute).astype(int)
    df = df[ts.dt.strftime("%y-%m-%d") == d]
    for col, outgoing in (("eth.src", True), ("eth.dst", False)):
        sub = df[df[col].isin(mac2i.keys())].copy()
        sub["dev"] = sub[col].map(mac2i)
        g = sub.groupby(["dev", "minute"])
        cnt = g.size(); byt = g["Size"].sum()
        for (dv, mi), v in cnt.items(): X[dv, di, mi, 0] += v
        for (dv, mi), v in byt.items(): X[dv, di, mi, 1] += v
        if outgoing:
            nd = g["IP.dst"].nunique()
            for (dv, mi), v in nd.items(): X[dv, di, mi, 2] = v
            pc = sub.dropna(subset=["port.dst"]).groupby(["dev", "minute", "port.dst"]).size()
            for (dv, mi), s in pc.groupby(level=[0, 1]):
                X[dv, di, mi, 3] = entropy(s.values.astype(float))
    print(d, len(df), "rows; valid minutes", mask[di].sum(), flush=True)

np.savez_compressed(os.path.join(ROOT, "agg_1min.npz"), X=X, mask=mask, days=np.array(DAYS), names=np.array(names))
act = (X[..., 0] > 0)[:, mask].mean(axis=1)
print(json.dumps({n: round(float(a), 3) for n, a in zip(names, act)}, ensure_ascii=False, indent=0))
