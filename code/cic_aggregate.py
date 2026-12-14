"""H15 · CIC IoT 2022 · pcap aggregator → 1-minute windows (prereg v2 §1–2, A13–A16). Run only after A16.
Each pcap file (Ethernet, classic pcap) is scanned with numba over a memmap; only packets whose timestamp lies in
the phase window of a usable day are kept (day grid 04:00 UTC). Sparse output for ALL MAC addresses (then
cic_confirm.py selects units per §2):
  rec: mac, day, minute(φ, 0..1439), pkts (both directions), bytes (both directions, original frame length), nip (distinct destination IPs, outgoing),
       ent (TCP/UDP destination-port entropy, outgoing, bits)
  pairs: day, minute, src, dst (unique MAC pairs per minute; for counting partners and source MACs in train)
Features as in pilot_aggregate.py (UNSW): a packet counts for a device when its MAC is eth.src or eth.dst.
Usage: python -I cic_aggregate.py <state Active|Idle> <branch_json> <out_npz> [file ...]
"""
import os, sys, json, math, time, numpy as np
from numba import njit

RAW = os.path.join(os.environ.get("H15_DATA", "data"), "CIC_IoT_2022", "raw")
# A17(c): day anchor (UTC hour) via environment variable; default 4 = prereg v2 §1 (Active). Idle: 16.
OFF = int(os.environ.get("H15_DAY_OFFSET_H", "4")) * 3600


@njit(cache=True)
def _u16(b, i):
    return (np.int64(b[i]) << 8) | np.int64(b[i + 1])


@njit(cache=True)
def scan(b, little, off0, d0, d1, phase_lo, phase_hi, usable, cnt_only, o_day, o_min, o_src, o_dst, o_len, o_ip, o_port):
    """phase_lo/hi: minute φ of day in [lo, hi). usable[d - d0] = True if day d is usable."""
    n = b.size; off = 24; k = 0
    while off + 16 <= n:
        if little:
            sec = np.int64(b[off]) | (np.int64(b[off + 1]) << 8) | (np.int64(b[off + 2]) << 16) | (np.int64(b[off + 3]) << 24)
            frac = np.int64(b[off + 4]) | (np.int64(b[off + 5]) << 8) | (np.int64(b[off + 6]) << 16) | (np.int64(b[off + 7]) << 24)
            incl = np.int64(b[off + 8]) | (np.int64(b[off + 9]) << 8) | (np.int64(b[off + 10]) << 16) | (np.int64(b[off + 11]) << 24)
            orig = np.int64(b[off + 12]) | (np.int64(b[off + 13]) << 8) | (np.int64(b[off + 14]) << 16) | (np.int64(b[off + 15]) << 24)
        else:
            sec = (np.int64(b[off]) << 24) | (np.int64(b[off + 1]) << 16) | (np.int64(b[off + 2]) << 8) | np.int64(b[off + 3])
            frac = (np.int64(b[off + 4]) << 24) | (np.int64(b[off + 5]) << 16) | (np.int64(b[off + 6]) << 8) | np.int64(b[off + 7])
            incl = (np.int64(b[off + 8]) << 24) | (np.int64(b[off + 9]) << 16) | (np.int64(b[off + 10]) << 8) | np.int64(b[off + 11])
            orig = (np.int64(b[off + 12]) << 24) | (np.int64(b[off + 13]) << 16) | (np.int64(b[off + 14]) << 8) | np.int64(b[off + 15])
        p = off + 16
        off = p + incl
        if off > n or incl < 14:
            continue
        t = sec - off0
        d = t // 86400
        phi = (t - d * 86400) // 60
        if d < d0 or d > d1 or not usable[d - d0] or phi < phase_lo or phi >= phase_hi:
            continue
        if cnt_only:
            k += 1; continue
        dst = np.int64(0); src = np.int64(0)
        for j in range(6):
            dst = (dst << 8) | np.int64(b[p + j]); src = (src << 8) | np.int64(b[p + 6 + j])
        et = _u16(b, p + 12); l3 = p + 14
        if et == 0x8100 and incl >= 18:
            et = _u16(b, p + 16); l3 = p + 18
        ip = np.int64(0); port = np.int64(-1); end = p + incl
        if et == 0x0800 and l3 + 20 <= end:
            ihl = (np.int64(b[l3]) & 15) * 4; proto = b[l3 + 9]
            ip = (np.int64(4) << 40) | (np.int64(b[l3 + 16]) << 24) | (np.int64(b[l3 + 17]) << 16) | (np.int64(b[l3 + 18]) << 8) | np.int64(b[l3 + 19])
            fragoff = _u16(b, l3 + 6) & 0x1FFF
            if (proto == 6 or proto == 17) and fragoff == 0 and l3 + ihl + 4 <= end:
                port = _u16(b, l3 + ihl + 2)
        elif et == 0x86DD and l3 + 40 <= end:
            h = np.int64(1469598103934665603)
            for j in range(16):
                h = (h ^ np.int64(b[l3 + 24 + j])) * np.int64(1099511628211)
            ip = (h & np.int64(0x7FFFFFFFFFFFFFFF)) | np.int64(1)
            nh = b[l3 + 6]
            if (nh == 6 or nh == 17) and l3 + 44 <= end:
                port = _u16(b, l3 + 42)
        o_day[k] = d; o_min[k] = phi; o_src[k] = src; o_dst[k] = dst; o_len[k] = orig; o_ip[k] = ip; o_port[k] = port
        k += 1
    return k


def read_file(path, d0, d1, plo, phi_, usable):
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    magic = bytes(mm[:4])
    if magic == b"\xd4\xc3\xb2\xa1": little, ns = True, False
    elif magic == b"\xa1\xb2\xc3\xd4": little, ns = False, False
    elif magic == b"\x4d\x3c\xb2\xa1": little, ns = True, True
    elif magic == b"\xa1\xb2\x3c\x4d": little, ns = False, True
    else: raise ValueError("not a classic pcap: " + path)
    lt = int.from_bytes(bytes(mm[20:24]), "little" if little else "big")
    if lt != 1: raise ValueError(f"linktype {lt} ≠ Ethernet: {path}")
    b = mm.view(np.ndarray)
    z = np.zeros(1, np.int64)
    n = scan(b, little, OFF, d0, d1, plo, phi_, usable, True, z, z, z, z, z, z, z)
    arr = [np.empty(n, np.int64) for _ in range(7)]
    k = scan(b, little, OFF, d0, d1, plo, phi_, usable, False, *arr)
    assert k == n
    del mm
    return arr


def entropy_groups(keys, ports):
    """destination-port entropy (bits) per group of keys (int64), port ≥ 0 only."""
    m = ports >= 0
    k2 = np.stack([keys[m], ports[m]], 1)
    u, c = np.unique(k2, axis=0, return_counts=True)
    gk, inv = np.unique(u[:, 0], return_inverse=True)
    tot = np.bincount(inv, weights=c)
    pr = c / tot[inv]
    ent = np.bincount(inv, weights=-pr * np.log2(pr))
    return gk, ent


def aggregate(day, minute, src, dst, ln, ip, port):
    """sparse form keyed by (mac, day, minute)."""
    key_t = day * 1440 + minute
    out = {}
    # both directions: packets and bytes
    for col in (src, dst):
        kk = np.stack([col, key_t], 1)
        u, inv = np.unique(kk, axis=0, return_inverse=True)
        inv = inv.ravel()
        pk = np.bincount(inv); by = np.bincount(inv, weights=ln)
        for (mac, kt), a, bb in zip(map(tuple, u), pk, by):
            r = out.setdefault((mac, kt), [0, 0.0, 0, 0.0]); r[0] += int(a); r[1] += float(bb)
    # outgoing packets: distinct destination IPs, port entropy
    m = ip != 0
    u = np.unique(np.stack([src[m], key_t[m], ip[m]], 1), axis=0)
    g, c = np.unique(u[:, :2], axis=0, return_counts=True)
    for (mac, kt), v in zip(map(tuple, g), c):
        out.setdefault((mac, kt), [0, 0.0, 0, 0.0])[2] = int(v)
    # entropy per (src, key_t): encode pairs as indices
    pair, inv = np.unique(np.stack([src, key_t], 1), axis=0, return_inverse=True)
    gk, ent = entropy_groups(inv.ravel().astype(np.int64), port)
    for gi, e in zip(gk, ent):
        mac, kt = pair[gi]
        out.setdefault((int(mac), int(kt)), [0, 0.0, 0, 0.0])[3] = float(e)
    keys = np.array(list(out.keys()), np.int64).reshape(-1, 2)
    vals = np.array(list(out.values()), np.float64).reshape(-1, 4)
    pairs = np.unique(np.stack([key_t, src, dst], 1), axis=0)
    return keys, vals, pairs


def main(state, branch_json, out, files):
    br = json.load(open(branch_json, encoding="utf-8"))
    import datetime as dt
    days = [(dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days for s in br["usable_days"]]
    d0, d1 = min(days), max(days)
    usable = np.zeros(d1 - d0 + 1, np.bool_)
    for d in days: usable[d - d0] = True
    ph = br["phase_hours_from_0400UTC"]
    assert ph == list(range(ph[0], ph[-1] + 1)), "phase window not contiguous: scanner needs fixing"
    plo, phi_ = ph[0] * 60, (ph[-1] + 1) * 60
    if not files:
        files = sorted(f for f in os.listdir(os.path.join(RAW, state)) if f.endswith(".pcap") and f[:10].replace("_", "") <= "20211207")
    K, V, P = [], [], []
    for f in files:
        t = time.time()
        arr = read_file(os.path.join(RAW, state, f), d0, d1, plo, phi_, usable)
        t1 = time.time() - t
        if arr[0].size:
            k, v, p = aggregate(*arr); K.append(k); V.append(v); P.append(p)
        print(f"{f:28s} scan {t1:6.1f}s  total {time.time()-t:6.1f}s  size {os.path.getsize(os.path.join(RAW, state, f))/1e9:.2f} GB", flush=True)
    K = np.concatenate(K); V = np.concatenate(V); P = np.unique(np.concatenate(P), axis=0)
    # a (mac, minute) key may appear in two files (Idle spans days): add packets/bytes; IP/entropy need re-aggregation
    u, inv = np.unique(K, axis=0, return_inverse=True)
    assert len(u) == len(K), "duplicate keys across files: IP/entropy need re-aggregation"
    np.savez_compressed(out, keys=K, vals=V, pairs=P, days=np.array(days), phase_lo=plo, phase_hi=phi_, files=np.array(files))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
