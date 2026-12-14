"""H15 · PA1 CIC · reproducibility gate (written before the rerun).
Compares the rerun against the backup of confirm_cic_main.json and confirm_cic_dstfree.json,
ignoring keys date, runtime_s, versions. PASS when n = 41, same MAC list, H1c k matches the reference values and all numbers agree to 1e-9.
Usage: python -I pa1_cic_repro_check.py <backup_dir> <new_dir> <out_json>
"""
import os, sys, json, math

SKIP = {"date", "runtime_s", "versions"}
TOL = 1e-9
EXPECT_K = {"main": {"i_power": 25, "ii_mixture": 25, "iii_ecusum": 27},
            "dstfree": {"i_power": 29, "ii_mixture": 27, "iii_ecusum": 28}}


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP: continue
            if k not in a or k not in b:
                out.append((path + "/" + k, a.get(k, "<missing>"), b.get(k, "<missing>"))); continue
            diff(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path + "/len", len(a), len(b))); return
        for i, (x, y) in enumerate(zip(a, b)): diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b: out.append((path, a, b))
    else:
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)): return
        if not (abs(a - b) <= TOL): out.append((path, a, b))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bak, new, outp = sys.argv[1:4]
    res = {}
    for cfg in ("main", "dstfree"):
        fn = f"confirm_cic_{cfg}.json"
        A = json.load(open(os.path.join(bak, fn), encoding="utf-8")); B = json.load(open(os.path.join(new, fn), encoding="utf-8"))
        d = []; diff(A, B, "", d)
        chk = {"n_41": B.get("n") == 41, "same_devices": A.get("devices") == B.get("devices"),
               "H1c_k": B["H1c"]["k"] == EXPECT_K[cfg], "all_numbers_1e-9": len(d) == 0}
        res[cfg] = {"checks": chk, "pass": all(chk.values()), "n_diffs": len(d),
                    "diffs_first200": [[p, str(x)[:120], str(y)[:120]] for p, x, y in d[:200]]}
    res["verdict"] = "PASS" if all(res[c]["pass"] for c in ("main", "dstfree")) else "FAIL"
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({c: (res[c]["checks"], res[c]["n_diffs"]) for c in ("main", "dstfree")}, ensure_ascii=False), res["verdict"])
