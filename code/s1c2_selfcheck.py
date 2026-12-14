"""S1c.2 — self-check simulation of T1, T3, T4 (S1\\THEORY_H15.md) + DEV UNSW (labelled DEV).
5 seeds × 4 000 runs = 20 000 runs per configuration. Writes results/s1c2_selfcheck.json."""
import os, sys, json, time, numpy as np
from math import comb, factorial, floor, log
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ALPHA = 0.05; SEEDS = [0, 1, 2, 3, 4]; R = 4000
t0 = time.time(); OUT = {}


def log_(*a): print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)


def tv_gauss(mu): return 2 * norm.cdf(abs(mu) / 2) - 1


def b_T3(x, m):
    J = floor(x); k = min(m, J); return min(1.0, ALPHA * x ** k / factorial(k)) if k > 0 else ALPHA


def b_T1(nu, m): return min(1.0, ALPHA * comb(nu + m, m))


def b_T1p(nu, m): n = nu + m; return min(1.0, ALPHA * n ** n / (nu ** nu * m ** m))


def top_last(Y, m):  # Y (R, n): last m columns strictly greater than all earlier columns
    return Y[:, -m:].min(axis=1) > Y[:, :-m].max(axis=1)


def rank_lr_oracle_path(Y, k):  # R-O wealth (k 1-based) over time, K = 1; (R, n)
    R_, n = Y.shape; W = np.ones((R_, n))
    pre = Y[:, :k - 1].max(axis=1); run = np.full(R_, np.inf)
    for t in range(k, n + 1):
        run = np.minimum(run, Y[:, t - 1]); W[:, t - 1] = np.where(run > pre, comb(t, t - k + 1), 0.0)
    return W


def conformal_p_rows(Y, rng):  # row-wise randomised conformal p-value, large statistic = anomalous
    R_, n = Y.shape; P = np.empty((R_, n)); th = rng.uniform(size=(R_, n))
    for t in range(n):
        gt = (Y[:, :t + 1] > Y[:, [t]]).sum(axis=1); eq = (Y[:, :t + 1] == Y[:, [t]]).sum(axis=1)
        P[:, t] = (gt + th[:, t] * eq) / (t + 1)
    return P


# ---------------- (i) T1 ----------------
t1 = []
for nu, m in ((5, 1), (5, 2), (8, 1), (8, 2)):
    n = nu + m; C = comb(n, m); zc = norm.ppf(1 - ALPHA) * np.sqrt(1 / m)
    for mu in (1.0, 3.0, 8.0):
        acc = {k: [] for k in ("RAND_top", "R_OR", "R_O", "CTM_power", "CHEAT_thr")}; nul = {k: [] for k in acc}
        for s in SEEDS:
            rng = np.random.default_rng([s, nu, m, int(mu * 10), 501])
            Ya = rng.standard_normal((R, n)); Ya[:, nu:] += mu
            Yq = np.take_along_axis(Ya, rng.permuted(np.tile(np.arange(n), (R, 1)), axis=1), axis=1)  # null Q = uniform permutation of the alt sample (∈ 𝒩_ex)
            for Y, store in ((Ya, acc), (Yq, nul)):
                U = rng.uniform(size=R)
                store["RAND_top"].append(np.mean(top_last(Y, m) & (U <= min(1, ALPHA * C))))
                W = rank_lr_oracle_path(Y, nu + 1)
                store["R_O"].append(np.mean((W >= 1 / ALPHA).any(axis=1)))
                store["R_OR"].append(np.mean((W[:, :-1] >= 1 / ALPHA).any(axis=1) | (W[:, -1] > U / ALPHA)))
                P = conformal_p_rows(Y, rng); lw = np.cumsum(np.log(0.92) + (0.92 - 1) * np.log(P), axis=1)
                store["CTM_power"].append(np.mean((lw >= np.log(1 / ALPHA)).any(axis=1)))
                store["CHEAT_thr"].append(np.mean(Y[:, nu:].mean(axis=1) > zc))  # valid only for N(0,1) i.i.d.
        for k in acc:
            pw, nl = float(np.mean(acc[k])), float(np.mean(nul[k]))
            t1.append({"nu": nu, "m": m, "mu": mu, "rule": k, "power": round(pw, 4), "power_seed_sd": round(float(np.std(acc[k])), 4),
                       "null_rate_on_Q": round(nl, 4), "bound_T1": round(b_T1(nu, m), 4), "bound_T1prime": round(b_T1p(nu, m), 4),
                       "exceeds_T1": pw > b_T1(nu, m) + 3 * np.std(acc[k]) / np.sqrt(5) + 1e-9, "valid_on_Q": nl <= ALPHA + 0.005})
OUT["T1"] = t1; log_("T1 done")

# ---------------- (i) T3: likelihood-ratio inequality under sloped null + valid/invalid rules ----------------
t3 = []
for mu in (0.5, 1.0, 2.0):
    D = tv_gauss(mu)
    for rho in (0.02, 0.05, 0.1):
        x = D / rho
        if x <= 1: continue
        nu = 10
        for m in sorted({1, 2, 3, floor(x), floor(x) + 2}):
            if m < 1 or m > 12: continue
            ti = np.minimum(1.0, np.arange(1, m + 1) / x); ratio = float(np.prod(1 / ti))
            worst_exact = 0.0
            for c in np.linspace(-3, mu + 6, 200):  # A_c = {post min > c}: exact computation
                p1, p0 = norm.sf(c - mu), norm.sf(c)
                pa = p1 ** m; pq = float(np.prod(ti * p1 + (1 - ti) * p0))
                if pq > 0: worst_exact = max(worst_exact, pa / (ratio * pq))
            worst = 0.0
            for s in SEEDS:  # A_c = {post mean > c}: MC, only when Q(A) has ≥ 200 hits
                rng = np.random.default_rng([s, int(mu * 10), int(rho * 1000), m, 502])
                Ya = rng.standard_normal((R, nu + m)); Ya[:, nu:] += mu
                Yq = rng.standard_normal((R, nu + m)); mix = rng.uniform(size=(R, m)) < ti; Yq[:, nu:] += mu * mix
                for c in np.linspace(-1, mu + 2, 12):
                    pa = np.mean(Ya[:, nu:].mean(axis=1) > c); hq = int(np.sum(Yq[:, nu:].mean(axis=1) > c))
                    if hq >= 200: worst = max(worst, pa / (ratio * hq / R))
            t3.append({"mu": mu, "Delta": round(D, 4), "rho": rho, "x": round(x, 3), "m": m, "ratio_bound": round(ratio, 3),
                       "max_Palt_over_ratio_Q_exact_minevent": round(worst_exact, 4), "max_Palt_over_ratio_Q_MC_meanevent": round(worst, 4), "T3_bound": round(b_T3(x, m), 4)})
OUT["T3_LR_check"] = t3; log_("T3 LR done")


# ---------------- BT4 ----------------
def bt4_wealth(Y, L, k, rho, cls, lam=0.5):
    """Y (R, n) per cycle; disjoint blocks of length L; returns (R, n) log wealth (updated at block end)."""
    R_, n = Y.shape; C = comb(L, k); B = C
    rp = L * rho if cls == "b" else rho * floor(L * L / 4)
    lw = np.zeros((R_, n)); cur = np.zeros(R_)
    for b in range(n // L):
        blk = Y[:, b * L:(b + 1) * L]; G = np.where(blk[:, -k:].min(axis=1) > blk[:, :-k].max(axis=1), C, 0.0)
        cur = cur + np.log(1 - lam + lam * G / (1 + B * rp)); lw[:, (b + 1) * L - 1:] = cur[:, None]
    return lw


def bt4_sr_wealth(Y, L, k, rho, cls):
    """Mixture over start block (Shiryaev–Roberts style), λ = 1, uniform weights 1/nb: W_b = (1/nb)[Σ_{s≤b} Π_{s..b} e + (nb − b)]."""
    R_, n = Y.shape; C = comb(L, k); rp = L * rho if cls == "b" else rho * floor(L * L / 4); nb = n // L
    lw = np.full((R_, n), 0.0); S = np.zeros(R_)  # S = Σ_{s≤b} Π_{s..b} e
    for b in range(nb):
        blk = Y[:, b * L:(b + 1) * L]; e = np.where(blk[:, -k:].min(axis=1) > blk[:, :-k].max(axis=1), C, 0.0) / (1 + C * rp)
        S = (S + 1.0) * e; W = (S + (nb - b - 1)) / nb
        lw[:, (b + 1) * L - 1:] = np.log(np.maximum(W, 1e-300))[:, None]
    return lw


def first_alarm(lw):
    hit = lw >= np.log(1 / ALPHA); return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, -1)


L, K_, N = 14, 2, 140
t4fa = []
for rho in (0.0, 0.002, 0.01):
    d = 2 * norm.ppf((1 + rho) / 2) if rho > 0 else 0.0  # mean step so that consecutive TV = ρ
    for nname in ("iid", "perm_of_AR0.6", "worst_linear_drift", "AR0.3", "AR0.6"):
        for cls, var in (("a", "lam0.5"), ("b", "lam0.5"), ("a", "SR"), ("b", "SR")):
            fa = []
            for s in SEEDS:
                rng = np.random.default_rng([s, int(rho * 1e4), ["iid", "perm_of_AR0.6", "worst_linear_drift", "AR0.3", "AR0.6"].index(nname), 503])
                Z = rng.standard_normal((R, N))
                if nname == "iid": Y = Z
                elif nname == "worst_linear_drift": Y = Z + d * np.arange(N)[None, :]
                else:
                    r = 0.3 if nname == "AR0.3" else 0.6; Y = np.empty_like(Z); Y[:, 0] = Z[:, 0]
                    for j in range(1, N): Y[:, j] = r * Y[:, j - 1] + np.sqrt(1 - r * r) * Z[:, j]
                    if nname.startswith("perm"): Y = rng.permuted(Y, axis=1)
                wf = bt4_wealth(Y, L, K_, rho, cls) if var == "lam0.5" else bt4_sr_wealth(Y, L, K_, rho, cls)
                fa.append(np.mean(first_alarm(wf) > 0))
            t4fa.append({"rho": rho, "null": nname, "class": cls, "variant": var, "false_alarm": round(float(np.mean(fa)), 4),
                         "seed_sd": round(float(np.std(fa)), 4), "covered_by_theorem": (nname in ("iid", "perm_of_AR0.6") or (nname == "worst_linear_drift" and cls == "a"))})
OUT["T4_false_alarm"] = t4fa; log_("T4 FA done")

# ---------------- (iii) T4 power versus floor ----------------
t4pw = []
nu = 4 * L + (L - K_)  # block-aligned change: the last k = 2 cycles of block 5 are post-change
for mu in (1.0, 2.0, 4.0, 8.0):
    D = tv_gauss(mu)
    for rho in (0.0, 0.0005, 0.001, 0.003):
        for cls, var in (("a", "lam0.5"), ("b", "lam0.5"), ("a", "SR"), ("b", "SR")):
            win, ev, early = [], [], []
            for s in SEEDS:
                rng = np.random.default_rng([s, int(mu * 10), int(rho * 1e4), 504])
                Y = rng.standard_normal((R, N)); Y[:, nu:] += mu
                fa_ = first_alarm(bt4_wealth(Y, L, K_, rho, cls) if var == "lam0.5" else bt4_sr_wealth(Y, L, K_, rho, cls))
                win.append(np.mean((fa_ > nu) & (fa_ <= nu + K_))); ev.append(np.mean(fa_ > nu)); early.append(np.mean((fa_ > 0) & (fa_ <= nu)))
            x = D / rho if rho > 0 else np.inf
            t4pw.append({"mu": mu, "Delta": round(D, 4), "rho": rho, "class": cls, "variant": var, "P_alarm_within_m2": round(float(np.mean(win)), 4),
                         "P_alarm_after_change": round(float(np.mean(ev)), 4), "P_early": round(float(np.mean(early)), 4),
                         "T3_bound_m2": round(b_T3(x, 2), 4) if rho > 0 else 1.0, "T3_bound_inf": round(min(1, ALPHA * x ** floor(x) / factorial(floor(x))), 4) if rho > 0 and x < 150 else 1.0,
                         "T1prime_bound_m2": round(b_T1p(nu, 2), 4), "T4_2_guarantee_rho_max": round((ALPHA - 1 / comb(L, K_)) / (L if cls == "b" else floor(L * L / 4)), 5)})
OUT["T4_power"] = t4pw; log_("T4 power done")
t42 = []
for mu in (2.0, 4.0, 8.0):
    for cls in ("a", "b"):
        gmax = (ALPHA - 1 / comb(L, K_)) / (L if cls == "b" else floor(L * L / 4))
        for rho in (0.0, 0.5 * gmax, gmax, 1.5 * gmax, 3 * gmax):
            pw = []
            for s in SEEDS:
                rng = np.random.default_rng([s, int(mu * 10), 505]); Y = rng.standard_normal((R, L)); Y[:, L - K_:] += mu
                pw.append(np.mean(first_alarm(bt4_wealth(Y, L, K_, rho, cls, lam=1.0)) > 0))
            t42.append({"mu": mu, "class": cls, "rho": round(rho, 6), "rho_over_guarantee": round(rho / gmax, 2), "power": round(float(np.mean(pw)), 4),
                        "P_last2_top_exact_if_mu_inf": 1.0})
OUT["T4_2_single_block"] = t42; log_("T4.2 done")

# ---------------- DEV UNSW ----------------
from h15lib import load_scores, NTRAIN
Dd = load_scores(); dev = {}
GRID = [0, 0.005, 0.01, 0.02, 0.05, 0.1]
for name in Dd["names"]:
    y = np.nanmean(Dd["scores"][name][NTRAIN:], axis=1)[None, :]
    res = {}
    for Lb, kb in ((8, 2), (16, 2)):
        for cls in ("a", "b"):
            for var in ("lam0.5", "SR"):
                f = (lambda r: bt4_wealth(y, Lb, kb, r, cls)) if var == "lam0.5" else (lambda r: bt4_sr_wealth(y, Lb, kb, r, cls))
                al = [bool(first_alarm(f(r))[0] > 0) for r in GRID]
                ok = [r for r, a in zip(GRID, al) if not a]
                res[f"L{Lb}_k{kb}_{cls}_{var}"] = {"alarm_by_rho": dict(zip(map(str, GRID), al)), "min_rho_no_alarm": (min(ok) if ok else None)}
    dev[name] = res
OUT["DEV_UNSW"] = {"label": "DEV — not evidence", "grid": GRID, "lambda": 0.5, "devices": dev}
OUT["runtime_s"] = round(time.time() - t0, 1)
json.dump(OUT, open(os.path.join(HERE, "..", "results", "s1c2_selfcheck.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
log_("saved")
