"""A8 item 1: how much do the conclusions depend on the placeholder cost rates?
Routes: 8 router presets + the real road, on N pairs per quadrant (held-out hazard map per quadrant). Each route is built once (routing does not use the rates) and then re-scored under changed rates.
(a) One-at-a-time: every rate x0.5 and x2.  (b) Latin hypercube over ALL rates, log-uniform x0.4..x2.5, discount rate 4..12%, rho x0.25..x4 (same ranges as A2, widened).  (c) break-even: multiplier on one rate at which the median cost ratio to the real road crosses 1.
Output: a8/results/sensitivity.json, sensitivity_draws.npz.  Usage: PYTHONPATH=. python a8/a8_sensitivity.py [pairs_per_quadrant=2] [draws=150]"""
import sys, json, numpy as np
from scipy.stats import kendalltau, qmc
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import twin as TW, a1_rsf as S, a2_lifecycle as L
NPQ = int(sys.argv[1]) if len(sys.argv) > 1 else 2; ND = int(sys.argv[2]) if len(sys.argv) > 2 else 150
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); PR = T.presets(); R0 = dict(L.RATES)
KEYS = ["cBase", "cEarth", "cStruct", "cGrade", "cHard", "mAnn", "rEv", "cClose", "cUser", "kUserGrade", "rho", "disc"]
def setrates(R):
    T.RATES = {**R0, **R}; T.pv = L.pv_factor(T.RATES["disc"], T.RATES["years"])
def total(xy): return float(T.evaluate_path(xy)[0][0])
paths = []   # (pair id, name, xy, quad)
for q in range(4):
    T.p = T.Ly.lsm = folds[f"lsm_q{q}"].astype("float32"); trips = T.net.trips(NPQ * 4, min_km=6, max_km=16, seed=21, quad=q, min_direct=0.3)
    sc = sorted(trips, key=lambda tr: -tr["km"] / max(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000, 1e-6))[:NPQ]
    for k, tr in enumerate(sc):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0])); pid = q * NPQ + k
        paths.append((pid, "Real road", tr["xy"], q))
        for n, x in PR.items():
            p = T.route(x, s, t)
            if p is not None: paths.append((pid, n, p, q))
        print("routed pair", pid, flush=True)
names = ["Real road"] + list(PR.keys()); pids = sorted({p[0] for p in paths}); quad_of = {p[0]: p[3] for p in paths}
def scoreall(R):
    out = {}
    for pid, n, xy, q in paths:
        if T.p is not folds or True: pass
        out[(pid, n)] = None
    return out
def run(R):
    setrates(R); res = np.full((len(pids), len(names)), np.nan); cur = -1
    for pid, n, xy, q in paths:
        if q != cur: T.p = T.Ly.lsm = folds[f"lsm_q{q}"].astype("float32"); cur = q
        res[pids.index(pid), names.index(n)] = total(xy)
    return res
base = run({}); print("baseline scored", flush=True)
def ratio_med(M, name="Hand-set"): return float(np.nanmedian(M[:, names.index(name)] / M[:, 0]))
def cheaper_share(M, name): return float(np.nanmean(M[:, names.index(name)] < M[:, 0]))
def rank_tau(M):
    ts = []
    for i in range(len(pids)):
        ok = ~np.isnan(M[i]) & ~np.isnan(base[i])
        if ok.sum() >= 4: ts.append(kendalltau(base[i][ok], M[i][ok])[0])
    return float(np.mean(ts))
def top1(M): return float(np.mean([names[int(np.nanargmin(M[i]))] == names[int(np.nanargmin(base[i]))] for i in range(len(pids))]))
# (a) one at a time
oat = {}
for k in KEYS:
    lo = run({k: R0[k] * 0.5}); hi = run({k: R0[k] * 2.0})
    oat[k] = dict(ratio_hand_x05=ratio_med(lo), ratio_hand_x2=ratio_med(hi), ratio_learn_x05=ratio_med(lo, "Learned (A1)"), ratio_learn_x2=ratio_med(hi, "Learned (A1)"), tau_x05=rank_tau(lo), tau_x2=rank_tau(hi), top1_x05=top1(lo), top1_x2=top1(hi))
    print("oat", k, {a: round(b, 3) for a, b in oat[k].items()}, flush=True)
# (b) latin hypercube
sam = qmc.LatinHypercube(d=len(KEYS), seed=5).random(ND); draws = np.zeros((ND, len(pids), len(names)))
for i in range(ND):
    R = {}
    for j, k in enumerate(KEYS):
        u = sam[i, j]
        if k == "disc": R[k] = 0.04 + 0.08 * u
        elif k == "rho": R[k] = R0[k] * float(np.exp(np.log(0.25) + u * (np.log(4) - np.log(0.25))))
        else: R[k] = R0[k] * float(np.exp(np.log(0.4) + u * (np.log(2.5) - np.log(0.4))))
    draws[i] = run(R)
    if i % 10 == 0: print("draw", i, flush=True)
tau = np.array([rank_tau(d) for d in draws]); t1 = np.array([top1(d) for d in draws])
summ = dict(pairs=len(pids), routes_per_pair=len(names), draws=ND, baseline_ratio_to_real={n: float(np.nanmedian(base[:, names.index(n)] / base[:, 0])) for n in names[1:]},
            baseline_cheaper_than_real_share={n: cheaper_share(base, n) for n in names[1:]},
            draws_cheaper_than_real_share={n: float(np.mean([cheaper_share(d, n) for d in draws])) for n in names[1:]},
            draws_cheaper_than_real_share_p5={n: float(np.percentile([cheaper_share(d, n) for d in draws], 5)) for n in names[1:]},
            draws_median_ratio={n: [float(np.percentile([ratio_med(d, n) for d in draws], p)) for p in (5, 50, 95)] for n in names[1:]},
            rank_tau_mean=float(tau.mean()), rank_tau_p5=float(np.percentile(tau, 5)), top1_same_mean=float(t1.mean()), top1_same_p5=float(np.percentile(t1, 5)), oat=oat,
            note="rates are placeholders; this tests whether conclusions depend on them, not whether absolute costs are right")
# (c) break-even multipliers for Hand-set vs real
grid = np.exp(np.linspace(np.log(0.1), np.log(10), 13)); be = {}
for k in ["cEarth", "cBase", "cGrade", "cHard", "cStruct", "rEv", "cClose"]:
    r = [ratio_med(run({k: R0[k] * m})) for m in grid]; be[k] = dict(multipliers=[round(float(m), 3) for m in grid], ratio_hand_vs_real=[round(x, 3) for x in r], crosses_1=bool(min(r) < 1 < max(r)))
summ["break_even"] = be; json.dump(summ, open("a8/results/sensitivity.json", "w"), indent=1); np.savez("a8/results/sensitivity_draws.npz", draws=draws, base=base, names=names)
print(json.dumps({k: v for k, v in summ.items() if k not in ("oat", "break_even")}, indent=1))
