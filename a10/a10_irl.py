"""A10: maximum-entropy inverse reinforcement learning of the route cost from real road trips (reduced scale: linear-in-features exp reward on a 30 m grid).
Cost of a step u->v = (0.5*(c_u + c_v) + grade/earthwork/stream penalties) * step length, c = exp(theta . phi(cell)). Fixed penalties are the router's own, so theta only has to explain what they do not.
Training: gradient of the demonstration log-likelihood = demo feature counts - expected counts under the soft-optimal policy (backward soft value iteration, forward visitation).
Test: same leave-one-quadrant-out protocol as A1 (a1_eval.py), same router, same trips, paired against the A1 resource-selection model on the same features.
Usage: PYTHONPATH=. python a10/a10_irl.py [seeds=1] [test_trips=20] [demos_per_quadrant=10] [iters=25]"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "a1"))
import numpy as np, pandas as pd
from numba import njit
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a1_metrics as M
from src import fastroute as fr
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
KAPPA = 4.0     # inverse temperature: without it the soft path count of 8-neighbour walks diverges (8*exp(-cost) > 1 per step)
DY = np.array([-1, -1, -1, 0, 0, 1, 1, 1]); DX = np.array([-1, 0, 1, -1, 1, -1, 0, 1])

@njit(cache=True)
def step_costs(cell, z, ts, st, ok, grade_w, soft, hard_g, hard_w, earth_w, cross, dy, dx, kappa):
    H, W = cell.shape; out = np.full((H, W, 8), np.inf)
    for r in range(H):
        for c in range(W):
            if not ok[r, c]: continue
            for k in range(8):
                vr = r + dy[k]; vc = c + dx[k]
                if vr < 0 or vr >= H or vc < 0 or vc >= W or not ok[vr, vc]: continue
                dc = 1.0 if (dy[k] == 0 or dx[k] == 0) else 1.4142135623730951
                g = abs(z[vr, vc] - z[r, c]) / (dc * 30.0)
                pen = grade_w * max(g - soft, 0.0) + hard_w * max(g - hard_g, 0.0)
                tsm = 0.5 * (ts[r, c] + ts[vr, vc]); pen += earth_w * np.sqrt(max(tsm * tsm - g * g, 0.0))
                w = (0.5 * (cell[r, c] + cell[vr, vc]) + pen) * dc
                if st[vr, vc] and not st[r, c]: w += cross
                out[r, c, k] = w * kappa
    return out

@njit(cache=True)
def expected_visits(cst, ok, s, t, T, dy, dx):
    """Soft value iteration to goal t (log domain), then forward visitation from s. Returns W: per-cell sum over visits of 0.5*dc*probability, i.e. the weights of the cell cost in the expected path cost."""
    H, W = ok.shape; NEG = -1e30
    V = np.full((H, W), NEG); V[t // W, t % W] = 0.0
    for it in range(T):
        Vn = V.copy()
        for r in range(H):
            for c in range(W):
                if not ok[r, c] or (r * W + c) == t: continue
                m = NEG; acc = 0.0; xs = np.empty(8); n = 0
                for k in range(8):
                    cc = cst[r, c, k]
                    if cc == np.inf: continue
                    vr = r + dy[k]; vc = c + dx[k]
                    if V[vr, vc] <= NEG / 2: continue
                    x = -cc + V[vr, vc]; xs[n] = x; n += 1
                    if x > m: m = x
                if n == 0: continue
                for i in range(n): acc += np.exp(xs[i] - m)
                Vn[r, c] = m + np.log(acc)
        V = Vn
    D = np.zeros((H, W)); D[s // W, s % W] = 1.0; We = np.zeros((H, W))
    for it in range(T):
        Dn = np.zeros((H, W))
        for r in range(H):
            for c in range(W):
                d = D[r, c]
                if d < 1e-14 or (r * W + c) == t or V[r, c] <= NEG / 2: continue
                for k in range(8):
                    cc = cst[r, c, k]
                    if cc == np.inf: continue
                    vr = r + dy[k]; vc = c + dx[k]
                    if V[vr, vc] <= NEG / 2: continue
                    p = np.exp(-cc + V[vr, vc] - V[r, c]); f = d * p
                    dc = 1.0 if (dy[k] == 0 or dx[k] == 0) else 1.4142135623730951
                    We[r, c] += 0.5 * dc * f; We[vr, vc] += 0.5 * dc * f; Dn[vr, vc] += f
        D = Dn
    return We, V[s // W, s % W]

def to_cells(Ly, xy):
    """Demo path as a connected 8-neighbour chain of (row, col)."""
    p = np.asarray(xy, float); seg = np.hypot(*np.diff(p, axis=0).T); s = np.r_[0, np.cumsum(seg)]; tt = np.arange(0, s[-1], 10.0)
    q = np.c_[np.interp(tt, s, p[:, 0]), np.interp(tt, s, p[:, 1])]
    c = ((q[:, 0] - Ly.transform.c) / 30).astype(int); r = ((Ly.transform.f - q[:, 1]) / 30).astype(int)
    ch = [(r[0], c[0])]
    for a, b in zip(r[1:], c[1:]):
        if (a, b) != ch[-1]: ch.append((a, b))
    return ch

def make_demo(Ly, tr, margin=22, band=35):
    ch = to_cells(Ly, tr["xy"]); rr = np.array([a for a, _ in ch]); cc = np.array([b for _, b in ch])
    if not (rr.min() >= 0 and cc.min() >= 0 and rr.max() < Ly.raw.shape[0] and cc.max() < Ly.raw.shape[1]): return dict(good=False, H=1, W=1)
    r0, r1 = max(rr.min() - margin, 0), min(rr.max() + margin + 1, Ly.raw.shape[0]); c0, c1 = max(cc.min() - margin, 0), min(cc.max() + margin + 1, Ly.raw.shape[1])
    H, W = r1 - r0, c1 - c0; ok = np.zeros((H, W), bool)
    for a, b in ch:
        ok[max(a - r0 - band, 0):a - r0 + band + 1, max(b - c0 - band, 0):b - c0 + band + 1] = True
    steps = [(a - r0, b - c0) for a, b in ch]
    inside = rr.min() >= 0 and cc.min() >= 0 and rr.max() < Ly.raw.shape[0] and cc.max() < Ly.raw.shape[1]
    good = inside and all(abs(steps[i + 1][0] - steps[i][0]) <= 1 and abs(steps[i + 1][1] - steps[i][1]) <= 1 for i in range(len(steps) - 1))
    return dict(r0=r0, c0=c0, H=H, W=W, ok=ok, chain=steps, good=good)

def window_arrays(Ly, d, P):
    sl = (slice(d["r0"], d["r0"] + d["H"]), slice(d["c0"], d["c0"] + d["W"]))
    return Ly.raw[sl].astype("float64"), np.tan(np.radians(Ly.slope[sl])).astype("float64"), np.ascontiguousarray(Ly.stream[sl]).astype(np.bool_)

def window_phi(Ly, d, use_lc, mu, sd):
    rr, cc = np.meshgrid(np.arange(d["r0"], d["r0"] + d["H"]), np.arange(d["c0"], d["c0"] + d["W"]), indexing="ij")
    X = S.feats(Ly, rr.ravel(), cc.ravel(), use_lc, False); return np.clip((X - mu) / sd, -4, 4).reshape(d["H"], d["W"], -1).astype("float64")

def fit_irl(Ly, demos, use_lc, P, iters=25, lr=0.08, l2=1e-3, log_every=5):
    r = np.random.default_rng(0); n = 150000
    rr = r.integers(0, Ly.raw.shape[0], n); cc = r.integers(0, Ly.raw.shape[1], n); X = S.feats(Ly, rr, cc, use_lc, False); mu, sd = X.mean(0), np.maximum(X.std(0), 0.1)
    prep = []
    for d in demos:
        z, ts, st = window_arrays(Ly, d, P); phi = window_phi(Ly, d, use_lc, mu, sd)
        Wd = np.zeros((d["H"], d["W"])); ch = d["chain"]
        for (a, b), (c, e) in zip(ch[:-1], ch[1:]):
            dc = 1.0 if (a == c or b == e) else 1.4142135623730951; Wd[a, b] += 0.5 * dc; Wd[c, e] += 0.5 * dc
        s = ch[0][0] * d["W"] + ch[0][1]; t = ch[-1][0] * d["W"] + ch[-1][1]
        prep.append((d, z, ts, st, phi, Wd, s, t, int(len(ch) * 1.5) + 10))
    F = prep[0][4].shape[2]; th = np.zeros(F); th0 = 0.0; m = np.zeros(F + 1); v = np.zeros(F + 1); hist = []
    for it in range(1, iters + 1):
        g = np.zeros(F + 1); nll = 0.0; tot = 0.0
        for d, z, ts, st, phi, Wd, s, t, T in prep:
            cell = np.exp(th0 + phi @ th); cst = step_costs(cell, z, ts, st, d["ok"], P["grade_w"], P["soft_grade"], P["hard_grade"], P["hard_w"], P["earth_w"], P["cross_pen"], DY, DX, KAPPA)
            We, Vs = expected_visits(cst, d["ok"], s, t, T, DY, DX); dW = (Wd - We) * cell * KAPPA
            demo_cost = sum(cst[a, b, int(np.where((DY == c - a) & (DX == e - b))[0][0])] for (a, b), (c, e) in zip(d["chain"][:-1], d["chain"][1:]))
            nll += (demo_cost + Vs) if Vs > -1e29 else 0.0
            g[0] += dW.sum(); g[1:] += (dW[..., None] * phi).sum((0, 1)); tot += len(d["chain"])
        g = g / tot + l2 * np.r_[0.0, th]; g = g * min(1.0, 5.0 / (np.linalg.norm(g) + 1e-12)); m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        upd = lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8); th0 -= upd[0]; th -= upd[1:]
        hist.append(float(nll / tot))
        if it % log_every == 0 or it == 1: log(f"  irl iter {it}: nll/step {nll/tot:.4f}  |grad| {np.abs(g).max():.4f}")
    return dict(mu=mu, sd=sd, theta=th, th0=th0, use_lc=use_lc, hist=hist)

def irl_cell(Ly, Mx):
    H, W = Ly.raw.shape; z = np.empty((H, W), "float32"); cols = np.arange(W)
    for r in range(0, H, 200):
        rr = np.repeat(np.arange(r, min(r + 200, H)), W); cc = np.tile(cols, min(200, H - r))
        z[r:r + 200] = (np.clip((S.feats(Ly, rr, cc, Mx["use_lc"], False) - Mx["mu"]) / Mx["sd"], -4, 4) @ Mx["theta"]).reshape(-1, W)
    z = z - z.mean(); return np.exp(z).astype("float32")      # centred like the A1 resource-selection cost, spread learned

if __name__ == "__main__":
    SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 1; NT = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    ND = int(sys.argv[3]) if len(sys.argv) > 3 else 10; IT = int(sys.argv[4]) if len(sys.argv) > 4 else 25
    OUT = "a10/results"; Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); net = RN.RoadNet("data/raw/osm_roads_tile.json")
    hand = {**fr.DEFAULT}; base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1)
    NO_ROAD_LC = [k for k in S.LC_CODES if k not in (50, 60)]; rows, coefs = [], {}
    for seed in range(SEEDS):
        for q in range(4):
            Ly.lsm = folds[f"lsm_q{q}"]; test = net.trips(NT, seed=100 * seed + q, quad=q)
            demos = []
            for qq in [k for k in range(4) if k != q]:
                for tr in net.trips(ND, min_km=5, max_km=11, seed=7000 + 100 * seed + qq, quad=qq):
                    d = make_demo(Ly, tr)
                    if d["good"] and d["H"] * d["W"] < 400000: demos.append(d)
            log(f"seed {seed} fold {q}: {len(demos)} demos, {len(test)} test trips")
            train_xy = net.way_points([k for k in range(4) if k != q])
            rsf = S.fit_rsf(Ly, train_xy, NO_ROAD_LC, False, seed=seed)
            irl = fit_irl(Ly, demos, NO_ROAD_LC, base, iters=IT)
            coefs[f"{seed}_{q}"] = dict(irl=[round(float(x), 3) for x in irl["theta"]], rsf=[round(float(x), 3) for x in rsf["coef"]], nll_first=irl["hist"][0], nll_last=irl["hist"][-1])
            methods = {"Shortest (distance only)": (R.linear_cell(Ly, {**hand, **dict(w_slope=0, w_lsm=0, w_ridge=0, w_valley=0, w_stream=0, w_relief=0, slope_w=0)}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0}),
                       "Hand-set weights": (R.linear_cell(Ly, hand), base), "Learned RSF (A1)": (S.rsf_cell(Ly, rsf), base), "Max-ent IRL": (irl_cell(Ly, irl), base)}
            for i, tr in enumerate(test):
                r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
                if not (len(r0) and len(r1)): continue
                for name, (cell, par) in methods.items():
                    path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
                    if path is None: continue
                    pxy = np.array([Ly.xy(a, b) for a, b in path]); rows.append(dict(seed=seed, quad=q, trip=i, km=tr["km"], method=name, **M.all_metrics(Ly, pxy, tr["xy"])))
            pd.DataFrame(rows).to_csv(f"{OUT}/trips.csv", index=False); json.dump(coefs, open(f"{OUT}/coefficients.json", "w"), indent=1); log(f"fold {q} done")
    df = pd.DataFrame(rows); tab = df.groupby("method")[["f150", "f300", "prec150", "rec150", "len_ratio", "steep_pred", "bends_pred"]].mean().round(3); print(tab.to_string()); tab.to_csv(f"{OUT}/summary.csv")
    piv = df.pivot_table(index=["seed", "quad", "trip"], columns="method", values="f150"); out = []
    for a, b in [("Max-ent IRL", "Learned RSF (A1)"), ("Max-ent IRL", "Hand-set weights"), ("Max-ent IRL", "Shortest (distance only)"), ("Learned RSF (A1)", "Hand-set weights")]:
        dd = (piv[a] - piv[b]).dropna(); bs = np.random.default_rng(0).choice(dd.values, (2000, len(dd))).mean(1)
        out.append(dict(a=a, b=b, mean_diff=dd.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n_pairs=len(dd), win_rate=(dd > 0).mean(), folds_a_wins=int((dd.groupby(level="quad").mean() > 0).sum())))
    pd.DataFrame(out).round(3).to_csv(f"{OUT}/paired.csv", index=False); print(pd.DataFrame(out).round(3).to_string()); log("done")
