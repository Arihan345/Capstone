"""A1 evaluation: learn road behaviour from OSM roads in some quadrants, predict real road trips in a held-out quadrant."""
import os, json, sys, time, numpy as np, pandas as pd
from src import fastroute as fr
import a1_roadnet as RN, a1_router as R, a1_rsf as S
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
OSM = sys.argv[1] if len(sys.argv) > 1 else "data/raw/osm_roads_tile.json"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
Ly = S.load_layers(); log("layers", Ly.raw.shape, "land cover:", Ly.has_lc)
net = RN.RoadNet(OSM); log("road network nodes", net.n, "ways", len(net.ways))
hand = {**fr.DEFAULT}; cal = json.load(open("models/route_params.json")); cal = {**fr.DEFAULT, **cal.get("params", cal)}
base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1)
TAG = ""
if os.environ.get("GRADEAWARE"):   # gradient-aware router: design-gradient length charge + hard 10 percent local limit
    base.update(g_des=0.08, hard_grade=0.10, hard_w=300.0, smooth=3); TAG = "_gradeaware"
def P(d): return {**base, **{k: v for k, v in d.items() if k in base and k not in ("g_des", "hard_grade", "hard_w", "smooth")}}
rows = []; coefs = {}
for q in range(4):
    test = net.trips(N, seed=q, quad=q, min_km=float(os.environ.get('MINKM', 6)))
    if len(test) < 5: log("quadrant", q, "only", len(test), "trips; skipped"); continue
    train_xy = net.way_points([0,1,2,3] if os.environ.get('SMOKE') else [k for k in range(4) if k != q])
    if len(train_xy) < 2000: log("quadrant", q, "too little training road; skipped"); continue
    log(f"quadrant {q}: {len(test)} test trips, {len(train_xy)} training road points")
    models = {"RSF terrain": S.fit_rsf(Ly, train_xy, False)}
    if Ly.has_lc: models["RSF + land cover"] = S.fit_rsf(Ly, train_xy, True)
    coefs[q] = {k: S.describe(m) for k, m in models.items()}
    methods = {"Shortest (distance only)": (R.linear_cell(Ly, {**hand, "w_slope": 0, "w_lsm": 0, "w_ridge": 0, "w_valley": 0, "w_stream": 0, "w_relief": 0, "slope_w": 0}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0, "g_des": 0.0}),
               "Hand-set weights": (R.linear_cell(Ly, hand), P({})),
               "Calibrated on 10 study-area roads": (R.linear_cell(Ly, cal), P(cal))}
    for k, m in models.items(): methods[k] = (S.rsf_cell(Ly, m), P({}))
    for i, tr in enumerate(test):
        r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
        if not (len(r0) and len(r1)): continue
        for name, (cell, par) in methods.items():
            path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
            if path is None: continue
            pxy = np.array([Ly.xy(a, b) for a, b in path]); p, r, f150 = fr.f1_corridor(pxy, tr["xy"], 150); _, _, f300 = fr.f1_corridor(pxy, tr["xy"], 300)
            rows.append(dict(quad=q, trip=i, km=tr["km"], method=name, f150=f150, f300=f300))
    log("quadrant", q, "done")
df = pd.DataFrame(rows); df.to_csv(f"a1/results/a1_results_trips{TAG}.csv", index=False)
summ = df.groupby("method")[["f150", "f300"]].agg(["mean", "std", "count"]).round(3)
print(summ.to_string())
piv = df.pivot_table(index=["quad", "trip"], columns="method", values="f150")
ref = "Shortest (distance only)"; out = []
for m in piv.columns:
    if m == ref: continue
    d = (piv[m] - piv[ref]).dropna().values
    if len(d) < 5: continue
    bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
    out.append(dict(method=m, mean_gain_vs_shortest=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n=len(d), win_rate=(d > 0).mean()))
pd.DataFrame(out).round(3).to_csv(f"a1/results/a1_results_paired{TAG}.csv", index=False); print(pd.DataFrame(out).round(3).to_string())
by_q = df.groupby(["quad", "method"])["f150"].mean().unstack().round(3); by_q.to_csv(f"a1/results/a1_results_by_quadrant{TAG}.csv"); print(by_q.to_string())
json.dump(coefs, open(f"a1/results/a1_rsf_coefficients{TAG}.json", "w"), indent=1); log("done")
