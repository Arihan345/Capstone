"""A1 evaluation (scope version): learn road behaviour on OSM roads in three quadrants, test on real road trips in the fourth.
Five seeds (different test trips AND different training samples), per-fold hazard layer, full metrics, ablations, study-area subset.
Usage: python a1_eval.py [osm.json] [trips_per_quadrant=30] [seeds=5]"""
import os, json, sys, time, numpy as np, pandas as pd
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a1_metrics as M
from src import fastroute as fr
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
OSM = sys.argv[1] if len(sys.argv) > 1 else "data/raw/osm_roads_tile.json"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 30; SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
OUT = os.environ.get("A1_OUT", "a1_out"); os.makedirs(OUT, exist_ok=True)
STUDY = (76.15, 32.05, 76.45, 32.35)
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); log("layers", Ly.raw.shape, "land cover:", Ly.has_lc)
net = RN.RoadNet(OSM); log("network", net.n, "nodes", len(net.ways), "roads")
hand = {**fr.DEFAULT}; cal = {**fr.DEFAULT, **json.load(open("models/route_params.json"))}
base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1)
P = lambda d: {**base, **{k: v for k, v in d.items() if k in base}}
zero = {"w_slope": 0, "w_lsm": 0, "w_ridge": 0, "w_valley": 0, "w_stream": 0, "w_relief": 0, "slope_w": 0}
rows, coefs = [], {}
for seed in range(SEEDS):
    for q in range(4):
        Ly.lsm = folds[f"lsm_q{q}"]            # hazard layer trained WITHOUT this quadrant's landslides
        test = net.trips(N, seed=100 * seed + q, quad=q)
        train_xy = net.way_points([k for k in range(4) if k != q])
        if len(test) < 5 or len(train_xy) < 2000: log("seed", seed, "quad", q, "skipped"); continue
        models = {"Learned: terrain": S.fit_rsf(Ly, train_xy, False, True, seed=seed), "Learned: terrain, no hazard layer": S.fit_rsf(Ly, train_xy, False, False, seed=seed)}
        NO_ROAD_LC = [k for k in S.LC_CODES if k not in (50, 60)]    # drop built-up and bare ground: both contain the road surface itself
        if Ly.has_lc: models["Learned: terrain + land cover, no built-up or bare (circularity check)"] = S.fit_rsf(Ly, train_xy, NO_ROAD_LC, False, seed=seed)
        if Ly.has_lc: models["Learned: terrain + land cover"] = S.fit_rsf(Ly, train_xy, True, True, seed=seed); models["Learned: terrain + land cover, no hazard layer"] = S.fit_rsf(Ly, train_xy, True, False, seed=seed)
        if seed == 0: coefs[q] = {k: S.describe(m) for k, m in models.items()}
        methods = {"Shortest (distance only)": (R.linear_cell(Ly, {**hand, **zero}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0}),
                   "Hand-set weights": (R.linear_cell(Ly, hand), P({})), "Hand-set, no hazard term": (R.linear_cell(Ly, {**hand, "w_lsm": 0}), P({})),
                   "Calibrated on 10 study-area roads": (R.linear_cell(Ly, cal), P(cal))}
        for k, m in models.items(): methods[k] = (S.rsf_cell(Ly, m), P({}))
        study = net.trips(10, seed=100 * seed + q, quad=0, bbox=STUDY, min_km=4, max_km=15) if q == 0 else []
        for kind, tl in (("quadrant", test), ("study_area", study)):
            for i, tr in enumerate(tl):
                r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
                if not (len(r0) and len(r1)): continue
                for name, (cell, par) in methods.items():
                    path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
                    if path is None: continue
                    pxy = np.array([Ly.xy(a, b) for a, b in path]); rows.append(dict(seed=seed, quad=q, kind=kind, trip=i, km=tr["km"], method=name, **M.all_metrics(Ly, pxy, tr["xy"])))
        log(f"seed {seed} quadrant {q}: {len(test)} trips, {len(study)} study-area trips, {len(train_xy)} training points")
    pd.DataFrame(rows).to_csv(f"{OUT}/trips.csv", index=False)
df = pd.DataFrame(rows); df.to_csv(f"{OUT}/trips.csv", index=False); json.dump(coefs, open(f"{OUT}/rsf_coefficients.json", "w"), indent=1)
def seed_table(d, col):
    per = d.groupby(["method", "seed"])[col].mean().unstack(); return pd.DataFrame({"mean": per.mean(1), "sd_over_seeds": per.std(1, ddof=1), "min_seed": per.min(1), "max_seed": per.max(1)})
for kind in ("quadrant", "study_area"):
    d = df[df.kind == kind]
    if d.empty: continue
    tab = pd.concat({c: seed_table(d, c) for c in ["f150", "f300", "prec150", "rec150", "len_ratio", "frechet_m", "steep_pred", "bends_pred"]}, axis=1).round(3)
    tab.to_csv(f"{OUT}/summary_{kind}.csv"); print(f"\n== {kind}: {len(d)//d.method.nunique()} trip-method rows per method, {d.seed.nunique()} seeds"); print(tab[["f150", "f300", "prec150", "rec150"]].to_string())
    # paired difference on the same trips, with a bootstrap over trips and the per-seed spread of the difference
    piv = d.pivot_table(index=["seed", "quad", "trip"], columns="method", values="f150"); out = []
    for a, b in [("Learned: terrain + land cover", "Hand-set weights"), ("Learned: terrain + land cover", "Shortest (distance only)"), ("Learned: terrain + land cover", "Learned: terrain"), ("Learned: terrain + land cover, no built-up or bare (circularity check)", "Hand-set weights"), ("Learned: terrain + land cover, no built-up or bare (circularity check)", "Learned: terrain, no hazard layer"),
                 ("Learned: terrain + land cover", "Learned: terrain + land cover, no hazard layer"), ("Learned: terrain", "Hand-set weights"), ("Learned: terrain + land cover", "Calibrated on 10 study-area roads"),
                 ("Hand-set weights", "Hand-set, no hazard term"), ("Hand-set weights", "Shortest (distance only)")]:
        if a not in piv or b not in piv: continue
        dd = (piv[a] - piv[b]).dropna(); bs = np.random.default_rng(0).choice(dd.values, (2000, len(dd))).mean(1); ps = dd.groupby("seed").mean()
        out.append(dict(a=a, b=b, mean_diff=dd.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), seed_sd=ps.std(ddof=1), seeds_a_wins=int((ps > 0).sum()), n_pairs=len(dd), win_rate=(dd > 0).mean()))
    pd.DataFrame(out).round(3).to_csv(f"{OUT}/paired_{kind}.csv", index=False); print(pd.DataFrame(out).round(3).to_string())
byq = df[df.kind == "quadrant"].groupby(["quad", "method"])["f150"].mean().unstack().round(3); byq.to_csv(f"{OUT}/by_quadrant.csv"); print("\n", byq.T.to_string()); log("done")
