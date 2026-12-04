"""A2 evaluation: what does a lifecycle objective change, relative to the learned (A1) route and to the real road?
For each held-out real-road trip (same trips and training as A1) it routes with: shortest, hand-set, learned (A1, circularity-safe features), lifecycle-optimal,
and blends of learned and lifecycle (lambda = share of the learned behaviour prior). Every path, including the real road, is scored with the same lifecycle
function; Monte Carlo over the placeholder rates gives the share of rate draws in which one alignment beats another.
Hazard used: the per-fold map for the test quadrant (no leakage), optionally shifted by a rain scenario from A3 (--scenario "heavy day (p95 of monsoon days)").
Usage: python a2_eval.py [trips_per_quadrant=20] [seeds=3] [--scenario NAME]"""
import os, sys, json, time, argparse, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "."]
import a1_roadnet as RN, a1_router as R, a1_rsf as S, a1_metrics as M, a2_lifecycle as L, a2_exposure as X
from src import fastroute as fr
ap = argparse.ArgumentParser(); ap.add_argument("n", nargs="?", type=int, default=20); ap.add_argument("seeds", nargs="?", type=int, default=3); ap.add_argument("--scenario", default=None)
ap.add_argument("--osm", default="data/raw/osm_roads_tile.json"); ap.add_argument("--out", default=os.environ.get("A2_OUT", "a2_out")); ap.add_argument("--rates", default=None, help="JSON file of rates to override the placeholders (e.g. from the PWD schedule)"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)
RATES = {**L.RATES, **(json.load(open(a.rates)) if a.rates else {})}
Ly = S.load_layers(); folds = np.load("models/tile_lsm_folds.npz"); net = RN.RoadNet(a.osm); expo, has_expo = X.exposure(Ly); log("layers ready; exposure data:", has_expo)
rain_delta = 0.0
if a.scenario:
    from a3_rain import RainModel
    j = json.load(open("models/rain_model.json")); rm = RainModel.from_json(j["model"]); rain_delta = rm.delta_logit(j["scenarios"][a.scenario]["raw_mm"]); log("rain scenario", a.scenario, "enabled:", rm.enabled, "delta logit", round(rain_delta, 3))
hand = {**fr.DEFAULT}; base = dict(grade_w=1.81, soft_grade=0.094, hard_grade=0.4, hard_w=16.358, earth_w=1.324, cross_pen=5.079, smooth=1); zero = {k: 0 for k in ("w_slope", "w_lsm", "w_ridge", "w_valley", "w_stream", "w_relief", "slope_w")}
SAFE_LC = [k for k in S.LC_CODES if k not in (50, 60)]; STUDY = (76.15, 32.05, 76.45, 32.35); LAMBDAS = (0.25, 0.5, 0.75)
rows = []
for seed in range(a.seeds):
    for q in range(4):
        lsm = folds[f"lsm_q{q}"]; p = lsm if rain_delta == 0 else 1 / (1 + np.exp(-(np.log(np.clip(lsm, 1e-6, 1 - 1e-6) / (1 - np.clip(lsm, 1e-6, 1 - 1e-6))) + rain_delta)))
        Ly.lsm = lsm; test = net.trips(a.n, seed=100 * seed + q, quad=q); train_xy = net.way_points([k for k in range(4) if k != q])
        if len(test) < 5 or len(train_xy) < 2000: continue
        m_safe = S.fit_rsf(Ly, train_xy, SAFE_LC, False, seed=seed); rsf = S.rsf_cell(Ly, m_safe); mR = float(np.median(rsf))
        life = L.lifecycle_cell(p, RATES); mL = float(np.median(life)); LP = L.lifecycle_router_params(RATES)
        methods = {"Shortest": (R.linear_cell(Ly, {**hand, **zero}), {**base, "grade_w": 0, "hard_w": 0, "earth_w": 0, "cross_pen": 0}), "Hand-set": (R.linear_cell(Ly, hand), base),
                   "Learned (A1)": (rsf, base), "Lifecycle-optimal": (life, {**base, **LP})}
        for lab, mult in (("no hazard term", 0.0), ("hazard weight x10", 10.0), ("hazard weight x100", 100.0)):   # sweep: when does landslide risk start to move the route?
            cell_h = L.lifecycle_cell(p * (mult > 0), {**RATES, "rho": RATES["rho"] * max(mult, 1.0)}); methods[f"Lifecycle, {lab}"] = (cell_h, {**base, **LP})
        for lam in LAMBDAS:
            f = (1 - lam) / mL; methods[f"Blend {int(lam*100)}% learned"] = (f * life + (lam / mR) * rsf, {**base, **{k: (v * f if k in ("grade_w", "hard_w", "earth_w", "cross_pen") else v) for k, v in LP.items()}})
        for i, tr in enumerate(test):
            r0, c0 = S.xy_to_rc(Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(Ly, tr["xy"][-1:])
            if not (len(r0) and len(r1)): continue
            paths = {"Real road": tr["xy"]}
            for name, (cell, par) in methods.items():
                path = R.route(Ly, cell, (r0[0], c0[0]), (r1[0], c1[0]), par, margin=60)
                if path is not None: paths[name] = np.array([Ly.xy(u, v) for u, v in path])
            if len(paths) < len(methods) + 1: continue
            names = list(paths); mets = [L.path_metrics(Ly, paths[n], p) for n in names]; mc = L.monte_carlo(mets, RATES, n=300, seed=1000 * seed + 10 * q + i)
            for j, n in enumerate(names):
                c = L.lifecycle(mets[j], RATES); f1 = M.all_metrics(Ly, paths[n], tr["xy"])["f150"] if n != "Real road" else 1.0
                rows.append(dict(seed=seed, quad=q, trip=i, km_real=tr["km"], method=n, f150=f1, **{k: c[k] for k in ("build", "maint", "repair", "closure", "user", "total", "events_per_year")}, length_km=mets[j]["length_km"], hz_km=mets[j]["hz_km"],
                                 mc_p10=float(np.percentile(mc[:, j], 10)), mc_p90=float(np.percentile(mc[:, j], 90)), **{f"mc_cheaper_than_real": float((mc[:, j] < mc[:, 0]).mean()), "mc_cheaper_than_learned": float((mc[:, j] < mc[:, names.index("Learned (A1)")]).mean())}))
        log(f"seed {seed} quadrant {q}: {len(test)} trips")
    pd.DataFrame(rows).to_csv(f"{a.out}/trips.csv", index=False)
df = pd.DataFrame(rows); df.to_csv(f"{a.out}/trips.csv", index=False)
if df.empty: sys.exit("no trips scored")
piv = df.pivot_table(index=["seed", "quad", "trip"], columns="method", values="total"); rel = piv.div(piv["Real road"], axis=0)
summ = pd.DataFrame({"npv_vs_real_road_mean": rel.mean(), "npv_vs_real_sd_over_seeds": rel.groupby(level=0).mean().std(ddof=1), "f150_mean": df.groupby("method").f150.mean(), "f150_sd_over_seeds": df.groupby(["method", "seed"]).f150.mean().groupby("method").std(ddof=1),
                     "repair_share": (df.groupby("method").repair.sum() / df.groupby("method").total.sum()), "closure_share": (df.groupby("method").closure.sum() / df.groupby("method").total.sum()), "events_per_year_per_trip": df.groupby("method").events_per_year.mean(), "hazard_km_mean": df.groupby("method").hz_km.mean(), "length_km_mean": df.groupby("method").length_km.mean(),
                     "mc_p_cheaper_than_real": df.groupby("method").mc_cheaper_than_real.mean(), "mc_p_cheaper_than_learned": df.groupby("method").mc_cheaper_than_learned.mean()}).round(3)
summ.to_csv(f"{a.out}/summary.csv"); print(summ.to_string())
d = (rel["Lifecycle-optimal"] - rel["Learned (A1)"]).dropna(); bs = np.random.default_rng(0).choice(d.values, (2000, len(d))).mean(1)
print(f"\nLifecycle-optimal minus learned, NPV as a share of the real road's NPV: {d.mean():+.3f} (95% interval {np.percentile(bs,2.5):+.3f} to {np.percentile(bs,97.5):+.3f}) over {len(d)} trips")
print("\nReading guide: a route that minimises the lifecycle objective beats the real road on that objective BY CONSTRUCTION (same DEM, same formula), so the real-road column is a sanity check, not a saving.")
print("The informative comparisons are (i) lifecycle vs learned on the same objective, (ii) the hazard-weight sweep, and (iii) the F1 cost of each objective.")
d2 = (df[df.method == "Lifecycle-optimal"].set_index(["seed", "quad", "trip"]).f150 - df[df.method == "Learned (A1)"].set_index(["seed", "quad", "trip"]).f150).dropna(); print(f"Corridor F1 cost of the lifecycle objective: {d2.mean():+.3f}")
json.dump(dict(rates=RATES, scenario=a.scenario, rain_delta_logit=rain_delta, exposure_used=has_expo, note="Rates are placeholders in relative units; only ratios are meaningful."), open(f"{a.out}/settings.json", "w"), indent=1); log("done")
