"""Held-out test of route accuracy against real roads.
 1. 5-fold cross-validation over the roads in data/raw/ref_roads.json (search weights on 4/5 of roads, test on the rest)
 2. Compare against two baselines on the SAME held-out roads: shortest path, and the hand-set weights used so far
 3. Fit final weights on all roads and save them to models/route_params.json
Usage: python run_calibration.py   (a few minutes; uses all CPU cores)"""
import json, sys, time, numpy as np, pandas as pd
from multiprocessing import Pool, cpu_count
from pathlib import Path
from src import prep, fastroute as fr, calibrate as cal

SHORTEST = dict(w_slope=0, w_lsm=0, w_ridge=0, w_valley=0, w_stream=0, w_relief=0, w_len=1.0, grade_w=0, hard_w=0,
                earth_w=0, cross_pen=0, slope_w=0, smooth=3, nbrs=8)
_G = {}
def _init():
    L = prep.load_layers(); _G["Ly"] = fr.Layers(L); _G["roads"] = cal.load_roads(_G["Ly"])

def _eval(Ly, roads, names, p):
    out = {}
    for n in names:
        r = roads[n]; path = fr.route(Ly, r["s"], r["g"], p)
        xy = [Ly.xy(a, b) for a, b in path] if path else [Ly.xy(*r["s"])]
        P, R, F = fr.f1_corridor(xy, r["xy"], 150); out[n] = (P, R, F, fr.f1_corridor(xy, r["xy"], 300)[2])
    return out

def _fold(args):
    k, train, test, nr, nf = args
    Ly, roads = _G["Ly"], _G["roads"]
    best, bs = cal.search(Ly, {n: roads[n] for n in train}, n_random=nr, n_refine=nf, seed=k)
    return k, test, best, bs, {"calibrated": _eval(Ly, roads, test, best), "default weights": _eval(Ly, roads, test, fr.DEFAULT),
                               "shortest path": _eval(Ly, roads, test, SHORTEST)}

if __name__ == "__main__":
    t0 = time.time(); _init(); names = list(_G["roads"])
    print(f"{len(names)} real roads:", names)
    if len(names) < 4: sys.exit("Need at least 4 roads in data/raw/ref_roads.json (run fetch_roads.py).")
    rng = np.random.default_rng(0); order = list(rng.permutation(names)); K = min(5, len(names))
    folds = [order[i::K] for i in range(K)]
    jobs = [(k, [n for n in names if n not in folds[k]], folds[k], 60, 60) for k in range(K)]
    with Pool(min(K, cpu_count()), initializer=_init) as pool: res = pool.map(_fold, jobs)
    rows = []
    for k, test, best, bs, ev in res:
        for method, d in ev.items():
            for n, (P, R, F, F300) in d.items(): rows.append(dict(road=n, fold=k, method=method, precision150=P, recall150=R, F1_150=F, F1_300=F300))
    df = pd.DataFrame(rows); Path("output").mkdir(exist_ok=True); df.to_csv("output/calibration_heldout.csv", index=False)
    print("\nHeld-out roads (each road scored by weights that never saw it):")
    print(df.groupby("method")[["precision150", "recall150", "F1_150", "F1_300"]].agg(["mean", "std"]).round(3).to_string())
    print("\nPer road F1@150:"); print(df.pivot(index="road", columns="method", values="F1_150").round(2).to_string())
    # final fit on everything
    Ly, roads = _G["Ly"], _G["roads"]
    best, bs = cal.search(Ly, roads, n_random=100, n_refine=100, seed=99)
    print(f"\nFinal weights fitted on all {len(names)} roads (in-sample F1@150 {bs:.3f}):")
    best = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best.items()}; print(best)
    Path("models").mkdir(exist_ok=True); json.dump(best, open("models/route_params.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s")
