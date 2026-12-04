"""Builds and saves the route set used by A8 items 3, 4, 5: 4 quadrants x 3 pairs x (8 router presets + the real road), UTM xy, with the held-out hazard map of each quadrant.
Same pair selection as a7_gradient_test (seed 21, most winding first). Output a8/results/routes.pkl"""
import sys, pickle, numpy as np
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import twin as TW, a1_rsf as S
N = 3; T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); PR = T.presets(); out = []
for q in range(4):
    T.p = T.Ly.lsm = folds[f"lsm_q{q}"].astype("float32"); trips = T.net.trips(N * 4, min_km=6, max_km=16, seed=21, quad=q, min_direct=0.3)
    sc = sorted(trips, key=lambda tr: -tr["km"] / max(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000, 1e-6))[:N]
    for k, tr in enumerate(sc):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
        out.append(dict(quad=q, pair=k, name="Real road", xy=np.asarray(tr["xy"]), km=float(tr["km"])))
        for n, x in PR.items():
            p = T.route(x, s, t)
            if p is not None: out.append(dict(quad=q, pair=k, name=n, xy=np.asarray(p), km=None))
        print("pair", q, k, flush=True)
pickle.dump(out, open("a8/results/routes.pkl", "wb")); print(len(out), "routes saved")
