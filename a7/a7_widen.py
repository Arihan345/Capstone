"""Wider validation of the integrated evaluator: origin-destination pairs from ALL four quadrants of the home tile (not just the 30 km study area), each scored with the quadrant's held-out hazard map.
Compares the real road with three searched presets on the six objectives and the geometry measures; no NSGA-II here (the question is whether the study-area findings hold elsewhere, at low cost).
Usage: PYTHONPATH=. python a7/a7_widen.py [pairs_per_quadrant=6]"""
import sys, json, numpy as np, pandas as pd
sys.path[:0] = ["a1", "a2", "a3", "a6", "a7", "."]
import twin as TW, a1_rsf as S
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
T = TW.Twin("baseline"); folds = np.load("models/tile_lsm_folds.npz"); PR = T.presets(); rows = []
for q in range(4):
    T.p = T.Ly.lsm = folds[f"lsm_q{q}"].astype("float32"); trips = T.net.trips(N * 4, min_km=6, max_km=16, seed=21, quad=q, min_direct=0.3)
    sc = sorted(trips, key=lambda tr: -tr["km"] / max(np.hypot(*(tr["xy"][-1] - tr["xy"][0])) / 1000, 1e-6))[:N]
    for k, tr in enumerate(sc):
        r0, c0 = S.xy_to_rc(T.Ly, tr["xy"][:1]); r1, c1 = S.xy_to_rc(T.Ly, tr["xy"][-1:]); s, t = (int(r0[0]), int(c0[0])), (int(r1[0]), int(c1[0]))
        fr, ir = T.evaluate_path(tr["xy"]); base = dict(quad=q, pair=k, real_km=tr["km"], real_dev_m=ir["development_m"])
        rows.append({**base, "route": "Real road", **dict(zip(TW.OBJ, fr)), "length_km": ir["length_km"], "development_m": ir["development_m"], "hairpins": ir["hairpins_needed"]})
        for name in ("Hand-set", "Learned (A1)", "Risk-averse"):
            p = T.route(PR[name], s, t)
            if p is None: continue
            f, i = T.evaluate_path(p); rows.append({**base, "route": name, **dict(zip(TW.OBJ, f)), "length_km": i["length_km"], "development_m": i["development_m"], "hairpins": i["hairpins_needed"]})
        print(q, k, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("a7/results/widen.csv", index=False)
real = df[df.route == "Real road"].set_index(["quad", "pair"]); out = {}
for name in ("Hand-set", "Learned (A1)", "Risk-averse"):
    x = df[df.route == name].set_index(["quad", "pair"]); j = x.join(real, rsuffix="_real", how="inner")
    out[name] = dict(n=len(j), cost_ratio_median=float((j.cost / j.cost_real).median()), cheaper_share=float((j.cost < j.cost_real).mean()), risk_lower_share=float((j.landslide_risk < j.landslide_risk_real).mean()), flood_lower_share=float((j.flood_exposure < j.flood_exposure_real).mean()),
                     people_lower_share=float((j.neg_people_served > j.neg_people_served_real).mean()), dev_median=float(j.development_m.median()), real_dev_median=float(j.development_m_real.median()), beats_real_on_all=float(((j[TW.OBJ] <= j[[o + "_real" for o in TW.OBJ]].values).all(axis=1)).mean()))
json.dump(out, open("a7/results/widen_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
